//! Universal TaskManager: scheduler, dispatcher, executors, metrics and lifecycle.

use crate::infra::task_manager::cancellation::CancellationToken;
use crate::infra::task_manager::classification::{Complexity, Priority, Workload};
use crate::infra::task_manager::metrics::{MetricsCollector, TaskStats};
use crate::infra::task_manager::queues::priority::{PriorityQueue, QueueItem, SchedulerPolicy};
use crate::infra::task_manager::resources::{ResourceLimits, TaskManagerConfig};
use crate::infra::task_manager::task::{BoxedTaskResult, TaskHandle, TaskInner, TaskMeta};
use crate::infra::task_manager::task_state::{TaskError, TaskState};
use crate::infra::task_manager::workers::compute::ComputePool;
use crate::infra::task_manager::workers::io::IoExecutor;
use crate::infra::task_manager::workers::{
    panic_payload_to_string, AsyncTaskFn, BlockingTaskFn, DispatchWork,
};
use std::collections::HashMap;
use std::future::Future;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Submission options shared by all executor kinds.
#[derive(Debug, Clone)]
pub struct TaskOptions {
    pub name: Option<String>,
    pub complexity: Complexity,
    pub priority: Priority,
    pub workload: Workload,
    pub timeout_ms: Option<u64>,
}

impl Default for TaskOptions {
    fn default() -> Self {
        Self {
            name: None,
            complexity: Complexity::DEFAULT,
            priority: Priority::DEFAULT,
            workload: Workload::General,
            timeout_ms: None,
        }
    }
}

impl TaskOptions {
    pub fn compute() -> Self {
        Self {
            workload: Workload::Compute,
            ..Self::default()
        }
    }

    pub fn io() -> Self {
        Self {
            workload: Workload::Io,
            ..Self::default()
        }
    }

    pub fn with_name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    pub fn with_complexity(mut self, complexity: Complexity) -> Self {
        self.complexity = complexity;
        self
    }

    pub fn with_priority(mut self, priority: Priority) -> Self {
        self.priority = priority;
        self
    }

    pub fn with_timeout_ms(mut self, timeout_ms: u64) -> Self {
        self.timeout_ms = Some(timeout_ms);
        self
    }
}

struct DispatchJob {
    task: Arc<TaskInner>,
    is_io: bool,
    work: DispatchWork,
}

struct SchedulerState {
    queue: PriorityQueue<DispatchJob>,
}

pub struct ManagerInner {
    config: TaskManagerConfig,
    next_id: AtomicU64,
    tasks: RwLock<HashMap<u64, Arc<TaskInner>>>,
    scheduler: Mutex<SchedulerState>,
    sched_cv: Condvar,
    metrics: Arc<MetricsCollector>,
    compute: ComputePool,
    io: IoExecutor,
    active_slots: AtomicUsize,
    shutdown_requested: AtomicBool,
    stop_dispatcher: AtomicBool,
    stop_housekeeper: AtomicBool,
    dispatcher_handle: Mutex<Option<JoinHandle<()>>>,
    housekeeper_handle: Mutex<Option<JoinHandle<()>>>,
}

impl ManagerInner {
    fn new(config: TaskManagerConfig) -> Arc<Self> {
        let compute_workers = config.compute_workers();
        let io_workers = config.effective_io_workers();
        let queue_size = config.effective_queue_size();
        let policy = SchedulerPolicy {
            priority_levels: config.priority_levels,
            aging_ms: config.aging_ms,
            strategy: config.strategy,
        };
        let compute = ComputePool::new(compute_workers);
        let io = IoExecutor::new(io_workers, io_workers.saturating_mul(4).max(8));
        Arc::new(Self {
            config,
            next_id: AtomicU64::new(1),
            tasks: RwLock::new(HashMap::new()),
            scheduler: Mutex::new(SchedulerState {
                queue: PriorityQueue::new(queue_size, policy),
            }),
            sched_cv: Condvar::new(),
            metrics: Arc::new(MetricsCollector::default()),
            compute,
            io,
            active_slots: AtomicUsize::new(0),
            shutdown_requested: AtomicBool::new(false),
            stop_dispatcher: AtomicBool::new(false),
            stop_housekeeper: AtomicBool::new(false),
            dispatcher_handle: Mutex::new(None),
            housekeeper_handle: Mutex::new(None),
        })
    }

    fn start_threads(self: &Arc<Self>) {
        let inner = self.clone();
        let dispatcher = thread::Builder::new()
            .name("datacode-task-dispatcher".to_string())
            .spawn(move || inner.dispatcher_loop())
            .expect("failed to spawn task dispatcher");
        *self
            .dispatcher_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(dispatcher);

        let inner = self.clone();
        let housekeeper = thread::Builder::new()
            .name("datacode-task-housekeeper".to_string())
            .spawn(move || inner.housekeeper_loop())
            .expect("failed to spawn task housekeeper");
        *self
            .housekeeper_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some(housekeeper);
    }

    fn release_active(self: &Arc<Self>) {
        self.active_slots.fetch_sub(1, Ordering::AcqRel);
        self.sched_cv.notify_all();
    }

    fn dispatcher_loop(self: Arc<Self>) {
        loop {
            let job = {
                let mut guard = self.scheduler.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if self.stop_dispatcher.load(Ordering::Acquire) {
                        return;
                    }
                    let max_concurrent = self.config.effective_max_concurrent();
                    if !guard.queue.is_empty()
                        && self.active_slots.load(Ordering::Acquire) < max_concurrent
                    {
                        if let Some(item) = guard.queue.pop_next(Instant::now()) {
                            self.active_slots.fetch_add(1, Ordering::AcqRel);
                            break item;
                        }
                    }
                    let wait = if guard.queue.is_empty() {
                        Duration::from_millis(100)
                    } else {
                        // Active slots are full; completion notifies the condvar.
                        Duration::from_millis(100)
                    };
                    let (g, _) = self
                        .sched_cv
                        .wait_timeout(guard, wait)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = g;
                }
            };
            self.dispatch(job);
        }
    }

    fn dispatch(self: &Arc<Self>, item: QueueItem<DispatchJob>) {
        let job = item.payload;
        if job.task.status().is_terminal() {
            self.release_active();
            return;
        }
        if !job.task.mark_running() {
            self.release_active();
            return;
        }
        self.metrics.record_dispatched(job.is_io);
        if job.is_io {
            let inner = self.clone();
            self.io
                .dispatch(job.task, job.work, Box::new(move || inner.release_active()));
        } else {
            let inner = self.clone();
            let task = job.task;
            let token = task.token();
            let work = job.work;
            let _ = self.compute.execute(Box::new(move || {
                if !task.status().is_terminal() {
                    run_blocking_work(task, work, token);
                }
                inner.release_active();
            }));
        }
    }

    fn housekeeper_loop(self: Arc<Self>) {
        while !self.stop_housekeeper.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(10));
            self.sweep_timeouts();
            self.cleanup_finished();
        }
    }

    fn sweep_timeouts(&self) {
        let now = Instant::now();
        let snapshot: Vec<Arc<TaskInner>> = {
            let map = self.tasks.read().unwrap_or_else(|e| e.into_inner());
            map.values().cloned().collect()
        };
        for task in snapshot {
            if !task.status().is_terminal() && task.is_expired(now) {
                task.timeout_now();
            }
        }
    }

    fn cleanup_finished(&self) {
        let ttl = Duration::from_millis(self.config.completed_ttl_ms);
        let retention = self.config.completed_retention;
        let now = Instant::now();
        let mut to_remove: Vec<(u64, Instant)> = Vec::new();
        {
            let map = self.tasks.read().unwrap_or_else(|e| e.into_inner());
            for (id, task) in map.iter() {
                if let Some(finished) = task.finished_at() {
                    to_remove.push((*id, finished));
                }
            }
        }
        to_remove.sort_by_key(|(_, t)| *t);
        let mut remove_ids: Vec<u64> = Vec::new();
        for (id, finished) in &to_remove {
            if ttl > Duration::ZERO && now.saturating_duration_since(*finished) >= ttl {
                remove_ids.push(*id);
            }
        }
        if to_remove.len() > retention {
            let excess = to_remove.len() - retention;
            for (id, _) in to_remove.iter().take(excess) {
                if !remove_ids.contains(id) {
                    remove_ids.push(*id);
                }
            }
        }
        if !remove_ids.is_empty() {
            let mut map = self.tasks.write().unwrap_or_else(|e| e.into_inner());
            for id in remove_ids {
                map.remove(&id);
            }
        }
    }

    fn register_task(&self, meta: TaskMeta, timeout_ms: u64) -> Arc<TaskInner> {
        let token = CancellationToken::new();
        let outer = meta.clone();
        let task = Arc::new(TaskInner::new(
            meta,
            token,
            self.metrics.clone(),
            timeout_ms,
        ));
        {
            let mut map = self.tasks.write().unwrap_or_else(|e| e.into_inner());
            map.insert(outer.id, task.clone());
        }
        self.metrics.record_submitted();
        task
    }
}

impl Drop for ManagerInner {
    fn drop(&mut self) {
        self.stop_housekeeper.store(true, Ordering::Release);
    }
}

fn run_blocking_work(task: Arc<TaskInner>, work: DispatchWork, token: CancellationToken) {
    match work {
        DispatchWork::Blocking(job) => {
            let outcome = catch_unwind(AssertUnwindSafe(|| job(token)));
            match outcome {
                Ok(Ok(value)) => {
                    task.complete_boxed(value);
                }
                Ok(Err(err)) => {
                    task.fail(err);
                }
                Err(payload) => {
                    task.fail(TaskError::Panicked(panic_payload_to_string(payload)));
                }
            }
        }
        DispatchWork::Async(_) => {
            task.fail(TaskError::Failed(
                "async job dispatched to compute pool".to_string(),
            ));
        }
    }
}

/// Universal TaskManager. Cheap to clone (`Arc` internally) and `Send + Sync`.
#[derive(Clone)]
pub struct TaskManager {
    inner: Arc<ManagerInner>,
}

impl TaskManager {
    /// Process-wide default manager configured from `datacode.toml`/`dpm.toml`/env.
    pub fn global() -> &'static TaskManager {
        static GLOBAL: std::sync::OnceLock<TaskManager> = std::sync::OnceLock::new();
        GLOBAL.get_or_init(|| TaskManager::new(TaskManagerConfig::load_default()))
    }

    pub fn new(config: TaskManagerConfig) -> Self {
        let inner = ManagerInner::new(config);
        inner.start_threads();
        Self { inner }
    }

    pub fn config(&self) -> &TaskManagerConfig {
        &self.inner.config
    }

    pub fn resource_limits(&self) -> ResourceLimits {
        ResourceLimits::from_config(&self.inner.config)
    }

    pub fn stats(&self) -> TaskStats {
        let (queued, capacity) = {
            let guard = self
                .inner
                .scheduler
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            (guard.queue.len() as u64, guard.queue.capacity() as u64)
        };
        self.inner.metrics.snapshot(
            queued,
            capacity,
            self.inner.config.effective_max_concurrent() as u64,
            self.inner.io.workers() as u64,
            self.inner.compute.workers() as u64,
        )
    }

    pub fn status(&self, id: u64) -> Option<TaskState> {
        self.inner
            .tasks
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .map(|t| t.status())
    }

    pub fn error(&self, id: u64) -> Option<TaskError> {
        self.inner
            .tasks
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .and_then(|t| t.error())
    }

    pub fn meta(&self, id: u64) -> Option<TaskMeta> {
        self.inner
            .tasks
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .map(|t| t.meta().clone())
    }

    pub fn get<T>(&self, id: u64) -> Option<TaskHandle<T>> {
        let inner = self
            .inner
            .tasks
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .cloned()?;
        Some(TaskHandle::from_inner(inner))
    }

    fn lookup_inner(&self, id: u64) -> Result<Arc<TaskInner>, TaskError> {
        self.inner
            .tasks
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(&id)
            .cloned()
            .ok_or(TaskError::NotFound(id))
    }

    pub fn wait(&self, id: u64) -> Result<(), TaskError> {
        self.lookup_inner(id)?.wait_outcome()
    }

    pub fn wait_timeout(&self, id: u64, timeout: Duration) -> Result<(), TaskError> {
        let task = self.lookup_inner(id)?;
        match task.wait_terminal_timeout(timeout) {
            Some(_) => task.wait_outcome(),
            None => Err(TaskError::TimedOut),
        }
    }

    pub fn result<T: Send + 'static>(&self, id: u64) -> Result<T, TaskError> {
        let inner = self.lookup_inner(id)?;
        let handle: TaskHandle<T> = TaskHandle::from_inner(inner);
        handle.result()
    }

    /// Cancel a task: removes queued tasks from the scheduler, or marks a
    /// running task cancelled and signals its cooperative token.
    pub fn cancel(&self, id: u64) -> bool {
        let task = match self.lookup_inner(id) {
            Ok(t) => t,
            Err(_) => return false,
        };
        {
            let mut guard = self
                .inner
                .scheduler
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(item) = guard.queue.remove_by_id(id) {
                let cancelled = task.cancel_queued();
                self.inner.sched_cv.notify_all();
                // TaskInner::finalize already recorded the queued cancellation.
                drop(item);
                return cancelled;
            }
        }
        let ok = task.cancel();
        if ok {
            self.inner.sched_cv.notify_all();
        }
        ok
    }

    fn submit_dispatch<T: Send + Sync + 'static>(
        &self,
        opts: TaskOptions,
        is_io: bool,
        work: DispatchWork,
    ) -> Result<TaskHandle<T>, TaskError> {
        if self.inner.shutdown_requested.load(Ordering::Acquire) {
            self.inner.metrics.record_rejected();
            return Err(TaskError::Rejected(
                "task manager is shutting down".to_string(),
            ));
        }
        let workload = if is_io && opts.workload == Workload::General {
            Workload::Io
        } else if !is_io && opts.workload == Workload::General {
            Workload::Compute
        } else {
            opts.workload
        };
        let timeout_ms = opts
            .timeout_ms
            .unwrap_or(self.inner.config.default_timeout_ms);
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        let meta = TaskMeta {
            id,
            name: opts.name.clone(),
            complexity: opts.complexity,
            priority: Priority::new(
                opts.priority.value(),
                self.inner.config.priority_levels.max(1),
            ),
            workload,
        };
        let task = self.inner.register_task(meta.clone(), timeout_ms);
        let job = DispatchJob {
            task: task.clone(),
            is_io,
            work,
        };
        let class = meta.complexity.task_class();
        let queue_item = QueueItem {
            id,
            class,
            priority: meta.priority,
            enqueued_at: Instant::now(),
            payload: job,
        };
        let push_result = {
            let mut guard = self
                .inner
                .scheduler
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            guard.queue.push(queue_item)
        };
        if let Err(item) = push_result {
            drop(item);
            self.inner
                .tasks
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .remove(&id);
            self.inner.metrics.record_rejected();
            return Err(TaskError::Rejected(
                "task queue is full (backpressure)".to_string(),
            ));
        }
        if timeout_ms > 0 {
            // Nothing else to do here; housekeeper and wait paths enforce it.
        }
        self.inner.sched_cv.notify_all();
        Ok(TaskHandle::from_inner(task))
    }

    /// Submit a blocking compute job to the bounded CPU worker pool.
    pub fn submit_compute<F, T>(&self, opts: TaskOptions, f: F) -> Result<TaskHandle<T>, TaskError>
    where
        F: FnOnce(CancellationToken) -> T + Send + 'static,
        T: Send + Sync + 'static,
    {
        let is_io = opts.workload.is_io();
        let work: BlockingTaskFn = Box::new(move |token| Ok(Box::new(f(token)) as BoxedTaskResult));
        self.submit_dispatch(opts, is_io, DispatchWork::Blocking(work))
    }

    /// Submit a blocking compute job that can fail explicitly.
    pub fn submit_compute_try<F, T>(
        &self,
        opts: TaskOptions,
        f: F,
    ) -> Result<TaskHandle<T>, TaskError>
    where
        F: FnOnce(CancellationToken) -> Result<T, TaskError> + Send + 'static,
        T: Send + Sync + 'static,
    {
        let is_io = opts.workload.is_io();
        let work: BlockingTaskFn =
            Box::new(move |token| f(token).map(|v| Box::new(v) as BoxedTaskResult));
        self.submit_dispatch(opts, is_io, DispatchWork::Blocking(work))
    }

    /// Submit a blocking IO job to the shared Tokio runtime (bounded IO threads).
    pub fn submit_io<F, T>(&self, opts: TaskOptions, f: F) -> Result<TaskHandle<T>, TaskError>
    where
        F: FnOnce(CancellationToken) -> T + Send + 'static,
        T: Send + Sync + 'static,
    {
        let mut opts = opts;
        if opts.workload == Workload::General {
            opts.workload = Workload::Io;
        }
        let work: BlockingTaskFn = Box::new(move |token| Ok(Box::new(f(token)) as BoxedTaskResult));
        self.submit_dispatch(opts, true, DispatchWork::Blocking(work))
    }

    /// Submit a blocking IO job that can fail explicitly.
    pub fn submit_io_try<F, T>(&self, opts: TaskOptions, f: F) -> Result<TaskHandle<T>, TaskError>
    where
        F: FnOnce(CancellationToken) -> Result<T, TaskError> + Send + 'static,
        T: Send + Sync + 'static,
    {
        let mut opts = opts;
        if opts.workload == Workload::General {
            opts.workload = Workload::Io;
        }
        let work: BlockingTaskFn =
            Box::new(move |token| f(token).map(|v| Box::new(v) as BoxedTaskResult));
        self.submit_dispatch(opts, true, DispatchWork::Blocking(work))
    }

    /// Submit an async IO job (future) on the shared Tokio runtime.
    pub fn submit_io_future<F, Fut, T>(
        &self,
        opts: TaskOptions,
        make_future: F,
    ) -> Result<TaskHandle<T>, TaskError>
    where
        F: FnOnce(CancellationToken) -> Fut + Send + 'static,
        Fut: Future<Output = T> + Send + 'static,
        T: Send + Sync + 'static,
    {
        let mut opts = opts;
        if opts.workload == Workload::General {
            opts.workload = Workload::Io;
        }
        let work: AsyncTaskFn = Box::new(move |token| {
            let fut = make_future(token);
            Box::pin(async move {
                let value = fut.await;
                Ok(Box::new(value) as BoxedTaskResult)
            })
        });
        self.submit_dispatch(opts, true, DispatchWork::Async(work))
    }

    /// Alias for [`Self::submit_io_future`].
    pub fn submit_async<F, Fut, T>(
        &self,
        opts: TaskOptions,
        make_future: F,
    ) -> Result<TaskHandle<T>, TaskError>
    where
        F: FnOnce(CancellationToken) -> Fut + Send + 'static,
        Fut: Future<Output = T> + Send + 'static,
        T: Send + Sync + 'static,
    {
        self.submit_io_future(opts, make_future)
    }

    /// Submit an async IO job that can fail explicitly.
    pub fn submit_io_future_try<F, Fut, T>(
        &self,
        opts: TaskOptions,
        make_future: F,
    ) -> Result<TaskHandle<T>, TaskError>
    where
        F: FnOnce(CancellationToken) -> Fut + Send + 'static,
        Fut: Future<Output = Result<T, TaskError>> + Send + 'static,
        T: Send + Sync + 'static,
    {
        let mut opts = opts;
        if opts.workload == Workload::General {
            opts.workload = Workload::Io;
        }
        let work: AsyncTaskFn = Box::new(move |token| {
            let fut = make_future(token);
            Box::pin(async move { fut.await.map(|v| Box::new(v) as BoxedTaskResult) })
        });
        self.submit_dispatch(opts, true, DispatchWork::Async(work))
    }

    /// Register an external (VM-bound) task that will be completed by the VM
    /// owner thread. The global manager only stores metadata and state.
    pub fn register_external_task(
        &self,
        opts: TaskOptions,
        timeout_ms: Option<u64>,
    ) -> Result<Arc<TaskInner>, TaskError> {
        if self.inner.shutdown_requested.load(Ordering::Acquire) {
            self.inner.metrics.record_rejected();
            return Err(TaskError::Rejected(
                "task manager is shutting down".to_string(),
            ));
        }
        // Backpressure: bound the number of queued tasks across the manager.
        let queued = {
            let map = self.inner.tasks.read().unwrap_or_else(|e| e.into_inner());
            map.values()
                .filter(|t| t.status() == TaskState::Queued)
                .count()
        };
        if queued >= self.inner.config.effective_queue_size() {
            self.inner.metrics.record_rejected();
            return Err(TaskError::Rejected(
                "task queue is full (backpressure)".to_string(),
            ));
        }
        let timeout_ms = timeout_ms
            .or(opts.timeout_ms)
            .unwrap_or(self.inner.config.default_timeout_ms);
        let id = self.inner.next_id.fetch_add(1, Ordering::Relaxed);
        let meta = TaskMeta {
            id,
            name: opts.name.clone(),
            complexity: opts.complexity,
            priority: Priority::new(
                opts.priority.value(),
                self.inner.config.priority_levels.max(1),
            ),
            workload: opts.workload,
        };
        Ok(self.inner.register_task(meta, timeout_ms))
    }

    /// Complete an external task without a Send payload (VM-bound result).
    pub fn complete_external(&self, task: &Arc<TaskInner>) -> bool {
        task.complete_external()
    }

    pub fn fail_external(&self, task: &Arc<TaskInner>, error: TaskError) -> bool {
        task.fail(error)
    }

    pub fn cancel_external(&self, task: &Arc<TaskInner>) -> bool {
        task.cancel()
    }

    /// Graceful shutdown: stop accepting new work, drain queued/active tasks
    /// up to `timeout`, cancel the remainder, then stop worker/dispatcher threads.
    pub fn shutdown(&self, timeout: Duration) {
        self.inner.shutdown_requested.store(true, Ordering::Release);
        let deadline = Instant::now() + timeout;
        loop {
            let empty = {
                let guard = self
                    .inner
                    .scheduler
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                guard.queue.is_empty()
            };
            let active = self.inner.active_slots.load(Ordering::Acquire);
            if empty && active == 0 {
                break;
            }
            if Instant::now() >= deadline {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        // Cancel anything that did not finish within the timeout.
        let remaining: Vec<Arc<TaskInner>> = {
            let map = self.inner.tasks.read().unwrap_or_else(|e| e.into_inner());
            map.values()
                .filter(|t| !t.status().is_terminal())
                .cloned()
                .collect()
        };
        for task in remaining {
            task.cancel();
        }
        // Drop queued jobs that were only marked terminal.
        {
            let mut guard = self
                .inner
                .scheduler
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            let _ = guard.queue.clear();
        }
        self.inner.stop_dispatcher.store(true, Ordering::Release);
        self.inner.sched_cv.notify_all();
        if let Some(handle) = self
            .inner
            .dispatcher_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = handle.join();
        }
        self.inner.stop_housekeeper.store(true, Ordering::Release);
        if let Some(handle) = self
            .inner
            .housekeeper_handle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = handle.join();
        }
        self.inner.compute.shutdown();
    }
}
