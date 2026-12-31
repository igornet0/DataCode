//! Task state, handles and single-consumer result semantics.

use crate::infra::task_manager::cancellation::CancellationToken;
use crate::infra::task_manager::classification::{Complexity, Priority, Workload};
use crate::infra::task_manager::metrics::MetricsCollector;
use crate::infra::task_manager::task_state::{TaskError, TaskState};
use std::any::Any;
use std::marker::PhantomData;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

/// Type-erased result stored by the Rust task manager (Send + Sync only).
pub type BoxedTaskResult = Box<dyn Any + Send + Sync>;

/// Static metadata attached to every task.
#[derive(Debug, Clone)]
pub struct TaskMeta {
    pub id: u64,
    pub name: Option<String>,
    pub complexity: Complexity,
    pub priority: Priority,
    pub workload: Workload,
}

impl TaskMeta {
    pub fn class(&self) -> crate::infra::task_manager::classification::TaskClass {
        self.complexity.task_class()
    }
}

struct TaskRecord {
    state: TaskState,
    /// `Some(Ok(value))` for Rust tasks, `Some(Err(error))` for failures, and
    /// `None` for completed VM-bound tasks whose payload lives in the VM's
    /// thread-local result registry.
    result: Option<Result<BoxedTaskResult, TaskError>>,
    consumed: bool,
    created_at: Instant,
    started_at: Option<Instant>,
    finished_at: Option<Instant>,
    queue_wait_ns: u64,
    execution_ns: u64,
    metrics_finished: bool,
    timeout_ms: u64,
}

/// Shared state of one task. Send + Sync.
pub struct TaskInner {
    meta: TaskMeta,
    token: CancellationToken,
    record: Mutex<TaskRecord>,
    cv: Condvar,
    metrics: Arc<MetricsCollector>,
}

impl TaskInner {
    pub fn new(
        meta: TaskMeta,
        token: CancellationToken,
        metrics: Arc<MetricsCollector>,
        timeout_ms: u64,
    ) -> Self {
        Self {
            meta,
            token,
            record: Mutex::new(TaskRecord {
                state: TaskState::Queued,
                result: None,
                consumed: false,
                created_at: Instant::now(),
                started_at: None,
                finished_at: None,
                queue_wait_ns: 0,
                execution_ns: 0,
                metrics_finished: false,
                timeout_ms,
            }),
            cv: Condvar::new(),
            metrics,
        }
    }

    pub fn meta(&self) -> &TaskMeta {
        &self.meta
    }

    pub fn id(&self) -> u64 {
        self.meta.id
    }

    pub fn token(&self) -> CancellationToken {
        self.token.clone()
    }

    pub fn timeout_ms(&self) -> u64 {
        self.record
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .timeout_ms
    }

    /// Mark the task as running. Returns false when it is already terminal.
    pub fn mark_running(&self) -> bool {
        let mut rec = self.record.lock().unwrap_or_else(|e| e.into_inner());
        if rec.state != TaskState::Queued {
            return false;
        }
        let now = Instant::now();
        rec.state = TaskState::Running;
        rec.started_at = Some(now);
        rec.queue_wait_ns = now.saturating_duration_since(rec.created_at).as_nanos() as u64;
        self.metrics.record_started();
        true
    }

    /// True once the task reached a terminal state (including cancellation/timeout).
    pub fn is_terminal(&self) -> bool {
        self.record
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .state
            .is_terminal()
    }

    fn finalize(
        &self,
        new_state: TaskState,
        result: Option<Result<BoxedTaskResult, TaskError>>,
    ) -> bool {
        let mut rec = self.record.lock().unwrap_or_else(|e| e.into_inner());
        if rec.state.is_terminal() {
            return false;
        }
        let now = Instant::now();
        let was_started = rec.started_at.is_some();
        let queue_wait_ns = rec.queue_wait_ns;
        let execution_ns = rec
            .started_at
            .map(|s| now.saturating_duration_since(s).as_nanos() as u64)
            .unwrap_or(0);
        rec.state = new_state;
        rec.result = result;
        rec.finished_at = Some(now);
        rec.execution_ns = execution_ns;
        if !rec.metrics_finished {
            rec.metrics_finished = true;
            if was_started {
                self.metrics.record_finished(
                    new_state == TaskState::Completed,
                    new_state == TaskState::Cancelled,
                    new_state == TaskState::TimedOut,
                    queue_wait_ns,
                    execution_ns,
                );
            } else {
                self.metrics.record_terminal_queued(
                    new_state == TaskState::Cancelled,
                    new_state == TaskState::TimedOut,
                );
            }
        }
        drop(rec);
        self.cv.notify_all();
        true
    }

    pub fn complete_boxed(&self, value: BoxedTaskResult) -> bool {
        if self.token.is_cancelled() {
            return self.finalize(TaskState::Cancelled, Some(Err(TaskError::Cancelled)));
        }
        self.finalize(TaskState::Completed, Some(Ok(value)))
    }

    /// Complete a VM-bound task whose payload was stored in the VM thread-local registry.
    pub fn complete_external(&self) -> bool {
        if self.token.is_cancelled() {
            return self.finalize(TaskState::Cancelled, Some(Err(TaskError::Cancelled)));
        }
        self.finalize(TaskState::Completed, None)
    }

    pub fn fail(&self, error: TaskError) -> bool {
        if self.token.is_cancelled() {
            return self.finalize(TaskState::Cancelled, Some(Err(TaskError::Cancelled)));
        }
        self.finalize(TaskState::Failed, Some(Err(error)))
    }

    /// Cancel the task. Queued and running tasks become terminal immediately;
    /// cooperative task bodies observe [`CancellationToken::is_cancelled`].
    pub fn cancel(&self) -> bool {
        self.token.cancel();
        let state = self.status();
        if state.is_terminal() {
            return false;
        }
        self.finalize(TaskState::Cancelled, Some(Err(TaskError::Cancelled)))
    }

    /// Transition a queued task to cancelled (no worker active).
    pub fn cancel_queued(&self) -> bool {
        self.token.cancel();
        self.finalize(TaskState::Cancelled, Some(Err(TaskError::Cancelled)))
    }

    /// Mark the task as timed out.
    pub fn timeout_now(&self) -> bool {
        let state = self.status();
        if state.is_terminal() {
            return false;
        }
        self.token.cancel();
        self.finalize(TaskState::TimedOut, Some(Err(TaskError::TimedOut)))
    }

    /// True if the task has exceeded its configured timeout deadline.
    pub fn is_expired(&self, now: Instant) -> bool {
        let rec = self.record.lock().unwrap_or_else(|e| e.into_inner());
        if rec.state.is_terminal() || rec.timeout_ms == 0 {
            return false;
        }
        let started = rec.started_at.unwrap_or(rec.created_at);
        now.saturating_duration_since(started).as_millis() >= rec.timeout_ms as u128
    }

    pub fn status(&self) -> TaskState {
        self.record.lock().unwrap_or_else(|e| e.into_inner()).state
    }

    pub fn created_at(&self) -> Instant {
        self.record
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .created_at
    }

    pub fn finished_at(&self) -> Option<Instant> {
        self.record
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .finished_at
    }

    pub fn queue_wait_ns(&self) -> u64 {
        self.record
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .queue_wait_ns
    }

    pub fn execution_ns(&self) -> u64 {
        self.record
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .execution_ns
    }

    pub fn wait_terminal(&self) -> TaskState {
        let mut rec = self.record.lock().unwrap_or_else(|e| e.into_inner());
        while !rec.state.is_terminal() {
            rec = self.cv.wait(rec).unwrap_or_else(|e| e.into_inner());
        }
        rec.state
    }

    /// Wait until terminal or until `timeout` elapses. Returns `None` on timeout.
    pub fn wait_terminal_timeout(&self, timeout: Duration) -> Option<TaskState> {
        let deadline = Instant::now() + timeout;
        let mut rec = self.record.lock().unwrap_or_else(|e| e.into_inner());
        while !rec.state.is_terminal() {
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            let (guard, _) = self
                .cv
                .wait_timeout(rec, deadline.saturating_duration_since(now))
                .unwrap_or_else(|e| e.into_inner());
            rec = guard;
        }
        Some(rec.state)
    }

    /// Wait and convert the terminal state into a result (without consuming it).
    pub fn wait_outcome(&self) -> Result<(), TaskError> {
        match self.wait_terminal() {
            TaskState::Completed => Ok(()),
            TaskState::Cancelled => Err(TaskError::Cancelled),
            TaskState::TimedOut => Err(TaskError::TimedOut),
            TaskState::Failed => Err(self
                .record
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .result
                .as_ref()
                .and_then(|r| r.as_ref().err().cloned())
                .unwrap_or_else(|| TaskError::Failed("task failed".to_string()))),
            TaskState::Queued | TaskState::Running => Err(TaskError::Failed(
                "task did not reach a terminal state".to_string(),
            )),
        }
    }

    /// Consume the result exactly once. Calling it a second time returns
    /// [`TaskError::AlreadyConsumed`].
    pub fn take_result(&self) -> Result<BoxedTaskResult, TaskError> {
        let state = self.wait_terminal();
        let mut rec = self.record.lock().unwrap_or_else(|e| e.into_inner());
        if rec.consumed {
            return Err(TaskError::AlreadyConsumed);
        }
        rec.consumed = true;
        match state {
            TaskState::Completed => match rec.result.take() {
                Some(Ok(value)) => Ok(value),
                Some(Err(err)) => Err(err),
                None => Err(TaskError::Failed(
                    "task has no payload in the Rust task manager".to_string(),
                )),
            },
            TaskState::Cancelled => Err(TaskError::Cancelled),
            TaskState::TimedOut => Err(TaskError::TimedOut),
            TaskState::Failed => match rec.result.take() {
                Some(Err(err)) => Err(err),
                _ => Err(TaskError::Failed("task failed".to_string())),
            },
            TaskState::Queued | TaskState::Running => {
                Err(TaskError::Failed("task is not finished".to_string()))
            }
        }
    }

    /// Inspect the error without consuming the result.
    pub fn error(&self) -> Option<TaskError> {
        let rec = self.record.lock().unwrap_or_else(|e| e.into_inner());
        match rec.state {
            TaskState::Completed | TaskState::Queued | TaskState::Running => None,
            TaskState::Cancelled => Some(TaskError::Cancelled),
            TaskState::TimedOut => Some(TaskError::TimedOut),
            TaskState::Failed => rec
                .result
                .as_ref()
                .and_then(|r| r.as_ref().err().cloned())
                .or_else(|| Some(TaskError::Failed("task failed".to_string()))),
        }
    }
}

/// Typed handle to a submitted task. Cloning a handle shares the same task
/// state and the same single-consumer result slot.
pub struct TaskHandle<T> {
    inner: Arc<TaskInner>,
    _marker: PhantomData<fn() -> T>,
}

impl<T> Clone for TaskHandle<T> {
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            _marker: PhantomData,
        }
    }
}

impl<T> TaskHandle<T> {
    pub(crate) fn from_inner(inner: Arc<TaskInner>) -> Self {
        Self {
            inner,
            _marker: PhantomData,
        }
    }

    pub fn inner(&self) -> &Arc<TaskInner> {
        &self.inner
    }

    pub fn id(&self) -> u64 {
        self.inner.id()
    }

    pub fn meta(&self) -> &TaskMeta {
        self.inner.meta()
    }

    pub fn status(&self) -> TaskState {
        self.inner.status()
    }

    pub fn cancel(&self) -> bool {
        self.inner.cancel()
    }

    pub fn wait(&self) -> Result<(), TaskError> {
        self.inner.wait_outcome()
    }

    pub fn wait_timeout(&self, timeout: Duration) -> Result<(), TaskError> {
        match self.inner.wait_terminal_timeout(timeout) {
            Some(_) => self.inner.wait_outcome(),
            None => Err(TaskError::TimedOut),
        }
    }

    pub fn error(&self) -> Option<TaskError> {
        self.inner.error()
    }
}

impl<T: Send + 'static> TaskHandle<T> {
    /// Wait for completion and consume the typed result.
    pub fn result(&self) -> Result<T, TaskError> {
        let boxed = self.inner.take_result()?;
        boxed
            .downcast::<T>()
            .map(|v| *v)
            .map_err(|_| TaskError::Failed("task result type mismatch".to_string()))
    }
}
