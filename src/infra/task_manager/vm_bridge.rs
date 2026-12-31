//! Safe VM-bound task execution bridge.
//!
//! `Value` and `Vm` are not `Send` (Rc/RefCell + thread-local call context), so
//! DataCode callables cannot be sent to Rust worker threads. Instead, a submitted
//! callable is registered in the global [`TaskManager`] (metadata/state) and its
//! `Value` payload is stored in a thread-local store owned by the submitting VM.
//! The VM owner thread pumps those tasks through the existing nested call engine
//! (`invoke_value_callable` / `call_function_by_index`).

use crate::common::value::Value;
use crate::infra::task_manager::classification::{Priority, TaskClass};
use crate::infra::task_manager::manager::TaskManager;
use crate::infra::task_manager::queues::priority::SchedulerPolicy;
use crate::infra::task_manager::resources::SchedulerStrategy;
use crate::infra::task_manager::task::TaskInner;
use crate::infra::task_manager::task_state::{TaskError, TaskState};
use crate::infra::task_manager::workers::panic_payload_to_string;
use crate::vm::execution_context::RestoreVmCallContextGuard;
use crate::vm::natives::utils::invoke_value_callable;
use crate::vm::vm::Vm;
use std::cell::RefCell;
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const CLASS_COUNT: usize = 3;
// Weighted round-robin weights for the Balanced strategy (Light : Standard : Heavy).
const CLASS_WEIGHTS: [usize; CLASS_COUNT] = [3, 2, 1];

struct PendingVmTask {
    callable: Value,
    args: Vec<Value>,
    task: Arc<TaskInner>,
    enqueued_at: Instant,
    class: TaskClass,
    priority: Priority,
}

struct VmTaskStore {
    depth: usize,
    pending: HashMap<u64, PendingVmTask>,
    last_class: usize,
    weighted_cursor: usize,
    weighted_used: usize,
    results: HashMap<u64, Value>,
    consumed: HashMap<u64, ()>,
}

impl VmTaskStore {
    fn new() -> Self {
        Self {
            depth: 0,
            pending: HashMap::new(),
            last_class: 0,
            weighted_cursor: 0,
            weighted_used: 0,
            results: HashMap::new(),
            consumed: HashMap::new(),
        }
    }
}

thread_local! {
    static VM_TASK_STORES: RefCell<HashMap<u64, VmTaskStore>> = RefCell::new(HashMap::new());
}

static NEXT_VM_TASK_ID: AtomicU64 = AtomicU64::new(1);

/// Allocate a fresh stable id for a VM instance (used as thread-local store key).
pub fn next_vm_id() -> u64 {
    NEXT_VM_TASK_ID.fetch_add(1, Ordering::Relaxed)
}

fn with_store<R>(vm_id: u64, f: impl FnOnce(&mut VmTaskStore) -> R) -> R {
    VM_TASK_STORES.with(|cell| {
        let mut map = cell.borrow_mut();
        let store = map.entry(vm_id).or_insert_with(VmTaskStore::new);
        f(store)
    })
}

/// Mark the beginning of a `Vm::run` execution for this VM id. Nested runs on
/// the same VM increment a depth counter; the store is released when it hits 0.
pub fn begin_run(vm_id: u64) {
    with_store(vm_id, |store| {
        store.depth += 1;
    });
}

/// Mark the end of a `Vm::run`. At depth 0 pending VM tasks are failed with
/// `NotFoundInVm` and the per-VM payloads are dropped.
pub fn end_run(vm_id: u64) {
    let abandoned: Vec<Arc<TaskInner>> = VM_TASK_STORES.with(|cell| {
        let mut map = cell.borrow_mut();
        let Some(store) = map.get_mut(&vm_id) else {
            return Vec::new();
        };
        if store.depth > 0 {
            store.depth -= 1;
        }
        if store.depth == 0 {
            let removed = map.remove(&vm_id).unwrap_or_else(VmTaskStore::new);
            return removed
                .pending
                .into_values()
                .map(|entry| entry.task)
                .collect();
        }
        Vec::new()
    });
    for task in abandoned {
        if !task.status().is_terminal() {
            task.fail(TaskError::NotFoundInVm);
        }
    }
}

/// Queue a DataCode callable for execution on the VM owner thread.
pub fn enqueue(vm_id: u64, task: Arc<TaskInner>, callable: Value, args: Vec<Value>) {
    let id = task.id();
    let meta = task.meta().clone();
    let entry = PendingVmTask {
        callable,
        args,
        task,
        enqueued_at: Instant::now(),
        class: meta.class(),
        priority: meta.priority,
    };
    let rejected = with_store(vm_id, |store| {
        let cfg = TaskManager::global().config();
        if store.pending.len() >= cfg.effective_queue_size() {
            return Some(entry.task.clone());
        }
        store.pending.insert(id, entry);
        None
    });
    if let Some(task) = rejected {
        task.fail(TaskError::Rejected(
            "task queue is full (backpressure)".to_string(),
        ));
    }
}

/// Remove a pending VM-bound task (used by cancellation and batch rollback).
pub fn drop_pending(vm_id: u64, task_id: u64) {
    let removed = VM_TASK_STORES.with(|cell| {
        cell.borrow_mut()
            .get_mut(&vm_id)
            .and_then(|store| store.pending.remove(&task_id))
    });
    if let Some(entry) = removed {
        if !entry.task.status().is_terminal() {
            entry.task.cancel();
        }
    }
}

fn policy() -> SchedulerPolicy {
    let cfg = TaskManager::global().config();
    SchedulerPolicy {
        priority_levels: cfg.priority_levels,
        aging_ms: cfg.aging_ms,
        strategy: cfg.strategy,
    }
}

fn class_index(class: TaskClass) -> usize {
    match class {
        TaskClass::Lightweight => 0,
        TaskClass::Standard => 1,
        TaskClass::Heavy => 2,
    }
}

fn wait_time(entry: &PendingVmTask, now: Instant) -> Duration {
    now.saturating_duration_since(entry.enqueued_at)
}

/// Best item inside a single scheduling class by effective (aged) priority,
/// longest wait on ties, then lowest id for deterministic FIFO ordering.
fn best_in_class(
    store: &VmTaskStore,
    ci: usize,
    policy: &SchedulerPolicy,
    now: Instant,
) -> Option<u64> {
    let mut best: Option<(u64, u8, Duration)> = None;
    for (&id, entry) in &store.pending {
        if class_index(entry.class) != ci {
            continue;
        }
        let wait = wait_time(entry, now);
        let eff = policy.effective_priority(entry.priority, wait);
        let better = match best {
            None => true,
            Some((best_id, best_eff, best_wait)) => {
                eff > best_eff
                    || (eff == best_eff
                        && (wait > best_wait || (wait == best_wait && id < best_id)))
            }
        };
        if better {
            best = Some((id, eff, wait));
        }
    }
    best.map(|(id, _, _)| id)
}

fn pop_highest_priority(
    store: &VmTaskStore,
    policy: &SchedulerPolicy,
    now: Instant,
) -> Option<u64> {
    let mut best: Option<(u64, u8, Duration)> = None;
    for (&id, entry) in &store.pending {
        let wait = wait_time(entry, now);
        let eff = policy.effective_priority(entry.priority, wait);
        let better = match best {
            None => true,
            Some((best_id, best_eff, best_wait)) => {
                eff > best_eff
                    || (eff == best_eff
                        && (wait > best_wait || (wait == best_wait && id < best_id)))
            }
        };
        if better {
            best = Some((id, eff, wait));
        }
    }
    best.map(|(id, _, _)| id)
}

fn pop_round_robin(store: &mut VmTaskStore, policy: &SchedulerPolicy, now: Instant) -> Option<u64> {
    for step in 1..=CLASS_COUNT {
        let ci = (store.last_class + step) % CLASS_COUNT;
        if let Some(id) = best_in_class(store, ci, policy, now) {
            store.last_class = ci;
            return Some(id);
        }
    }
    None
}

fn pop_weighted(store: &mut VmTaskStore, policy: &SchedulerPolicy, now: Instant) -> Option<u64> {
    // Weighted interleaving of classes, skipping empty ones so unused weight
    // is redistributed instead of idling.
    for _ in 0..=CLASS_COUNT {
        let mut ci = store.weighted_cursor;
        let mut probe = 0;
        while probe < CLASS_COUNT {
            let has_class = store.pending.values().any(|e| class_index(e.class) == ci);
            if has_class && store.weighted_used < CLASS_WEIGHTS[ci] {
                if let Some(id) = best_in_class(store, ci, policy, now) {
                    store.weighted_used += 1;
                    if store.weighted_used >= CLASS_WEIGHTS[ci] {
                        store.weighted_used = 0;
                        store.weighted_cursor = (ci + 1) % CLASS_COUNT;
                    } else {
                        store.weighted_cursor = ci;
                    }
                    return Some(id);
                }
            }
            ci = (ci + 1) % CLASS_COUNT;
            probe += 1;
        }
        if store.weighted_used != 0 {
            store.weighted_used = 0;
            store.weighted_cursor = (store.weighted_cursor + 1) % CLASS_COUNT;
        } else {
            break;
        }
    }
    pop_round_robin(store, policy, now)
}

fn pop_next(vm_id: u64) -> Option<(u64, PendingVmTask)> {
    VM_TASK_STORES.with(|cell| {
        let mut map = cell.borrow_mut();
        let store = map.get_mut(&vm_id)?;
        // Drop stale entries whose task became terminal (cancelled/timed out).
        store
            .pending
            .retain(|_, entry| !entry.task.status().is_terminal());
        if store.pending.is_empty() {
            return None;
        }
        let policy = policy();
        let now = Instant::now();
        let id = match policy.strategy {
            SchedulerStrategy::Priority => pop_highest_priority(store, &policy, now),
            SchedulerStrategy::Fairness => pop_round_robin(store, &policy, now),
            SchedulerStrategy::Balanced => pop_weighted(store, &policy, now),
        }?;
        let entry = store.pending.remove(&id)?;
        Some((id, entry))
    })
}

fn pending_len_unfiltered(vm_id: u64) -> usize {
    VM_TASK_STORES.with(|cell| {
        cell.borrow()
            .get(&vm_id)
            .map(|s| s.pending.len())
            .unwrap_or(0)
    })
}

/// Number of non-terminal VM-bound tasks pending for this VM.
pub fn pending_len(vm_id: u64) -> usize {
    VM_TASK_STORES.with(|cell| {
        cell.borrow()
            .get(&vm_id)
            .map(|s| {
                s.pending
                    .values()
                    .filter(|e| !e.task.status().is_terminal())
                    .count()
            })
            .unwrap_or(0)
    })
}

fn has_pending(vm_id: u64) -> bool {
    pending_len_unfiltered(vm_id) > 0
}

fn task_is_pending(vm_id: u64, task_id: u64) -> bool {
    VM_TASK_STORES.with(|cell| {
        cell.borrow()
            .get(&vm_id)
            .map(|s| s.pending.contains_key(&task_id))
            .unwrap_or(false)
    })
}

fn store_result(vm_id: u64, id: u64, value: Value) {
    with_store(vm_id, |store| {
        store.results.insert(id, value);
    });
}

fn remove_result(vm_id: u64, id: u64) -> Option<Value> {
    VM_TASK_STORES.with(|cell| {
        cell.borrow_mut()
            .get_mut(&vm_id)
            .and_then(|store| store.results.remove(&id))
    })
}

/// Execute a single pending VM task. Returns true when a task was run.
fn pump_one(vm: &mut Vm) -> bool {
    let vm_id = vm.task_vm_id();
    let (id, entry) = loop {
        let Some((id, entry)) = pop_next(vm_id) else {
            return false;
        };
        if entry.task.status().is_terminal() {
            continue;
        }
        if !entry.task.mark_running() {
            continue;
        }
        break (id, entry);
    };
    let task = entry.task;
    let outcome = {
        let _guard = RestoreVmCallContextGuard::push(vm as *mut Vm);
        catch_unwind(AssertUnwindSafe(|| {
            invoke_value_callable(&entry.callable, &entry.args)
        }))
    };
    match outcome {
        Ok(Ok(value)) => {
            // Pick up native errors raised by direct native callables.
            if let Some(native_err) = crate::infra::runtime_state::take_native_error() {
                let msg = native_err
                    .split_once(':')
                    .map(|(_, rest)| rest.trim().to_string())
                    .unwrap_or(native_err);
                task.fail(TaskError::Failed(msg));
                return true;
            }
            if task.status().is_terminal() || task.token().is_cancelled() {
                // Cancelled/timed out while the callable was running.
                return true;
            }
            store_result(vm_id, id, value);
            let completed = task.complete_external();
            if !completed || task.status() != TaskState::Completed {
                remove_result(vm_id, id);
            }
        }
        Ok(Err(lang_err)) => {
            let msg = lang_err.to_string();
            task.fail(TaskError::Failed(msg));
        }
        Err(payload) => {
            task.fail(TaskError::Panicked(panic_payload_to_string(payload)));
        }
    }
    true
}

/// Pump up to `max` pending VM tasks. Returns the number of attempted tasks.
pub fn pump_with_vm(vm: &mut Vm, max: usize) -> usize {
    let mut ran = 0;
    for _ in 0..max {
        if !pump_one(vm) {
            break;
        }
        ran += 1;
    }
    ran
}

/// Pump all pending tasks for a VM (used when a run finishes successfully).
pub fn flush_pending(vm: &mut Vm) {
    let vm_id = vm.task_vm_id();
    while has_pending(vm_id) {
        if !pump_one(vm) {
            break;
        }
    }
}

/// Wait until the task reaches a terminal state, pumping pending VM tasks on
/// this VM according to scheduler policy. If `timeout_ms` is Some and elapsed,
/// returns false while leaving the task pending/running.
pub fn wait_until(vm: &mut Vm, task_id: u64, timeout_ms: Option<u64>) -> bool {
    let deadline = timeout_ms.map(|ms| Instant::now() + Duration::from_millis(ms));
    let vm_id = vm.task_vm_id();
    loop {
        match TaskManager::global().status(task_id) {
            Some(status) if status.is_terminal() => return true,
            None => return false,
            Some(_) => {}
        }
        // Only tasks pending on this VM can progress while we are on the owner
        // thread. Foreign/running tasks cannot be advanced here.
        if !task_is_pending(vm_id, task_id) {
            return false;
        }
        if let Some(d) = deadline {
            if Instant::now() >= d {
                return false;
            }
        }
        if !pump_one(vm) {
            return false;
        }
        if let Some(d) = deadline {
            if Instant::now() >= d {
                return TaskManager::global()
                    .status(task_id)
                    .map(|s| s.is_terminal())
                    .unwrap_or(false);
            }
        }
    }
}

/// Consume the result of a VM-bound task exactly once.
pub fn take_result(vm_id: u64, task_id: u64) -> Result<Value, TaskError> {
    let already = with_store(vm_id, |store| store.consumed.contains_key(&task_id));
    if already {
        return Err(TaskError::AlreadyConsumed);
    }
    // Mark as consumed for every terminal outcome (including errors).
    let mgr = TaskManager::global();
    let status = mgr.status(task_id);
    match status {
        Some(status) if status.is_terminal() => {
            with_store(vm_id, |store| {
                store.consumed.insert(task_id, ());
            });
        }
        Some(_) => return Err(TaskError::Failed("task is not finished".to_string())),
        None => return Err(TaskError::NotFound(task_id)),
    }
    if let Some(value) = remove_result(vm_id, task_id) {
        return Ok(value);
    }
    if let Some(err) = mgr.error(task_id) {
        return Err(err);
    }
    Err(TaskError::NotFoundInVm)
}

/// True if the current VM's store already consumed the task result.
pub fn is_consumed(vm_id: u64, task_id: u64) -> bool {
    with_store(vm_id, |store| store.consumed.contains_key(&task_id))
}

/// Current VM task id from the active VM context, if any.
pub fn current_vm_task_id() -> Option<u64> {
    let ptr = crate::vm::vm::current_vm_ptr()?;
    // SAFETY: `current_vm_ptr` is set by the VM owner thread for the duration of
    // the active native call; task natives only run on that thread.
    let vm = unsafe { &*ptr };
    Some(vm.task_vm_id())
}

/// Wait helper usable from natives (uses the active VM pointer).
pub fn wait_current_vm(task_id: u64, timeout_ms: Option<u64>) -> bool {
    let Some(ptr) = crate::vm::vm::current_vm_ptr() else {
        return false;
    };
    // SAFETY: `current_vm_ptr` refers to the VM currently executing this native on
    // its owner thread; no other thread accesses the VM or its values.
    let vm = unsafe { &mut *ptr };
    wait_until(vm, task_id, timeout_ms)
}
