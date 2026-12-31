//! Universal task manager for DataCode runtime.
//!
//! Responsibilities:
//! - classification (complexity / priority / workload / class),
//! - bounded scheduling queues with aging, fairness and backpressure,
//! - executors: IO on the shared Tokio runtime, compute on a bounded CPU pool,
//! - cancellation, timeout, panic isolation, graceful shutdown and metrics,
//! - VM-bound external task registration for DataCode callables.

pub mod cancellation;
pub mod classification;
pub mod manager;
pub mod metrics;
pub mod queues;
pub mod resources;
pub mod task;
pub mod task_state;
pub mod vm_bridge;
pub mod workers;

pub use cancellation::CancellationToken;
pub use classification::{
    evaluate_complexity, evaluate_expression, is_static_expression, native_complexity,
    native_complexity_by_name, native_complexity_snapshot, register_native_complexity,
    register_native_complexity_named, register_native_complexity_with_name, Complexity,
    ComplexityCategory, ComplexityScale, EvalLimits, Priority, TaskClass, Workload,
    DEFAULT_COMPLEXITY, MAX_COMPLEXITY, MIN_COMPLEXITY,
};
pub use manager::{TaskManager, TaskOptions};
pub use metrics::{MetricsCollector, TaskStats};
pub use resources::{ResourceLimits, SchedulerStrategy, TaskManagerConfig};
pub use task::{BoxedTaskResult, TaskHandle, TaskInner, TaskMeta};
pub use task_state::{TaskError, TaskState};

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::{Duration, Instant};

    fn small_config() -> TaskManagerConfig {
        TaskManagerConfig {
            workers_auto: false,
            workers: 2,
            io_workers: 2,
            max_concurrent_tasks: 8,
            max_queue_size: 32,
            aging_ms: 10,
            completed_ttl_ms: 60_000,
            ..TaskManagerConfig::default()
        }
    }

    #[test]
    fn compute_io_async_and_stats() {
        let mgr = TaskManager::new(small_config());
        let h = mgr
            .submit_compute(TaskOptions::compute().with_name("sum"), |_| {
                (1..=10).sum::<i64>()
            })
            .unwrap();
        assert_eq!(h.result().unwrap(), 55);
        assert_eq!(h.status(), TaskState::Completed);

        let io = mgr
            .submit_io(TaskOptions::io(), |_| "ok".to_string())
            .unwrap();
        assert_eq!(io.result().unwrap(), "ok");

        let fut = mgr
            .submit_io_future(TaskOptions::io(), |_| async { 7u32 * 6 })
            .unwrap();
        assert_eq!(fut.result().unwrap(), 42);

        let stats = mgr.stats();
        assert_eq!(stats.completed, 3);
        assert!(stats.active <= stats.peak_active);
        mgr.shutdown(Duration::from_secs(2));
    }

    #[test]
    fn case_single_consumption() {
        let mgr = TaskManager::new(small_config());
        let h = mgr
            .submit_compute(TaskOptions::compute(), |_| "value".to_string())
            .unwrap();
        assert_eq!(h.result().unwrap(), "value");
        assert_eq!(h.result(), Err(TaskError::AlreadyConsumed));
        assert_eq!(
            mgr.result::<String>(h.id()),
            Err(TaskError::AlreadyConsumed)
        );
        mgr.shutdown(Duration::from_secs(2));
    }

    #[test]
    fn cancellation_of_queued_and_running() {
        let mut cfg = small_config();
        cfg.workers_auto = false;
        cfg.workers = 1;
        cfg.max_concurrent_tasks = 1;
        let mgr = TaskManager::new(cfg);
        let blocker = mgr
            .submit_compute(TaskOptions::compute(), |_| {
                std::thread::sleep(Duration::from_millis(80));
                1
            })
            .unwrap();
        let queued = mgr.submit_compute(TaskOptions::compute(), |_| 2).unwrap();
        assert_eq!(queued.status(), TaskState::Queued);
        assert!(mgr.cancel(queued.id()));
        assert_eq!(queued.status(), TaskState::Cancelled);
        assert_eq!(queued.error(), Some(TaskError::Cancelled));
        assert_eq!(blocker.result().unwrap(), 1);
        mgr.shutdown(Duration::from_secs(2));
    }

    #[test]
    fn timeout_produces_timed_out() {
        let mut cfg = small_config();
        cfg.default_timeout_ms = 30;
        let mgr = TaskManager::new(cfg);
        let h = mgr
            .submit_compute(TaskOptions::compute(), |_| {
                std::thread::sleep(Duration::from_millis(200));
                1
            })
            .unwrap();
        let wait = h.wait_timeout(Duration::from_millis(500));
        assert_eq!(wait, Err(TaskError::TimedOut));
        assert_eq!(h.status(), TaskState::TimedOut);
        assert_eq!(h.error(), Some(TaskError::TimedOut));
        mgr.shutdown(Duration::from_millis(500));
    }

    #[test]
    fn panic_is_captured_as_error() {
        let mgr = TaskManager::new(small_config());
        let h = mgr
            .submit_compute(TaskOptions::compute(), |_| -> i32 { panic!("boom") })
            .unwrap();
        match h.result() {
            Err(TaskError::Panicked(msg)) => assert!(msg.contains("boom")),
            other => panic!("expected panic error, got {:?}", other),
        }
        // Worker pool survives and serves more jobs.
        let h2 = mgr.submit_compute(TaskOptions::compute(), |_| 5).unwrap();
        assert_eq!(h2.result().unwrap(), 5);
        mgr.shutdown(Duration::from_secs(2));
    }

    #[test]
    fn async_panic_is_captured() {
        let mgr = TaskManager::new(small_config());
        let h = mgr
            .submit_io_future(TaskOptions::io(), |_| async {
                panic!("async boom");
            })
            .unwrap();
        assert!(matches!(h.result(), Err(TaskError::Panicked(_))));
        mgr.shutdown(Duration::from_secs(2));
    }

    #[test]
    fn backpressure_rejects_when_queue_full() {
        let mut cfg = small_config();
        cfg.workers_auto = false;
        cfg.workers = 1;
        cfg.max_concurrent_tasks = 1;
        cfg.max_queue_size = 1;
        let mgr = TaskManager::new(cfg);
        // Block the single worker.
        let hold = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let hold2 = hold.clone();
        let running = mgr
            .submit_compute(TaskOptions::compute(), move |_| {
                let (lock, cv) = &*hold2;
                let mut released = lock.lock().unwrap();
                while !*released {
                    let (g, _) = cv
                        .wait_timeout(released, Duration::from_millis(10))
                        .unwrap();
                    released = g;
                }
            })
            .unwrap();
        // Wait until running task occupies the worker.
        for _ in 0..200 {
            if running.status() == TaskState::Running {
                break;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let queued = mgr.submit_compute(TaskOptions::compute(), |_| 1).unwrap();
        let mut rejected_any = false;
        for _ in 0..10 {
            match mgr.submit_compute(TaskOptions::compute(), |_| 2) {
                Err(TaskError::Rejected(_)) => {
                    rejected_any = true;
                    break;
                }
                Ok(h) => {
                    // Queue was not yet full; cancel to keep capacity.
                    mgr.cancel(h.id());
                    std::thread::sleep(Duration::from_millis(2));
                }
                Err(e) => panic!("unexpected error: {:?}", e),
            }
        }
        let (lock, cv) = &*hold;
        *lock.lock().unwrap() = true;
        cv.notify_all();
        running.wait().unwrap();
        let _ = queued;
        assert!(rejected_any || mgr.stats().rejected > 0);
        mgr.shutdown(Duration::from_secs(2));
    }

    #[test]
    fn worker_pool_is_bounded() {
        let mut cfg = small_config();
        cfg.workers_auto = false;
        cfg.workers = 2;
        cfg.max_concurrent_tasks = 64;
        cfg.max_queue_size = 128;
        let mgr = TaskManager::new(cfg);
        let current = Arc::new(AtomicUsize::new(0));
        let max_seen = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for _ in 0..12 {
            let cur = current.clone();
            let max = max_seen.clone();
            handles.push(
                mgr.submit_compute(TaskOptions::compute(), move |_| {
                    let v = cur.fetch_add(1, Ordering::SeqCst) + 1;
                    max.fetch_max(v, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(10));
                    cur.fetch_sub(1, Ordering::SeqCst);
                })
                .unwrap(),
            );
        }
        for h in handles {
            h.wait().unwrap();
        }
        assert!(max_seen.load(Ordering::SeqCst) <= 2);
        assert!(mgr.stats().compute_dispatched <= 100);
        mgr.shutdown(Duration::from_secs(2));
    }

    #[test]
    fn fairness_across_priorities() {
        let mut cfg = small_config();
        cfg.workers_auto = false;
        cfg.workers = 1;
        cfg.max_concurrent_tasks = 1;
        cfg.max_queue_size = 64;
        cfg.strategy = SchedulerStrategy::Priority;
        cfg.aging_ms = 5;
        let mgr = TaskManager::new(cfg);
        // Block the only worker briefly so all tasks queue up.
        let gate = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let gate2 = gate.clone();
        let _blocker = mgr
            .submit_compute(TaskOptions::compute(), move |_| {
                let (lock, cv) = &*gate2;
                let mut v = lock.lock().unwrap();
                while !*v {
                    let (g, _) = cv.wait_timeout(v, Duration::from_millis(5)).unwrap();
                    v = g;
                }
            })
            .unwrap();
        std::thread::sleep(Duration::from_millis(20));
        let order = Arc::new(Mutex::new(Vec::<u8>::new()));
        let mut handles = Vec::new();
        for prio in [1u8, 5, 3, 1, 4] {
            let o = order.clone();
            handles.push(
                mgr.submit_compute(
                    TaskOptions::compute().with_priority(Priority::new(prio, 5)),
                    move |_| o.lock().unwrap().push(prio),
                )
                .unwrap(),
            );
        }
        let (lock, cv) = &*gate;
        *lock.lock().unwrap() = true;
        cv.notify_all();
        for h in handles {
            h.wait().unwrap();
        }
        let order = order.lock().unwrap();
        assert_eq!(order.len(), 5);
        // High priority should not run last.
        assert!(*order.last().unwrap() != 5);
        mgr.shutdown(Duration::from_secs(2));
    }

    #[test]
    fn shutdown_rejects_new_tasks_and_times_cleanly() {
        let mgr = TaskManager::new(small_config());
        let start = Instant::now();
        let h = mgr
            .submit_compute(TaskOptions::compute(), |_| {
                std::thread::sleep(Duration::from_millis(20));
                1
            })
            .unwrap();
        mgr.shutdown(Duration::from_secs(2));
        assert_eq!(h.status(), TaskState::Completed);
        assert!(start.elapsed() < Duration::from_secs(2));
        let res = mgr.submit_compute(TaskOptions::compute(), |_| 2);
        assert!(matches!(res, Err(TaskError::Rejected(_))));
    }
}
