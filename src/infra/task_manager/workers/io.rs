//! IO executor built on the shared Tokio runtime (`infra::async_bridge`).
//!
//! Async jobs run directly as Tokio tasks; blocking IO jobs run through
//! `spawn_blocking`. A semaphore bounds concurrent IO work to `io_workers`.
//! Tokio's JoinHandle is used to turn a panic into `TaskError::Panicked`.

use crate::infra::async_bridge;
use crate::infra::task_manager::task::TaskInner;
use crate::infra::task_manager::task_state::TaskError;
use crate::infra::task_manager::workers::{panic_payload_to_string, DispatchWork};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;
use tokio::sync::Semaphore;

pub struct IoExecutor {
    semaphore: Arc<Semaphore>,
    workers: usize,
    tokiomax_blocking: usize,
}

impl IoExecutor {
    pub fn new(workers: usize, max_blocking_threads: usize) -> Self {
        let workers = workers.max(1);
        let max_blocking_threads = max_blocking_threads.max(workers);
        async_bridge::ensure_blocking_pool(max_blocking_threads);
        Self {
            semaphore: Arc::new(Semaphore::new(workers)),
            workers,
            tokiomax_blocking: max_blocking_threads,
        }
    }

    pub fn workers(&self) -> usize {
        self.workers
    }

    pub fn max_blocking_threads(&self) -> usize {
        self.tokiomax_blocking
    }

    /// Spawn a job on the shared Tokio runtime. `on_done` is invoked once the
    /// job is finished (on every path, including panic).
    pub fn dispatch(
        &self,
        task: Arc<TaskInner>,
        work: DispatchWork,
        on_done: Box<dyn FnOnce() + Send + 'static>,
    ) {
        let semaphore = self.semaphore.clone();
        let token = task.token();
        async_bridge::spawn(async move {
            let _permit = match semaphore.acquire_owned().await {
                Ok(permit) => permit,
                Err(_) => {
                    task.fail(TaskError::Rejected("io executor closed".to_string()));
                    on_done();
                    return;
                }
            };
            let outcome: Result<Result<(), TaskError>, String> = match work {
                DispatchWork::Blocking(job) => {
                    let task_for_job = task.clone();
                    let join = async_bridge::spawn_blocking(move || {
                        let result = catch_unwind(AssertUnwindSafe(|| job(token)));
                        match result {
                            Ok(Ok(value)) => {
                                task_for_job.complete_boxed(value);
                                Ok(())
                            }
                            Ok(Err(err)) => {
                                task_for_job.fail(err);
                                Ok(())
                            }
                            Err(payload) => Err(panic_payload_to_string(payload)),
                        }
                    })
                    .await;
                    match join {
                        Ok(Ok(())) => Ok(Ok(())),
                        Ok(Err(panic_msg)) => {
                            task.fail(TaskError::Panicked(panic_msg));
                            Ok(Ok(()))
                        }
                        Err(join_err) => {
                            // Task body panicked outside catch_unwind or was cancelled.
                            let msg = if join_err.is_panic() {
                                "blocking io task panicked".to_string()
                            } else {
                                "blocking io task cancelled".to_string()
                            };
                            task.fail(TaskError::Panicked(msg));
                            Ok(Ok(()))
                        }
                    }
                }
                DispatchWork::Async(make_future) => {
                    let fut = make_future(token);
                    let join = tokio::spawn(fut).await;
                    match join {
                        Ok(Ok(value)) => {
                            task.complete_boxed(value);
                            Ok(Ok(()))
                        }
                        Ok(Err(err)) => {
                            task.fail(err);
                            Ok(Ok(()))
                        }
                        Err(join_err) => {
                            let msg = if let Ok(inner) = join_err.try_into_panic() {
                                panic_payload_to_string(inner)
                            } else {
                                "async task cancelled".to_string()
                            };
                            task.fail(TaskError::Panicked(msg));
                            Ok(Ok(()))
                        }
                    }
                }
            };
            // Blocking branch returns errors via task completion already.
            let _ = outcome;
            on_done();
        });
    }
}
