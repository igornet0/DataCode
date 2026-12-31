//! Worker pools: bounded CPU workers and the shared Tokio IO executor.

pub mod compute;
pub mod io;

pub use compute::ComputePool;
pub use io::IoExecutor;

use crate::infra::task_manager::cancellation::CancellationToken;
use crate::infra::task_manager::task::BoxedTaskResult;
use crate::infra::task_manager::task_state::TaskError;
use std::any::Any;
use std::future::Future;
use std::pin::Pin;

/// Result of executing a task body.
pub type JobOutput = Result<BoxedTaskResult, TaskError>;

/// Blocking task closure executed on a CPU worker or on a blocking IO thread.
pub type BlockingTaskFn = Box<dyn FnOnce(CancellationToken) -> JobOutput + Send + 'static>;

/// Async task closure returning a future executed on the shared Tokio runtime.
pub type BoxFutureResult = Pin<Box<dyn Future<Output = JobOutput> + Send + 'static>>;
pub type AsyncTaskFn = Box<dyn FnOnce(CancellationToken) -> BoxFutureResult + Send + 'static>;

/// Convert a panic payload into a readable message.
pub fn panic_payload_to_string(payload: Box<dyn Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

/// Work item handed to an executor.
pub enum DispatchWork {
    Blocking(BlockingTaskFn),
    Async(AsyncTaskFn),
}

impl std::fmt::Debug for DispatchWork {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DispatchWork::Blocking(_) => f.write_str("Blocking(..)"),
            DispatchWork::Async(_) => f.write_str("Async(..)"),
        }
    }
}
