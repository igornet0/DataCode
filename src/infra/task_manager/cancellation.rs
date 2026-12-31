//! Cooperative cancellation token shared with task closures.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug)]
pub struct CancellationInner {
    cancelled: AtomicBool,
}

/// Cloneable cooperative cancellation token.
#[derive(Debug, Clone)]
pub struct CancellationToken {
    inner: Arc<CancellationInner>,
}

impl CancellationToken {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CancellationInner {
                cancelled: AtomicBool::new(false),
            }),
        }
    }

    pub fn cancel(&self) {
        self.inner.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::Acquire)
    }

    /// Return an error if the token was cancelled (for use inside task bodies).
    pub fn check(&self) -> Result<(), crate::infra::task_manager::task_state::TaskError> {
        if self.is_cancelled() {
            Err(crate::infra::task_manager::task_state::TaskError::Cancelled)
        } else {
            Ok(())
        }
    }
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}
