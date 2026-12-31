//! Task lifecycle state and shared task error type.

use std::fmt;

/// Lifecycle state of a task.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TaskState {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
    TimedOut,
}

impl TaskState {
    pub fn as_str(self) -> &'static str {
        match self {
            TaskState::Queued => "queued",
            TaskState::Running => "running",
            TaskState::Completed => "completed",
            TaskState::Failed => "failed",
            TaskState::Cancelled => "cancelled",
            TaskState::TimedOut => "timeout",
        }
    }

    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            TaskState::Completed | TaskState::Failed | TaskState::Cancelled | TaskState::TimedOut
        )
    }
}

impl fmt::Display for TaskState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Unified error returned by task submission, waiting and result retrieval.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TaskError {
    Cancelled,
    TimedOut,
    Panicked(String),
    Failed(String),
    Rejected(String),
    NotFound(u64),
    AlreadyConsumed,
    NotFoundInVm,
    InvalidArgument(String),
}

impl fmt::Display for TaskError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TaskError::Cancelled => f.write_str("task cancelled"),
            TaskError::TimedOut => f.write_str("task timed out"),
            TaskError::Panicked(msg) => write!(f, "task panicked: {}", msg),
            TaskError::Failed(msg) => write!(f, "{}", msg),
            TaskError::Rejected(msg) => write!(f, "task rejected: {}", msg),
            TaskError::NotFound(id) => write!(f, "task {} not found", id),
            TaskError::AlreadyConsumed => f.write_str("task result was already consumed"),
            TaskError::NotFoundInVm => f.write_str("task payload is not owned by this VM context"),
            TaskError::InvalidArgument(msg) => write!(f, "invalid argument: {}", msg),
        }
    }
}

impl std::error::Error for TaskError {}
