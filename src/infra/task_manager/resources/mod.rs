//! Resource limits and CPU budgeting.

pub mod cpu;
pub mod limits;

pub use cpu::CpuBudget;
pub use limits::{
    parse_memory_size, parse_memory_str, ResourceLimits, SchedulerStrategy, TaskManagerConfig,
};
