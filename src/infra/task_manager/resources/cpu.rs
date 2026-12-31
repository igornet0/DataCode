//! CPU budgeting helpers.
//!
//! The compute worker pool is sized from [`crate::infra::task_manager::resources::TaskManagerConfig`].
//! This module centralises the arithmetic and gives a runtime snapshot of available parallelism.

#[derive(Debug, Clone, Copy)]
pub struct CpuBudget {
    pub available_parallelism: usize,
    pub cpu_limit_percent: u8,
    pub compute_workers: usize,
}

impl CpuBudget {
    pub fn from_config(cfg: &super::limits::TaskManagerConfig) -> Self {
        let available = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(2)
            .clamp(1, 32);
        Self {
            available_parallelism: available,
            cpu_limit_percent: cfg.cpu_limit_percent,
            compute_workers: cfg.compute_workers(),
        }
    }
}
