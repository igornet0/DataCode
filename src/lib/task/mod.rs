//! Built-in `task` module: public task manager API for DataCode programs.
//!
//! Public surface:
//! - `task.manager.submit(...)`, `submit_many`, `get`, `cancel`, `status`, `wait`, `stats`
//! - `Task` host object: `id`, `status()`, `result()`, `error()`, `cancel()`, `wait()`
//!
//! DataCode callables execute on the VM owner thread through the safe VM-bound
//! bridge (`infra::task_manager::vm_bridge`); Rust-native compute/IO work uses
//! the bounded executors in `infra::task_manager`.

pub mod natives;
