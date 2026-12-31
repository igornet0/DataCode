//! Sync bridge for async database / network calls (MongoDB, MSSQL, WebSocket).
//!
//! Historically this lived in `web::browser::runtime`, but browser automation
//! moved to the optional DataWeb native module, so the bridge is a standalone
//! helper that has nothing to do with browsers.

use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;
use tokio::runtime::Runtime;

/// Hint for the shared runtime's blocking pool size. Effective before the
/// runtime is first initialized; afterwards the IO semaphore still bounds
/// concurrent blocking jobs.
pub fn ensure_blocking_pool(max_blocking_threads: usize) {
    MAX_BLOCKING_THREADS.store(max_blocking_threads.max(1), Ordering::Relaxed);
}

static MAX_BLOCKING_THREADS: AtomicUsize = AtomicUsize::new(512);

fn dedicated_runtime() -> &'static Runtime {
    static RT: OnceLock<Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .enable_all()
            .max_blocking_threads(MAX_BLOCKING_THREADS.load(Ordering::Relaxed))
            .thread_name("datacode-async-bridge")
            .build()
            .expect("failed to create datacode async bridge tokio runtime")
    })
}

/// Shared multi-thread Tokio runtime used by IO/bridge work.
pub fn runtime() -> &'static Runtime {
    dedicated_runtime()
}

/// Spawn a future on the shared runtime.
pub fn spawn<F>(fut: F) -> tokio::task::JoinHandle<F::Output>
where
    F: Future + Send + 'static,
    F::Output: Send + 'static,
{
    dedicated_runtime().spawn(fut)
}

/// Spawn a blocking closure on the shared runtime's blocking pool.
pub fn spawn_blocking<F, R>(f: F) -> tokio::task::JoinHandle<R>
where
    F: FnOnce() -> R + Send + 'static,
    R: Send + 'static,
{
    dedicated_runtime().spawn_blocking(f)
}

/// Drive an async future from sync code.
///
/// Requires a multi-thread Tokio runtime when already inside async context
/// (`block_in_place`). WebSocket client tasks are therefore spawned on their own
/// multi-thread runtimes (not `LocalSet`).
pub fn block_on<F: Future>(fut: F) -> F::Output {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) => tokio::task::block_in_place(|| handle.block_on(fut)),
        Err(_) => dedicated_runtime().block_on(fut),
    }
}
