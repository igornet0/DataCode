//! Bounded compute worker pool.
//!
//! Workers are fixed at construction time (no thread-per-task). Each job catches
//! panics so a panicking task never kills a pool worker.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{self, Sender};
use std::sync::Mutex;
use std::thread::{self, JoinHandle};

type PoolJob = Box<dyn FnOnce() + Send + 'static>;

pub struct ComputePool {
    sender: Mutex<Option<Sender<PoolJob>>>,
    handles: Mutex<Vec<JoinHandle<()>>>,
    workers: usize,
}

impl ComputePool {
    pub fn new(workers: usize) -> Self {
        let workers = workers.max(1);
        let (tx, rx) = mpsc::channel::<PoolJob>();
        let rx = std::sync::Arc::new(Mutex::new(rx));
        let mut handles = Vec::with_capacity(workers);
        for i in 0..workers {
            let rx = rx.clone();
            let handle = thread::Builder::new()
                .name(format!("datacode-task-compute-{}", i))
                .spawn(move || loop {
                    let job = {
                        let guard = match rx.lock() {
                            Ok(g) => g,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                        match guard.recv() {
                            Ok(job) => job,
                            Err(_) => break,
                        }
                    };
                    // The job wrapper already catches panics; this is a second
                    // line of defence so the worker thread survives.
                    let _ = catch_unwind(AssertUnwindSafe(job));
                })
                .expect("failed to spawn compute worker thread");
            handles.push(handle);
        }
        Self {
            sender: Mutex::new(Some(tx)),
            handles: Mutex::new(handles),
            workers,
        }
    }

    pub fn workers(&self) -> usize {
        self.workers
    }

    pub fn execute(&self, job: PoolJob) -> Result<(), String> {
        let guard = match self.sender.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        match guard.as_ref() {
            Some(tx) => tx
                .send(job)
                .map_err(|_| "compute pool is shut down".to_string()),
            None => Err("compute pool is shut down".to_string()),
        }
    }

    pub fn shutdown(&self) {
        {
            let mut guard = match self.sender.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.take();
        }
        let handles = {
            let mut guard = match self.handles.lock() {
                Ok(g) => g,
                Err(poisoned) => poisoned.into_inner(),
            };
            std::mem::take(&mut *guard)
        };
        for handle in handles {
            let _ = handle.join();
        }
    }
}

impl Drop for ComputePool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    #[test]
    fn runs_jobs_and_survives_panic() {
        let pool = ComputePool::new(2);
        let counter = Arc::new(AtomicUsize::new(0));
        let c2 = counter.clone();
        pool.execute(Box::new(move || {
            c2.fetch_add(1, Ordering::SeqCst);
        }))
        .unwrap();
        pool.execute(Box::new(|| panic!("boom"))).unwrap();
        let c3 = counter.clone();
        pool.execute(Box::new(move || {
            c3.fetch_add(1, Ordering::SeqCst);
        }))
        .unwrap();
        // Wait for both increments.
        for _ in 0..100 {
            if counter.load(Ordering::SeqCst) == 2 {
                break;
            }
            thread::sleep(std::time::Duration::from_millis(5));
        }
        assert_eq!(counter.load(Ordering::SeqCst), 2);
        pool.shutdown();
    }
}
