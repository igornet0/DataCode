//! Lock-free-ish runtime metrics for TaskManager.

use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Default)]
pub struct MetricsCollector {
    submitted: AtomicU64,
    completed: AtomicU64,
    failed: AtomicU64,
    cancelled: AtomicU64,
    rejected: AtomicU64,
    timed_out: AtomicU64,
    active: AtomicU64,
    peak_active: AtomicU64,
    queue_wait_ns_total: AtomicU64,
    execution_ns_total: AtomicU64,
    queue_wait_ns_max: AtomicU64,
    execution_ns_max: AtomicU64,
    io_dispatched: AtomicU64,
    compute_dispatched: AtomicU64,
}

/// Immutable snapshot returned by `stats()`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TaskStats {
    pub submitted: u64,
    pub completed: u64,
    pub failed: u64,
    pub cancelled: u64,
    pub rejected: u64,
    pub timed_out: u64,
    pub active: u64,
    pub peak_active: u64,
    pub queued: u64,
    pub queue_capacity: u64,
    pub max_concurrent_tasks: u64,
    pub io_workers: u64,
    pub compute_workers: u64,
    pub avg_queue_wait_ms: f64,
    pub max_queue_wait_ms: f64,
    pub avg_execution_ms: f64,
    pub max_execution_ms: f64,
    pub total_queue_wait_ms: f64,
    pub total_execution_ms: f64,
    pub io_dispatched: u64,
    pub compute_dispatched: u64,
}

impl MetricsCollector {
    pub fn record_submitted(&self) {
        self.submitted.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_rejected(&self) {
        self.rejected.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_started(&self) {
        let cur = self.active.fetch_add(1, Ordering::AcqRel) + 1;
        let mut peak = self.peak_active.load(Ordering::Relaxed);
        while cur > peak {
            match self.peak_active.compare_exchange_weak(
                peak,
                cur,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => peak = actual,
            }
        }
    }

    pub fn record_dispatched(&self, io: bool) {
        if io {
            self.io_dispatched.fetch_add(1, Ordering::Relaxed);
        } else {
            self.compute_dispatched.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Record a task that reached a terminal state before a worker started it.
    pub fn record_terminal_queued(&self, cancelled: bool, timed_out: bool) {
        if cancelled {
            self.cancelled.fetch_add(1, Ordering::Relaxed);
        } else if timed_out {
            self.timed_out.fetch_add(1, Ordering::Relaxed);
        } else {
            self.failed.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_finished(
        &self,
        success: bool,
        cancelled: bool,
        timed_out: bool,
        queue_wait_ns: u64,
        execution_ns: u64,
    ) {
        self.active.fetch_sub(1, Ordering::AcqRel);
        if cancelled {
            self.cancelled.fetch_add(1, Ordering::Relaxed);
        } else if timed_out {
            self.timed_out.fetch_add(1, Ordering::Relaxed);
        } else if success {
            self.completed.fetch_add(1, Ordering::Relaxed);
        } else {
            self.failed.fetch_add(1, Ordering::Relaxed);
        }
        self.queue_wait_ns_total
            .fetch_add(queue_wait_ns, Ordering::Relaxed);
        self.queue_wait_ns_max
            .fetch_max(queue_wait_ns, Ordering::Relaxed);
        self.execution_ns_total
            .fetch_add(execution_ns, Ordering::Relaxed);
        self.execution_ns_max
            .fetch_max(execution_ns, Ordering::Relaxed);
    }

    pub fn snapshot(
        &self,
        queued: u64,
        queue_capacity: u64,
        max_concurrent: u64,
        io: u64,
        compute: u64,
    ) -> TaskStats {
        let finished = self.completed.load(Ordering::Relaxed)
            + self.failed.load(Ordering::Relaxed)
            + self.cancelled.load(Ordering::Relaxed)
            + self.timed_out.load(Ordering::Relaxed);
        let wait_total = self.queue_wait_ns_total.load(Ordering::Relaxed);
        let exec_total = self.execution_ns_total.load(Ordering::Relaxed);
        let denom = finished.max(1) as f64;
        TaskStats {
            submitted: self.submitted.load(Ordering::Relaxed),
            completed: self.completed.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            cancelled: self.cancelled.load(Ordering::Relaxed),
            rejected: self.rejected.load(Ordering::Relaxed),
            timed_out: self.timed_out.load(Ordering::Relaxed),
            active: self.active.load(Ordering::Relaxed),
            peak_active: self.peak_active.load(Ordering::Relaxed),
            queued,
            queue_capacity,
            max_concurrent_tasks: max_concurrent,
            io_workers: io,
            compute_workers: compute,
            avg_queue_wait_ms: wait_total as f64 / 1_000_000.0 / denom,
            max_queue_wait_ms: self.queue_wait_ns_max.load(Ordering::Relaxed) as f64 / 1_000_000.0,
            avg_execution_ms: exec_total as f64 / 1_000_000.0 / denom,
            max_execution_ms: self.execution_ns_max.load(Ordering::Relaxed) as f64 / 1_000_000.0,
            total_queue_wait_ms: wait_total as f64 / 1_000_000.0,
            total_execution_ms: exec_total as f64 / 1_000_000.0,
            io_dispatched: self.io_dispatched.load(Ordering::Relaxed),
            compute_dispatched: self.compute_dispatched.load(Ordering::Relaxed),
        }
    }
}
