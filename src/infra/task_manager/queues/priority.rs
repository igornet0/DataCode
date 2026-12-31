//! Multi-class priority queue with aging, fairness and a bounded capacity.
//!
//! Scheduling classes (Lightweight / Standard / Heavy) depend on *complexity*,
//! while ordering within a class depends on *priority*. Priority is independent
//! from workload, which is only used by the dispatcher to choose an executor.

use crate::infra::task_manager::classification::{Priority, TaskClass};
use crate::infra::task_manager::resources::SchedulerStrategy;
use std::collections::VecDeque;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy)]
pub struct SchedulerPolicy {
    pub priority_levels: u8,
    pub aging_ms: u64,
    pub strategy: SchedulerStrategy,
}

impl SchedulerPolicy {
    pub fn effective_priority(&self, priority: Priority, wait: Duration) -> u8 {
        let levels = self.priority_levels.max(1);
        let base = priority.value().clamp(1, levels);
        if self.aging_ms == 0 {
            return base;
        }
        let aging_steps = (wait.as_millis() as u64) / self.aging_ms;
        let aged = (base as u64).saturating_add(aging_steps);
        aged.min(levels as u64) as u8
    }
}

#[derive(Debug)]
pub struct QueueItem<T> {
    pub id: u64,
    pub class: TaskClass,
    pub priority: Priority,
    pub enqueued_at: Instant,
    pub payload: T,
}

impl<T> QueueItem<T> {
    pub fn wait_time(&self, now: Instant) -> Duration {
        now.saturating_duration_since(self.enqueued_at)
    }
}

fn class_index(class: TaskClass) -> usize {
    match class {
        TaskClass::Lightweight => 0,
        TaskClass::Standard => 1,
        TaskClass::Heavy => 2,
    }
}

const CLASS_COUNT: usize = 3;
// Weighted round-robin weights for the Balanced strategy (Light : Standard : Heavy).
const CLASS_WEIGHTS: [usize; CLASS_COUNT] = [3, 2, 1];

pub struct PriorityQueue<T> {
    queues: [VecDeque<QueueItem<T>>; CLASS_COUNT],
    len: usize,
    capacity: usize,
    policy: SchedulerPolicy,
    last_class: usize,
    weighted_cursor: usize,
    weighted_used: usize,
    stats_popped: [u64; CLASS_COUNT],
}

impl<T> PriorityQueue<T> {
    pub fn new(capacity: usize, policy: SchedulerPolicy) -> Self {
        Self {
            queues: [VecDeque::new(), VecDeque::new(), VecDeque::new()],
            len: 0,
            capacity: capacity.max(1),
            policy,
            last_class: 0,
            weighted_cursor: 0,
            weighted_used: 0,
            stats_popped: [0; CLASS_COUNT],
        }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn policy(&self) -> SchedulerPolicy {
        self.policy
    }

    pub fn class_len(&self, class: TaskClass) -> usize {
        self.queues[class_index(class)].len()
    }

    pub fn class_counts(&self) -> [usize; CLASS_COUNT] {
        [
            self.queues[0].len(),
            self.queues[1].len(),
            self.queues[2].len(),
        ]
    }

    /// Push an item. Returns the item back when the queue is full.
    pub fn push(&mut self, item: QueueItem<T>) -> Result<(), QueueItem<T>> {
        if self.len >= self.capacity {
            return Err(item);
        }
        self.queues[class_index(item.class)].push_back(item);
        self.len += 1;
        Ok(())
    }

    /// Remove a queued item by task id (used for cancellation of queued tasks).
    pub fn remove_by_id(&mut self, id: u64) -> Option<QueueItem<T>> {
        for q in &mut self.queues {
            if let Some(pos) = q.iter().position(|it| it.id == id) {
                let item = q.remove(pos)?;
                self.len -= 1;
                return Some(item);
            }
        }
        None
    }

    /// Pop the next eligible item according to the configured strategy.
    pub fn pop_next(&mut self, now: Instant) -> Option<QueueItem<T>> {
        if self.len == 0 {
            return None;
        }
        match self.policy.strategy {
            SchedulerStrategy::Priority => self.pop_highest_priority(now),
            SchedulerStrategy::Fairness => self.pop_round_robin(now),
            SchedulerStrategy::Balanced => self.pop_weighted(now),
        }
    }

    fn pop_highest_priority(&mut self, now: Instant) -> Option<QueueItem<T>> {
        // Compare effective (aged) priority; ties go to the class with the
        // longest-waiting head item, then FIFO within the class.
        let mut best: Option<(usize, usize, u8, Duration)> = None;
        for (ci, q) in self.queues.iter().enumerate() {
            if q.is_empty() {
                continue;
            }
            // Items inside a class are not kept sorted by effective priority because
            // aging changes scores over time; scan heads of each priority bucket.
            // To keep O(n) bounded, scan the class queue for its best item.
            for (idx, item) in q.iter().enumerate() {
                let eff = self
                    .policy
                    .effective_priority(item.priority, item.wait_time(now));
                let wait = item.wait_time(now);
                let better = match best {
                    None => true,
                    Some((_, _, best_eff, best_wait)) => {
                        eff > best_eff || (eff == best_eff && wait > best_wait)
                    }
                };
                if better {
                    best = Some((ci, idx, eff, wait));
                }
            }
        }
        let (ci, idx, _, _) = best?;
        let item = self.queues[ci].remove(idx)?;
        self.len -= 1;
        self.stats_popped[ci] += 1;
        Some(item)
    }

    fn pop_round_robin(&mut self, now: Instant) -> Option<QueueItem<T>> {
        for step in 1..=CLASS_COUNT {
            let ci = (self.last_class + step) % CLASS_COUNT;
            if let Some(item) = self.pop_best_in_class(ci, now) {
                self.last_class = ci;
                return Some(item);
            }
        }
        None
    }

    fn pop_weighted(&mut self, now: Instant) -> Option<QueueItem<T>> {
        // Weighted interleaving of classes, skipping empty ones so unused
        // weight is redistributed instead of idling the scheduler.
        for _ in 0..=CLASS_COUNT {
            let mut ci = self.weighted_cursor;
            let mut probe = 0;
            while probe < CLASS_COUNT {
                if !self.queues[ci].is_empty() && self.weighted_used < CLASS_WEIGHTS[ci] {
                    if let Some(item) = self.pop_best_in_class(ci, now) {
                        self.weighted_used += 1;
                        if self.weighted_used >= CLASS_WEIGHTS[ci] {
                            self.weighted_used = 0;
                            self.weighted_cursor = (ci + 1) % CLASS_COUNT;
                        } else {
                            self.weighted_cursor = ci;
                        }
                        return Some(item);
                    }
                }
                ci = (ci + 1) % CLASS_COUNT;
                probe += 1;
            }
            // All active classes exhausted their current weight: reset weights.
            if self.weighted_used != 0 {
                self.weighted_used = 0;
                self.weighted_cursor = (self.weighted_cursor + 1) % CLASS_COUNT;
            } else {
                break;
            }
        }
        // Fallback (should only be reachable with inconsistent weight state).
        self.pop_round_robin(now)
    }

    fn pop_best_in_class(&mut self, ci: usize, now: Instant) -> Option<QueueItem<T>> {
        let q = &self.queues[ci];
        if q.is_empty() {
            return None;
        }
        let mut best_idx = 0;
        let mut best_eff = 0u8;
        let mut best_wait = Duration::ZERO;
        for (idx, item) in q.iter().enumerate() {
            let wait = item.wait_time(now);
            let eff = self.policy.effective_priority(item.priority, wait);
            if idx == 0 || eff > best_eff || (eff == best_eff && wait > best_wait) {
                best_idx = idx;
                best_eff = eff;
                best_wait = wait;
            }
        }
        let item = self.queues[ci].remove(best_idx)?;
        self.len -= 1;
        self.stats_popped[ci] += 1;
        Some(item)
    }

    pub fn popped_counts(&self) -> [u64; CLASS_COUNT] {
        self.stats_popped
    }

    pub fn clear(&mut self) -> Vec<QueueItem<T>> {
        let mut out = Vec::with_capacity(self.len);
        for q in &mut self.queues {
            out.extend(q.drain(..));
        }
        self.len = 0;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy(strategy: SchedulerStrategy) -> SchedulerPolicy {
        SchedulerPolicy {
            priority_levels: 5,
            aging_ms: 100,
            strategy,
        }
    }

    fn item(id: u64, class: TaskClass, prio: u8, now: Instant) -> QueueItem<u64> {
        QueueItem {
            id,
            class,
            priority: Priority::new(prio, 5),
            enqueued_at: now,
            payload: id,
        }
    }

    #[test]
    fn bounded_capacity_and_remove() {
        let now = Instant::now();
        let mut q = PriorityQueue::new(2, policy(SchedulerStrategy::Balanced));
        assert!(q.push(item(1, TaskClass::Lightweight, 3, now)).is_ok());
        assert!(q.push(item(2, TaskClass::Standard, 3, now)).is_ok());
        assert!(q.push(item(3, TaskClass::Heavy, 3, now)).is_err());
        assert_eq!(q.len(), 2);
        let removed = q.remove_by_id(1).unwrap();
        assert_eq!(removed.id, 1);
        assert_eq!(q.len(), 1);
        assert!(q.push(item(3, TaskClass::Heavy, 3, now)).is_ok());
    }

    #[test]
    fn priority_strategy_orders_by_priority() {
        let now = Instant::now();
        let mut q = PriorityQueue::new(10, policy(SchedulerStrategy::Priority));
        q.push(item(1, TaskClass::Lightweight, 1, now)).unwrap();
        q.push(item(2, TaskClass::Standard, 5, now)).unwrap();
        q.push(item(3, TaskClass::Heavy, 3, now)).unwrap();
        assert_eq!(q.pop_next(now).unwrap().id, 2);
        assert_eq!(q.pop_next(now).unwrap().id, 3);
        assert_eq!(q.pop_next(now).unwrap().id, 1);
    }

    #[test]
    fn aging_promotes_waiting_task() {
        let now = Instant::now();
        let mut q = PriorityQueue::new(10, policy(SchedulerStrategy::Priority));
        q.push(item(1, TaskClass::Lightweight, 1, now)).unwrap();
        q.push(item(2, TaskClass::Standard, 3, now)).unwrap();
        // Task 1 waited 400ms => 1 + 4 age steps = level 5.
        let later = now + Duration::from_millis(400);
        assert_eq!(q.pop_next(later).unwrap().id, 1);
    }

    #[test]
    fn fairness_rotates_classes() {
        let now = Instant::now();
        let mut q = PriorityQueue::new(10, policy(SchedulerStrategy::Fairness));
        q.push(item(1, TaskClass::Lightweight, 3, now)).unwrap();
        q.push(item(2, TaskClass::Standard, 3, now)).unwrap();
        q.push(item(3, TaskClass::Heavy, 3, now)).unwrap();
        let mut order = Vec::new();
        for _ in 0..3 {
            order.push(q.pop_next(now).unwrap().id);
        }
        assert_eq!(order.len(), 3);
        // All classes serve once in round-robin order.
        assert_eq!(order, vec![2, 3, 1]);
    }

    #[test]
    fn balanced_redistributes_empty_class_weight() {
        let now = Instant::now();
        let mut q = PriorityQueue::new(10, policy(SchedulerStrategy::Balanced));
        for id in 1..=3 {
            q.push(item(id, TaskClass::Standard, 3, now)).unwrap();
        }
        let mut ids = Vec::new();
        while let Some(it) = q.pop_next(now) {
            ids.push(it.id);
        }
        assert_eq!(ids.len(), 3);
    }
}
