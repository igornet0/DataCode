//! Complexity scale, workload and priority classification.
//!
//! Complexity is *estimated computational cost* (1..=100) and is deliberately
//! independent from Priority (urgency) and Workload (kind of resource usage).

use serde::{Deserialize, Serialize};

/// Lowest valid complexity value.
pub const MIN_COMPLEXITY: u8 = 1;
/// Highest valid complexity value.
pub const MAX_COMPLEXITY: u8 = 100;
/// Default complexity when a callable has no `complexity(...)` annotation.
pub const DEFAULT_COMPLEXITY: u8 = 10;

/// Normalized complexity (1..=100) with a categorized view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Complexity(u8);

impl Complexity {
    /// Default complexity used when no annotation or a failed evaluation exists.
    pub const DEFAULT: Complexity = Complexity(DEFAULT_COMPLEXITY);

    /// Construct from a numeric value, clamping into `1..=100`.
    pub fn from_f64(value: f64) -> Self {
        if !value.is_finite() {
            return Self::DEFAULT;
        }
        let rounded = value.round();
        let clamped = rounded.clamp(MIN_COMPLEXITY as f64, MAX_COMPLEXITY as f64);
        Complexity(clamped as u8)
    }

    /// Construct from an integer, clamping into `1..=100`.
    pub fn from_i64(value: i64) -> Self {
        let clamped = value.clamp(MIN_COMPLEXITY as i64, MAX_COMPLEXITY as i64);
        Complexity(clamped as u8)
    }

    /// Construct from a raw u8, clamping into `1..=100`.
    pub fn new(value: u8) -> Self {
        Complexity(value.clamp(MIN_COMPLEXITY, MAX_COMPLEXITY))
    }

    /// Raw normalized value.
    pub fn value(self) -> u8 {
        self.0
    }

    /// Category on the default extended scale.
    pub fn category(self) -> ComplexityCategory {
        ComplexityCategory::from_complexity(self)
    }

    /// Scheduler class derived from complexity.
    pub fn task_class(self) -> TaskClass {
        if self.0 <= 25 {
            TaskClass::Lightweight
        } else if self.0 <= 75 {
            TaskClass::Standard
        } else {
            TaskClass::Heavy
        }
    }
}

impl Default for Complexity {
    fn default() -> Self {
        Self::DEFAULT
    }
}

/// Human-readable complexity bands; the scale is extensible via [`ComplexityScale`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ComplexityCategory {
    VeryLow,
    Low,
    Medium,
    High,
    VeryHigh,
}

impl ComplexityCategory {
    pub fn as_str(self) -> &'static str {
        match self {
            ComplexityCategory::VeryLow => "very_low",
            ComplexityCategory::Low => "low",
            ComplexityCategory::Medium => "medium",
            ComplexityCategory::High => "high",
            ComplexityCategory::VeryHigh => "very_high",
        }
    }
}

/// Extensible boundaries of the default 1–100 complexity scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ComplexityScale {
    pub very_low_max: u8,
    pub low_max: u8,
    pub medium_max: u8,
    pub high_max: u8,
}

impl Default for ComplexityScale {
    fn default() -> Self {
        Self {
            very_low_max: 10,
            low_max: 25,
            medium_max: 50,
            high_max: 75,
        }
    }
}

impl ComplexityScale {
    pub fn category_for(&self, value: u8) -> ComplexityCategory {
        if value <= self.very_low_max {
            ComplexityCategory::VeryLow
        } else if value <= self.low_max {
            ComplexityCategory::Low
        } else if value <= self.medium_max {
            ComplexityCategory::Medium
        } else if value <= self.high_max {
            ComplexityCategory::High
        } else {
            ComplexityCategory::VeryHigh
        }
    }
}

impl ComplexityCategory {
    pub fn from_complexity(c: Complexity) -> Self {
        ComplexityScale::default().category_for(c.0)
    }
}

/// Scheduler class based on complexity (independent from priority/workload).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TaskClass {
    Lightweight,
    Standard,
    Heavy,
}

impl TaskClass {
    pub fn as_str(self) -> &'static str {
        match self {
            TaskClass::Lightweight => "lightweight",
            TaskClass::Standard => "standard",
            TaskClass::Heavy => "heavy",
        }
    }
}

/// Nature of the work; determines the executor used by the dispatcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Workload {
    Io,
    Compute,
    Gpu,
    General,
}

impl Workload {
    pub fn as_str(self) -> &'static str {
        match self {
            Workload::Io => "io",
            Workload::Compute => "compute",
            Workload::Gpu => "gpu",
            Workload::General => "general",
        }
    }

    pub fn is_io(self) -> bool {
        matches!(self, Workload::Io | Workload::General)
    }
}

/// Scheduling urgency (not computational cost). Higher value = more urgent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct Priority(u8);

impl Priority {
    pub const LOWEST: Priority = Priority(1);
    pub const LOW: Priority = Priority(2);
    pub const NORMAL: Priority = Priority(3);
    pub const HIGH: Priority = Priority(4);
    pub const CRITICAL: Priority = Priority(5);
    pub const DEFAULT: Priority = Priority::NORMAL;
    /// Default number of priority levels.
    pub const DEFAULT_LEVELS: u8 = 5;

    pub fn new(level: u8, levels: u8) -> Self {
        let levels = levels.max(1);
        Priority(level.clamp(1, levels))
    }

    pub fn value(self) -> u8 {
        self.0
    }
}

impl Default for Priority {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_and_clamps() {
        assert_eq!(Complexity::from_i64(-50).value(), 1);
        assert_eq!(Complexity::from_i64(0).value(), 1);
        assert_eq!(Complexity::from_i64(101).value(), 100);
        assert_eq!(Complexity::from_f64(f64::NAN), Complexity::DEFAULT);
        assert_eq!(Complexity::from_f64(f64::INFINITY), Complexity::DEFAULT);
        assert_eq!(Complexity::from_f64(49.6).value(), 50);
    }

    #[test]
    fn categories_and_classes() {
        assert_eq!(Complexity::new(1).category(), ComplexityCategory::VeryLow);
        assert_eq!(Complexity::new(10).category(), ComplexityCategory::VeryLow);
        assert_eq!(Complexity::new(25).category(), ComplexityCategory::Low);
        assert_eq!(Complexity::new(50).category(), ComplexityCategory::Medium);
        assert_eq!(Complexity::new(75).category(), ComplexityCategory::High);
        assert_eq!(
            Complexity::new(100).category(),
            ComplexityCategory::VeryHigh
        );
        assert_eq!(Complexity::new(25).task_class(), TaskClass::Lightweight);
        assert_eq!(Complexity::new(26).task_class(), TaskClass::Standard);
        assert_eq!(Complexity::new(75).task_class(), TaskClass::Standard);
        assert_eq!(Complexity::new(76).task_class(), TaskClass::Heavy);
    }

    #[test]
    fn priority_clamped_to_levels() {
        assert_eq!(Priority::new(0, 5).value(), 1);
        assert_eq!(Priority::new(9, 5).value(), 5);
        assert_eq!(Priority::new(9, 10).value(), 9);
    }
}
