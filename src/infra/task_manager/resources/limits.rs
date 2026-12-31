//! TaskManager configuration and resource limits.
//!
//! Settings can be supplied programmatically, via environment variables, or via
//! the project config (`[runtime]`, `[runtime.task_manager]`,
//! `[runtime.resources]`, `[runtime.scheduler]` in `datacode.toml` / `dpm.toml`).

use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SchedulerStrategy {
    Balanced,
    Priority,
    Fairness,
}

impl SchedulerStrategy {
    pub fn as_str(self) -> &'static str {
        match self {
            SchedulerStrategy::Balanced => "balanced",
            SchedulerStrategy::Priority => "priority",
            SchedulerStrategy::Fairness => "fairness",
        }
    }
}

/// Resource and scheduling configuration for the TaskManager.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskManagerConfig {
    pub enabled: bool,
    /// True when `workers = "auto"`.
    pub workers_auto: bool,
    /// Explicit compute worker count (used when `workers_auto == false`).
    pub workers: usize,
    pub io_workers: usize,
    pub max_concurrent_tasks: usize,
    pub max_queue_size: usize,
    pub priority_levels: u8,
    pub strategy: SchedulerStrategy,
    /// Priority aging interval in milliseconds.
    pub aging_ms: u64,
    /// CPU usage cap in percent (1..=100); scales compute worker pool.
    pub cpu_limit_percent: u8,
    /// Memory limit in bytes (0 = unlimited). Parsed from "4GB" etc.
    pub memory_limit_bytes: u64,
    /// Default timeout per task in milliseconds (0 = none).
    pub default_timeout_ms: u64,
    /// Maximum completed task metadata entries retained for `status()`/`stats()`.
    pub completed_retention: usize,
    /// Age in milliseconds after which finished task metadata is cleaned up.
    pub completed_ttl_ms: u64,
}

impl Default for TaskManagerConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            workers_auto: true,
            workers: 0,
            io_workers: 4,
            max_concurrent_tasks: 256,
            max_queue_size: 1024,
            priority_levels: 5,
            strategy: SchedulerStrategy::Balanced,
            aging_ms: 50,
            cpu_limit_percent: 100,
            memory_limit_bytes: 4 * 1024 * 1024 * 1024,
            default_timeout_ms: 0,
            completed_retention: 1024,
            completed_ttl_ms: 300_000,
        }
    }
}

impl TaskManagerConfig {
    /// Resolve the effective compute worker count considering auto/cpu_limit.
    pub fn compute_workers(&self) -> usize {
        let base = if self.workers_auto {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(2)
                .clamp(1, 32)
        } else {
            self.workers.max(1)
        };
        let pct = self.cpu_limit_percent.clamp(1, 100) as usize;
        (base * pct / 100).max(1)
    }

    pub fn effective_io_workers(&self) -> usize {
        self.io_workers.max(1).min(self.max_concurrent_tasks.max(1))
    }

    pub fn effective_max_concurrent(&self) -> usize {
        self.max_concurrent_tasks.max(1)
    }

    pub fn effective_queue_size(&self) -> usize {
        self.max_queue_size.max(1)
    }

    /// Parse runtime settings from a TOML document (silently ignores absent sections).
    pub fn from_toml_str(src: &str) -> Self {
        let mut cfg = Self::default();
        let Ok(root) = toml::from_str::<toml::Value>(src) else {
            return cfg;
        };
        let Some(runtime) = root.get("runtime").and_then(|v| v.as_table()) else {
            return cfg;
        };

        if let Some(tm) = runtime.get("task_manager").and_then(|v| v.as_table()) {
            if let Some(v) = tm.get("enabled").and_then(|v| v.as_bool()) {
                cfg.enabled = v;
            }
            if let Some(v) = tm.get("workers") {
                match v {
                    toml::Value::String(s) if s.eq_ignore_ascii_case("auto") => {
                        cfg.workers_auto = true;
                    }
                    toml::Value::Integer(n) if *n > 0 => {
                        cfg.workers_auto = false;
                        cfg.workers = *n as usize;
                    }
                    _ => {}
                }
            }
            if let Some(n) = tm.get("max_concurrent_tasks").and_then(|v| v.as_integer()) {
                if n > 0 {
                    cfg.max_concurrent_tasks = n as usize;
                }
            }
            if let Some(n) = tm.get("max_queue_size").and_then(|v| v.as_integer()) {
                if n > 0 {
                    cfg.max_queue_size = n as usize;
                }
            }
            if let Some(n) = tm.get("io_workers").and_then(|v| v.as_integer()) {
                if n > 0 {
                    cfg.io_workers = n as usize;
                }
            }
            if let Some(n) = tm.get("default_timeout_ms").and_then(|v| v.as_integer()) {
                if n >= 0 {
                    cfg.default_timeout_ms = n as u64;
                }
            }
        }
        if let Some(res) = runtime.get("resources").and_then(|v| v.as_table()) {
            if let Some(n) = res.get("cpu_limit").and_then(|v| v.as_integer()) {
                cfg.cpu_limit_percent = n.clamp(1, 100) as u8;
            }
            if let Some(v) = res.get("memory_limit") {
                if let Some(bytes) = parse_memory_size(v) {
                    cfg.memory_limit_bytes = bytes;
                }
            }
        }
        if let Some(sched) = runtime.get("scheduler").and_then(|v| v.as_table()) {
            if let Some(s) = sched.get("strategy").and_then(|v| v.as_str()) {
                cfg.strategy = match s.to_ascii_lowercase().as_str() {
                    "priority" => SchedulerStrategy::Priority,
                    "fairness" | "fair" => SchedulerStrategy::Fairness,
                    _ => SchedulerStrategy::Balanced,
                };
            }
            if let Some(n) = sched.get("priority_levels").and_then(|v| v.as_integer()) {
                if n > 0 {
                    cfg.priority_levels = n.clamp(1, 16) as u8;
                }
            }
            if let Some(n) = sched.get("aging_ms").and_then(|v| v.as_integer()) {
                if n > 0 {
                    cfg.aging_ms = n as u64;
                }
            }
        }
        cfg
    }

    /// Load config from `path` if it exists.
    pub fn from_file(path: &Path) -> Option<Self> {
        let src = std::fs::read_to_string(path).ok()?;
        Some(Self::from_toml_str(&src))
    }

    /// Load configuration from environment and the nearest `datacode.toml`/`dpm.toml`.
    pub fn load_default() -> Self {
        let mut cfg = Self::default();
        if let Ok(path) = std::env::var("DATACODE_CONFIG") {
            if let Some(file_cfg) = Self::from_file(Path::new(&path)) {
                cfg = file_cfg;
            }
        } else {
            for name in ["datacode.toml", "dpm.toml"] {
                if let Some(file_cfg) = Self::from_file(Path::new(name)) {
                    cfg = file_cfg;
                    break;
                }
            }
        }
        if let Ok(v) = std::env::var("DATACODE_TASK_WORKERS") {
            if v.eq_ignore_ascii_case("auto") {
                cfg.workers_auto = true;
            } else if let Ok(n) = v.parse::<usize>() {
                if n > 0 {
                    cfg.workers_auto = false;
                    cfg.workers = n;
                }
            }
        }
        if let Ok(v) = std::env::var("DATACODE_CPU_LIMIT") {
            if let Ok(n) = v.parse::<i64>() {
                cfg.cpu_limit_percent = n.clamp(1, 100) as u8;
            }
        }
        if let Ok(v) = std::env::var("DATACODE_MEMORY_LIMIT") {
            if let Some(bytes) = parse_memory_size(&toml::Value::String(v)) {
                cfg.memory_limit_bytes = bytes;
            }
        }
        cfg
    }
}

/// Parse a memory size such as `4GB`, `512MB`, `1024` (bytes).
pub fn parse_memory_size(value: &toml::Value) -> Option<u64> {
    match value {
        toml::Value::Integer(n) if *n >= 0 => Some(*n as u64),
        toml::Value::String(s) => parse_memory_str(s),
        _ => None,
    }
}

pub fn parse_memory_str(s: &str) -> Option<u64> {
    let t = s.trim().to_ascii_uppercase().replace(' ', "");
    if t.is_empty() {
        return None;
    }
    let (num, mult) = if let Some(v) = t.strip_suffix("GB").or_else(|| t.strip_suffix("GIB")) {
        (v, 1024u64 * 1024 * 1024)
    } else if let Some(v) = t.strip_suffix("MB").or_else(|| t.strip_suffix("MIB")) {
        (v, 1024u64 * 1024)
    } else if let Some(v) = t.strip_suffix("KB").or_else(|| t.strip_suffix("KIB")) {
        (v, 1024u64)
    } else if let Some(v) = t.strip_suffix("B") {
        (v, 1)
    } else {
        (t.as_str(), 1)
    };
    let n: f64 = num.parse().ok()?;
    if !n.is_finite() || n < 0.0 {
        return None;
    }
    Some((n * mult as f64) as u64)
}

/// Snapshot of effective resource limits for stats/introspection.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceLimits {
    pub compute_workers: usize,
    pub io_workers: usize,
    pub max_concurrent_tasks: usize,
    pub max_queue_size: usize,
    pub cpu_limit_percent: u8,
    pub memory_limit_bytes: u64,
    pub priority_levels: u8,
    pub strategy: String,
    pub aging_ms: u64,
}

impl ResourceLimits {
    pub fn from_config(cfg: &TaskManagerConfig) -> Self {
        Self {
            compute_workers: cfg.compute_workers(),
            io_workers: cfg.effective_io_workers(),
            max_concurrent_tasks: cfg.effective_max_concurrent(),
            max_queue_size: cfg.effective_queue_size(),
            cpu_limit_percent: cfg.cpu_limit_percent,
            memory_limit_bytes: cfg.memory_limit_bytes,
            priority_levels: cfg.priority_levels,
            strategy: cfg.strategy.as_str().to_string(),
            aging_ms: cfg.aging_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_runtime_toml_sections() {
        let src = r#"
            [runtime]
            mode = "adaptive"

            [runtime.task_manager]
            enabled = true
            workers = "auto"
            max_concurrent_tasks = 128

            [runtime.resources]
            cpu_limit = 80
            memory_limit = "4GB"

            [runtime.scheduler]
            strategy = "balanced"
            priority_levels = 5
            aging_ms = 100
        "#;
        let cfg = TaskManagerConfig::from_toml_str(src);
        assert!(cfg.enabled);
        assert!(cfg.workers_auto);
        assert_eq!(cfg.max_concurrent_tasks, 128);
        assert_eq!(cfg.cpu_limit_percent, 80);
        assert_eq!(cfg.memory_limit_bytes, 4 * 1024 * 1024 * 1024);
        assert_eq!(cfg.priority_levels, 5);
        assert_eq!(cfg.aging_ms, 100);
        assert_eq!(cfg.strategy, SchedulerStrategy::Balanced);
    }

    #[test]
    fn parses_memory_units() {
        assert_eq!(parse_memory_str("4GB"), Some(4 * 1024 * 1024 * 1024));
        assert_eq!(parse_memory_str("512MB"), Some(512 * 1024 * 1024));
        assert_eq!(parse_memory_str("1024"), Some(1024));
    }
}
