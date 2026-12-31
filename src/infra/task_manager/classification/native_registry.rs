//! Side-registry for complexity metadata of native/ABI functions.
//!
//! The ABI layout is intentionally untouched: native complexity lives in a
//! process-wide `Send + Sync` registry keyed by native index and/or export name.

use super::complexity::Complexity;
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

struct NativeComplexityRegistry {
    by_index: HashMap<usize, Complexity>,
    by_name: HashMap<String, Complexity>,
}

fn registry() -> &'static RwLock<NativeComplexityRegistry> {
    static REG: OnceLock<RwLock<NativeComplexityRegistry>> = OnceLock::new();
    REG.get_or_init(|| {
        RwLock::new(NativeComplexityRegistry {
            by_index: HashMap::new(),
            by_name: HashMap::new(),
        })
    })
}

/// Register complexity metadata for a built-in native index.
pub fn register_native_complexity(native_index: usize, complexity: Complexity) {
    if let Ok(mut reg) = registry().write() {
        reg.by_index.insert(native_index, complexity);
    }
}

/// Register complexity metadata by export name (built-in or ABI).
pub fn register_native_complexity_named(name: impl Into<String>, complexity: Complexity) {
    if let Ok(mut reg) = registry().write() {
        reg.by_name.insert(name.into(), complexity);
    }
}

/// Register metadata for both index and name.
pub fn register_native_complexity_with_name(
    native_index: Option<usize>,
    name: Option<&str>,
    complexity: Complexity,
) {
    if let Ok(mut reg) = registry().write() {
        if let Some(idx) = native_index {
            reg.by_index.insert(idx, complexity);
        }
        if let Some(name) = name {
            reg.by_name.insert(name.to_string(), complexity);
        }
    }
}

/// Complexity registered for a native index, if any.
pub fn native_complexity(native_index: usize) -> Option<Complexity> {
    registry()
        .read()
        .ok()
        .and_then(|reg| reg.by_index.get(&native_index).copied())
}

/// Complexity registered for a native export name, if any.
pub fn native_complexity_by_name(name: &str) -> Option<Complexity> {
    registry()
        .read()
        .ok()
        .and_then(|reg| reg.by_name.get(name).copied())
}

/// Snapshot of registered native complexity metadata (for diagnostics/tests).
pub fn native_complexity_snapshot() -> (HashMap<usize, Complexity>, HashMap<String, Complexity>) {
    match registry().read() {
        Ok(reg) => (reg.by_index.clone(), reg.by_name.clone()),
        Err(_) => (HashMap::new(), HashMap::new()),
    }
}
