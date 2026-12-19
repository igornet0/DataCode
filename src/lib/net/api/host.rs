//! Helpers to build and inspect native web-framework host objects.

use crate::common::value::{ObjectKind, Value};
use crate::common::web_host;
use std::collections::HashMap;

/// Build a host object with the given type tag, id, and extra fields.
pub(crate) fn host_object(tag: &str, id: usize, extra: Vec<(String, Value)>) -> Value {
    let mut map = HashMap::new();
    map.insert(web_host::HOST_MARKER.to_string(), Value::String(tag.to_string()));
    map.insert(
        web_host::HOST_ID.to_string(),
        Value::Number(id as f64),
    );
    for (k, v) in extra {
        map.insert(k, v);
    }
    Value::legacy_object(map)
}

/// Read the numeric id from a host object, if it is one.
pub(crate) fn host_id(v: &Value) -> Option<usize> {
    let Value::Object(rc) = v else {
        return None;
    };
    let obj = rc.borrow();
    if !obj.str_key_contains(web_host::HOST_MARKER) {
        return None;
    }
    obj.str_key_get(web_host::HOST_ID)
        .and_then(value_as_usize)
}

/// Convert a `Value` to `f64` (number, finite int, or finite float).
pub(crate) fn value_as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => Some(*n),
        Value::Int(crate::common::numeric::IntValue::Finite(n)) => Some(*n as f64),
        Value::Float(crate::common::numeric::FloatValue::Finite(n)) => Some(*n),
        _ => None,
    }
}

/// Convert a `Value` to `usize` (whole non-negative number/int).
pub(crate) fn value_as_usize(v: &Value) -> Option<usize> {
    let n = value_as_f64(v)?;
    if n >= 0.0 && n.fract() == 0.0 {
        Some(n as usize)
    } else {
        None
    }
}

/// Convert a `Value` to `u16` (whole number/int in range).
pub(crate) fn value_as_u16(v: &Value) -> Option<u16> {
    let n = value_as_f64(v)?;
    if n >= 0.0 && n <= u16::MAX as f64 {
        Some(n as u16)
    } else {
        None
    }
}

/// Read the type tag of a host object.
#[allow(dead_code)]
pub(crate) fn host_tag(v: &Value) -> Option<String> {
    let Value::Object(rc) = v else {
        return None;
    };
    let obj = rc.borrow();
    match obj.str_key_get(web_host::HOST_MARKER) {
        Some(Value::String(s)) => Some(s.clone()),
        _ => None,
    }
}

/// Build a callable host object (has `__call__` native) used for decorators and `call_next`.
pub(crate) fn callable_host_object(tag: &str, id: usize, call_native: usize) -> Value {
    host_object(
        tag,
        id,
        vec![(
            web_host::HOST_CALL.to_string(),
            Value::NativeFunction(call_native),
        )],
    )
}

/// Extract a `Value` from a native argument list, defensively dropping a leading namespace
/// receiver (`net`, `net.api`, `net.schema`) if present (zero-arg module-method heuristic).
pub(crate) fn strip_namespace_receiver(args: &[Value]) -> &[Value] {
    if args.is_empty() {
        return args;
    }
    match &args[0] {
        Value::Object(rc) => {
            let obj = rc.borrow();
            // Callables (native functions, `__call__` host constructors, class objects) are
            // never namespace receivers: an argument list may legitimately start with one.
            if is_callable_value(&args[0]) {
                return args;
            }
            // Namespace objects (`net`, `net.http`, `net.api`, `net.schema`, `net.error`):
            // plain host objects always carry `__dc_host__` and are never namespace receivers.
            if obj.str_key_contains(web_host::HOST_MARKER) {
                return args;
            }
            let is_ns = obj
                .str_key_pairs()
                .iter()
                .any(|(k, _)| {
                    k == "http" || k == "data" || k == "api" || k == "schema" || k == "error"
                });
            if is_ns {
                return &args[1..];
            }
        }
        _ => {}
    }
    args
}

/// True when `v` is a callable value (native function or callable object such as a `net.error`
/// class constructor / class) so it must be passed through as a real argument.
fn is_callable_value(v: &Value) -> bool {
    match v {
        Value::NativeFunction(_) => true,
        Value::Object(rc) => {
            let obj = rc.borrow();
            if let Some(call) = obj.str_key_get(web_host::HOST_CALL) {
                if matches!(call, Value::NativeFunction(_)) {
                    return true;
                }
            }
            if let Some(Value::String(kind)) = obj.str_key_get("__kind") {
                return kind == "class" || kind == "function";
            }
            false
        }
        _ => false,
    }
}

/// Borrow a host object's legacy map (if it is one).
#[allow(dead_code)]
pub(crate) fn as_legacy<'a>(v: &'a Value) -> Option<std::cell::Ref<'a, ObjectKind>> {
    if let Value::Object(rc) = v {
        if rc.borrow().str_key_contains(web_host::HOST_MARKER) {
            return Some(rc.borrow());
        }
    }
    None
}
