//! Argument helpers for `net` natives.

use crate::common::numeric::{FloatValue, IntValue};
use crate::common::value::{ObjectKind, Value};
use crate::net::error::WebError;
use std::collections::HashMap;

pub fn require_string(args: &[Value], idx: usize, name: &str) -> Result<String, WebError> {
    match args.get(idx) {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Null) | None => Err(WebError::type_err(format!(
            "expected string {name} at argument {}",
            idx + 1
        ))),
        Some(other) => Err(WebError::type_err(format!(
            "expected string {name}, got {}",
            other.to_string()
        ))),
    }
}

pub fn optional_string(args: &[Value], idx: usize) -> Option<String> {
    match args.get(idx) {
        Some(Value::String(s)) => Some(s.clone()),
        _ => None,
    }
}

fn value_as_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => Some(*n),
        Value::Int(IntValue::Finite(n)) => Some(*n as f64),
        Value::Int(IntValue::PosInfinity) => Some(f64::INFINITY),
        Value::Int(IntValue::NegInfinity) => Some(f64::NEG_INFINITY),
        Value::Float(FloatValue::Finite(n)) => Some(*n),
        Value::Float(FloatValue::PosInfinity) => Some(f64::INFINITY),
        Value::Float(FloatValue::NegInfinity) => Some(f64::NEG_INFINITY),
        Value::Float(FloatValue::NaN) => Some(f64::NAN),
        _ => None,
    }
}

pub fn optional_f64(args: &[Value], idx: usize) -> Option<f64> {
    args.get(idx).and_then(value_as_f64)
}

pub fn value_as_string_map(v: &Value) -> Result<HashMap<String, String>, WebError> {
    let Value::Object(rc) = v else {
        return Err(WebError::type_err("expected object for string map"));
    };
    let mut out = HashMap::new();
    match &*rc.borrow() {
        ObjectKind::Legacy(m) => {
            for (k, val) in m {
                out.insert(k.clone(), value_to_plain_string(val));
            }
        }
        ObjectKind::Inline(entries) => {
            for (k, val) in entries {
                if let Value::String(sk) = k {
                    out.insert(sk.clone(), value_to_plain_string(val));
                }
            }
        }
        ObjectKind::Bucket(_) => {
            return Err(WebError::type_err(
                "net options must use a plain object literal (string keys)",
            ));
        }
    }
    Ok(out)
}

pub fn value_to_plain_string(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// Read string-keyed entries from a Legacy/Inline object into a HashMap of Values.
pub fn object_entries(v: &Value) -> Result<HashMap<String, Value>, WebError> {
    let Value::Object(rc) = v else {
        return Err(WebError::type_err("expected object"));
    };
    let mut out = HashMap::new();
    match &*rc.borrow() {
        ObjectKind::Legacy(m) => {
            for (k, val) in m {
                out.insert(k.clone(), val.clone());
            }
        }
        ObjectKind::Inline(entries) => {
            for (k, val) in entries {
                if let Value::String(sk) = k {
                    out.insert(sk.clone(), val.clone());
                }
            }
        }
        ObjectKind::Bucket(_) => {
            return Err(WebError::type_err(
                "net options must use a plain object literal (string keys)",
            ));
        }
    }
    Ok(out)
}

/// Parse HTTP call options from remaining args after URL.
///
/// Supports:
/// - single options object: `{ params, headers, body, json, timeout }`
/// - positional slots in order: params, headers, body, json, timeout
pub fn parse_http_options(args: &[Value]) -> Result<HttpOptions, WebError> {
    let mut opts = HttpOptions::default();
    if args.is_empty() {
        return Ok(opts);
    }
    if args.len() == 1 {
        if let Value::Object(_) = &args[0] {
            return parse_http_options_object(&args[0]);
        }
    }
    // Positional optional: params, headers, body, json, timeout
    if let Some(v) = args.get(0) {
        if !matches!(v, Value::Null) {
            opts.params = Some(value_as_string_map(v)?);
        }
    }
    if let Some(v) = args.get(1) {
        if !matches!(v, Value::Null) {
            opts.headers = Some(value_as_string_map(v)?);
        }
    }
    if let Some(v) = args.get(2) {
        if !matches!(v, Value::Null) {
            opts.body = Some(value_to_plain_string(v));
        }
    }
    if let Some(v) = args.get(3) {
        if !matches!(v, Value::Null) {
            opts.json = Some(v.clone());
        }
    }
    if let Some(v) = args.get(4) {
        if !matches!(v, Value::Null) {
            opts.timeout = Some(
                value_as_f64(v).ok_or_else(|| WebError::type_err("timeout must be a number"))?,
            );
        }
    }
    Ok(opts)
}

fn parse_http_options_object(v: &Value) -> Result<HttpOptions, WebError> {
    let entries = object_entries(v)?;
    let mut opts = HttpOptions::default();
    if let Some(p) = entries.get("params") {
        if !matches!(p, Value::Null) {
            opts.params = Some(value_as_string_map(p)?);
        }
    }
    if let Some(h) = entries.get("headers") {
        if !matches!(h, Value::Null) {
            opts.headers = Some(value_as_string_map(h)?);
        }
    }
    if let Some(b) = entries.get("body") {
        if !matches!(b, Value::Null) {
            opts.body = Some(value_to_plain_string(b));
        }
    }
    if let Some(j) = entries.get("json") {
        if !matches!(j, Value::Null) {
            opts.json = Some(j.clone());
        }
    }
    if let Some(t) = entries.get("timeout") {
        if !matches!(t, Value::Null) {
            opts.timeout = Some(
                value_as_f64(t).ok_or_else(|| WebError::type_err("timeout must be a number"))?,
            );
        }
    }
    Ok(opts)
}

#[derive(Debug, Default)]
pub struct HttpOptions {
    pub params: Option<HashMap<String, String>>,
    pub headers: Option<HashMap<String, String>>,
    pub body: Option<String>,
    pub json: Option<Value>,
    pub timeout: Option<f64>,
}
