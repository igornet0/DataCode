//! Error host objects for `net.error` — the single error namespace of the network
//! subsystem (`net.http`, `net.api`, `net.schema`, `net.websocket`, ...).
//!
//! Hierarchy:
//!
//! ```text
//! NetError
//! ├── HTTPException            (status_code, headers, detail)
//! ├── NetworkError
//! │   ├── ConnectionError
//! │   └── TimeoutError
//! ├── RequestError
//! ├── ResponseError
//! ├── ValidationError
//! ├── SerializationError
//! ├── ServerError
//! └── WebSocketError
//! ```
//!
//! Every error is a host object (`__dc_host__: "net.error"`) carrying the stable fields
//! `message`, `code`, `type`, `details`, `cause` (plus `__error_type` used by the VM's
//! typed `catch` matching), and `HTTPException` additionally `status_code`, `headers`,
//! `detail`.
//!
//! A constructor is a plain map of the class name to a `NativeFunction` (so `error.HTTPException`
//! can be passed to `@app.exception_handler(error.HTTPException)` and recognized by its marker);
//! calling it builds the host object.

use crate::common::value::Value;
use crate::common::web_host;
use crate::net::api::host::{strip_namespace_receiver, value_as_u16};
use std::collections::HashMap;

/// Marker `type` value for `HTTPException` (also its class name).
pub const HTTP_EXCEPTION: &str = "HTTPException";
/// Marker `type` value for `NetError` (base class).
pub const NET_ERROR: &str = "NetError";

/// Host tag for all `net.error` instances and class constructors.
pub const HOST_TAG: &str = "net.error";

/// All error class names in the `net.error` hierarchy (base first).
pub const CLASSES: &[(&str, usize)] = &[
    ("NetError", 0),
    ("HTTPException", 1),
    ("NetworkError", 2),
    ("ConnectionError", 3),
    ("TimeoutError", 4),
    ("RequestError", 5),
    ("ResponseError", 6),
    ("ValidationError", 7),
    ("SerializationError", 8),
    ("ServerError", 9),
    ("WebSocketError", 10),
];

/// Default `code` (machine-readable identifier) for each error class.
pub fn default_code(type_name: &str) -> &'static str {
    match type_name {
        "HTTPException" => "ERR_HTTP",
        "NetworkError" => "ERR_NETWORK",
        "ConnectionError" => "ERR_CONNECTION",
        "TimeoutError" => "ERR_TIMEOUT",
        "RequestError" => "ERR_REQUEST",
        "ResponseError" => "ERR_RESPONSE",
        "ValidationError" => "ERR_VALIDATION",
        "SerializationError" => "ERR_SERIALIZATION",
        "ServerError" => "ERR_SERVER",
        "WebSocketError" => "ERR_WEBSOCKET",
        _ => "ERR_NET",
    }
}

/// True if `class_name` (a concrete error class) is `target` or inherits from it.
pub fn is_a(class_name: &str, target: &str) -> bool {
    if class_name == target {
        return true;
    }
    match class_name {
        "ConnectionError" | "TimeoutError" => match target {
            "NetworkError" | "NetError" => true,
            _ => false,
        },
        "NetworkError" | "RequestError" | "ResponseError" | "ValidationError"
        | "SerializationError" | "ServerError" | "WebSocketError" => target == "NetError",
        "HTTPException" => target == "NetError",
        _ => false,
    }
}

/// Read the error class name from a host object produced by `net.error` (either an instance
/// with `__error_type`, a class constructor, or a `__dc_host__: "net.error[.<Class>]"` tag).
pub fn error_class_name(value: &Value) -> Option<String> {
    let Value::Object(rc) = value else {
        return None;
    };
    let obj = rc.borrow();
    // Raw constructor marker: __dc_host__ == "net.error.<Class>" (without calling it).
    if let Some(Value::String(tag)) = obj.str_key_get(web_host::HOST_MARKER) {
        if let Some(rest) = tag.strip_prefix("net.error.") {
            return Some(rest.to_string());
        }
    }
    if let Some(Value::String(name)) = obj.str_key_get(crate::vm::natives::basic::ERROR_TYPE_KEY) {
        return Some(name.clone());
    }
    if let Some(Value::String(ty)) = obj.str_key_get("type") {
        return Some(ty.clone());
    }
    None
}

/// Build the class constructor map for `net.error` — `HashMap<class_name, NativeFunction(idx)>`.
pub fn class_function_map(native_base: usize, native_count: usize) -> HashMap<String, Value> {
    let mut map = HashMap::new();
    for (offset, (name, _)) in CLASSES.iter().enumerate() {
        if offset >= native_count {
            break;
        }
        // Constructor stub: __call__ points to the real class native registered at the base.
        let mut ctor = HashMap::new();
        ctor.insert(
            web_host::HOST_MARKER.to_string(),
            Value::String(format!("{}.{}", HOST_TAG, name)),
        );
        ctor.insert(
            web_host::HOST_CALL.to_string(),
            Value::NativeFunction(native_base + offset),
        );
        map.insert(name.to_string(), Value::legacy_object(ctor));
    }
    map
}

/// Build an error host object with the common fields.
///
/// Positional convention (base classes): `Class(message, details=None, cause=None[, code[, type]])`.
/// A non-string `code` may be passed as the 2nd positional argument. A single map in
/// `message` position is a fields map (`{message, code, type, details, cause}`).
fn error_object(
    type_name: &str,
    position: usize,
    args: &[Value],
    extra: Vec<(String, Value)>,
    defaults: Vec<(String, String)>,
) -> Value {
    let mut map = HashMap::new();
    map.insert(
        web_host::HOST_MARKER.to_string(),
        Value::String(HOST_TAG.to_string()),
    );
    map.insert(
        crate::vm::natives::basic::ERROR_TYPE_KEY.to_string(),
        Value::String(type_name.to_string()),
    );

    let map_arg = args.get(position).and_then(|v| match v {
        Value::Object(rc) if !rc.borrow().str_key_contains(web_host::HOST_MARKER) => {
            Some(Value::Object(rc.clone()))
        }
        _ => None,
    });
    let _ = map_arg;
    let plain_obj = |v: &Value| -> Option<Value> {
        match v {
            Value::Object(rc) if !rc.borrow().str_key_contains(web_host::HOST_MARKER) => {
                Some(Value::Object(rc.clone()))
            }
            _ => None,
        }
    };

    // Positional convention (non-HTTPException): `Class(message, details=None, cause=None[, code[, type]])`.
    // A single plain map in `message` position is a fields map (`{message, code, type, details, cause}`).
    // `HTTPException` is special: argument 0 is `status_code`, argument 1 is `detail`, argument 2 is
    // `headers`; its common fields come only from the builder defaults / `detail`, never from `args`.
    let positional = |i: usize| -> Option<Value> { args.get(position + i).cloned() };
    let is_http = type_name == HTTP_EXCEPTION;
    let message = if is_http {
        defaults
            .iter()
            .find(|(k, _)| k == "message")
            .map(|(_, v)| Value::String(v.clone()))
            .unwrap_or_else(|| Value::String(String::new()))
    } else {
        match positional(0) {
            Some(Value::String(s)) => Value::String(s),
            Some(Value::Number(n)) => Value::String(format!("{}", n)),
            Some(Value::Object(rc)) if !rc.borrow().str_key_contains(web_host::HOST_MARKER) => rc
                .borrow()
                .str_key_get("message")
                .cloned()
                .unwrap_or_else(|| Value::String(String::new())),
            _ => defaults
                .iter()
                .find(|(k, _)| k == "message")
                .map(|(_, v)| Value::String(v.clone()))
                .unwrap_or_else(|| Value::String(String::new())),
        }
    };
    // Fields map in `message` position supplies any common fields the caller wrote.
    let fields_map = |key: &str| -> Option<Value> {
        if is_http {
            return None;
        }
        match positional(0) {
            Some(Value::Object(rc)) if !rc.borrow().str_key_contains(web_host::HOST_MARKER) => {
                rc.borrow().str_key_get(key).cloned()
            }
            _ => None,
        }
    };
    let code = if is_http {
        Value::String(default_code(type_name).to_string())
    } else {
        positional(3)
            .filter(|v| !matches!(v, Value::Null))
            .or_else(|| fields_map("code"))
            .or_else(|| match positional(1) {
                Some(Value::String(s)) => Some(Value::String(s)),
                _ => None,
            })
            .unwrap_or_else(|| Value::String(default_code(type_name).to_string()))
    };
    let ty = if is_http {
        Value::String(type_name.to_string())
    } else {
        positional(4)
            .filter(|v| !matches!(v, Value::Null))
            .or_else(|| fields_map("type"))
            .unwrap_or_else(|| Value::String(type_name.to_string()))
    };
    let details = if is_http {
        // `HTTPException(status_code, detail_map)`: a structured detail map doubles as `details`.
        extra
            .iter()
            .find(|(k, _)| k == "detail")
            .and_then(|(_, v)| plain_obj(v))
            .unwrap_or(Value::Null)
    } else {
        positional(1)
            .filter(|v| !matches!(v, Value::Null))
            .or_else(|| fields_map("details"))
            .unwrap_or(Value::Null)
    };
    // `HTTPException` has no `cause` parameter: any third positional is `headers`, not a cause.
    let cause = if is_http {
        Value::Null
    } else {
        positional(2)
            .filter(|v| !matches!(v, Value::Null))
            .or_else(|| fields_map("cause"))
            .unwrap_or(Value::Null)
    };

    map.insert("message".to_string(), message);
    map.insert("code".to_string(), code);
    map.insert("type".to_string(), ty);
    map.insert("details".to_string(), details);
    map.insert("cause".to_string(), cause);

    for (k, v) in extra {
        map.insert(k, v);
    }
    Value::legacy_object(map)
}

/// Base `NetError(message="", code=?, details=None, cause=None)`.
pub fn native_error_net_error(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    error_object(
        NET_ERROR,
        0,
        args,
        vec![],
        vec![("message".to_string(), String::new())],
    )
}

/// `HTTPException(status_code=500, detail="", headers=None, message=?, ...)`.
pub fn native_error_http_exception(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let status = args.first().and_then(value_as_u16).unwrap_or(500);
    // `HTTPException(status_code, detail, headers)`: a plain map in position 1 is a structured
    // `detail` payload (e.g. `{"msg": ...}`, `{"loc": ..., "msg": ...}`), also exposed through
    // `details`; `message` falls back to `detail.msg` for structured detail.
    let detail = match args.get(1) {
        Some(Value::Object(rc)) => {
            if rc.borrow().str_key_contains(web_host::HOST_MARKER) {
                Value::String(String::new())
            } else {
                Value::Object(rc.clone())
            }
        }
        Some(other) => other.clone(),
        None => Value::String(String::new()),
    };
    let headers = args.get(2).cloned();
    build_http_exception(status, detail, headers, args)
}

/// Shared `HTTPException` builder: `status`, `detail`, optional `headers` map, common fields.
fn build_http_exception(
    status: u16,
    detail: Value,
    headers: Option<Value>,
    args: &[Value],
) -> Value {
    let mut extra = vec![
        ("status_code".to_string(), Value::Number(status as f64)),
        ("detail".to_string(), detail.clone()),
    ];
    if let Some(h) = headers {
        let is_map = match &h {
            Value::Object(rc) => !rc.borrow().str_key_contains(web_host::HOST_MARKER),
            _ => false,
        };
        if is_map {
            extra.push(("headers".to_string(), h));
        }
    }
    // message defaults to detail string (or detail.msg for structured detail).
    let mut defaults = vec![("message".to_string(), String::new())];
    match &detail {
        Value::String(s) => defaults[0].1 = s.clone(),
        Value::Object(rc) => {
            if let Some(Value::String(msg)) = rc.borrow().str_key_get("msg") {
                defaults[0].1 = msg.clone();
            }
        }
        _ => {}
    }
    error_object(HTTP_EXCEPTION, 0, args, extra, defaults)
}

/// `NetworkError(message="", ...)`.
pub fn native_error_network_error(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    error_object("NetworkError", 0, args, vec![], vec![])
}

/// `ConnectionError(message="", ...)`.
pub fn native_error_connection_error(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    error_object("ConnectionError", 0, args, vec![], vec![])
}

/// `TimeoutError(message="", ...)`.
pub fn native_error_timeout_error(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    error_object("TimeoutError", 0, args, vec![], vec![])
}

/// `RequestError(message="", ...)`.
pub fn native_error_request_error(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    error_object("RequestError", 0, args, vec![], vec![])
}

/// `ResponseError(message="", ...)`.
pub fn native_error_response_error(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    error_object("ResponseError", 0, args, vec![], vec![])
}

/// `ValidationError(message="", ...)`.
pub fn native_error_validation_error(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    error_object("ValidationError", 0, args, vec![], vec![])
}

/// `SerializationError(message="", ...)`.
pub fn native_error_serialization_error(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    error_object("SerializationError", 0, args, vec![], vec![])
}

/// `ServerError(message="", ...)`.
pub fn native_error_server_error(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    error_object("ServerError", 0, args, vec![], vec![])
}

/// `WebSocketError(message="", ...)`.
pub fn native_error_websocket_error(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    error_object("WebSocketError", 0, args, vec![], vec![])
}

/// Human-readable message of any host error object (used for logging / string fallback).
pub fn describe(value: &Value) -> Option<String> {
    let Value::Object(rc) = value else {
        return None;
    };
    let obj = rc.borrow();
    let class = error_class_name(value)?;
    let message = obj
        .str_key_get("message")
        .map(|m| m.to_string())
        .unwrap_or_default();
    Some(if message.is_empty() {
        class
    } else {
        format!("{}: {}", class, message)
    })
}

/// `error.validate(schema, value)` — validate `value` against a `net.schema` descriptor.
///
/// Raises a structured `ValidationError` (native error channel) on mismatch and returns
/// `True` on success. The error details mirror the FastAPI-style 422 shape:
/// `{"loc": [], "msg": "...", "type": "validation_error"}`.
pub fn native_error_validate(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let (schema, value) = match args.len() {
        0 => return Value::Null,
        1 => (&args[0], Value::Null),
        _ => (&args[0], args[1].clone()),
    };
    match crate::net::schema::validation::validate(schema, &value) {
        Ok(()) => Value::Bool(true),
        Err(msg) => {
            let mut details = HashMap::new();
            details.insert(
                "loc".to_string(),
                Value::Array(std::rc::Rc::new(std::cell::RefCell::new(Vec::new()))),
            );
            details.insert("msg".to_string(), Value::String(msg.clone()));
            details.insert(
                "type".to_string(),
                Value::String("validation_error".to_string()),
            );
            // Same shape as `ValidationError(message, details)`: the structured FastAPI-style
            // detail map is stored under `details` so `err.details["loc"|"msg"|"type"]` works
            // when the error is caught in user code.
            let err =
                native_error_validation_error(&[Value::String(msg), Value::legacy_object(details)]);
            crate::net::error::raise_value(err);
            Value::Null
        }
    }
}

/// Reserved placeholder native (former `net.api.HTTPException` slot) — keeps existing `net.api`
/// native indices stable after `HTTPException` moved to `net.error`.
pub fn native_error_reserved_slot(_args: &[Value]) -> Value {
    Value::Null
}

/// Build a `net.error` host object of class `type_name` programmatically (used by native
/// raises such as schema validation failures and HTTP transport errors). `status_code`/`headers`
/// are only applied for `HTTPException`; other classes pass `500`/`None` and ignore them.
pub fn build_error_object(
    type_name: &str,
    message: &str,
    status_code: u16,
    headers: Option<Value>,
) -> Value {
    let mut args = vec![Value::String(message.to_string())];
    if type_name == HTTP_EXCEPTION {
        args = vec![
            Value::Number(status_code as f64),
            Value::String(message.to_string()),
        ];
        if let Some(h) = headers {
            args.push(h);
        }
    }
    match type_name {
        "HTTPException" => native_error_http_exception(&args),
        "NetworkError" => native_error_network_error(&args),
        "ConnectionError" => native_error_connection_error(&args),
        "TimeoutError" => native_error_timeout_error(&args),
        "RequestError" => native_error_request_error(&args),
        "ResponseError" => native_error_response_error(&args),
        "ValidationError" => native_error_validation_error(&args),
        "SerializationError" => native_error_serialization_error(&args),
        "ServerError" => native_error_server_error(&args),
        "WebSocketError" => native_error_websocket_error(&args),
        _ => native_error_net_error(&args),
    }
}
