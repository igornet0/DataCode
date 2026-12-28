//! Explicit response host objects: `Response`, `JSONResponse`, `HTMLResponse`,
//! `RedirectResponse`, `FileResponse`.
//!
//! These are host objects with a `__dc_host__` marker and a `__dc_id__` pointing at a
//! [`crate::vm::web_registry`] response descriptor. For Stage 0 the response data is carried in
//! the object itself; the worker serializes it at the server boundary.

use crate::common::value::Value;
use crate::common::web_host;
use crate::net::api::host::strip_namespace_receiver;

/// `Response(content="", status_code=200, headers={}, media_type=None)`.
pub fn native_api_response(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    build_response(args, "net.api.Response", None)
}

/// `JSONResponse(content, status_code=200, headers={})`.
pub fn native_api_json_response(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    build_response(args, "net.api.Response", Some("application/json"))
}

/// `HTMLResponse(content, status_code=200)`.
pub fn native_api_html_response(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    build_response(args, "net.api.Response", Some("text/html"))
}

fn build_response(args: &[Value], tag: &str, media_type: Option<&str>) -> Value {
    let mut map = std::collections::HashMap::new();
    map.insert(
        web_host::HOST_MARKER.to_string(),
        Value::String(tag.to_string()),
    );
    if let Some(content) = args.first() {
        if !matches!(content, Value::Null) {
            map.insert("content".to_string(), content.clone());
        }
    }
    // status_code
    if let Some(n) = args.get(1).and_then(crate::net::api::host::value_as_f64) {
        map.insert("status_code".to_string(), Value::Number(n));
    }
    // headers
    if let Some(Value::Object(_)) = args.get(2) {
        map.insert("headers".to_string(), args[2].clone());
    }
    if let Some(mt) = media_type {
        map.insert("media_type".to_string(), Value::String(mt.to_string()));
    } else if let Some(Value::String(mt)) = args.get(3) {
        if !mt.is_empty() {
            map.insert("media_type".to_string(), Value::String(mt.clone()));
        }
    }
    Value::legacy_object(map)
}

/// `RedirectResponse(url, status_code=307)`.
pub fn native_api_redirect_response(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let mut map = std::collections::HashMap::new();
    map.insert(
        web_host::HOST_MARKER.to_string(),
        Value::String("net.api.Response".to_string()),
    );
    if let Some(url) = args.first() {
        map.insert("url".to_string(), url.clone());
    }
    let status = args
        .get(1)
        .and_then(crate::net::api::host::value_as_u16)
        .unwrap_or(307);
    map.insert("status_code".to_string(), Value::Number(status as f64));
    map.insert("redirect".to_string(), Value::Bool(true));
    Value::legacy_object(map)
}

/// `FileResponse(path, filename=None, media_type=None, headers={})`.
pub fn native_api_file_response(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let mut map = std::collections::HashMap::new();
    map.insert(
        web_host::HOST_MARKER.to_string(),
        Value::String("net.api.Response".to_string()),
    );
    if let Some(path) = args.first() {
        map.insert("path".to_string(), path.clone());
    }
    if let Some(Value::String(name)) = args.get(1) {
        map.insert("filename".to_string(), Value::String(name.clone()));
    }
    Value::legacy_object(map)
}
