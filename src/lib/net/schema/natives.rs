//! `net.schema` validator descriptor natives.

use crate::common::value::Value;
use crate::common::web_host;
use crate::net::api::host::strip_namespace_receiver;

fn opt_number(args: &[Value], idx: usize) -> Option<f64> {
    args.get(idx).and_then(crate::net::api::host::value_as_f64)
}

fn opt_usize(args: &[Value], idx: usize) -> Option<usize> {
    opt_number(args, idx).and_then(|n| if n >= 0.0 { Some(n as usize) } else { None })
}

/// Build a schema descriptor host object.
fn schema(kind: &str, fields: Vec<(String, Value)>) -> Value {
    let mut map = std::collections::HashMap::new();
    map.insert(
        web_host::HOST_MARKER.to_string(),
        Value::String(web_host::SCHEMA_HOST.to_string()),
    );
    map.insert("kind".to_string(), Value::String(kind.to_string()));
    for (k, v) in fields {
        map.insert(k, v);
    }
    Value::legacy_object(map)
}

/// `Int(min=None, max=None)`.
pub fn native_schema_int(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let mut fields = Vec::new();
    if let Some(min) = opt_number(args, 0) {
        fields.push(("min".to_string(), Value::Number(min)));
    }
    if let Some(max) = opt_number(args, 1) {
        fields.push(("max".to_string(), Value::Number(max)));
    }
    schema("int", fields)
}

/// `Float(min=None, max=None)`.
pub fn native_schema_float(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let mut fields = Vec::new();
    if let Some(min) = opt_number(args, 0) {
        fields.push(("min".to_string(), Value::Number(min)));
    }
    if let Some(max) = opt_number(args, 1) {
        fields.push(("max".to_string(), Value::Number(max)));
    }
    schema("float", fields)
}

/// `Str(min_len=None, max_len=None, pattern=None)`.
pub fn native_schema_str(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let mut fields = Vec::new();
    if let Some(min_len) = opt_usize(args, 0) {
        fields.push(("min_len".to_string(), Value::Number(min_len as f64)));
    }
    if let Some(max_len) = opt_usize(args, 1) {
        fields.push(("max_len".to_string(), Value::Number(max_len as f64)));
    }
    if let Some(Value::String(p)) = args.get(2) {
        fields.push(("pattern".to_string(), Value::String(p.clone())));
    }
    schema("str", fields)
}

/// `Bool()`.
pub fn native_schema_bool(args: &[Value]) -> Value {
    let _ = strip_namespace_receiver(args);
    schema("bool", vec![])
}

/// `Optional(schema, default=None)`.
pub fn native_schema_optional(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let mut fields = Vec::new();
    if let Some(inner) = args.first() {
        fields.push(("inner".to_string(), inner.clone()));
    }
    if let Some(default) = args.get(1) {
        fields.push(("default".to_string(), default.clone()));
    }
    schema("optional", fields)
}

/// `List(schema)`.
pub fn native_schema_list(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let mut fields = Vec::new();
    if let Some(inner) = args.first() {
        fields.push(("inner".to_string(), inner.clone()));
    }
    schema("list", fields)
}

/// `Dict(properties=None, value_kind=None, required=False)`: an object, optionally with
/// per-field schemas (`properties = { "name": schema.Str(...) }`), a uniform value schema
/// kind, and `required = True` to reject missing declared properties.
pub fn native_schema_dict(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let mut fields = Vec::new();
    if let Some(Value::Object(_)) = args.first() {
        fields.push(("properties".to_string(), args[0].clone()));
    }
    if let Some(Value::String(kind)) = args.get(1) {
        fields.push(("value_kind".to_string(), Value::String(kind.clone())));
    }
    if let Some(req) = args.get(2) {
        if req.is_truthy() {
            fields.push(("required".to_string(), Value::Bool(true)));
        }
    }
    schema("dict", fields)
}
