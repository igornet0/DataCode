//! `net.api.Request` host object, constructed per-request by the worker from a `Job`.

use crate::common::value::Value;

/// Build a request host object from request parts (worker-side; no cross-thread `Value`).
pub fn build_request_host_object(
    method: &str,
    url: &str,
    path: &str,
    headers: Value,
    query: Value,
    params: Value,
    body: Value,
    client: Option<String>,
) -> Value {
    let mut map = std::collections::HashMap::new();
    map.insert(
        crate::common::web_host::HOST_MARKER.to_string(),
        Value::String(crate::common::web_host::REQUEST_HOST.to_string()),
    );
    map.insert("method".to_string(), Value::String(method.to_string()));
    map.insert("url".to_string(), Value::String(url.to_string()));
    map.insert("path".to_string(), Value::String(path.to_string()));
    map.insert("headers".to_string(), headers);
    map.insert("query".to_string(), query);
    map.insert("params".to_string(), params);
    map.insert("body".to_string(), body);
    map.insert(
        "client".to_string(),
        client.map(Value::String).unwrap_or(Value::Null),
    );
    // `json()` method.
    map.insert(
        "json".to_string(),
        Value::NativeFunction(crate::vm::native_indices::builtin::RESPONSE_JSON),
    );
    Value::legacy_object(map)
}
