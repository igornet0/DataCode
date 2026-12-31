// HTTP server (datacode-server)
// Stage 1: GET / returns fixed string. Stage 2: load app.dc with net.api handlers, dispatch to VM.
// VM is not Send, so we run the server on the current thread and store VM in thread-local.

use crate::common::value::Value;
use crate::infra::cli::HttpServerConfig;
use axum::{
    body::Body, extract::connect_info::ConnectInfo, extract::Request, http::StatusCode,
    response::IntoResponse, Router,
};
use hyper::server::conn::http1::Builder as Http1Builder;
use hyper_util::rt::TokioIo;
use hyper_util::service::TowerToHyperService;
use std::cell::RefCell;
use std::collections::HashMap;
use std::net::SocketAddr;
use std::path::Path;
use std::rc::Rc;
use tokio::net::TcpListener;
use tokio::runtime::Builder;
use tokio::task::LocalSet;
use tower::util::MapRequestLayer;

/// Route entry: (method, path_template, handler_index). Path template may contain {name} segments.
type RouteEntry = (String, String, usize);

/// Registered exception handler (app_id, function index, optional exception class name or `"*"`).
type ExceptionHandlerEntry = (usize, usize, Option<String>);

/// Per-server request-handling state (cloneable into the axum layer).
#[derive(Clone)]
struct VmState {
    /// Maximum request body size in bytes.
    body_limit: usize,
}

thread_local! {
    static HTTP_VM: RefCell<Option<crate::vm::Vm>> = RefCell::new(None);
    static ROUTE_TABLE: RefCell<Option<Vec<RouteEntry>>> = RefCell::new(None);
    static EXC_HANDLERS: RefCell<Vec<ExceptionHandlerEntry>> = RefCell::new(Vec::new());
    static DEBUG_MODE: RefCell<bool> = RefCell::new(false);
}

/// Outcome of matching a request against the route table.
enum RouteMatch {
    /// Exact (method, template) match.
    Hit {
        handler_idx: usize,
        params: HashMap<String, String>,
    },
    /// Path matches some template but not with this method; carries the allowed methods.
    MethodNotAllowed(Vec<String>),
    /// No template matches this path.
    NotFound,
}

type ResponsePayload = (u16, Vec<(String, String)>, Vec<u8>);

/// Match request path against template like /users/{id}, return param map or None.
fn match_path_template(template: &str, path: &str) -> Option<HashMap<String, String>> {
    let t_segments: Vec<&str> = template.split('/').filter(|s| !s.is_empty()).collect();
    let p_segments: Vec<&str> = path.split('/').filter(|s| !s.is_empty()).collect();
    if t_segments.len() != p_segments.len() {
        return None;
    }
    let mut params = HashMap::new();
    for (t, p) in t_segments.iter().zip(p_segments.iter()) {
        if t.starts_with('{') && t.ends_with('}') {
            let name = &t[1..t.len() - 1];
            params.insert(name.to_string(), (*p).to_string());
        } else if t != p {
            return None;
        }
    }
    Some(params)
}

/// Classify a request against the route table: exact hit, 405 (path matches, method differs),
/// or 404 (no template matches).
fn match_route(table: &[RouteEntry], method: &str, path: &str) -> RouteMatch {
    // 1. Exact (method, template) match.
    if let Some((_, _, idx)) = table.iter().find(|(m, t, _)| m == method && t == path) {
        return RouteMatch::Hit {
            handler_idx: *idx,
            params: HashMap::new(),
        };
    }
    // 2. Path-parameter match for the same method.
    if let Some((handler_idx, params)) = table.iter().find_map(|(m, template, idx)| {
        if m == method {
            match_path_template(template, path).map(|p| (*idx, p))
        } else {
            None
        }
    }) {
        return RouteMatch::Hit {
            handler_idx,
            params,
        };
    }
    // 3. Path matches some template under a different method → 405 with Allow.
    let mut allowed: Vec<String> = Vec::new();
    for (m, template, _) in table {
        if match_path_template(template, path).is_some() && !allowed.contains(m) {
            allowed.push(m.clone());
        }
    }
    if !allowed.is_empty() {
        return RouteMatch::MethodNotAllowed(allowed);
    }
    RouteMatch::NotFound
}

/// Build Request value for DataCode handler: { method, path, headers, query, body, params }.
fn build_request_value(
    method: &str,
    path: &str,
    headers: &[(String, String)],
    query: &str,
    body: &[u8],
    params: &HashMap<String, String>,
) -> Value {
    let body_str = String::from_utf8_lossy(body).to_string();
    let mut req = HashMap::new();
    req.insert("method".to_string(), Value::String(method.to_string()));
    req.insert("path".to_string(), Value::String(path.to_string()));
    req.insert("query".to_string(), Value::String(query.to_string()));
    let headers_map: HashMap<String, Value> = headers
        .iter()
        .map(|(k, v)| (k.clone(), Value::String(v.clone())))
        .collect();
    req.insert("headers".to_string(), Value::legacy_object(headers_map));
    req.insert("body".to_string(), Value::String(body_str));
    let params_map: HashMap<String, Value> = params
        .iter()
        .map(|(k, v)| (k.clone(), Value::String(v.clone())))
        .collect();
    req.insert("params".to_string(), Value::legacy_object(params_map));
    Value::legacy_object(req)
}

/// Build the argument list for a route handler.
///
/// For each declared parameter, in order:
/// - a parameter named after a `{param}` path segment receives that path value
///   (`fn get_user(id)`);
/// - a parameter with a default value receives its default (so `fn hello(name = "мир")`
///   works over HTTP without being handed the request object as `name`);
/// - any other parameter (`fn handler(req)`) receives the request object.
///
/// Zero-argument handlers receive no args.
fn build_handler_args(
    vm: &crate::vm::Vm,
    handler_idx: usize,
    request_value: &Value,
    params: &HashMap<String, String>,
) -> Vec<Value> {
    let Some(function) = vm.get_functions().get(handler_idx) else {
        return vec![request_value.clone()];
    };
    let param_names = &function.param_names;
    if param_names.is_empty() {
        return Vec::new();
    }
    param_names
        .iter()
        .enumerate()
        .map(|(index, name)| {
            if let Some(value) = params.get(name) {
                return Value::String(value.clone());
            }
            if let Some(default) = function.default_values.get(index).and_then(|v| v.as_ref()) {
                return default.clone();
            }
            request_value.clone()
        })
        .collect()
}

/// Convert handler return Value to HTTP (status, headers, body).
fn is_api_response_object(rc: &crate::common::value::ObjectHandle) -> bool {
    let map = rc.borrow();
    matches!(
        map.str_key_get(crate::common::web_host::HOST_MARKER),
        Some(Value::String(tag)) if tag == "net.api.Response"
    )
}

fn value_to_http_response(v: Value) -> ResponsePayload {
    match &v {
        Value::String(s) => (200, vec![], s.as_bytes().to_vec()),
        Value::Object(rc) if is_api_response_object(rc) => {
            // `net.api.Response` host object (`Response`/`JSONResponse`/`HTMLResponse`/...):
            // map its `status_code`, `headers`, `media_type`/`media_type` and `content` onto
            // the HTTP response instead of serializing the host object envelope itself.
            let map = rc.borrow();
            let status = map
                .str_key_get("status_code")
                .and_then(|n| match n {
                    Value::Number(x) => Some(*x as u16),
                    _ => None,
                })
                .unwrap_or(200);
            let headers: Vec<(String, String)> = map
                .str_key_get("headers")
                .and_then(|h| match h {
                    Value::Object(hrc) => Some(
                        hrc.borrow()
                            .str_key_pairs()
                            .into_iter()
                            .filter_map(|(k, v)| match v {
                                Value::String(s) => Some((k.clone(), s.clone())),
                                Value::Number(n) => Some((k.clone(), format!("{}", n))),
                                Value::Bool(b) => Some((k.clone(), b.to_string())),
                                _ => None,
                            })
                            .collect::<Vec<_>>(),
                    ),
                    _ => None,
                })
                .unwrap_or_default();
            let media_type = map.str_key_get("media_type").and_then(|m| match m {
                Value::String(s) => Some(s.clone()),
                _ => None,
            });
            let mut headers = headers;
            let content = map.str_key_get("content").cloned().unwrap_or(Value::Null);
            // `RedirectResponse(url, status_code)`: emit `Location` when not explicitly set.
            if map
                .str_key_get("redirect")
                .map(|b| b.is_truthy())
                .unwrap_or(false)
            {
                if let Some(Value::String(url)) = map.str_key_get("url") {
                    if !headers
                        .iter()
                        .any(|(k, _)| k.eq_ignore_ascii_case("location"))
                    {
                        headers.push(("location".to_string(), url.clone()));
                    }
                }
            }
            // `FileResponse(path, filename, media_type, headers)`: serve the file bytes.
            if matches!(content, Value::Null) {
                if let Some(Value::String(path)) = map.str_key_get("path") {
                    if let Some(mt) = &media_type {
                        if !headers
                            .iter()
                            .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                        {
                            headers.push(("content-type".to_string(), mt.clone()));
                        }
                    }
                    if let Some(Value::String(filename)) = map.str_key_get("filename") {
                        if !headers
                            .iter()
                            .any(|(k, _)| k.eq_ignore_ascii_case("content-disposition"))
                        {
                            headers.push((
                                "content-disposition".to_string(),
                                format!("attachment; filename=\"{}\"", filename),
                            ));
                        }
                    }
                    let body = std::fs::read(path).unwrap_or_default();
                    return (status, headers, body);
                }
            }
            let body: Vec<u8> = match &content {
                Value::String(s) => {
                    if let Some(mt) = &media_type {
                        if !headers
                            .iter()
                            .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                        {
                            headers.push(("content-type".to_string(), mt.clone()));
                        }
                    }
                    s.as_bytes().to_vec()
                }
                Value::Null => Vec::new(),
                other => {
                    if !headers
                        .iter()
                        .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                    {
                        headers.push((
                            "content-type".to_string(),
                            media_type
                                .clone()
                                .unwrap_or_else(|| "application/json".to_string()),
                        ));
                    }
                    value_to_json_bytes(other).unwrap_or_default()
                }
            };
            (status, headers, body)
        }
        Value::Object(rc) => {
            // A plain object with top-level `status`/`headers`/`body`(string) keys is a legacy
            // raw-response envelope; anything else is a JSON object response and must still
            // carry `content-type: application/json`.
            let is_legacy_envelope = {
                let map = rc.borrow();
                map.str_key_get("status").is_some()
                    && map.str_key_get("headers").is_some()
                    && matches!(map.str_key_get("body"), Some(Value::String(_)))
            };
            if !is_legacy_envelope {
                let mut headers =
                    vec![("content-type".to_string(), "application/json".to_string())];
                // Keep an explicit `headers` map from a plain object when it is a real envelope
                // (`status` + `headers`, no string `body`) so custom response headers still work.
                let map = rc.borrow();
                let has_explicit_status = map.str_key_get("status").is_some();
                if has_explicit_status {
                    if let Some(Value::Object(hrc)) = map.str_key_get("headers") {
                        for (k, v) in hrc.borrow().str_key_pairs() {
                            if let Value::String(s) = v {
                                if !k.eq_ignore_ascii_case("content-type") {
                                    headers.push((k.clone(), s.clone()));
                                }
                            }
                        }
                    }
                }
                drop(map);
                return (200, headers, value_to_json_bytes(&v).unwrap_or_default());
            }
            let status = {
                let map = rc.borrow();
                map.str_key_get("status")
                    .and_then(|n| {
                        if let Value::Number(x) = n {
                            Some(*x as u16)
                        } else {
                            None
                        }
                    })
                    .unwrap_or(200)
            };
            let headers: Vec<(String, String)> = {
                let map = rc.borrow();
                map.str_key_get("headers")
                    .and_then(|h| {
                        if let Value::Object(hrc) = h {
                            let hm = hrc.borrow();
                            Some(
                                hm.str_key_pairs()
                                    .into_iter()
                                    .filter_map(|(k, v)| {
                                        if let Value::String(s) = v {
                                            Some((k.clone(), s.clone()))
                                        } else {
                                            None
                                        }
                                    })
                                    .collect(),
                            )
                        } else {
                            None
                        }
                    })
                    .unwrap_or_default()
            };
            let body = {
                let body_opt = {
                    let map = rc.borrow();
                    map.str_key_get("body").and_then(|b| {
                        if let Value::String(s) = b {
                            Some(s.as_bytes().to_vec())
                        } else {
                            None
                        }
                    })
                };
                body_opt.unwrap_or_else(|| value_to_json_bytes(&v).unwrap_or_default())
            };
            (status, headers, body)
        }
        _ => (
            200,
            vec![("content-type".to_string(), "application/json".to_string())],
            value_to_json_bytes(&v).unwrap_or_else(|_| b"{}".to_vec()),
        ),
    }
}

fn value_to_json_bytes(v: &Value) -> Result<Vec<u8>, ()> {
    let j = value_to_serde_json(v)?;
    serde_json::to_vec(&j).map_err(|_| ())
}

fn value_to_serde_json(v: &Value) -> Result<serde_json::Value, ()> {
    use crate::common::numeric::{FloatValue, IntValue};
    use serde_json::json;
    Ok(match v {
        Value::Null => json!(null),
        Value::Bool(b) => json!(b),
        Value::Number(n) => json!(*n),
        Value::Int(IntValue::Finite(i)) => json!(*i),
        Value::Int(IntValue::PosInfinity) => json!("inf"),
        Value::Int(IntValue::NegInfinity) => json!("-inf"),
        Value::Float(FloatValue::Finite(f)) => json!(*f),
        Value::Float(FloatValue::NaN) => json!(null),
        Value::Float(FloatValue::PosInfinity) => json!("inf"),
        Value::Float(FloatValue::NegInfinity) => json!("-inf"),
        Value::String(s) => json!(s),
        Value::Array(rc) => {
            let arr = rc.borrow();
            let out: Result<Vec<_>, _> = arr.iter().map(value_to_serde_json).collect();
            json!(out?)
        }
        Value::Object(rc) => {
            let map = rc.borrow();
            let out: Result<HashMap<String, _>, _> = map
                .str_key_pairs()
                .into_iter()
                .map(|(k, v)| value_to_serde_json(v).map(|j| (k.clone(), j)))
                .collect();
            json!(out?)
        }
        _ => json!(v.to_string()),
    })
}

fn format_size(bytes: usize) -> String {
    if bytes < 1024 {
        format!("{}B", bytes)
    } else if bytes < 1024 * 1024 {
        format!("{:.1}KB", bytes as f64 / 1024.0)
    } else {
        format!("{:.1}MB", bytes as f64 / (1024.0 * 1024.0))
    }
}

fn body_preview(body: &[u8], max_len: usize) -> String {
    let s = String::from_utf8_lossy(body);
    let one_line: String = s.replace(['\n', '\r'], " ").chars().take(max_len).collect();
    if body.len() > max_len {
        format!("{}...", one_line.trim())
    } else {
        one_line.trim().to_string()
    }
}

/// ANSI color codes for terminal output (reset after each colored segment).
const ANSI_RESET: &str = "\x1b[0m";
const ANSI_GREEN: &str = "\x1b[32m";
const ANSI_YELLOW: &str = "\x1b[33m";
const ANSI_RED: &str = "\x1b[31m";

fn status_color(status: u16) -> &'static str {
    if (200..300).contains(&status) {
        ANSI_GREEN
    } else if (500..600).contains(&status) {
        ANSI_RED
    } else {
        ANSI_YELLOW
    }
}

/// Column widths for aligned [RESPONSE] log output (visible chars, not counting ANSI codes).
const COL_IP: usize = 13;
const COL_METHOD: usize = 6;
const COL_PATH: usize = 40;
const COL_STATUS: usize = 12;
const COL_SIZE: usize = 8;
const COL_DURATION: usize = 6; // width for the number, then "ms"
const COL_PREVIEW: usize = 40;

fn truncate_pad_left(s: &str, width: usize) -> String {
    let truncate_at = width.saturating_sub(3);
    let s = if s.chars().count() > width {
        let truncated: String = s.chars().take(truncate_at).collect();
        format!("{}...", truncated)
    } else {
        s.to_string()
    };
    format!("{:<width$}", s, width = width)
}

fn log_response(
    client_ip: &str,
    method: &str,
    path: &str,
    status: u16,
    body_len: usize,
    duration_ms: u64,
    body: &[u8],
) {
    let reason = status_reason(status);
    let size = format_size(body_len);
    let preview = body_preview(body, COL_PREVIEW);
    let color = status_color(status);
    let status_reason = format!("{} {}", status, reason);
    let ip = truncate_pad_left(client_ip, COL_IP);
    let method_pad = format!("{:<width$}", method, width = COL_METHOD);
    let path_pad = truncate_pad_left(path, COL_PATH);
    let status_pad = truncate_pad_left(&status_reason, COL_STATUS);
    let size_pad = format!("{:>width$}", size, width = COL_SIZE);
    let duration_pad = format!("{:>width$}ms", duration_ms, width = COL_DURATION);
    let preview_pad = truncate_pad_left(&preview, COL_PREVIEW);
    println!(
        "[RESPONSE] {} → {}{}{} {} | {}{}{} | {} | {} | {}",
        ip,
        color,
        method_pad,
        ANSI_RESET,
        path_pad,
        color,
        status_pad,
        ANSI_RESET,
        size_pad,
        duration_pad,
        preview_pad
    );
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        206 => "Partial Content",
        301 => "Moved Permanently",
        302 => "Found",
        303 => "See Other",
        304 => "Not Modified",
        307 => "Temporary Redirect",
        308 => "Permanent Redirect",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        406 => "Not Acceptable",
        408 => "Request Timeout",
        409 => "Conflict",
        410 => "Gone",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Unknown",
    }
}

fn client_ip_from_headers(headers: &axum::http::HeaderMap) -> String {
    if let Some(v) = headers.get("x-real-ip") {
        if let Ok(s) = v.to_str() {
            return s.trim().to_string();
        }
    }
    if let Some(v) = headers.get("x-forwarded-for") {
        if let Ok(s) = v.to_str() {
            return s
                .split(',')
                .next()
                .map(|x| x.trim())
                .unwrap_or("-")
                .to_string();
        }
    }
    "-".to_string()
}

async fn root_handler_with_log(
    ConnectInfo(peer_addr): ConnectInfo<SocketAddr>,
    req: Request,
) -> impl IntoResponse {
    let start = std::time::Instant::now();
    let from_headers = client_ip_from_headers(req.headers());
    let client_ip = if from_headers == "-" {
        peer_addr.ip().to_string()
    } else {
        from_headers
    };
    let body = "Hello from DataCode";
    let duration_ms = start.elapsed().as_millis() as u64;
    log_response(
        &client_ip,
        "GET",
        "/",
        200,
        body.len(),
        duration_ms,
        body.as_bytes(),
    );
    body.into_response()
}

async fn vm_handler(
    axum::extract::State(state): axum::extract::State<VmState>,
    ConnectInfo(peer_addr): ConnectInfo<SocketAddr>,
    req: Request,
) -> impl IntoResponse {
    let start = std::time::Instant::now();
    let method = req.method().to_string();
    let path = req.uri().path().to_string();
    let query = req.uri().query().unwrap_or("").to_string();
    let from_headers = client_ip_from_headers(req.headers());
    let client_ip = if from_headers == "-" {
        peer_addr.ip().to_string()
    } else {
        from_headers
    };
    let headers_vec: Vec<(String, String)> = req
        .headers()
        .iter()
        .map(|(k, v)| (k.as_str().to_string(), v.to_str().unwrap_or("").to_string()))
        .collect();

    // Read the body with an explicit limit: too large → 413, read error → 400.
    let body_limit = state.body_limit;
    let body_result = axum::body::to_bytes(req.into_body(), body_limit).await;
    let body: Vec<u8> = match body_result {
        Ok(bytes) => bytes.to_vec(),
        Err(e) => {
            let err_str = e.to_string();
            let is_payload_too_large = err_str.contains("length limit exceeded")
                || err_str.contains("LengthLimitError")
                || err_str.contains("PayloadTooLarge");
            let (status, msg) = if is_payload_too_large {
                (413, "Payload Too Large")
            } else {
                (400, "Bad Request")
            };
            log_response(
                &client_ip,
                &method,
                &path,
                status,
                msg.len(),
                start.elapsed().as_millis() as u64,
                msg.as_bytes(),
            );
            return (
                StatusCode::from_u16(status).unwrap_or(StatusCode::BAD_REQUEST),
                [("content-type", "text/plain")],
                msg.to_string(),
            )
                .into_response();
        }
    };

    // Resolve the route (404 / 405 / hit) and dispatch.
    // `exchange` carries a framework-produced (status, headers, body) response; `err` is the raw
    // text error (route miss or handler failure) handled below.
    let outcome: Result<ResponsePayload, String> = HTTP_VM.with(|vm_cell| {
        ROUTE_TABLE.with(|table_cell| {
            let mut vm_opt = vm_cell.borrow_mut();
            let vm = vm_opt.as_mut().ok_or_else(|| "VM not set".to_string())?;
            let table = table_cell.borrow();
            let route_table = table
                .as_ref()
                .ok_or_else(|| "Route table not set".to_string())?;

            match match_route(route_table, &method, &path) {
                RouteMatch::NotFound => Err("not_found".to_string()),
                RouteMatch::MethodNotAllowed(allowed) => {
                    Err(format!("method_not_allowed:{}", allowed.join(",")))
                }
                RouteMatch::Hit {
                    handler_idx,
                    params,
                } => {
                    let request_value =
                        build_request_value(&method, &path, &headers_vec, &query, &body, &params);
                    let handler_args = build_handler_args(vm, handler_idx, &request_value, &params);
                    match vm.call_function_by_index(handler_idx, &handler_args) {
                        Ok(v) => Ok(value_to_http_response(v)),
                        Err(e) => {
                            // `@app.exception_handler(...)`: give registered handlers a chance
                            // to replace the response before it is sent.
                            if let Some(replaced) =
                                dispatch_exception_handlers(vm, &e, request_value)
                            {
                                Ok(replaced)
                            } else {
                                Ok(http_response_from_lang_error(&e, &method, &path))
                            }
                        }
                    }
                }
            }
        })
    });

    let duration_ms = start.elapsed().as_millis() as u64;

    // Always reset the VM (even on handler error) so state never leaks between requests.
    HTTP_VM.with(|vm_cell| {
        if let Some(vm) = vm_cell.borrow_mut().as_mut() {
            vm.reset_stores_and_globals_for_stateless();
        }
    });

    let (status, headers, body) = match outcome {
        Ok(payload) => payload,
        Err(msg) => {
            let (status, headers, body) = route_error_response(&msg);
            log_response(
                &client_ip,
                &method,
                &path,
                status,
                body.len(),
                duration_ms,
                &body,
            );
            return response_from_parts(status, &headers, body);
        }
    };

    log_response(
        &client_ip,
        &method,
        &path,
        status,
        body.len(),
        duration_ms,
        &body,
    );
    response_from_parts(status, &headers, body)
}

/// Build an axum response from a status code, header pairs and raw body bytes.
fn response_from_parts(
    status: u16,
    headers: &[(String, String)],
    body: Vec<u8>,
) -> axum::response::Response {
    let mut r = axum::response::Response::builder().status(status);
    for (k, v) in headers {
        if let (Ok(name), Ok(value)) = (
            axum::http::header::HeaderName::try_from(k.as_str()),
            axum::http::header::HeaderValue::try_from(v.as_str()),
        ) {
            r = r.header(name, value);
        }
    }
    r.body(Body::from(body)).unwrap().into_response()
}

/// Map a route-level error string (`not_found`, `method_not_allowed:...`) to its response.
fn route_error_response(msg: &str) -> (u16, Vec<(String, String)>, Vec<u8>) {
    if msg == "not_found" {
        let body = format!("404 Not Found: {}", msg);
        (
            404,
            vec![("content-type".to_string(), "text/plain".to_string())],
            body.into_bytes(),
        )
    } else {
        // msg = "method_not_allowed:GET,POST"
        let allowed = msg.strip_prefix("method_not_allowed:").unwrap_or("");
        let body = format!("405 Method Not Allowed (Allow: {})", allowed);
        let mut headers = vec![("content-type".to_string(), "text/plain".to_string())];
        if !allowed.is_empty() {
            headers.push(("allow".to_string(), allowed.to_string()));
        }
        (405, headers, body.into_bytes())
    }
}

/// Convert a VM handler error to an HTTP response.
///
/// - A raised `net.error.HTTPException` keeps its `status_code`, `headers` and `detail` JSON
///   (`{"detail": ...}`), never becomes a 500.
/// - Other `net.error` classes are mapped to their HTTP status: `ValidationError` → 422
///   (FastAPI-style `{"detail": [{"loc": ..., "msg": ..., "type": ...}]}`), `ConnectionError` /
///   `TimeoutError` / `NetworkError` → 502/504 (upstream), `RequestError` → 400, `ResponseError`
///   / `SerializationError` / `ServerError` / `WebSocketError` → 500 with a generic body.
/// - Any other internal/server error is logged in full and hidden from the client (generic 500).
fn http_response_from_lang_error(
    error: &crate::common::error::LangError,
    method: &str,
    path: &str,
) -> ResponsePayload {
    let error_value = error.error_value();
    http_response_from_error_value(error, error_value, method, path)
}

/// Response conversion for an error, separating the pure classification from VM state.
fn http_response_from_error_value(
    error: &crate::common::error::LangError,
    error_value: Option<&Value>,
    method: &str,
    path: &str,
) -> ResponsePayload {
    use crate::common::error::ErrorType;
    let json = |status: u16, body: serde_json::Value| -> ResponsePayload {
        (
            status,
            vec![("content-type".to_string(), "application/json".to_string())],
            serde_json::to_vec(&body).unwrap_or_else(|_| b"{}".to_vec()),
        )
    };
    let generic = |status: u16, msg: &str| -> ResponsePayload {
        (
            status,
            vec![("content-type".to_string(), "text/plain".to_string())],
            msg.as_bytes().to_vec(),
        )
    };

    // 1. Structured host object (net.error instance thrown by `raise error.X(...)`).
    if let Some(value) = error_value {
        if let Some(class) = crate::net::error::classes::error_class_name(value) {
            if let Value::Object(rc) = value {
                let obj = rc.borrow();
                let field = |k: &str| obj.str_key_get(k).cloned();
                match class.as_str() {
                    "HTTPException" => {
                        let status = field("status_code")
                            .and_then(|v| crate::net::api::host::value_as_u16(&v))
                            .unwrap_or(500);
                        let mut headers: Vec<(String, String)> = field("headers")
                            .and_then(|h| match h {
                                Value::Object(hrc) => Some(
                                    hrc.borrow()
                                        .str_key_pairs()
                                        .into_iter()
                                        .filter_map(|(k, v)| match v {
                                            Value::String(s) => Some((k.clone(), s.clone())),
                                            _ => None,
                                        })
                                        .collect::<Vec<_>>(),
                                ),
                                _ => None,
                            })
                            .unwrap_or_default();
                        if !headers
                            .iter()
                            .any(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                        {
                            headers
                                .push(("content-type".to_string(), "application/json".to_string()));
                        }
                        let detail = field("detail")
                            .or_else(|| field("details"))
                            .unwrap_or_else(|| field("message").unwrap_or(Value::Null));
                        let mut detail_json =
                            value_to_serde_json(&detail).unwrap_or(serde_json::Value::Null);
                        if DEBUG_MODE.with(|d| *d.borrow()) {
                            if let (serde_json::Value::Object(m), Some(t)) =
                                (&mut detail_json, field("type"))
                            {
                                m.insert(
                                    "error_type".to_string(),
                                    serde_json::to_value(
                                        value_to_serde_json(&t).unwrap_or(serde_json::Value::Null),
                                    )
                                    .unwrap_or(serde_json::Value::Null),
                                );
                            }
                        }
                        let body = serde_json::json!({ "detail": detail_json });
                        return (
                            status,
                            headers,
                            serde_json::to_vec(&body).unwrap_or_else(|_| b"{}".to_vec()),
                        );
                    }
                    "ValidationError" => {
                        let details = field("details");
                        let body = match details {
                            Some(Value::Object(drc)) => serde_json::json!({
                                "detail": [value_to_serde_json(&Value::Object(drc)).unwrap_or(serde_json::Value::Null)]
                            }),
                            _ => serde_json::json!({
                                "detail": [{
                                    "loc": [],
                                    "msg": field("message").map(|m| m.to_string()).unwrap_or_default(),
                                    "type": "validation_error"
                                }]
                            }),
                        };
                        return json(422, body);
                    }
                    "ConnectionError" | "NetworkError" | "TimeoutError" => {
                        let status = if class == "TimeoutError" { 504 } else { 502 };
                        return json(
                            status,
                            serde_json::json!({ "detail": field("message").map(|m| m.to_string()).unwrap_or_default() }),
                        );
                    }
                    "RequestError" => {
                        return json(
                            400,
                            serde_json::json!({ "detail": field("message").map(|m| m.to_string()).unwrap_or_default() }),
                        );
                    }
                    _ => {
                        log_internal_error(
                            &format!("{} handler {} {}", class, method, path),
                            error,
                        );
                        return generic(500, "Internal Server Error");
                    }
                }
            }
        }
    }

    // 2. Typed LangError from the VM / natives (e.g. `net.error` raised by a native such as
    //    `error.validate` or an HTTP client call, or a typed catchable error).
    match error {
        crate::common::error::LangError::RuntimeError {
            message,
            error_type,
            ..
        } => {
            let typed = error_type.clone();
            match typed {
                Some(ErrorType::HTTPException) => {
                    let detail = message
                        .split_once(':')
                        .map(|(_, rest)| rest.trim())
                        .unwrap_or(message.as_str());
                    return json(404, serde_json::json!({ "detail": detail }));
                }
                Some(ErrorType::ValidationError) => {
                    let msg = message
                        .split_once(':')
                        .map(|(_, rest)| rest.trim())
                        .unwrap_or(message.as_str());
                    return json(
                        422,
                        serde_json::json!({ "detail": [{ "loc": [], "msg": msg, "type": "validation_error" }] }),
                    );
                }
                Some(ErrorType::ConnectionError) | Some(ErrorType::NetworkError) => {
                    let msg = message
                        .split_once(':')
                        .map(|(_, rest)| rest.trim())
                        .unwrap_or(message.as_str());
                    return json(502, serde_json::json!({ "detail": msg }));
                }
                Some(ErrorType::TimeoutError) => {
                    let msg = message
                        .split_once(':')
                        .map(|(_, rest)| rest.trim())
                        .unwrap_or(message.as_str());
                    return json(504, serde_json::json!({ "detail": msg }));
                }
                Some(ErrorType::RequestError) => {
                    let msg = message
                        .split_once(':')
                        .map(|(_, rest)| rest.trim())
                        .unwrap_or(message.as_str());
                    return json(400, serde_json::json!({ "detail": msg }));
                }
                _ => {}
            }
            // Internal errors are logged in full, never leaked to the production client.
            log_internal_error(&format!("handler error {} {}", method, path), error);
            generic(500, "Internal Server Error")
        }
        other => {
            log_internal_error(&format!("handler error {} {}", method, path), other);
            generic(500, "Internal Server Error")
        }
    }
}

/// Log internal error details server-side (message + stack trace when available).
fn log_internal_error(context: &str, error: &crate::common::error::LangError) {
    eprintln!("[ERROR] {}: {}", context, error);
}

/// Look for an `@app.exception_handler(...)` matching the thrown error and invoke it.
/// The handler receives the request value (and the error object is bound via the handler's
/// parameter if any — for now handlers get the request) and its return value becomes the HTTP
/// response. Returns the handler's response if one matched.
fn dispatch_exception_handlers(
    vm: &mut crate::vm::Vm,
    error: &crate::common::error::LangError,
    request_value: Value,
) -> Option<ResponsePayload> {
    let handlers: Vec<ExceptionHandlerEntry> = EXC_HANDLERS.with(|h| h.borrow().clone());
    if handlers.is_empty() {
        return None;
    }
    // Class name of the thrown error (host object or typed LangError).
    let class = error
        .error_value()
        .and_then(crate::net::error::classes::error_class_name)
        .or_else(|| match error {
            crate::common::error::LangError::RuntimeError { error_type, .. } => {
                error_type.as_ref().map(|t| format!("{:?}", t))
            }
            _ => None,
        })
        .or_else(|| {
            error.error_value().and_then(|v| {
                if let Value::Object(rc) = v {
                    rc.borrow().str_key_get("type").and_then(|t| match t {
                        Value::String(s) => Some(s.clone()),
                        _ => None,
                    })
                } else {
                    None
                }
            })
        });
    let arg = match error.error_value() {
        Some(v) => v.clone(),
        None => Value::String(error.to_string()),
    };
    for (_app_id, fn_index, exc_type) in handlers {
        let matches = match &exc_type {
            None => true,
            Some(t) if t == "*" => true,
            Some(t) => match &class {
                Some(c) => crate::net::error::classes::is_a(c, t) || c == t,
                None => false,
            },
        };
        if matches {
            // Exception handler receives the request value; the error object is passed as a
            // second argument when the handler takes one (handlers written as
            // `fn handler(req)` keep working with just the request).
            let handler_arity = vm
                .get_functions()
                .get(fn_index)
                .map(|f| f.arity)
                .unwrap_or(1);
            let args = if handler_arity >= 2 {
                vec![request_value.clone(), arg.clone()]
            } else {
                vec![arg.clone()]
            };
            match vm.call_function_by_index(fn_index, &args) {
                Ok(v) => return Some(value_to_http_response(v)),
                Err(e) => {
                    log_internal_error("exception handler error", &e);
                    return Some((
                        500,
                        vec![("content-type".to_string(), "text/plain".to_string())],
                        b"Internal Server Error".to_vec(),
                    ));
                }
            }
        }
    }
    None
}

/// If host is localhost or 0.0.0.0, print a hint with the machine's LAN IP for connecting from other devices.
fn print_local_network_hint(host: &str, port: u16) {
    if !host.eq_ignore_ascii_case("localhost") && host != "0.0.0.0" {
        return;
    }
    if let Ok(ip) = local_ip_address::local_ip() {
        println!("Local network: http://{}:{}", ip, port);
    }
}

/// Start HTTP server. If config.app_file is set, load app and dispatch routes registered via `net.api`.
pub fn start_http_server(config: HttpServerConfig) -> Result<(), String> {
    // SocketAddr::parse() accepts only "ip:port", not hostnames like "localhost"
    let bind_host = if config.host.eq_ignore_ascii_case("localhost") {
        "127.0.0.1"
    } else {
        config.host.as_str()
    };
    let addr: SocketAddr = format!("{}:{}", bind_host, config.port)
        .parse()
        .map_err(|e| format!("Invalid address: {}", e))?;

    if let Some(ref app_path) = config.app_file {
        // Stage 2: load app, build route table, run VM thread + axum
        let source = std::fs::read_to_string(app_path)
            .map_err(|e| format!("Failed to read app file {}: {}", app_path, e))?;
        let base_path = Path::new(app_path)
            .parent()
            .map(|p| p.to_path_buf())
            .ok_or_else(|| "Invalid app path".to_string())?;
        let lib_path = base_path.join("__lib__.dc");
        let lib_path_opt = if lib_path.exists() {
            Some(lib_path.as_path())
        } else {
            None
        };
        crate::vm::file_import::set_base_path(Some(base_path.clone()));
        let script_args =
            crate::infra::cli::resolve_main_args(&source, &config.raw_args, &config.script_args);
        let (_, vm) = crate::run_with_vm_with_main_args_and_lib(
            &source,
            Some(script_args),
            lib_path_opt,
            Some(base_path.as_path()),
            Some(app_path.as_ref()),
        )
        .map_err(|e| format!("Failed to run app: {}", e))?;

        // Routes registered through `net.api` (`App`/`Router` decorators) live in the VM's
        // WebRegistry; it is the single source of HTTP route definitions.
        let reg = vm.web_registry();
        let route_table: Vec<RouteEntry> = reg
            .routes
            .iter()
            .map(|r| (r.method.clone(), r.template.clone(), r.handler_fn_index))
            .collect();
        let exc_handlers: Vec<ExceptionHandlerEntry> = reg
            .exception_handlers
            .iter()
            .map(|h| (h.app_id, h.fn_index, h.exc_type.clone()))
            .collect();
        let debug_mode = reg.apps.iter().any(|a| a.debug);
        drop(reg);
        if route_table.is_empty() {
            return Err("No routes found in app".to_string());
        }

        HTTP_VM.with(|cell| *cell.borrow_mut() = Some(vm));
        ROUTE_TABLE.with(|cell| *cell.borrow_mut() = Some(route_table.clone()));
        EXC_HANDLERS.with(|cell| *cell.borrow_mut() = exc_handlers);
        DEBUG_MODE.with(|cell| *cell.borrow_mut() = debug_mode);

        println!("HTTP server (DataCode) starting with app: {}", app_path);
        println!("Address: http://{}", addr);
        print_local_network_hint(&config.host, config.port);
        for (m, p, _) in &route_table {
            println!("  {} {}", m, p);
        }
        println!();

        let router = Router::new().fallback(vm_handler).with_state(VmState {
            body_limit: config.body_limit,
        });

        // Single-threaded runtime so VM (not Send) stays on this thread
        let rt = Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| format!("Failed to create tokio runtime: {}", e))?;
        rt.block_on(async {
            let listener = TcpListener::bind(addr)
                .await
                .map_err(|e| format!("Failed to bind {}: {}", addr, e))?;
            let local_set = Rc::new(LocalSet::new());
            let local_set_clone = local_set.clone();
            #[allow(unreachable_code)]
            local_set
                .run_until(async move {
                    loop {
                        let (stream, peer_addr) = listener
                            .accept()
                            .await
                            .map_err(|e| format!("Accept error: {}", e))?;
                        let layer = MapRequestLayer::new(move |mut req: hyper::Request<Body>| {
                            req.extensions_mut().insert(ConnectInfo(peer_addr));
                            req
                        });
                        let app =
                            TowerToHyperService::new(router.clone().layer(layer).with_state(()));
                        local_set_clone.spawn_local(async move {
                            let io = TokioIo::new(stream);
                            if let Err(e) = Http1Builder::new().serve_connection(io, app).await {
                                eprintln!("Connection error: {}", e);
                            }
                        });
                    }
                    Ok::<(), String>(())
                })
                .await
                .map_err(|e| format!("HTTP server error: {}", e))
        })
    } else {
        // Stage 1: fixed GET /
        println!("HTTP server (DataCode) starting...");
        println!("Address: http://{}", addr);
        print_local_network_hint(&config.host, config.port);
        println!("GET / -> \"Hello from DataCode\"");
        println!();

        let router = Router::new()
            .route("/", axum::routing::get(root_handler_with_log))
            .with_state(());
        let rt = tokio::runtime::Runtime::new()
            .map_err(|e| format!("Failed to create tokio runtime: {}", e))?;
        rt.block_on(async {
            let listener = TcpListener::bind(addr)
                .await
                .map_err(|e| format!("Failed to bind {}: {}", addr, e))?;
            loop {
                let (stream, peer_addr) = listener
                    .accept()
                    .await
                    .map_err(|e| format!("Accept error: {}", e))?;
                let layer = MapRequestLayer::new(move |mut req: hyper::Request<Body>| {
                    req.extensions_mut().insert(ConnectInfo(peer_addr));
                    req
                });
                let app = TowerToHyperService::new(router.clone().layer(layer).with_state(()));
                tokio::spawn(async move {
                    let io = TokioIo::new(stream);
                    if let Err(e) = Http1Builder::new().serve_connection(io, app).await {
                        eprintln!("Connection error: {}", e);
                    }
                });
            }
        })
    }
}
