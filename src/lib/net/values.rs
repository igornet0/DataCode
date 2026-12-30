//! Host structs for `net` runtime values.

use crate::common::value::Value;
use std::collections::HashMap;

/// HTTP response returned by `http.get` / `post` / …
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub status_text: String,
    pub ok: bool,
    pub url: String,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
    pub json_cache: Option<Value>,
    /// `net.error` error class for a non-2xx final HTTP status (`None` when `ok`).
    /// `4xx` → `RequestError`, `5xx` → `ServerError`; other unexpected statuses → `ResponseError`.
    pub error_type: Option<String>,
    pub error_message: Option<String>,
}

impl HttpResponse {
    pub fn new(status: u16, url: String, headers: HashMap<String, String>, body: Vec<u8>) -> Self {
        Self {
            status_text: status_text(status).to_string(),
            ok: (200..300).contains(&status),
            status,
            url,
            headers,
            body,
            json_cache: None,
            error_type: (!(200..300).contains(&status))
                .then(|| error_type_for_status(status).to_string()),
            error_message: None,
        }
    }

    pub fn failed(
        url: String,
        error_type: String,
        error_message: String,
    ) -> Self {
        Self {
            status: 0,
            status_text: error_type.clone(),
            ok: false,
            url,
            headers: HashMap::new(),
            body: Vec::new(),
            json_cache: None,
            error_type: Some(error_type),
            error_message: Some(error_message),
        }
    }

    /// Raise the `net.error` class matching a non-2xx response as a native error
    /// (`error_type: "<Message>"` prefix channel) and return `Value::Null`.
    pub fn raise_as_error(&self) -> Value {
        let class = self
            .error_type
            .clone()
            .unwrap_or_else(|| error_type_for_status(self.status).to_string());
        let mut msg = format!("HTTP {} {}", self.status, self.status_text);
        if let Ok(text) = String::from_utf8(self.body.clone()) {
            let snippet = text.trim();
            if !snippet.is_empty() {
                let short: String = snippet.chars().take(200).collect();
                msg.push_str(": ");
                msg.push_str(&short);
            }
        }
        crate::net::error::raise(crate::net::error::WebError::net(&class, msg));
        Value::Null
    }

    pub fn body_string(&self) -> Result<String, String> {
        String::from_utf8(self.body.clone())
            .map_err(|e| format!("ValueError: response body is not valid UTF-8: {}", e))
    }

    pub fn size(&self) -> usize {
        self.body.len()
    }
}

/// Default `net.error` class for a non-2xx HTTP status code.
pub fn error_type_for_status(status: u16) -> &'static str {
    if (400..500).contains(&status) {
        "RequestError"
    } else if (500..600).contains(&status) {
        "ServerError"
    } else {
        "ResponseError"
    }
}

fn status_text(status: u16) -> &'static str {
    match status {
        100 => "Continue",
        101 => "Switching Protocols",
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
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
        408 => "Request Timeout",
        409 => "Conflict",
        410 => "Gone",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Unknown",
    }
}
