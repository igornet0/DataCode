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
        }
    }

    pub fn body_string(&self) -> Result<String, String> {
        String::from_utf8(self.body.clone())
            .map_err(|e| format!("ValueError: response body is not valid UTF-8: {}", e))
    }

    pub fn size(&self) -> usize {
        self.body.len()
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
