//! Errors for the built-in `net` module — `net.error`.
//!
//! `WebError` is the internal Rust error type used by `net.http` / `net.api` / `net.schema`
//! to report failures to natives; [`WebError::display`] keeps the legacy `"<Type>: <msg>"`
//! prefix form understood by the VM's native-error channel (`take_native_error`).
//!
//! `net.error` in the DataCode language is the single error namespace of the network
//! subsystem: see [`classes`] for the host-object hierarchy (`NetError`, `HTTPException`,
//! `NetworkError`, ...).

pub mod classes;

use crate::infra::runtime_state::set_native_error;

#[derive(Debug, Clone)]
pub struct WebError {
    pub message: String,
}

impl WebError {
    pub fn value(msg: impl Into<String>) -> Self {
        Self {
            message: format!("ValueError: {}", msg.into()),
        }
    }

    pub fn type_err(msg: impl Into<String>) -> Self {
        Self {
            message: format!("TypeError: {}", msg.into()),
        }
    }

    pub fn io(msg: impl Into<String>) -> Self {
        Self {
            message: format!("IOError: {}", msg.into()),
        }
    }

    pub fn runtime(msg: impl Into<String>) -> Self {
        Self {
            message: format!("RuntimeError: {}", msg.into()),
        }
    }

    /// Build a `net.error` class error: `<TypeName>: <message>`.
    pub fn net(class: &str, msg: impl Into<String>) -> Self {
        Self {
            message: format!("{}: {}", class, msg.into()),
        }
    }

    pub fn display(&self) -> &str {
        &self.message
    }

    /// Message without the `"<Type>:"` prefix.
    /// Error type name (e.g. `ValidationError`) when the message carries a known error-type
    /// prefix; `None` otherwise (legacy `ValueError:`/`TypeError:`/`IOError:`/`RuntimeError:`
    /// prefixes are not `net.error` classes).
    pub fn error_type_name(&self) -> Option<&str> {
        let (prefix, _) = self.message.split_once(':')?;
        let p = prefix.trim();
        if crate::common::error::ErrorType::from_name(p).is_some() {
            Some(p)
        } else {
            None
        }
    }

    pub fn bare_message(&self) -> &str {
        self.message
            .split_once(':')
            .map(|(_, rest)| rest.trim_start())
            .unwrap_or(&self.message)
    }
}

impl std::fmt::Display for WebError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for WebError {}

pub fn raise(err: WebError) {
    // If the error carries a `net.error` class prefix, raise a structured host object so
    // `catch e` receives all fields; otherwise fall back to the plain text channel.
    if let Some(class) = err.error_type_name() {
        let obj = classes::build_error_object(class, err.bare_message(), 500, None);
        raise_value(obj);
    } else {
        set_native_error(err.message);
    }
}

pub fn raise_msg(msg: impl Into<String>) {
    set_native_error(msg.into());
}

/// Raise a structured `net.error` host object (a native error carrying all its fields:
/// `message`, `code`, `type`, `details`, `cause`, and for `HTTPException` `status_code`,
/// `headers`, `detail`). The text channel is filled from the object's `message` so the error
/// channel and the VM's `<Type>:` mapping stay consistent.
pub fn raise_value(value: crate::common::value::Value) {
    let type_name = crate::net::error::classes::error_class_name(&value)
        .unwrap_or_else(|| "NetError".to_string());
    let message = match &value {
        crate::common::value::Value::Object(rc) => rc
            .borrow()
            .str_key_get("message")
            .map(|m| m.to_string())
            .unwrap_or_default(),
        _ => String::new(),
    };
    crate::infra::runtime_state::set_native_error_value(
        format!("{}: {}", type_name, message),
        value,
    );
}
