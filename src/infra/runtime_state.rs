//! Thread-local runtime state shared by natives, the VM and the WebSocket server.

use std::path::PathBuf;

thread_local! {
    static USER_SESSION_PATH: std::cell::RefCell<Option<PathBuf>> = std::cell::RefCell::new(None);
    static USE_VE_FLAG: std::cell::RefCell<bool> = std::cell::RefCell::new(false);
    static NATIVE_ERROR: std::cell::RefCell<Option<String>> = std::cell::RefCell::new(None);
    /// Structured host error object (e.g. a `net.error` instance) raised by a native alongside
    /// its `"<Type>: <message>"` text. The VM attaches it to the caught exception so `catch e`
    /// binds the object with all its fields instead of a plain string.
    static NATIVE_ERROR_VALUE: std::cell::RefCell<Option<crate::common::value::Value>> =
        std::cell::RefCell::new(None);
}

pub fn set_user_session_path(path: Option<PathBuf>) {
    USER_SESSION_PATH.with(|p| *p.borrow_mut() = path);
}

pub fn get_user_session_path() -> Option<PathBuf> {
    USER_SESSION_PATH.with(|p| p.borrow().clone())
}

pub fn set_use_ve(use_ve: bool) {
    USE_VE_FLAG.with(|f| *f.borrow_mut() = use_ve);
}

pub fn get_use_ve() -> bool {
    USE_VE_FLAG.with(|f| *f.borrow())
}

/// True while client code runs inside a WebSocket session (a DCP package or an
/// `@ws_route` handler). Such code is sandboxed: no server paths, no host
/// details, no writes to the server disk.
pub fn client_sandbox_active() -> bool {
    get_use_ve() || crate::dcp::dcp_session_active()
}

pub fn set_native_error(msg: String) {
    NATIVE_ERROR.with(|e| *e.borrow_mut() = Some(msg));
}

pub fn take_native_error() -> Option<String> {
    NATIVE_ERROR.with(|e| e.borrow_mut().take())
}

/// Raise a structured host error object from a native (used by `net.error`).
pub fn set_native_error_value(msg: String, value: crate::common::value::Value) {
    NATIVE_ERROR.with(|e| *e.borrow_mut() = Some(msg));
    NATIVE_ERROR_VALUE.with(|e| *e.borrow_mut() = Some(value));
}

/// Replace the pending structured error payload without touching the text channel.
pub fn set_native_error_value_only(value: crate::common::value::Value) {
    NATIVE_ERROR_VALUE.with(|e| *e.borrow_mut() = Some(value));
}

pub fn take_native_error_value() -> Option<crate::common::value::Value> {
    NATIVE_ERROR_VALUE.with(|e| e.borrow_mut().take())
}
