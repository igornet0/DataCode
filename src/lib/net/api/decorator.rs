//! Pending-decorator application (the `__call__` of route/middleware/exception decorators).
//!
//! The apply-decorator native is implemented in [`crate::net::api::natives`]; this module holds
//! helpers to build callable decorator host objects.

use crate::common::value::Value;
use crate::common::web_host;
use crate::net::api::host::callable_host_object;

/// Build a callable decorator host object for a pending decorator id.
pub fn build_decorator_object(id: usize, call_native: usize) -> Value {
    callable_host_object(web_host::DECORATOR_HOST, id, call_native)
}
