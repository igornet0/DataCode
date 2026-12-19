//! Marker keys and helpers for the native web framework's host objects.
//!
//! Host objects are plain `Value::Object` (Legacy maps) that carry metadata so the VM, the
//! `net.api` / `net.schema` natives, and the HTTP server can recognize them without moving
//! `Value`/`Rc` across threads. The registry data lives in Rust (Send-friendly), while the VM
//! only holds the markers plus a numeric id.

/// Recognizes an object as a native web-framework host object (e.g. `net.api.App`, `Response`).
pub const HOST_MARKER: &str = "__dc_host__";

/// Numeric id of the host object in the per-VM [`crate::vm::vm::Vm`] web registry.
pub const HOST_ID: &str = "__dc_id__";

/// Callable host object: the value under this key is a `NativeFunction`/`Function`.
pub const HOST_CALL: &str = "__call__";

/// HTTP-exception marker: a thrown host object carrying this key encodes as a RuntimeError with
/// the `__DC_HTTP_EXCEPTION__:<json>` prefix at the server boundary.
pub const HTTP_EXC_MARKER: &str = "__dc_http_exc__";

/// Prefix used to encode an HTTP exception in a VM error message.
pub const HTTP_EXC_PREFIX: &str = "__DC_HTTP_EXCEPTION__:";

/// `net.api.App` host object type tag stored under [`HOST_MARKER`].
pub const APP_HOST: &str = "net.api.App";
/// `net.api.Router` host object type tag.
pub const ROUTER_HOST: &str = "net.api.Router";
/// Generic response host object type tag.
pub const RESPONSE_HOST: &str = "net.api.Response";
/// A pending decorator returned by route/middleware factory methods.
pub const DECORATOR_HOST: &str = "net.api.decorator";
/// A request host object (constructed per-request by the worker).
pub const REQUEST_HOST: &str = "net.api.Request";
/// A `call_next` middleware-chain continuation host object.
pub const CALL_NEXT_HOST: &str = "net.api.call_next";
/// `net.schema` validator descriptor host object.
pub const SCHEMA_HOST: &str = "net.schema";

/// Host-callable decorator object returned by the `route(method, path)` / `ws_route(type)`
/// factory natives; `__call__` stamps route metadata onto the decorated function.
pub const ROUTE_DECORATOR_HOST: &str = "dc.route_decorator";

/// Whether a legacy-map object carries the host marker.
pub fn is_host_object(map: &crate::common::value::ObjectKind) -> bool {
    map.str_key_contains(HOST_MARKER)
}
