//! Native web framework API (`net.api`): `App`, `Router`, responses.
//! Errors live in the dedicated `net.error` namespace (see [`crate::net::error`]).
//!
//! Host objects are plain `Value::Object` (Legacy maps) with a `__dc_host__` marker plus a
//! numeric `__dc_id__`; the actual state lives in the per-VM [`crate::vm::web_registry::WebRegistry`]
//! (Send-friendly). No `Value`/`Rc` ever crosses a thread boundary.

pub mod app;
pub mod decorator;
pub mod host;
pub mod natives;
pub mod request;
pub mod response;

pub use natives::*;
