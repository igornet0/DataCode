//! Built-in `net` module: HTTP client and HTML→table extraction.
//!
//! Browser automation is **not** part of this module and is never exposed as
//! `net.browser`. It lives in the optional external `web` module provided by the
//! `DataWeb` native module (`dataweb`), which DataCode loads at startup when
//! installed and exposes as `web.browser`.

pub mod args;
pub mod api;
pub mod data;
pub mod error;
pub mod http;
pub mod natives;
pub mod schema;
pub mod security;
pub mod values;

pub use values::HttpResponse;

/// Access the current VM (same pattern as `system` natives).
pub(crate) fn with_vm<T, F: FnOnce(&crate::vm::Vm) -> T>(f: F) -> Option<T> {
    let ptr = crate::vm::vm::current_vm_ptr()?;
    Some(unsafe { f(&*ptr) })
}

/// Scoped mutable access to the current VM. Call only from native code while `VM_CALL_CONTEXT`
/// is set (so the VM is not borrowed elsewhere). Never hold the returned value across calls.
pub(crate) fn with_vm_mut<T, F: FnOnce(&mut crate::vm::Vm) -> T>(f: F) -> Option<T> {
    let ptr = crate::vm::vm::current_vm_ptr()?;
    Some(unsafe { f(&mut *ptr) })
}
