//! Thread-local execution context for the VM on the current OS thread.
//!
//! Natives and interpreter helpers read the active [`crate::vm::vm::Vm`] from here. Future fields
//! (script path, import roots, session id) can be added without new `thread_local!` keys.

use crate::vm::vm::Vm;
use std::cell::Cell;

/// Active VM pointer plus room for future embedder-facing metadata.
#[derive(Clone, Copy)]
pub struct VmExecutionContext {
    pub vm: *mut Vm,
    /// Frame depth below the innermost *nested run* (host->VM call such as an HTTP
    /// handler). When an escaping error unwinds above this depth, the nested run ends
    /// and returns the error instead of continuing to unwind into the host-embedded
    /// outer frames (e.g. the `<main>` script frame of a server app).
    ///
    /// `usize::MAX` means "no nested run is active" (plain top-level `Vm::run`); native
    /// calls and `step()` preserve the fields from the enclosing context, so a native
    /// invoked from a nested run keeps the nested boundary active.
    pub nested_depth: usize,
    /// Handler-stack depth owned by that nested run.
    pub nested_handlers_depth: usize,
}

// `Cell` + `const` init: read on every stack push/pop, so no borrow flag and no lazy-init check.
thread_local! {
    pub(crate) static VM_CALL_CONTEXT: Cell<Option<VmExecutionContext>> = const { Cell::new(None) };
}

#[inline]
pub(crate) fn current_vm_ptr() -> Option<*mut Vm> {
    VM_CALL_CONTEXT.with(|c| c.get().map(|ctx| ctx.vm))
}

#[inline]
pub(crate) fn current_vm_context() -> Option<VmExecutionContext> {
    VM_CALL_CONTEXT.with(|c| c.get())
}


/// Nested native/table helpers: restore [`VM_CALL_CONTEXT`] on drop (do not set to `None` mid-opcode).
pub(crate) struct RestoreVmCallContextGuard {
    previous: Option<VmExecutionContext>,
}

impl RestoreVmCallContextGuard {
    pub(crate) fn push(vm_ptr: *mut Vm) -> Self {
        let previous = VM_CALL_CONTEXT.with(|ctx| {
            let prev = ctx.get();
            ctx.set(Some(VmExecutionContext {
                vm: vm_ptr,
                nested_depth: prev.map(|p| p.nested_depth).unwrap_or(usize::MAX),
                nested_handlers_depth: prev.map(|p| p.nested_handlers_depth).unwrap_or(0),
            }));
            prev
        });
        Self { previous }
    }
}

impl Drop for RestoreVmCallContextGuard {
    fn drop(&mut self) {
        VM_CALL_CONTEXT.with(|ctx| {
            ctx.set(self.previous);
        });
    }
}
