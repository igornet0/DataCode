//! Guards for run() context: restore thread-locals and VM state on drop.
//! RestoreArgvIdGuard stays in vm.rs (needs direct Vm reference).

/// Clears RunContext::SCRIPT_ARGV_VALUE_ID on drop only if this run set it (had argv_patch).
pub struct ClearScriptArgvGuard(pub(crate) bool);
impl Drop for ClearScriptArgvGuard {
    fn drop(&mut self) {
        if self.0 {
            crate::vm::run_context::RunContext::set_script_argv_value_id(None);
        }
    }
}

/// Restores Plot context from thread-local on drop (any exit path from run()).
pub struct PlotContextGuard(pub(crate) *mut Option<crate::plot::PlotContext>);
impl Drop for PlotContextGuard {
    fn drop(&mut self) {
        unsafe {
            *self.0 = crate::plot::PlotContext::take_current();
        }
    }
}

/// Restores VM base_path from RunContext on drop (any exit path from run()).
pub struct RunContextGuard(pub(crate) *mut Option<std::path::PathBuf>);
impl Drop for RunContextGuard {
    fn drop(&mut self) {
        if let Some(ctx) = crate::vm::run_context::RunContext::take_current() {
            unsafe {
                *self.0 = ctx.base_path;
            }
        }
    }
}

/// Runs native-module teardown hooks (for example `dataweb.cleanup`) after a run,
/// on every exit path (success, error, early return).
pub struct NativeModuleCleanupGuard(pub(crate) *mut crate::vm::Vm);
impl Drop for NativeModuleCleanupGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                (*self.0).run_native_cleanup_hooks();
            }
        }
    }
}
