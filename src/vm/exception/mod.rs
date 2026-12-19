// Exception opcode handlers: BeginTry, EndTry, Catch, EndCatch, Throw, PopExceptionHandler.
// Logic preserved 1:1 from executor.rs — no semantic changes.

use crate::common::error::{ErrorType, LangError};
use crate::common::value_store::ValueStore;
use crate::vm::exceptions::ExceptionHandler;
use crate::vm::frame::CallFrame;
use crate::vm::heavy_store::HeavyStore;
use crate::vm::store_convert::load_value;
use crate::vm::types::VMStatus;

use crate::vm::interpreter::helpers::pop_to_value_id;

pub fn op_begin_try(
    handler_index: usize,
    stack: &mut Vec<crate::common::TaggedValue>,
    frames: &mut Vec<CallFrame>,
    exception_handlers: &mut Vec<ExceptionHandler>,
    error_type_table: &mut Vec<String>,
) -> Result<VMStatus, LangError> {
    let frame = frames.last().unwrap();
    let chunk = &frame.function.chunk;

    if handler_index < chunk.exception_handlers.len() {
        let handler_info = &chunk.exception_handlers[handler_index];

        if error_type_table.is_empty() {
            *error_type_table = chunk.error_type_table.clone();
        }

        let stack_height = crate::vm::stack::logical_len(stack);
        let frame_index = frames.len() - 1;
        let handler = ExceptionHandler {
            catch_ips: handler_info.catch_ips.clone(),
            error_types: handler_info.error_types.clone(),
            error_var_slots: handler_info.error_var_slots.clone(),
            else_ip: handler_info.else_ip,
            finally_ip: handler_info.finally_ip,
            stack_height,
            had_error: false,
            frame_index,
        };
        exception_handlers.push(handler);
    } else {
        let stack_height = crate::vm::stack::logical_len(stack);
        let frame_index = frames.len() - 1;
        let handler = ExceptionHandler {
            catch_ips: Vec::new(),
            error_types: Vec::new(),
            error_var_slots: Vec::new(),
            else_ip: None,
            finally_ip: None,
            stack_height,
            had_error: false,
            frame_index,
        };
        exception_handlers.push(handler);
    }
    Ok(VMStatus::Continue)
}

pub fn op_end_try(
    frames: &mut Vec<CallFrame>,
    exception_handlers: &mut Vec<ExceptionHandler>,
) -> Result<VMStatus, LangError> {
    if let Some(handler) = exception_handlers.last_mut() {
        if !handler.had_error {
            if let Some(else_ip) = handler.else_ip {
                let frame = frames.last_mut().unwrap();
                frame.ip = else_ip;
            }
        }
        // With a `finally` block the handler must stay on the stack until the single
        // `PopExceptionHandler` after the finally body runs for both the normal and the
        // exception paths (END_TRY is only executed on the normal path; the catch/else
        // paths reach that POP directly without END_TRY).
        if handler.finally_ip.is_none() {
            exception_handlers.pop();
        }
    }
    Ok(VMStatus::Continue)
}

pub fn op_catch() -> Result<VMStatus, LangError> {
    Ok(VMStatus::Continue)
}

pub fn op_end_catch() -> Result<VMStatus, LangError> {
    Ok(VMStatus::Continue)
}

pub fn op_throw(
    line: usize,
    stack: &mut Vec<crate::common::TaggedValue>,
    frames: &mut Vec<CallFrame>,
    exception_handlers: &mut Vec<ExceptionHandler>,
    value_store: &mut ValueStore,
    heavy_store: &mut HeavyStore,
) -> Result<VMStatus, LangError> {
    let error_value_id =
        pop_to_value_id(stack, frames, exception_handlers, value_store, heavy_store)?;
    // `throw`/`raise` terminates the current statement: the throw expression is not a
    // continuation value. If no handler catches it, the resumed frame (an outer `try` or
    // the caller) must not see the throw operand sitting above its `stack_start`.
    // If the stack has no active watermark, `active_sp_for` is `None`; the throw expression
    // still pushed its operand (plus any leftover temporaries above the frame base), so use
    // the physical length as the top and truncate to the frame base.
    // The throw operand was popped by `pop_to_value_id` above, so any remaining slots above
    // the frame base are dead expression temporaries. Physically truncate them too (the
    // watermark is already at the base, so `truncate_to` would leave the backing Vec slots).
    if let Some(frame) = frames.last() {
        if stack.len() > frame.stack_start {
            let base = frame.stack_start;
            if let Some(sp) = crate::vm::stack::active_sp_for(stack) {
                crate::vm::stack::truncate_to(stack, sp, base.min(*sp));
            }
            if stack.len() > base {
                stack.truncate(base);
            }
        }
    }
    let error_value = load_value(error_value_id, value_store, heavy_store);
    let error = match thrown_error_object(&error_value) {
        Some((error_type, message)) => {
            let mut err = LangError::runtime_error_with_type(message, line, error_type);
            // Preserve the original host error object so a matching `catch e` binds the object.
            if crate::net::error::classes::error_class_name(&error_value).is_some() {
                err = err.with_error_value(error_value.clone());
            }
            err
        }
        None => {
            // Non-host throws: still bind the thrown string/code to the catch variable (the
            // `catch e` form binds the thrown value; uncaught errors format it for display).
            LangError::runtime_error(error_value.to_string(), line).with_error_value(error_value.clone())
        }
    };

    match ExceptionHandler::handle_exception(
        stack,
        frames,
        exception_handlers,
        error,
        value_store,
        heavy_store,
    ) {
        Ok(()) => {}
        Err(e) => return Err(e),
    }
    // A handler may be attached to an outer frame: frames of the unwound calls were popped and
    // the handler's frame is now on top. If the active error-type table is empty (e.g. the
    // unwinding path cleared it), restore it from the handler's frame chunk so later typed
    // catches in that frame resolve against the right table.
    if let Some(frame) = frames.last() {
        if !frame.function.chunk.error_type_table.is_empty() {
            if let Some(vm_ptr) = crate::vm::vm::current_vm_ptr() {
                let vm = unsafe { &mut *vm_ptr };
                vm.restore_error_type_table_if_empty(&frame.function.chunk.error_type_table);
            }
        }
    }
    Ok(VMStatus::Continue)
}

/// Type and message of an error object from an exception constructor (`ValueError("...")`).
fn thrown_error_object(value: &crate::common::value::Value) -> Option<(ErrorType, String)> {
    use crate::vm::natives::basic::{ERROR_MESSAGE_KEY, ERROR_TYPE_KEY};
    let crate::common::value::Value::Object(rc) = value else {
        return None;
    };
    let obj = rc.borrow();
    let type_name = match obj.str_key_get(ERROR_TYPE_KEY) {
        Some(crate::common::value::Value::String(t)) => t.clone(),
        _ => {
            // Host error objects from `net.error` also carry `__dc_host__` + `type`.
            let tag = obj
                .str_key_get(crate::common::web_host::HOST_MARKER)
                .and_then(|v| match v {
                    crate::common::value::Value::String(s) => {
                        s.strip_prefix("net.error.").map(|r| r.to_string())
                    }
                    _ => None,
                });
            match tag {
                Some(t) => t,
                None => obj
                    .str_key_get("type")
                    .and_then(|v| match v {
                        crate::common::value::Value::String(s) => Some(s.clone()),
                        _ => None,
                    })?,
            }
        }
    };
    let error_type = ErrorType::from_name(&type_name)?;
    let message = obj
        .str_key_get(ERROR_MESSAGE_KEY)
        .or_else(|| obj.str_key_get("message"))
        .map(|m| m.to_string())
        .unwrap_or_default();
    Some((error_type, message))
}

pub fn op_pop_exception_handler(
    exception_handlers: &mut Vec<ExceptionHandler>,
) -> Result<VMStatus, LangError> {
    exception_handlers.pop();
    Ok(VMStatus::Continue)
}
