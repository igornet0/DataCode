//! Runtime decorators for legacy-style HTTP/WebSocket routes:
//!
//! - `from datacode_server import route` — `@route("GET", "/path") fn index(req) { ... }`
//! - `from websocket import ws_route` — `@ws_route("execute") fn handler(req) { ... }`
//!
//! Both are ordinary generic decorators applied by the compiler (evaluated at runtime, bottom-up).
//! The factory native (`native_route_decorator` / `native_websocket_ws_route`) validates its
//! arguments and returns a callable host object carrying the metadata under `__dc_host__`,
//! `__dc_route_meta__` and `__dc_route_args__`. When applied to a function value, the shared
//! apply native (`native_apply_route_decorator`) reads that metadata and stamps the target
//! [`crate::bytecode::Function`] (`route_method`/`route_path` or `ws_route_type`), then returns
//! the original function value unchanged (like `net.api`'s decorate-and-return-the-function).
//! Without importing the module, the decorator name is an ordinary undefined variable and
//! raises `Undefined variable: route` / `ws_route`.

use crate::common::value::Value;
use crate::common::web_host;
use crate::vm::vm::{current_vm_ptr, Vm};

/// Host marker used for the decorator object returned by the factory natives.
pub const ROUTE_DECORATOR_TAG: &str = web_host::ROUTE_DECORATOR_HOST;
/// Key under which the decorator factory stores the decorator kind.
const META_KIND: &str = "__dc_route_meta__";
/// Key under which the decorator factory stores the decorator arguments.
const META_ARGS: &str = "__dc_route_args__";

const KIND_ROUTE: &str = "route";
const KIND_WS_ROUTE: &str = "ws_route";

fn host_object(tag: &str, extra: Vec<(String, Value)>) -> Value {
    let mut map = std::collections::HashMap::new();
    map.insert(web_host::HOST_MARKER.to_string(), Value::String(tag.to_string()));
    for (k, v) in extra {
        map.insert(k, v);
    }
    Value::legacy_object(map)
}

fn host_tag(v: &Value) -> Option<String> {
    let Value::Object(rc) = v else {
        return None;
    };
    let obj = rc.borrow();
    match obj.str_key_get(web_host::HOST_MARKER) {
        Some(Value::String(s)) => Some(s.clone()),
        _ => None,
    }
}

fn read_meta_args(v: &Value) -> Option<(String, Vec<String>)> {
    let Value::Object(rc) = v else {
        return None;
    };
    let obj = rc.borrow();
    let kind = match obj.str_key_get(META_KIND) {
        Some(Value::String(s)) => s.clone(),
        _ => return None,
    };
    let args = match obj.str_key_get(META_ARGS) {
        Some(Value::Array(arr)) => arr
            .borrow()
            .iter()
            .filter_map(|item| match item {
                Value::String(s) => Some(s.clone()),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    };
    Some((kind, args))
}

fn build_decorator(kind: &str, args: Vec<String>, apply_native: usize) -> Value {
    debug_assert!(apply_native != usize::MAX);
    let arg_values: Vec<Value> = args.iter().cloned().map(Value::String).collect();
    host_object(
        ROUTE_DECORATOR_TAG,
        vec![
            (META_KIND.to_string(), Value::String(kind.to_string())),
            (
                META_ARGS.to_string(),
                Value::Array(std::rc::Rc::new(std::cell::RefCell::new(arg_values))),
            ),
            (
                web_host::HOST_CALL.to_string(),
                Value::NativeFunction(apply_native),
            ),
        ],
    )
}

/// Build a decorator host object for `route(method, path)`.
pub fn make_route_decorator(method: String, path: String, apply_native: usize) -> Value {
    build_decorator(KIND_ROUTE, vec![method, path], apply_native)
}

/// Build a decorator host object for `ws_route(msg_type)`.
pub fn make_ws_route_decorator(msg_type: &str, apply_native: usize) -> Value {
    build_decorator(KIND_WS_ROUTE, vec![msg_type.to_string()], apply_native)
}

/// `route(method, path)` native from `datacode_server`. `apply_native` is the `__call__` target
/// shared by both route decorators ([`crate::vm::route_decorator_apply_native`]).
pub fn native_route_decorator(apply_native: usize, args: &[Value]) -> Value {
    let method = match args.first() {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        Some(Value::String(_)) => {
            crate::websocket::set_native_error(
                "ValueError: route() method must not be empty (e.g. \"GET\")".to_string(),
            );
            return Value::Null;
        }
        Some(other) => {
            crate::websocket::set_native_error(format!(
                "TypeError: route() first argument must be a string (e.g. \"GET\"), got {}",
                crate::common::value_ord::value_ord_type_name(other)
            ));
            return Value::Null;
        }
        None => {
            crate::websocket::set_native_error(
                "TypeError: route() requires (method, path) string arguments".to_string(),
            );
            return Value::Null;
        }
    };
    let path = match args.get(1) {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        Some(Value::String(_)) => {
            crate::websocket::set_native_error(
                "ValueError: route() path must not be empty (e.g. \"/\")".to_string(),
            );
            return Value::Null;
        }
        Some(other) => {
            crate::websocket::set_native_error(format!(
                "TypeError: route() second argument must be a string (e.g. \"/\"), got {}",
                crate::common::value_ord::value_ord_type_name(other)
            ));
            return Value::Null;
        }
        None => {
            crate::websocket::set_native_error(
                "TypeError: route() requires (method, path) string arguments".to_string(),
            );
            return Value::Null;
        }
    };
    make_route_decorator(method, path, apply_native)
}

/// Build the `datacode_server` module object (`route`).
pub fn make_datacode_server_object(route_native: usize) -> Value {
    let mut obj = std::collections::HashMap::new();
    obj.insert("route".to_string(), Value::NativeFunction(route_native));
    Value::legacy_object(obj)
}

/// Shared `__call__` target for `route(...)` and `ws_route(...)` decorators.
///
/// `args = [decorator_object, fn_value]`; stamps the metadata onto the target function and
/// returns the original function value unchanged (so the decorated name stays callable).
pub fn native_apply_route_decorator(args: &[Value]) -> Value {
    let Some(receiver) = args.first() else {
        return Value::Null;
    };
    let fn_value = args.get(1).cloned().unwrap_or(Value::Null);
    if host_tag(receiver).as_deref() != Some(ROUTE_DECORATOR_TAG) {
        return fn_value;
    }
    let Some((_kind, meta_args)) = read_meta_args(receiver) else {
        return fn_value;
    };

    let Some(fn_idx) = resolve_function_index(&fn_value) else {
        crate::websocket::set_native_error(
            "TypeError: route decorators can only be applied to a function".to_string(),
        );
        return Value::Null;
    };

    let route_meta: Option<(String, String)> = if meta_args.len() == 2 {
        Some((meta_args[0].clone(), meta_args[1].clone()))
    } else {
        None
    };
    let ws_meta: Option<String> = if meta_args.len() == 1 {
        Some(meta_args[0].clone())
    } else {
        None
    };

    let Some(vm_ptr) = current_vm_ptr() else {
        return fn_value;
    };
    unsafe {
        let vm = &mut *vm_ptr;
        if let Some(target) = vm.get_functions_mut().get_mut(fn_idx) {
            if let Some((method, path)) = &route_meta {
                target.route_method = Some(method.clone());
                target.route_path = Some(path.clone());
            }
            if let Some(ws_type) = &ws_meta {
                target.ws_route_type = Some(ws_type.clone());
            }
        }
    }

    // Return the original function value so the decorated name remains a callable function
    // (`typeof index == "function"`); the metadata lives on `bytecode::Function`.
    fn_value
}

/// Resolve a function value to an index into `vm.get_functions()`/`vm.get_functions_mut()`.
pub fn resolve_function_index(fn_value: &Value) -> Option<usize> {
    let vm_ptr = current_vm_ptr()?;
    let vm = unsafe { &*vm_ptr };
    resolve_function_index_in_vm(vm, fn_value)
}

/// Resolve a function value to its index in `vm.get_functions()`.
pub fn resolve_function_index_in_vm(vm: &Vm, fn_value: &Value) -> Option<usize> {
    match fn_value {
        Value::Function(i) => {
            if *i < vm.get_functions().len() {
                Some(*i)
            } else {
                None
            }
        }
        Value::ModuleFunction {
            module_uid,
            local_index,
        } => vm.get_module_function_index(*module_uid, *local_index),
        _ => None,
    }
}
