//! Built-in `websocket` module for ws_app.dc configuration.

use crate::common::value::Value;
use crate::infra::runtime_state::set_native_error;
use crate::vm::PermissionPolicy;
use crate::websocket::config::with_bootstrap_config;

fn arg_object_first(
    args: &[Value],
    fn_name: &str,
) -> Option<std::rc::Rc<std::cell::RefCell<crate::common::value::ObjectKind>>> {
    match args.first() {
        Some(Value::Object(rc)) => Some(rc.clone()),
        _ => {
            set_native_error(format!(
                "TypeError: {}() requires an options object",
                fn_name
            ));
            None
        }
    }
}

fn arg_string(args: &[Value], fn_name: &str) -> Option<String> {
    match args.first() {
        Some(Value::String(s)) => Some(s.clone()),
        _ => {
            set_native_error(format!(
                "TypeError: {}() argument must be a string",
                fn_name
            ));
            None
        }
    }
}

/// `websocket.configure({ "execute_policy": "restricted" | "allow_all",
///                       "allow_write": bool, "write_quota_mb": number })`
pub fn native_websocket_configure(args: &[Value]) -> Value {
    let Some(obj_rc) = arg_object_first(args, "configure") else {
        return Value::Null;
    };
    let obj = obj_rc.borrow();
    with_bootstrap_config(|config| {
        if let Some(policy_val) = obj.str_key_get("execute_policy") {
            let policy = match policy_val {
                Value::String(s) if s == "restricted" => PermissionPolicy::Restricted,
                Value::String(s) if s == "allow_all" => PermissionPolicy::AllowAll,
                Value::String(s) => {
                    set_native_error(format!(
                        "ValueError: unknown execute_policy '{}', use 'allow_all' or 'restricted'",
                        s
                    ));
                    return;
                }
                _ => {
                    set_native_error("TypeError: execute_policy must be a string".to_string());
                    return;
                }
            };
            config.execute_permission_policy = policy;
        }
        if let Some(value) = obj.str_key_get("allow_write") {
            match value {
                Value::Bool(b) => config.allow_write = *b,
                _ => {
                    set_native_error("TypeError: allow_write must be a bool".to_string());
                    return;
                }
            }
        }
        if let Some(value) = obj.str_key_get("write_quota_mb") {
            match value {
                Value::Number(n) if n.is_finite() && *n >= 0.0 => {
                    config.write_quota_bytes = (*n * 1024.0 * 1024.0) as u64;
                }
                _ => {
                    set_native_error(
                        "TypeError: write_quota_mb must be a non-negative number".to_string(),
                    );
                    return;
                }
            }
        }
    });
    Value::Null
}

/// `websocket.disable_builtin("smb_connect")`
pub fn native_websocket_disable_builtin(args: &[Value]) -> Value {
    let Some(name) = arg_string(args, "disable_builtin") else {
        return Value::Null;
    };
    with_bootstrap_config(|config| {
        config.disabled_builtins.insert(name);
    });
    Value::Null
}

/// `websocket.enable_builtin("smb_connect")`
pub fn native_websocket_enable_builtin(args: &[Value]) -> Value {
    let Some(name) = arg_string(args, "enable_builtin") else {
        return Value::Null;
    };
    with_bootstrap_config(|config| {
        config.disabled_builtins.remove(&name);
    });
    Value::Null
}

/// `ws_route("type")` — decorator factory exposed by the built-in `websocket` module.
///
/// `from websocket import ws_route` makes `ws_route` available; calling it with a message type
/// returns a decorator that marks the decorated function's `ws_route_type` so the WebSocket
/// server routes messages of that type to the function.
pub fn native_websocket_ws_route(args: &[Value]) -> Value {
    let method = match args.first() {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        Some(Value::String(_)) => {
            crate::infra::runtime_state::set_native_error(
                "ValueError: ws_route() message type must not be empty".to_string(),
            );
            return Value::Null;
        }
        Some(other) => {
            crate::infra::runtime_state::set_native_error(format!(
                "TypeError: ws_route() argument must be a string, got {}",
                crate::common::value_ord::value_ord_type_name(other)
            ));
            return Value::Null;
        }
        None => {
            crate::infra::runtime_state::set_native_error(
                "TypeError: ws_route() requires a message type string".to_string(),
            );
            return Value::Null;
        }
    };
    crate::ws_route_decorator::make_ws_route_decorator(
        &method,
        crate::vm::modules::ws_route_decorator_apply_native(),
    )
}
