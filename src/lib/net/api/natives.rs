//! `net.api` native functions and their registration.
//!
//! The apply-decorator native is the `__call__` target for pending decorators: when the compiler
//! applies `@app.get("/x")`, it calls the returned callable host object with the function value;
//! this native reads the pending-decorator id from the receiver, records the handler function
//! index in the registry, and returns the original function value (rebinding the name).

use crate::common::value::Value;
use crate::net::api::host::host_id;
use crate::net::with_vm_mut;
use crate::vm::web_registry::{PendingDecorator, RouteDef};

/// Native index of the apply-decorator native, assigned during registration.
pub(crate) static APPLY_DECORATOR_INDEX: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Base native index of the `net.api`/`net.schema` block, assigned during registration.
static API_BASE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

/// Relative offsets of the `net.api` natives within the `api` block (see `register_net_module`).
pub mod off {
    pub const APP: usize = 0;
    pub const ROUTER: usize = 1;
    pub const RESPONSE: usize = 2;
    pub const JSON_RESPONSE: usize = 3;
    pub const HTML_RESPONSE: usize = 4;
    pub const REDIRECT_RESPONSE: usize = 5;
    pub const FILE_RESPONSE: usize = 6;
    // `HTTPException` moved to `net.error`; its former slot is occupied by the
    // reserved placeholder in `register_net_module`, so every offset below stays stable.
    pub const APPLY_DECORATOR: usize = 8;
    pub const APP_GET: usize = 9;
    pub const APP_POST: usize = 10;
    pub const APP_PUT: usize = 11;
    pub const APP_PATCH: usize = 12;
    pub const APP_DELETE: usize = 13;
    pub const APP_HEAD: usize = 14;
    pub const APP_OPTIONS: usize = 15;
    pub const APP_ROUTE: usize = 16;
    pub const APP_MIDDLEWARE: usize = 17;
    pub const APP_EXCEPTION_HANDLER: usize = 18;
    pub const APP_RUN: usize = 19;
    pub const APP_INCLUDE_ROUTER: usize = 20;
    pub const APP_GROUP: usize = 21;
}

/// Set the base native index (called once from `register_net_module`).
pub fn set_api_base(base: usize) {
    API_BASE.store(base, std::sync::atomic::Ordering::Relaxed);
    APPLY_DECORATOR_INDEX.store(
        base + off::APPLY_DECORATOR,
        std::sync::atomic::Ordering::Relaxed,
    );
}

/// Return the registered apply-decorator native index (usize::MAX if not yet registered).
pub(crate) fn apply_decorator_native_index() -> usize {
    APPLY_DECORATOR_INDEX.load(std::sync::atomic::Ordering::Relaxed)
}

/// Return the base native index of the api block (usize::MAX if not registered).
fn api_base() -> usize {
    API_BASE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Build the method map attached to an `App` host object.
pub fn app_method_map() -> std::collections::HashMap<String, Value> {
    let b = api_base();
    if b == usize::MAX {
        return std::collections::HashMap::new();
    }
    let mut m = std::collections::HashMap::new();
    let native = |off: usize| Value::NativeFunction(b + off);
    m.insert("get".to_string(), native(off::APP_GET));
    m.insert("post".to_string(), native(off::APP_POST));
    m.insert("put".to_string(), native(off::APP_PUT));
    m.insert("patch".to_string(), native(off::APP_PATCH));
    m.insert("delete".to_string(), native(off::APP_DELETE));
    m.insert("head".to_string(), native(off::APP_HEAD));
    m.insert("options".to_string(), native(off::APP_OPTIONS));
    m.insert("route".to_string(), native(off::APP_ROUTE));
    m.insert("middleware".to_string(), native(off::APP_MIDDLEWARE));
    m.insert(
        "exception_handler".to_string(),
        native(off::APP_EXCEPTION_HANDLER),
    );
    m.insert("run".to_string(), native(off::APP_RUN));
    m.insert(
        "include_router".to_string(),
        native(off::APP_INCLUDE_ROUTER),
    );
    m.insert("group".to_string(), native(off::APP_GROUP));
    m
}

/// `__call__` native for pending decorators. args = [decorator_object, fn_value].
pub fn native_api_apply_decorator(args: &[Value]) -> Value {
    if args.is_empty() {
        return Value::Null;
    }
    let receiver = &args[0];
    let Some(dec_id) = host_id(receiver) else {
        return Value::Null;
    };
    // The function value to register (may be Function(index) or ModuleFunction).
    let fn_value = args.get(1).cloned().unwrap_or(Value::Null);

    with_vm_mut(|vm| {
        // Extract the pending decorator definition.
        let pending = {
            let mut reg = vm.web_registry_mut();
            let pos = reg.pending_decorators.iter().position(|p| p.id() == dec_id);
            pos.map(|p| reg.pending_decorators.remove(p))
        };

        let Some(pending) = pending else {
            return;
        };

        // Resolve the handler function index.
        let fn_index = match &fn_value {
            Value::Function(i) => Some(*i),
            Value::ModuleFunction {
                module_uid,
                local_index,
            } => vm.get_module_function_index(*module_uid, *local_index),
            _ => None,
        };
        let Some(fn_index) = fn_index else {
            return;
        };

        let mut reg = vm.web_registry_mut();
        match pending {
            PendingDecorator::Route {
                app_id,
                router_id,
                method,
                template,
                options,
                ..
            } => {
                let id = reg.alloc_id();
                let tags = options
                    .get("tags")
                    .and_then(|v| match v {
                        Value::String(s) => Some(vec![s.clone()]),
                        _ => None,
                    })
                    .unwrap_or_default();
                let summary = options.get("summary").and_then(|v| match v {
                    Value::String(s) => Some(s.clone()),
                    _ => None,
                });
                let mut template = template;
                let mut tags = tags;
                let mut app_id = app_id;
                if let Some(rid) = router_id {
                    if let Some(router) = reg.router(rid).cloned() {
                        app_id = router.app_id;
                        if let Some(ref prefix) = router.prefix {
                            template = crate::net::api::app::join_route_path(prefix, &template);
                        }
                        if router.mounted {
                            if let Some(ref mount_prefix) = router.mount_prefix {
                                template =
                                    crate::net::api::app::join_route_path(mount_prefix, &template);
                            }
                        }
                        for tag in &router.tags {
                            if !tags.contains(tag) {
                                tags.push(tag.clone());
                            }
                        }
                    }
                }
                reg.routes.push(RouteDef {
                    id,
                    app_id,
                    method,
                    template,
                    handler_fn_index: fn_index,
                    router_id,
                    tags,
                    summary,
                    params: Vec::new(),
                });
            }
            PendingDecorator::Middleware {
                app_id,
                router_id,
                kind,
                ..
            } => {
                let id = reg.alloc_id();
                reg.middlewares
                    .push(crate::vm::web_registry::MiddlewareDef {
                        id,
                        app_id,
                        router_id,
                        route_id: None,
                        kind,
                        fn_index,
                    });
            }
            PendingDecorator::ExceptionHandler {
                app_id, exc_type, ..
            } => {
                let id = reg.alloc_id();
                reg.exception_handlers
                    .push(crate::vm::web_registry::ExceptionHandlerDef {
                        id,
                        app_id,
                        fn_index,
                        exc_type,
                    });
            }
        }
    });

    // Return the original function value so the name rebinding keeps the function.
    fn_value
}
