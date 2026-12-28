//! `net.api.App` and `net.api.Router` host objects and their methods.

use crate::common::value::Value;
use crate::common::web_host;
use crate::net::api::host::{callable_host_object, host_id, host_tag, strip_namespace_receiver};
use crate::net::with_vm_mut;
use crate::vm::web_registry::{AppConfig, PendingDecorator, RouterConfig};
use std::collections::HashMap;

/// Options commonly accepted by App/Router constructors. Named arguments bind positionally in
/// the order declared by `get_method_param_names` (see `compiler::natives`), so we map them back
/// to names here; a trailing options object is also accepted for parity.
fn options_as_map(names: &[&str], args: &[Value]) -> HashMap<String, Value> {
    let mut opts = HashMap::new();
    // Positional (named) arguments in declared order.
    for (i, name) in names.iter().enumerate() {
        if let Some(v) = args.get(i) {
            if !matches!(v, Value::Null) {
                opts.insert(name.to_string(), v.clone());
            }
        }
    }
    // A trailing plain object supplies any remaining options.
    for arg in args {
        if let Value::Object(rc) = arg {
            let obj = rc.borrow();
            for (k, v) in obj.str_key_pairs() {
                opts.entry(k.clone()).or_insert_with(|| v.clone());
            }
        }
    }
    opts
}

fn opt_string(opts: &HashMap<String, Value>, key: &str) -> Option<String> {
    match opts.get(key) {
        Some(Value::String(s)) => Some(s.clone()),
        _ => None,
    }
}

fn opt_usize(opts: &HashMap<String, Value>, key: &str) -> Option<usize> {
    opts.get(key)
        .and_then(crate::net::api::host::value_as_usize)
}

/// Declared parameter names for `net.api.App(...)` (must match `get_method_param_names`).
const APP_PARAMS: &[&str] = &[
    "title",
    "description",
    "version",
    "host",
    "port",
    "workers",
    "body_limit",
    "timeout",
    "debug",
];

/// Declared parameter names for `net.api.Router(...)`.
const ROUTER_PARAMS: &[&str] = &["prefix", "tags"];

/// `net.api.App(...)` constructor.
pub fn native_api_app(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let opts = options_as_map(APP_PARAMS, args);
    with_vm_mut(|vm| {
        let id = {
            let mut reg = vm.web_registry_mut();
            let id = reg.alloc_id();
            let app = AppConfig {
                id,
                title: opt_string(&opts, "title"),
                description: opt_string(&opts, "description"),
                version: opt_string(&opts, "version"),
                host: opt_string(&opts, "host"),
                port: opt_string(&opts, "port").and_then(|p| p.parse().ok()),
                workers: opt_usize(&opts, "workers").unwrap_or(1),
                body_limit: opt_usize(&opts, "body_limit").unwrap_or(1024 * 1024),
                timeout_ms: opt_usize(&opts, "timeout").map(|t| t as u64).unwrap_or(0),
                debug: opts.get("debug").map(|v| v.is_truthy()).unwrap_or(false),
            };
            reg.apps.push(app);
            id
        };
        // Methods are populated from the registered native block (see `app_method_map`).
        let mut map: std::collections::HashMap<String, Value> =
            crate::net::api::natives::app_method_map();
        map.insert(
            web_host::HOST_MARKER.to_string(),
            Value::String(web_host::APP_HOST.to_string()),
        );
        map.insert(
            crate::common::web_host::HOST_ID.to_string(),
            Value::Number(id as f64),
        );
        // Expose config as readable properties.
        for (key, val) in [
            ("title", opt_string(&opts, "title")),
            ("description", opt_string(&opts, "description")),
            ("version", opt_string(&opts, "version")),
            ("host", opt_string(&opts, "host")),
        ] {
            if let Some(v) = val {
                map.insert(key.to_string(), Value::String(v));
            }
        }
        Value::legacy_object(map)
    })
    .unwrap_or(Value::Null)
}

/// `net.api.Router(...)` constructor.
pub fn native_api_router(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let opts = options_as_map(ROUTER_PARAMS, args);
    with_vm_mut(|vm| {
        let id = {
            let mut reg = vm.web_registry_mut();
            let id = reg.alloc_id();
            let app_id = reg.apps.first().map(|a| a.id).unwrap_or(0);
            let router = RouterConfig {
                id,
                app_id,
                prefix: opt_string(&opts, "prefix"),
                tags: opt_string(&opts, "tags")
                    .map(|t| t.split(',').map(|s| s.trim().to_string()).collect())
                    .unwrap_or_default(),
                dependencies: Vec::new(),
                mounted: false,
                mount_prefix: None,
            };
            reg.routers.push(router);
            id
        };
        // Attach the same route/middleware methods as App (Router shares the route methods).
        let mut fields: Vec<(String, Value)> = crate::net::api::natives::app_method_map()
            .into_iter()
            .collect();
        fields.push((
            crate::common::web_host::HOST_ID.to_string(),
            Value::Number(id as f64),
        ));
        let mut map = std::collections::HashMap::new();
        map.insert(
            web_host::HOST_MARKER.to_string(),
            Value::String(web_host::ROUTER_HOST.to_string()),
        );
        for (k, v) in fields {
            map.insert(k, v);
        }
        // Expose config as readable properties.
        if let Some(p) = opt_string(&opts, "prefix") {
            map.insert("prefix".to_string(), Value::String(p));
        }
        if let Some(t) = opt_string(&opts, "tags") {
            map.insert("tags".to_string(), Value::String(t));
        }
        Value::legacy_object(map)
    })
    .unwrap_or(Value::Null)
}

/// Join a URL prefix and a route path, normalizing separators.
pub(crate) fn join_route_path(prefix: &str, path: &str) -> String {
    let prefix = prefix.trim().trim_end_matches('/');
    let path = path.trim();
    if prefix.is_empty() {
        if path.is_empty() {
            return "/".to_string();
        }
        return if path.starts_with('/') {
            path.to_string()
        } else {
            format!("/{path}")
        };
    }
    let prefix = if prefix.starts_with('/') {
        prefix.to_string()
    } else {
        format!("/{prefix}")
    };
    if path.is_empty() || path == "/" {
        return prefix;
    }
    let path = path.trim_start_matches('/');
    format!("{prefix}/{path}")
}

/// Register a route via a pending decorator (used by `app.get(...)`, `router.post(...)`, etc.).
fn register_route_pending(
    receiver: &Value,
    method: &str,
    template: &str,
    opts: &HashMap<String, Value>,
) -> Value {
    let Some(id) = host_id(receiver) else {
        return Value::Null;
    };
    let is_router = host_tag(receiver).as_deref() == Some(web_host::ROUTER_HOST);
    let pending = with_vm_mut(|vm| {
        let mut reg = vm.web_registry_mut();
        let dec_id = reg.alloc_id();
        let (app_id, router_id) = if is_router {
            let app_id = reg.router(id).map(|r| r.app_id).unwrap_or(0);
            (app_id, Some(id))
        } else {
            (id, None)
        };
        reg.pending_decorators.push(PendingDecorator::Route {
            id: dec_id,
            app_id,
            router_id,
            method: method.to_string(),
            template: template.to_string(),
            options: opts.clone(),
        });
        dec_id
    })
    .unwrap_or(usize::MAX);

    // Return a callable decorator host object; its `__call__` native (NET_API_APPLY_DECORATOR)
    // is filled in at registration time by `attach_app_methods`.
    let call_native = crate::net::api::natives::apply_decorator_native_index();
    callable_host_object(web_host::DECORATOR_HOST, pending, call_native)
}

/// `app.get("/path", **opts)` → pending route decorator. args = [app, path, ...opts].
pub fn native_app_get(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    if args.len() < 2 {
        return Value::Null;
    }
    let receiver = &args[0];
    let path = match &args[1] {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    let opts = options_as_map(&[], &args[2..]);
    register_route_pending(receiver, "GET", &path, &opts)
}

/// Shared implementation for `post`/`put`/`patch`/`delete`/`head`/`options` methods.
fn native_app_verb(method: &str, args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    if args.len() < 2 {
        return Value::Null;
    }
    let receiver = &args[0];
    let path = match &args[1] {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    let opts = options_as_map(&[], &args[2..]);
    register_route_pending(receiver, method, &path, &opts)
}

pub fn native_app_post(args: &[Value]) -> Value {
    native_app_verb("POST", args)
}
pub fn native_app_put(args: &[Value]) -> Value {
    native_app_verb("PUT", args)
}
pub fn native_app_patch(args: &[Value]) -> Value {
    native_app_verb("PATCH", args)
}
pub fn native_app_delete(args: &[Value]) -> Value {
    native_app_verb("DELETE", args)
}
pub fn native_app_head(args: &[Value]) -> Value {
    native_app_verb("HEAD", args)
}
pub fn native_app_options(args: &[Value]) -> Value {
    native_app_verb("OPTIONS", args)
}

/// `app.route(method, "/path", **opts)` → pending route decorator. args = [app, method, path, ...].
pub fn native_app_route(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    if args.len() < 3 {
        return Value::Null;
    }
    let receiver = &args[0];
    let method = match &args[1] {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    let path = match &args[2] {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    };
    let opts = options_as_map(&[], &args[3..]);
    register_route_pending(receiver, &method, &path, &opts)
}

/// `app.middleware("http")` → pending middleware decorator. args = [app, kind].
pub fn native_app_middleware(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    if args.is_empty() {
        return Value::Null;
    }
    let receiver = &args[0];
    let kind = args
        .get(1)
        .and_then(|a| match a {
            Value::String(s) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_else(|| "http".to_string());
    let Some(id) = host_id(receiver) else {
        return Value::Null;
    };
    let pending = with_vm_mut(|vm| {
        let mut reg = vm.web_registry_mut();
        let dec_id = reg.alloc_id();
        reg.pending_decorators.push(PendingDecorator::Middleware {
            id: dec_id,
            app_id: id,
            router_id: None,
            kind,
        });
        dec_id
    })
    .unwrap_or(usize::MAX);
    let call_native = crate::net::api::natives::apply_decorator_native_index();
    callable_host_object(web_host::DECORATOR_HOST, pending, call_native)
}

/// `app.exception_handler(Type)` → pending exception-handler decorator. args = [app, Type].
pub fn native_app_exception_handler(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    if args.is_empty() {
        return Value::Null;
    }
    let receiver = &args[0];
    let exc_type = args.get(1).and_then(|a| match a {
        Value::String(s) => Some(s.clone()),
        other => crate::net::error::classes::error_class_name(other),
    });
    let Some(id) = host_id(receiver) else {
        return Value::Null;
    };
    let pending = with_vm_mut(|vm| {
        let mut reg = vm.web_registry_mut();
        let dec_id = reg.alloc_id();
        reg.pending_decorators
            .push(PendingDecorator::ExceptionHandler {
                id: dec_id,
                app_id: id,
                exc_type,
            });
        dec_id
    })
    .unwrap_or(usize::MAX);
    let call_native = crate::net::api::natives::apply_decorator_native_index();
    callable_host_object(web_host::DECORATOR_HOST, pending, call_native)
}

/// `app.run(host=..., port=...)` — record startup intent only; the server starts from the CLI.
pub fn native_app_run(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let opts = options_as_map(&["host", "port"], args);
    let Some(receiver) = args.first() else {
        return Value::Null;
    };
    let Some(id) = host_id(receiver) else {
        return Value::Null;
    };
    with_vm_mut(|vm| {
        let mut reg = vm.web_registry_mut();
        reg.startup = Some(crate::vm::web_registry::StartupConfig {
            app_id: id,
            host: opt_string(&opts, "host"),
            port: opt_string(&opts, "port").and_then(|p| p.parse().ok()),
        });
    });
    Value::Null
}

/// `app.include_router(router, prefix=..., tags=...)` — attach a router to an app.
///
/// Routes already registered on the router get the include prefix prepended (after the
/// router's own prefix) and the include tags appended; routes registered later pick up the
/// mounted prefix/tags directly in `native_api_apply_decorator`.
pub fn native_app_include_router(args: &[Value]) -> Value {
    let args = strip_namespace_receiver(args);
    let Some(app_id) = args.first().and_then(host_id) else {
        return Value::Null;
    };
    let Some(router_id) = args.get(1).and_then(host_id) else {
        return Value::Null;
    };
    let opts = options_as_map(&["prefix", "tags"], args.get(2..).unwrap_or(&[]));
    let include_prefix = opt_string(&opts, "prefix").unwrap_or_default();
    let include_tags: Vec<String> = opt_string(&opts, "tags")
        .map(|t| t.split(',').map(|s| s.trim().to_string()).collect())
        .unwrap_or_default();

    with_vm_mut(|vm| {
        let mut reg = vm.web_registry_mut();
        for route in reg
            .routes
            .iter_mut()
            .filter(|r| r.router_id == Some(router_id))
        {
            route.app_id = app_id;
            if !include_prefix.is_empty() {
                route.template = join_route_path(&include_prefix, &route.template);
            }
            for tag in &include_tags {
                if !route.tags.contains(tag) {
                    route.tags.push(tag.clone());
                }
            }
        }
        if let Some(router) = reg.routers.iter_mut().find(|r| r.id == router_id) {
            router.app_id = app_id;
            router.mounted = true;
            if !include_prefix.is_empty() {
                router.mount_prefix = Some(include_prefix);
            }
            for tag in include_tags {
                if !router.tags.contains(&tag) {
                    router.tags.push(tag);
                }
            }
        }
    });
    Value::Null
}

/// `app.group(prefix=..., tags=...)` — return a group (Router) object.
pub fn native_app_group(args: &[Value]) -> Value {
    native_api_router(args)
}
