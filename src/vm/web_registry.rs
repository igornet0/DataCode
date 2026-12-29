//! Per-VM registry for the native web framework (`net.api` / `net.schema`).
//!
//! The registry lives inside [`crate::vm::vm::Vm`] in a `RefCell` so it:
//! - survives [`crate::vm::vm::Vm::reset_stores_and_globals_for_stateless`] (only value/heavy
//!   stores and globals are cleared, the registry is untouched);
//! - is isolated between worker VMs;
//! - stores only Send-friendly data (function indices, ids, config), never `Value`/`Rc`.

use std::collections::HashMap;

/// A single route registered through `net.api`.
#[derive(Debug, Clone)]
pub struct RouteDef {
    pub id: usize,
    pub app_id: usize,
    pub method: String,
    /// Path template, e.g. `/users/{id}`.
    pub template: String,
    /// Index of the handler user-function in the VM's `functions` table.
    pub handler_fn_index: usize,
    pub router_id: Option<usize>,
    pub tags: Vec<String>,
    pub summary: Option<String>,
    /// Per-parameter conversion/validation rules (from function annotations).
    pub params: Vec<ParamRule>,
}

/// Conversion + validation rule for a single path/query parameter.
#[derive(Debug, Clone)]
pub struct ParamRule {
    pub name: String,
    /// `"path"` or `"query"`.
    pub location: String,
    /// Target type: `"int"`, `"float"`, `"str"`, `"bool"`.
    pub kind: String,
    pub required: bool,
    pub default: Option<crate::common::value::Value>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub min_len: Option<usize>,
    pub max_len: Option<usize>,
    pub pattern: Option<String>,
}

/// Application configuration recorded by `net.api.App(...)`.
#[derive(Debug, Clone)]
pub struct AppConfig {
    pub id: usize,
    pub title: Option<String>,
    pub description: Option<String>,
    pub version: Option<String>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub workers: usize,
    pub body_limit: usize,
    pub timeout_ms: u64,
    pub debug: bool,
}

/// A `net.api.Router` (or group) configuration.
#[derive(Debug, Clone)]
pub struct RouterConfig {
    pub id: usize,
    pub app_id: usize,
    pub prefix: Option<String>,
    pub tags: Vec<String>,
    /// Shared settings inherited by nested routers/routes.
    pub dependencies: Vec<usize>,
    /// Whether the router was attached to an application via `app.include_router(...)`.
    pub mounted: bool,
    /// Prefix supplied by `app.include_router(router, prefix=...)`.
    pub mount_prefix: Option<String>,
}

/// Middleware registration (global / router / route scope).
#[derive(Debug, Clone)]
pub struct MiddlewareDef {
    pub id: usize,
    pub app_id: usize,
    pub router_id: Option<usize>,
    pub route_id: Option<usize>,
    /// `"http"` for HTTP middleware.
    pub kind: String,
    pub fn_index: usize,
}

/// Exception handler registration.
#[derive(Debug, Clone)]
pub struct ExceptionHandlerDef {
    pub id: usize,
    pub app_id: usize,
    pub fn_index: usize,
    /// Exception type name, or empty for a catch-all handler.
    pub exc_type: Option<String>,
}

/// Startup intent recorded by `app.run(...)`; the CLI/server wrapper starts the server after VM
/// execution returns.
#[derive(Debug, Clone)]
pub struct StartupConfig {
    pub app_id: usize,
    pub host: Option<String>,
    pub port: Option<u16>,
}

/// A pending decorator produced by `app.get(...)` / `app.middleware(...)` / etc. It is applied
/// when the decorated function is compiled (the `__call__` native resolves this id).
#[derive(Debug, Clone)]
pub enum PendingDecorator {
    Route {
        id: usize,
        app_id: usize,
        router_id: Option<usize>,
        method: String,
        template: String,
        options: HashMap<String, crate::common::value::Value>,
    },
    Middleware {
        id: usize,
        app_id: usize,
        router_id: Option<usize>,
        kind: String,
    },
    ExceptionHandler {
        id: usize,
        app_id: usize,
        exc_type: Option<String>,
    },
}

impl PendingDecorator {
    pub fn id(&self) -> usize {
        match self {
            PendingDecorator::Route { id, .. }
            | PendingDecorator::Middleware { id, .. }
            | PendingDecorator::ExceptionHandler { id, .. } => *id,
        }
    }
}

/// Registry state for the web framework in a single VM.
#[derive(Debug, Clone, Default)]
pub struct WebRegistry {
    pub apps: Vec<AppConfig>,
    pub routers: Vec<RouterConfig>,
    pub routes: Vec<RouteDef>,
    pub middlewares: Vec<MiddlewareDef>,
    pub exception_handlers: Vec<ExceptionHandlerDef>,
    pub startup: Option<StartupConfig>,
    pub pending_decorators: Vec<PendingDecorator>,
    pub next_id: usize,
}

impl WebRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocate a fresh registry id.
    pub fn alloc_id(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Find an app by id.
    pub fn app(&self, id: usize) -> Option<&AppConfig> {
        self.apps.iter().find(|a| a.id == id)
    }

    /// Find a router by id.
    pub fn router(&self, id: usize) -> Option<&RouterConfig> {
        self.routers.iter().find(|r| r.id == id)
    }

    /// Routes belonging to a given app.
    pub fn routes_for_app(&self, app_id: usize) -> impl Iterator<Item = &RouteDef> {
        self.routes.iter().filter(move |r| r.app_id == app_id)
    }
}
