//! Native functions and host-object builders for the `task` module.

use crate::common::value::Value;
use crate::common::web_host;
use crate::infra::runtime_state::set_native_error;
use crate::infra::task_manager::classification::{
    evaluate_complexity, native_complexity, native_complexity_by_name, Complexity, Priority,
    Workload, DEFAULT_COMPLEXITY,
};
use crate::infra::task_manager::manager::{TaskManager, TaskOptions};
use crate::infra::task_manager::vm_bridge;
use crate::vm::vm::Vm;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Marker key identifying the `task.manager` namespace object.
pub const MANAGER_MARKER_KEY: &str = "__dc_task_manager__";
/// Host type tag for Task objects.
pub const TASK_HOST: &str = "task.Task";

/// Relative offsets of `task` natives within the registered block.
pub mod off {
    pub const MANAGER_SUBMIT: usize = 0;
    pub const MANAGER_SUBMIT_MANY: usize = 1;
    pub const MANAGER_GET: usize = 2;
    pub const MANAGER_CANCEL: usize = 3;
    pub const MANAGER_STATUS: usize = 4;
    pub const MANAGER_WAIT: usize = 5;
    pub const MANAGER_STATS: usize = 6;
    pub const TASK_STATUS: usize = 7;
    pub const TASK_RESULT: usize = 8;
    pub const TASK_ERROR: usize = 9;
    pub const TASK_CANCEL: usize = 10;
    pub const TASK_WAIT: usize = 11;
}

/// Base native index assigned during module registration.
static TASK_BASE: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Set the native base index (called from [`crate::vm::modules::register_module`]).
pub fn set_task_base(base: usize) {
    TASK_BASE.store(base, Ordering::Relaxed);
    register_complexity_metadata(base);
}

fn task_base() -> Option<usize> {
    let b = TASK_BASE.load(Ordering::Relaxed);
    (b != usize::MAX).then_some(b)
}

fn register_complexity_metadata(base: usize) {
    use crate::infra::task_manager::classification::register_native_complexity_with_name;
    let entries: &[(usize, &str, u8)] = &[
        (off::MANAGER_SUBMIT, "task.manager.submit", 15),
        (off::MANAGER_SUBMIT_MANY, "task.manager.submit_many", 25),
        (off::MANAGER_GET, "task.manager.get", 5),
        (off::MANAGER_CANCEL, "task.manager.cancel", 5),
        (off::MANAGER_STATUS, "task.manager.status", 5),
        (off::MANAGER_WAIT, "task.manager.wait", 10),
        (off::MANAGER_STATS, "task.manager.stats", 8),
        (off::TASK_STATUS, "task.Task.status", 3),
        (off::TASK_RESULT, "task.Task.result", 5),
        (off::TASK_ERROR, "task.Task.error", 3),
        (off::TASK_CANCEL, "task.Task.cancel", 5),
        (off::TASK_WAIT, "task.Task.wait", 10),
    ];
    for (offset, name, complexity) in entries {
        register_native_complexity_with_name(
            Some(base + offset),
            Some(name),
            Complexity::new(*complexity),
        );
    }
}

/// Build the method map attached to every Task host object.
pub fn task_method_map() -> HashMap<String, Value> {
    let Some(b) = task_base() else {
        return HashMap::new();
    };
    let native = |o: usize| Value::NativeFunction(b + o);
    let mut m = HashMap::new();
    m.insert("status".to_string(), native(off::TASK_STATUS));
    m.insert("result".to_string(), native(off::TASK_RESULT));
    m.insert("error".to_string(), native(off::TASK_ERROR));
    m.insert("cancel".to_string(), native(off::TASK_CANCEL));
    m.insert("wait".to_string(), native(off::TASK_WAIT));
    m
}

/// Build a Task host object for `id` (returns `Null` when the task is unknown).
pub fn task_object(id: u64) -> Value {
    let mgr = TaskManager::global();
    let Some(meta) = mgr.meta(id) else {
        return Value::Null;
    };
    let mut map = task_method_map();
    map.insert(
        web_host::HOST_MARKER.to_string(),
        Value::String(TASK_HOST.to_string()),
    );
    map.insert(web_host::HOST_ID.to_string(), Value::Number(id as f64));
    map.insert("id".to_string(), Value::Number(id as f64));
    map.insert(
        "complexity".to_string(),
        Value::Number(meta.complexity.value() as f64),
    );
    map.insert(
        "category".to_string(),
        Value::String(meta.complexity.category().as_str().to_string()),
    );
    map.insert(
        "class".to_string(),
        Value::String(meta.class().as_str().to_string()),
    );
    map.insert(
        "priority".to_string(),
        Value::Number(meta.priority.value() as f64),
    );
    map.insert(
        "workload".to_string(),
        Value::String(meta.workload.as_str().to_string()),
    );
    if let Some(name) = &meta.name {
        map.insert("name".to_string(), Value::String(name.clone()));
    }
    Value::legacy_object(map)
}

fn value_as_f64(v: &Value) -> Option<f64> {
    v.as_finite_f64()
}

fn value_as_u64(v: &Value) -> Option<u64> {
    let n = value_as_f64(v)?;
    if n >= 0.0 && n.fract() == 0.0 && n <= u64::MAX as f64 {
        Some(n as u64)
    } else {
        None
    }
}

fn task_id_from_value(v: &Value) -> Option<u64> {
    if let Value::Object(rc) = v {
        let obj = rc.borrow();
        let is_task = matches!(
            obj.str_key_get(web_host::HOST_MARKER),
            Some(Value::String(s)) if s == TASK_HOST
        );
        if is_task {
            if let Some(idv) = obj
                .str_key_get(web_host::HOST_ID)
                .or_else(|| obj.str_key_get("id"))
            {
                return value_as_u64(idv);
            }
        }
        // Plain numeric id stored in a dict is not a task id.
        if obj.str_key_contains(MANAGER_MARKER_KEY) {
            return None;
        }
    }
    value_as_u64(v)
}

/// Drop a leading `task.manager` namespace receiver when present.
fn strip_manager_receiver(args: &[Value]) -> &[Value] {
    if let Some(Value::Object(rc)) = args.first() {
        if rc.borrow().str_key_contains(MANAGER_MARKER_KEY) {
            return &args[1..];
        }
    }
    args
}

fn is_callable(v: &Value) -> bool {
    matches!(
        v,
        Value::Function(_) | Value::ModuleFunction { .. } | Value::NativeFunction(_)
    )
}

fn raise(msg: impl Into<String>) -> Value {
    let msg = msg.into();
    let full = if msg.starts_with("RuntimeError:")
        || msg.starts_with("TypeError:")
        || msg.starts_with("ValueError:")
    {
        msg
    } else {
        format!("RuntimeError: {}", msg)
    };
    set_native_error(full);
    Value::Null
}

fn with_vm<R>(f: impl FnOnce(&Vm) -> R) -> Option<R> {
    let ptr = crate::vm::vm::current_vm_ptr()?;
    // SAFETY: native functions execute on the VM owner thread while the VM context
    // pointer is set, so the shared borrow is valid for this call.
    Some(unsafe { f(&*ptr) })
}

#[derive(Debug, Clone, Default)]
struct ParsedOptions {
    priority: Option<u8>,
    complexity: Option<Complexity>,
    timeout_ms: Option<u64>,
    timeout: Option<u64>,
    name: Option<String>,
    workload: Option<Workload>,
    args: Option<Vec<Value>>,
}

impl ParsedOptions {
    fn effective_timeout(&self) -> Option<u64> {
        self.timeout_ms.or(self.timeout)
    }

    fn merge_from(&mut self, other: &ParsedOptions) {
        if other.priority.is_some() {
            self.priority = other.priority;
        }
        if other.complexity.is_some() {
            self.complexity = other.complexity;
        }
        if other.timeout_ms.is_some() {
            self.timeout_ms = other.timeout_ms;
        }
        if other.timeout.is_some() {
            self.timeout = other.timeout;
        }
        if other.name.is_some() {
            self.name = other.name.clone();
        }
        if other.workload.is_some() {
            self.workload = other.workload;
        }
        if other.args.is_some() {
            self.args = other.args.clone();
        }
    }
}

fn parse_workload(v: &Value) -> Result<Workload, String> {
    match v {
        Value::String(s) => match s.to_ascii_lowercase().as_str() {
            "io" => Ok(Workload::Io),
            "compute" | "cpu" => Ok(Workload::Compute),
            "gpu" => Ok(Workload::Gpu),
            "general" | "auto" => Ok(Workload::General),
            other => Err(format!(
                "invalid workload '{}' (expected io, compute, gpu, or general)",
                other
            )),
        },
        Value::Null => Ok(Workload::General),
        _ => Err("workload must be a string".to_string()),
    }
}

fn parse_options_object(v: &Value, opts: &mut ParsedOptions) -> Result<(), String> {
    let Value::Object(rc) = v else {
        return Ok(());
    };
    let entries = rc.borrow().str_key_entries_cloned();
    for (k, val) in entries {
        match k.as_str() {
            "priority" if !matches!(val, Value::Null) => {
                let n =
                    value_as_f64(&val).ok_or_else(|| "priority must be a number".to_string())?;
                if !n.is_finite() {
                    return Err("priority must be finite".to_string());
                }
                opts.priority = Some(n.round().clamp(1.0, 255.0) as u8);
            }
            "complexity" if !matches!(val, Value::Null) => {
                let n =
                    value_as_f64(&val).ok_or_else(|| "complexity must be a number".to_string())?;
                opts.complexity = Some(Complexity::from_f64(n));
            }
            "timeout_ms" if !matches!(val, Value::Null) => {
                opts.timeout_ms = Some(
                    value_as_u64(&val)
                        .ok_or_else(|| "timeout_ms must be a non-negative integer".to_string())?,
                );
            }
            "timeout" if !matches!(val, Value::Null) => {
                opts.timeout = Some(
                    value_as_u64(&val)
                        .ok_or_else(|| "timeout must be a non-negative integer".to_string())?,
                );
            }
            "name" if !matches!(val, Value::Null) => match val {
                Value::String(s) => opts.name = Some(s),
                _ => return Err("name must be a string".to_string()),
            },
            "workload" if !matches!(val, Value::Null) => {
                opts.workload = Some(parse_workload(&val)?);
            }
            "args" if !matches!(val, Value::Null) => {
                opts.args = Some(value_to_arg_vec(&val)?);
            }
            "fn" | "callable" | "function" => {}
            _ => {}
        }
    }
    Ok(())
}

fn value_to_arg_vec(v: &Value) -> Result<Vec<Value>, String> {
    match v {
        Value::Array(rc) => Ok(rc.borrow().clone()),
        Value::Tuple(rc) => Ok(rc.borrow().clone()),
        Value::Null => Ok(Vec::new()),
        _ => Err("args must be an array".to_string()),
    }
}

fn parse_slots(rest: &[Value], first_is_args: bool) -> Result<ParsedOptions, String> {
    let mut opts = ParsedOptions::default();
    // Canonical positions after callable/callables:
    // 0 args, 1 priority, 2 complexity, 3 timeout_ms, 4 timeout, 5 name, 6 workload.
    let slot = |idx: usize| rest.get(idx);
    if first_is_args {
        if let Some(v) = slot(0) {
            match v {
                Value::Null => {}
                Value::Array(_) | Value::Tuple(_) => opts.args = Some(value_to_arg_vec(v)?),
                Value::Object(_) => parse_options_object(v, &mut opts)?,
                _ => return Err("args must be an array".to_string()),
            }
        }
    }
    if let Some(v) = slot(1) {
        if !matches!(v, Value::Null) {
            let n = value_as_f64(v).ok_or_else(|| "priority must be a number".to_string())?;
            if !n.is_finite() {
                return Err("priority must be finite".to_string());
            }
            opts.priority = Some(n.round().clamp(1.0, 255.0) as u8);
        }
    }
    if let Some(v) = slot(2) {
        if !matches!(v, Value::Null) {
            let n = value_as_f64(v).ok_or_else(|| "complexity must be a number".to_string())?;
            opts.complexity = Some(Complexity::from_f64(n));
        }
    }
    if let Some(v) = slot(3) {
        if !matches!(v, Value::Null) {
            opts.timeout_ms = Some(
                value_as_u64(v)
                    .ok_or_else(|| "timeout_ms must be a non-negative integer".to_string())?,
            );
        }
    }
    if let Some(v) = slot(4) {
        if !matches!(v, Value::Null) {
            opts.timeout = Some(
                value_as_u64(v)
                    .ok_or_else(|| "timeout must be a non-negative integer".to_string())?,
            );
        }
    }
    if let Some(v) = slot(5) {
        if !matches!(v, Value::Null) {
            match v {
                Value::String(s) => opts.name = Some(s.clone()),
                _ => return Err("name must be a string".to_string()),
            }
        }
    }
    if let Some(v) = slot(6) {
        if !matches!(v, Value::Null) {
            opts.workload = Some(parse_workload(v)?);
        }
    }
    // Allow a trailing options object in any later position.
    for v in rest.iter().skip(7) {
        if matches!(v, Value::Object(_)) {
            parse_options_object(v, &mut opts)?;
        }
    }
    Ok(opts)
}

fn callable_name_and_complexity(
    callable: &Value,
    call_args: &[Value],
    explicit: Option<Complexity>,
) -> (Option<String>, Complexity) {
    let mut name = None;
    let mut annotated = None;
    let mut native_meta = None;
    let info = with_vm(|vm| match callable {
        Value::Function(idx) => {
            if let Some(func) = vm.get_functions().get(*idx) {
                name = Some(func.name.clone());
                if let Some(ann) = func.complexity.as_ref() {
                    let mut eval_args = call_args.to_vec();
                    for i in eval_args.len()..func.param_names.len() {
                        if let Some(Some(def)) = func.default_values.get(i) {
                            eval_args.push(def.clone());
                        } else {
                            break;
                        }
                    }
                    annotated = Some(evaluate_complexity(
                        Some(ann),
                        &func.param_names,
                        &eval_args,
                    ));
                }
            }
        }
        Value::ModuleFunction {
            module_uid,
            local_index,
        } => {
            if let Some(idx) = vm.get_module_function_index(*module_uid, *local_index) {
                if let Some(func) = vm.get_functions().get(idx) {
                    name = Some(func.name.clone());
                    if let Some(ann) = func.complexity.as_ref() {
                        let mut eval_args = call_args.to_vec();
                        for i in eval_args.len()..func.param_names.len() {
                            if let Some(Some(def)) = func.default_values.get(i) {
                                eval_args.push(def.clone());
                            } else {
                                break;
                            }
                        }
                        annotated = Some(evaluate_complexity(
                            Some(ann),
                            &func.param_names,
                            &eval_args,
                        ));
                    }
                }
            }
        }
        Value::NativeFunction(idx) => {
            if let Some(c) = native_complexity(*idx) {
                native_meta = Some(c);
            } else if let Some(export) = vm.abi_export_name_for_native_index(*idx) {
                native_meta = native_complexity_by_name(export);
            } else if *idx <= crate::vm::native_indices::builtin::ARRAY_REMOVE {
                let n = crate::vm::native_indices::builtin_native_name(*idx);
                native_meta = native_complexity_by_name(n);
            }
        }
        _ => {}
    });
    let _ = info;
    let complexity = if let Some(c) = explicit {
        c
    } else if let Some(c) = annotated {
        c
    } else if let Some(c) = native_meta {
        c
    } else {
        Complexity::new(DEFAULT_COMPLEXITY)
    };
    (name, complexity)
}

fn build_task_options(callable: &Value, args: &[Value], opts: &ParsedOptions) -> TaskOptions {
    let mgr = TaskManager::global();
    let cfg = mgr.config();
    let (auto_name, complexity) = callable_name_and_complexity(callable, args, opts.complexity);
    let priority = Priority::new(
        opts.priority.unwrap_or(Priority::DEFAULT.value()),
        cfg.priority_levels.max(1),
    );
    let workload = opts.workload.unwrap_or(Workload::General);
    let name = opts
        .name
        .clone()
        .or(auto_name)
        .unwrap_or_else(|| "task".to_string());
    TaskOptions {
        name: Some(name),
        complexity,
        priority,
        workload,
        timeout_ms: opts.effective_timeout(),
    }
}

fn submit_one(
    vm_id: u64,
    callable: Value,
    args: Vec<Value>,
    opts: &ParsedOptions,
) -> Result<Value, String> {
    if !is_callable(&callable) {
        return Err("task.manager.submit: first argument must be callable".to_string());
    }
    let task_opts = build_task_options(&callable, &args, opts);
    let timeout_ms = task_opts.timeout_ms;
    let mgr = TaskManager::global();
    let task = mgr
        .register_external_task(task_opts, timeout_ms)
        .map_err(|e| e.to_string())?;
    let id = task.id();
    vm_bridge::enqueue(vm_id, task, callable, args);
    Ok(task_object(id))
}

/// `manager.submit(callable, args=[], priority=..., complexity=..., timeout_ms=..., name=..., workload=...)`
pub fn native_manager_submit(args: &[Value]) -> Value {
    let args = strip_manager_receiver(args);
    let Some(callable) = args.first() else {
        return raise("RuntimeError: task.manager.submit: missing callable");
    };
    if matches!(callable, Value::Null) {
        return raise("RuntimeError: task.manager.submit: missing callable");
    }
    let opts = match parse_slots(&args[1..], true) {
        Ok(o) => o,
        Err(e) => return raise(format!("RuntimeError: task.manager.submit: {}", e)),
    };
    let call_args = opts.args.clone().unwrap_or_default();
    let Some(vm_id) = vm_bridge::current_vm_task_id() else {
        return raise("RuntimeError: task.manager.submit: VM context is not available");
    };
    match submit_one(vm_id, callable.clone(), call_args, &opts) {
        Ok(v) => v,
        Err(e) => raise(format!("RuntimeError: {}", e)),
    }
}

fn submit_many_entries(
    value: &Value,
) -> Result<Vec<(Value, Option<Vec<Value>>, ParsedOptions)>, String> {
    let items = match value {
        Value::Array(rc) => rc.borrow().clone(),
        Value::Tuple(rc) => rc.borrow().clone(),
        _ => return Err("first argument must be an array of callables".to_string()),
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        if is_callable(&item) {
            out.push((item, None, ParsedOptions::default()));
            continue;
        }
        if let Value::Object(rc) = &item {
            let entries = rc.borrow().str_key_entries_cloned();
            let mut callable = None;
            let mut item_opts = ParsedOptions::default();
            let mut item_args = None;
            for (k, v) in entries {
                match k.as_str() {
                    "fn" | "callable" | "function" => callable = Some(v),
                    "args" => {
                        if !matches!(v, Value::Null) {
                            item_args = Some(value_to_arg_vec(&v)?);
                        }
                    }
                    _ => {
                        let mut tmp = ParsedOptions::default();
                        let mut map = HashMap::new();
                        map.insert(k, v);
                        parse_options_object(&Value::legacy_object(map), &mut tmp)?;
                        item_opts.merge_from(&tmp);
                    }
                }
            }
            if let Some(c) = callable {
                if is_callable(&c) {
                    out.push((c, item_args, item_opts));
                    continue;
                }
            }
        }
        return Err(
            "every submit_many item must be callable or an object with fn/callable".to_string(),
        );
    }
    Ok(out)
}

/// `manager.submit_many(callables, ...) -> [Task, ...]`
pub fn native_manager_submit_many(args: &[Value]) -> Value {
    let args = strip_manager_receiver(args);
    let Some(items_val) = args.first() else {
        return raise("RuntimeError: task.manager.submit_many: missing callables array");
    };
    if matches!(items_val, Value::Null) {
        return raise("RuntimeError: task.manager.submit_many: missing callables array");
    }
    let base_opts = match parse_slots(&args[1..], true) {
        Ok(o) => o,
        Err(e) => return raise(format!("RuntimeError: task.manager.submit_many: {}", e)),
    };
    let entries = match submit_many_entries(items_val) {
        Ok(v) => v,
        Err(e) => return raise(format!("RuntimeError: task.manager.submit_many: {}", e)),
    };
    let Some(vm_id) = vm_bridge::current_vm_task_id() else {
        return raise("RuntimeError: task.manager.submit_many: VM context is not available");
    };
    let base_args = base_opts.args.clone().unwrap_or_default();
    let mut tasks: Vec<Value> = Vec::with_capacity(entries.len());
    let mut created_ids: Vec<u64> = Vec::with_capacity(entries.len());
    for (callable, item_args, item_opts) in entries {
        let mut opts = base_opts.clone();
        if item_opts.priority.is_some()
            || item_opts.complexity.is_some()
            || item_opts.timeout_ms.is_some()
            || item_opts.timeout.is_some()
            || item_opts.name.is_some()
            || item_opts.workload.is_some()
            || item_opts.args.is_some()
        {
            opts.merge_from(&item_opts);
        }
        let call_args = item_args
            .or_else(|| opts.args.clone())
            .unwrap_or_else(|| base_args.clone());
        match submit_one(vm_id, callable, call_args, &opts) {
            Ok(task_val) => {
                if let Some(id) = task_id_from_value(&task_val) {
                    created_ids.push(id);
                }
                tasks.push(task_val);
            }
            Err(e) => {
                // Roll back tasks created earlier in this batch.
                let mgr = TaskManager::global();
                for id in created_ids {
                    mgr.cancel(id);
                    vm_bridge::drop_pending(vm_id, id);
                }
                return raise(format!("RuntimeError: task.manager.submit_many: {}", e));
            }
        }
    }
    Value::Array(std::rc::Rc::new(std::cell::RefCell::new(tasks)))
}

fn arg_to_task_id(args: &[Value]) -> Option<u64> {
    args.first().and_then(task_id_from_value)
}

/// `manager.get(task_or_id) -> Task | null`
pub fn native_manager_get(args: &[Value]) -> Value {
    let args = strip_manager_receiver(args);
    let Some(id) = arg_to_task_id(args) else {
        return Value::Null;
    };
    task_object(id)
}

/// `manager.cancel(task_or_id) -> bool`
pub fn native_manager_cancel(args: &[Value]) -> Value {
    let args = strip_manager_receiver(args);
    let Some(id) = arg_to_task_id(args) else {
        return Value::Bool(false);
    };
    let ok = TaskManager::global().cancel(id);
    if ok {
        if let Some(vm_id) = vm_bridge::current_vm_task_id() {
            vm_bridge::drop_pending(vm_id, id);
        }
    }
    Value::Bool(ok)
}

/// `manager.status(task_or_id) -> string | null`
pub fn native_manager_status(args: &[Value]) -> Value {
    let args = strip_manager_receiver(args);
    let Some(id) = arg_to_task_id(args) else {
        return Value::Null;
    };
    match TaskManager::global().status(id) {
        Some(s) => Value::String(s.as_str().to_string()),
        None => Value::Null,
    }
}

/// `manager.wait(task_or_id, timeout_ms=None) -> Task | null`
pub fn native_manager_wait(args: &[Value]) -> Value {
    let args = strip_manager_receiver(args);
    let Some(id) = arg_to_task_id(args) else {
        return Value::Null;
    };
    let timeout_ms = args
        .get(1)
        .filter(|v| !matches!(v, Value::Null))
        .and_then(value_as_u64);
    let _ = vm_bridge::wait_current_vm(id, timeout_ms);
    task_object(id)
}

fn push_num(map: &mut HashMap<String, Value>, key: &str, v: u64) {
    map.insert(key.to_string(), Value::Number(v as f64));
}

fn push_float(map: &mut HashMap<String, Value>, key: &str, v: f64) {
    map.insert(key.to_string(), Value::Number(v));
}

/// `manager.stats() -> dict`
pub fn native_manager_stats(args: &[Value]) -> Value {
    let _ = strip_manager_receiver(args);
    let mgr = TaskManager::global();
    let s = mgr.stats();
    let mut map = HashMap::new();
    push_num(&mut map, "submitted", s.submitted);
    push_num(&mut map, "completed", s.completed);
    push_num(&mut map, "failed", s.failed);
    push_num(&mut map, "cancelled", s.cancelled);
    push_num(&mut map, "rejected", s.rejected);
    push_num(&mut map, "timed_out", s.timed_out);
    push_num(&mut map, "active", s.active);
    push_num(&mut map, "peak_active", s.peak_active);
    push_num(&mut map, "queued", s.queued);
    push_num(&mut map, "queue_capacity", s.queue_capacity);
    push_num(&mut map, "max_concurrent_tasks", s.max_concurrent_tasks);
    push_num(&mut map, "io_workers", s.io_workers);
    push_num(&mut map, "compute_workers", s.compute_workers);
    push_float(&mut map, "avg_queue_wait_ms", s.avg_queue_wait_ms);
    push_float(&mut map, "max_queue_wait_ms", s.max_queue_wait_ms);
    push_float(&mut map, "avg_execution_ms", s.avg_execution_ms);
    push_float(&mut map, "max_execution_ms", s.max_execution_ms);
    push_float(&mut map, "total_queue_wait_ms", s.total_queue_wait_ms);
    push_float(&mut map, "total_execution_ms", s.total_execution_ms);
    push_num(&mut map, "io_dispatched", s.io_dispatched);
    push_num(&mut map, "compute_dispatched", s.compute_dispatched);
    let vm_pending = vm_bridge::current_vm_task_id()
        .map(vm_bridge::pending_len)
        .unwrap_or(0);
    push_num(&mut map, "vm_pending", vm_pending as u64);
    Value::legacy_object(map)
}

fn task_receiver(args: &[Value]) -> Option<(u64, Value)> {
    let recv = args.first()?.clone();
    let id = task_id_from_value(&recv)?;
    Some((id, recv))
}

/// `Task.status() -> string`
pub fn native_task_status(args: &[Value]) -> Value {
    let Some((id, _)) = task_receiver(args) else {
        return Value::String("not_found".to_string());
    };
    match TaskManager::global().status(id) {
        Some(s) => Value::String(s.as_str().to_string()),
        None => Value::String("not_found".to_string()),
    }
}

/// `Task.result(timeout_ms=None) -> value` (single consumption).
pub fn native_task_result(args: &[Value]) -> Value {
    let Some((id, _)) = task_receiver(args) else {
        return raise("RuntimeError: invalid task object");
    };
    let timeout_ms = args
        .get(1)
        .filter(|v| !matches!(v, Value::Null))
        .and_then(value_as_u64);
    let _ = vm_bridge::wait_current_vm(id, timeout_ms);
    let mgr = TaskManager::global();
    match mgr.status(id) {
        Some(s) if s.is_terminal() => {}
        Some(s) => {
            return raise(format!(
                "RuntimeError: task {} is not finished (status: {})",
                id,
                s.as_str()
            ));
        }
        None => return raise(format!("RuntimeError: task {} not found", id)),
    }
    let Some(vm_id) = vm_bridge::current_vm_task_id() else {
        return raise("RuntimeError: task result requires VM context");
    };
    match vm_bridge::take_result(vm_id, id) {
        Ok(v) => v,
        Err(e) => raise(format!("RuntimeError: {}", e)),
    }
}

/// `Task.error() -> string | null`
pub fn native_task_error(args: &[Value]) -> Value {
    let Some((id, _)) = task_receiver(args) else {
        return Value::Null;
    };
    match TaskManager::global().error(id) {
        Some(e) => Value::String(e.to_string()),
        None => Value::Null,
    }
}

/// `Task.cancel() -> bool`
pub fn native_task_cancel(args: &[Value]) -> Value {
    let Some((id, _)) = task_receiver(args) else {
        return Value::Bool(false);
    };
    let ok = TaskManager::global().cancel(id);
    if ok {
        if let Some(vm_id) = vm_bridge::current_vm_task_id() {
            vm_bridge::drop_pending(vm_id, id);
        }
    }
    Value::Bool(ok)
}

/// `Task.wait(timeout_ms=None) -> Task`
pub fn native_task_wait(args: &[Value]) -> Value {
    let Some((id, recv)) = task_receiver(args) else {
        return Value::Null;
    };
    let timeout_ms = args
        .get(1)
        .filter(|v| !matches!(v, Value::Null))
        .and_then(value_as_u64);
    let _ = vm_bridge::wait_current_vm(id, timeout_ms);
    recv
}
