//! Compiles method calls: special cases (clone, suffixes, joins, DB receivers) and generic dispatch.

use crate::bytecode::OpCode;
use crate::common::error::LangError;
use crate::common::value::{ObjectKind, Value};
use crate::compiler::args;
use crate::compiler::builtin_methods::{self, ReceiverFamily, ZeroArgDispatch};
use crate::compiler::context::CompilationContext;
use crate::compiler::expr;
use crate::compiler::variable::VariableResolver;

/// Compile-time filter for [`OpCode::SetAddIntegral`] / [`OpCode::SetDiscardIntegral`].
/// Non-integral keys fall back at runtime to hash-based mutation (see `set_mut_material_from_stack`).
fn set_method_key_may_be_integral(key_expr: &Expr) -> bool {
    match key_expr {
        Expr::Literal {
            value: Value::Number(n),
            ..
        } => n.fract() == 0.0,
        Expr::Literal {
            value: Value::Int(_),
            ..
        } => true,
        Expr::Variable { .. } => true,
        _ => false,
    }
}

fn is_grid_module(receiver: Option<&Expr>) -> bool {
    matches!(receiver, Some(Expr::Variable { name, .. }) if name == "grid")
}

fn expr_var_name(expr: &Expr) -> Option<&str> {
    if let Expr::Variable { name, .. } = expr {
        Some(name.as_str())
    } else {
        None
    }
}

fn try_emit_grid_module_opcode(
    ctx: &mut CompilationContext,
    method: &str,
    args: &[Arg],
    line: usize,
) -> bool {
    let slot2 = |a0: &Expr, a1: &Expr| {
        let b = expr_var_name(a0)?;
        let i = expr_var_name(a1)?;
        let bs = ctx.scope.resolve_local(b)?;
        let is = ctx.scope.resolve_local(i)?;
        Some((bs, is))
    };
    let slot3 = |a0: &Expr, a1: &Expr, a2: &Expr| {
        let b = expr_var_name(a0)?;
        let i = expr_var_name(a1)?;
        let v = expr_var_name(a2)?;
        let bs = ctx.scope.resolve_local(b)?;
        let is = ctx.scope.resolve_local(i)?;
        let vs = ctx.scope.resolve_local(v)?;
        Some((bs, is, vs))
    };
    match (method, args) {
        ("get_i32", [Arg::Positional(a0), Arg::Positional(a1)]) => {
            if let Some((bs, is)) = slot2(a0, a1) {
                ctx.chunk.write_with_line(OpCode::GridGetI32(bs, is), line);
                return true;
            }
        }
        ("set_i32", [Arg::Positional(a0), Arg::Positional(a1), Arg::Positional(a2)]) => {
            if let Some((bs, is, vs)) = slot3(a0, a1, a2) {
                ctx.chunk
                    .write_with_line(OpCode::GridSetI32(bs, is, vs), line);
                return true;
            }
        }
        ("get_u8", [Arg::Positional(a0), Arg::Positional(a1)]) => {
            if let Some((bs, is)) = slot2(a0, a1) {
                ctx.chunk.write_with_line(OpCode::GridGetU8(bs, is), line);
                return true;
            }
        }
        ("set_u8", [Arg::Positional(a0), Arg::Positional(a1), Arg::Positional(a2)]) => {
            if let Some((bs, is, vs)) = slot3(a0, a1, a2) {
                ctx.chunk
                    .write_with_line(OpCode::GridSetU8(bs, is, vs), line);
                return true;
            }
        }
        ("test_blocked", [Arg::Positional(a0), Arg::Positional(a1)]) => {
            if let Some((bs, is)) = slot2(a0, a1) {
                ctx.chunk
                    .write_with_line(OpCode::GridTestBlocked(bs, is), line);
                return true;
            }
        }
        ("heap_push", [Arg::Positional(a0), Arg::Positional(a1), Arg::Positional(a2)]) => {
            if let Some((hs, ns, fs)) = slot3(a0, a1, a2) {
                ctx.chunk
                    .write_with_line(OpCode::GridHeapPush(hs, ns, fs), line);
                return true;
            }
        }
        ("heap_len", [Arg::Positional(a0)]) => {
            if let Some(h) = expr_var_name(a0) {
                if let Some(hs) = ctx.scope.resolve_local(h) {
                    ctx.chunk.write_with_line(OpCode::GridHeapLen(hs), line);
                    return true;
                }
            }
        }
        _ => {}
    }
    false
}
use crate::debug_println;
use crate::parser::ast::{Arg, Expr};
use crate::vm::native_call_registry::NativeCallParamRegistry;

/// Receiver is syntactically a plain `{...}` dict literal (bucket map), not an instance/custom object.
fn expr_is_definitely_plain_dict_literal(e: &Expr) -> bool {
    match e {
        Expr::ObjectLiteral { .. } => true,
        Expr::Literal {
            value: Value::Object(rc),
            ..
        } => {
            let o = rc.borrow();
            object_kind_lacks_visibility_metadata(&o)
        }
        _ => false,
    }
}

#[inline]
fn object_kind_lacks_visibility_metadata(o: &ObjectKind) -> bool {
    !o.str_key_contains("__class_name")
        && !o.str_key_contains("__private_fields")
        && !o.str_key_contains("__protected_fields")
        && !o.str_key_contains("__private_methods")
        && !o.str_key_contains("__protected_methods")
}

/// Whether `.get()` / `.clear()` may use plain-dict fast opcodes (`ObjectGetIntegral` / `ObjectClear`).
/// Class instances (`map = HashMap()`) must use `GetArrayElement + Call` so user `fn get` runs.
fn should_emit_plain_dict_method_fast_path(
    receiver_ast: Option<&Expr>,
    ctx: &CompilationContext,
) -> bool {
    match receiver_ast {
        Some(Expr::Variable { name, .. }) => !ctx.known_class_instance_vars.contains(name),
        Some(e) if expr_is_definitely_plain_dict_literal(e) => true,
        Some(_) => false,
        None => false,
    }
}

/// `cluster.get("primary")` keeps the DB receiver path (args evaluated before receiver).
/// Plain dict `.get(int_var [, default])` uses `compile_module_method` → `ObjectGetIntegral`.
fn get_method_uses_db_receiver_path(args: &[Arg]) -> bool {
    let first = args.first();
    matches!(
        first,
        Some(Arg::Positional(Expr::Literal {
            value: Value::String(_),
            ..
        })) | Some(Arg::Named {
            value: Expr::Literal {
                value: Value::String(_),
                ..
            },
            ..
        })
    )
}

/// Compiles one call argument expression to the stack (`positional`, named value, or unpack).
#[inline]
fn compile_call_arg(ctx: &mut CompilationContext, arg: &Arg) -> Result<(), LangError> {
    match arg {
        Arg::Positional(expr) => expr::compile_expr(ctx, expr),
        Arg::Named { value, .. } => expr::compile_expr(ctx, value),
        Arg::UnpackObject(expr) | Arg::UnpackArray(expr) => expr::compile_expr(ctx, expr),
    }
}

pub fn compile_method_call(ctx: &mut CompilationContext, expr: &Expr) -> Result<(), LangError> {
    if let Expr::MethodCall {
        object,
        method,
        args: call_args,
        line,
    } = expr
    {
        *ctx.current_line = *line;

        if method.starts_with('@') {
            return Err(LangError::ParseError {
                message: format!(
                    "Special methods cannot be called directly (got `.{}()`); they are invoked by operators and builtins",
                    method
                ),
                line: *line,
                file: ctx.source_name.map(|s| s.to_string()),
            });
        }

        // Специальная обработка для метода clone()
        if method == "clone" {
            expr::compile_expr(ctx, object)?;
            return compile_clone_method(ctx, call_args, *line);
        }

        // Специальная обработка для метода suffixes
        if method == "suffixes" {
            expr::compile_expr(ctx, object)?;
            return compile_suffixes_method(ctx, call_args, *line);
        }

        // Специальная обработка для JOIN методов
        if matches!(
            method.as_str(),
            "inner_join"
                | "left_join"
                | "right_join"
                | "full_join"
                | "cross_join"
                | "semi_join"
                | "anti_join"
                | "zip_join"
                | "asof_join"
                | "apply_join"
                | "join_on"
        ) {
            expr::compile_expr(ctx, object)?;
            return compile_join_method(ctx, method, call_args, *line);
        }

        // NOTE: We intentionally do NOT use the direct Constant+Call path for class methods.
        // Private and protected methods must go through GetArrayElement so the VM can enforce
        // visibility (__private_methods, __protected_methods) at runtime. The direct path would
        // bypass that check. So we always use compile_generic_method -> compile_module_method for
        // instance method calls.
        //
        // Для методов engine/cluster (run, execute, query, ...) сначала компилируем аргументы в временные слоты,
        // затем receiver, чтобы StoreLocal(receiver) не перезаписывал слот переменной-аргумента (например create_all).
        let is_db_receiver = matches!(
            method.as_str(),
            "names"
                | "connect"
                | "execute"
                | "query"
                | "run"
                | "schemas"
                | "tables"
                | "views"
                | "columns"
                | "indexes"
                | "primary_key"
                | "foreign_keys"
                | "inspect"
                | "table"
        ) || (method == "get" && get_method_uses_db_receiver_path(call_args))
            || (method == "add"
                && (call_args.len() >= 2 || get_method_uses_db_receiver_path(call_args)));
        if is_db_receiver {
            let mut arg_slots = Vec::with_capacity(call_args.len());
            for (i, arg) in call_args.iter().enumerate() {
                compile_call_arg(ctx, arg)?;
                let slot = ctx.scope.declare_local(&format!("__arg_{}", i));
                ctx.chunk.write_with_line(OpCode::StoreLocal(slot), *line);
                arg_slots.push(slot);
            }
            expr::compile_expr(ctx, object)?;
            let temp_object_slot = ctx.scope.begin_method_object_temp();
            ctx.chunk
                .write_with_line(OpCode::StoreLocalKeepView(temp_object_slot), *line);
            let result = compile_db_receiver_method_with_arg_slots(
                ctx,
                method,
                &arg_slots,
                temp_object_slot,
                *line,
            );
            ctx.scope.release_method_object_temp();
            result
        } else {
            // Общий случай: компилируем объект и вызываем compile_generic_method
            debug_println!("[DEBUG compile_method_call] Метод '{}' не распознан как метод класса, используем compile_generic_method", method);
            expr::compile_expr(ctx, object)?;
            compile_generic_method(ctx, object, method, call_args, *line)
        }
    } else {
        Err(LangError::ParseError {
            message: "Expected MethodCall expression".to_string(),
            line: expr.line(),
            file: None,
        })
    }
}

fn compile_clone_method(
    ctx: &mut CompilationContext,
    args: &[Arg],
    line: usize,
) -> Result<(), LangError> {
    // Для clone() не нужны аргументы
    if !args.is_empty() {
        return Err(LangError::ParseError {
            message: "clone() method takes no arguments".to_string(),
            line,
            file: None,
        });
    }
    // Используем специальный opcode для клонирования
    ctx.chunk.write_with_line(OpCode::Clone, line);
    Ok(())
}

fn compile_suffixes_method(
    ctx: &mut CompilationContext,
    args: &[Arg],
    line: usize,
) -> Result<(), LangError> {
    // Метод suffixes для применения суффиксов к колонкам таблицы
    // Проверяем количество аргументов (должно быть 2)
    if args.len() != 2 {
        return Err(LangError::ParseError {
            message: format!(
                "suffixes() method expects 2 arguments (left_suffix, right_suffix), got {}",
                args.len()
            ),
            line,
            file: None,
        });
    }

    // Table is already on the stack; stack layout before Call: table, left_suffix, right_suffix, native_fn.
    let temp_object_slot = ctx.scope.begin_method_object_temp();
    ctx.chunk
        .write_with_line(OpCode::StoreLocalKeepView(temp_object_slot), line);

    let Some(&function_index) = ctx.scope.globals.get("table_suffixes") else {
        ctx.scope.release_method_object_temp();
        return Err(LangError::ParseError {
            message: "Function 'table_suffixes' not found".to_string(),
            line,
            file: None,
        });
    };

    ctx.chunk
        .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
    for arg in args {
        compile_call_arg(ctx, arg)?;
    }
    ctx.chunk
        .write_with_line(OpCode::LoadGlobal(function_index), line);
    ctx.chunk.write_with_line(OpCode::Call(3), line);
    ctx.scope.release_method_object_temp();
    Ok(())
}

fn compile_join_method(
    ctx: &mut CompilationContext,
    method: &str,
    args: &[Arg],
    line: usize,
) -> Result<(), LangError> {
    let Some(&function_index) = ctx.scope.globals.get(method) else {
        return Err(LangError::ParseError {
            message: format!("Function '{}' not found", method),
            line,
            file: None,
        });
    };

    let temp_object_slot = ctx.scope.begin_method_object_temp();
    ctx.chunk
        .write_with_line(OpCode::StoreLocalKeepView(temp_object_slot), line);

    ctx.chunk
        .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
    for arg in args {
        compile_call_arg(ctx, arg)?;
    }
    ctx.chunk
        .write_with_line(OpCode::LoadGlobal(function_index), line);
    ctx.chunk
        .write_with_line(OpCode::Call(args.len() + 1), line);
    ctx.scope.release_method_object_temp();
    Ok(())
}

/// Named arg matches the plugin export's param list (from preloaded `native_call_descriptor`).
fn is_kwarg_name_for_export(ctx: &CompilationContext, export_key: &str, name: &str) -> bool {
    ctx.native_call_param_registry
        .and_then(|r| r.get(export_key))
        .map(|params| params.iter().any(|p| p == name))
        .unwrap_or(false)
}

/// Several exports may share a method name (e.g. dataset vs fold `split`): prefer the one whose
/// params include a named argument of this call, else the first registered.
fn pick_export_for_method<'r>(
    reg: &'r NativeCallParamRegistry,
    method: &str,
    args: &[Arg],
) -> Option<&'r str> {
    let exports = reg.exports_for_method(method);
    exports
        .iter()
        .find(|key| {
            let params = reg.get(key).unwrap_or(&[]);
            args.iter()
                .any(|a| matches!(a, Arg::Named { name, .. } if params.iter().any(|p| p == name)))
        })
        .or_else(|| exports.first())
        .map(|s| s.as_str())
}

/// Heuristic: plugin/module method path vs builtin (e.g. `String.split` vs `dataset.split`) when the
/// plugin registered `__method__` → export_key for this method name.
fn ambiguous_plugin_method_use_module_path(
    ctx: &CompilationContext,
    args: &[Arg],
    export_key: &str,
) -> bool {
    if args.is_empty() {
        return true;
    }
    if args.len() >= 2 {
        return true;
    }
    if args.iter().any(|a| {
        matches!(a, Arg::Named { name, .. } if is_kwarg_name_for_export(ctx, export_key, name.as_str()))
    }) {
        return true;
    }
    if let Arg::Positional(expr) = &args[0] {
        return matches!(
            expr,
            Expr::Literal {
                value: Value::Number(_),
                ..
            }
        );
    }
    false
}

fn compile_generic_method(
    ctx: &mut CompilationContext,
    object: &Expr,
    method: &str,
    args: &[Arg],
    line: usize,
) -> Result<(), LangError> {
    // Сохраняем объект во временную переменную
    let temp_object_slot = ctx.scope.begin_method_object_temp();
    ctx.chunk
        .write_with_line(OpCode::StoreLocalKeepView(temp_object_slot), line);

    // Проверяем, является ли это методом объекта (например, axis.imshow)
    let is_axis_method = matches!(method, "imshow" | "set_title" | "axis");
    let is_string_method = matches!(
        method,
        "lower"
            | "upper"
            | "isupper"
            | "islower"
            | "trim"
            | "join"
            | "contains"
            | "split"
            | "replace"
            | "capitalize"
    );

    let result = if is_axis_method {
        compile_axis_method(ctx, method, args, temp_object_slot, line)
    } else if let Some(reg) = ctx.native_call_param_registry {
        if let Some(export_key) = pick_export_for_method(reg, method, args) {
            if ambiguous_plugin_method_use_module_path(ctx, args, export_key) {
                let param_owned = reg.get(export_key).map(|s| s.to_vec());
                let param_refs: Vec<&str> = param_owned
                    .as_ref()
                    .map(|v| v.iter().map(|s| s.as_str()).collect())
                    .unwrap_or_default();
                let override_native = if param_refs.is_empty() {
                    None
                } else {
                    Some(param_refs.as_slice())
                };
                compile_module_method(
                    ctx,
                    method,
                    args,
                    temp_object_slot,
                    line,
                    override_native,
                    Some(object),
                )
            } else if is_string_method {
                compile_string_method(ctx, method, args, temp_object_slot, line)
            } else {
                compile_module_method(
                    ctx,
                    method,
                    args,
                    temp_object_slot,
                    line,
                    None,
                    Some(object),
                )
            }
        } else if is_string_method {
            compile_string_method(ctx, method, args, temp_object_slot, line)
        } else {
            compile_module_method(
                ctx,
                method,
                args,
                temp_object_slot,
                line,
                None,
                Some(object),
            )
        }
    } else if is_string_method {
        compile_string_method(ctx, method, args, temp_object_slot, line)
    } else {
        compile_module_method(
            ctx,
            method,
            args,
            temp_object_slot,
            line,
            None,
            Some(object),
        )
    };

    ctx.scope.release_method_object_temp();
    result
}

fn compile_axis_method(
    ctx: &mut CompilationContext,
    method: &str,
    args: &[Arg],
    temp_object_slot: usize,
    line: usize,
) -> Result<(), LangError> {
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
    for arg in args {
        compile_call_arg(ctx, arg)?;
    }

    ctx.chunk
        .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
    let method_name_index = ctx.chunk.add_constant(Value::String(method.to_string()));
    ctx.chunk
        .write_with_line(OpCode::Constant(method_name_index), line);
    ctx.chunk.write_with_line(OpCode::GetArrayElement, line);

    ctx.chunk
        .write_with_line(OpCode::Call(args.len() + 1), line);
    Ok(())
}

/// DB engine/cluster: args were evaluated first into `arg_slots`; rebuild stack as
/// `receiver`, then positional args, then `receiver` again for `GetArrayElement`, then `Call`.
fn compile_db_receiver_method_with_arg_slots(
    ctx: &mut CompilationContext,
    method: &str,
    arg_slots: &[usize],
    temp_object_slot: usize,
    line: usize,
) -> Result<(), LangError> {
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
    for &slot in arg_slots {
        ctx.chunk.write_with_line(OpCode::LoadLocal(slot), line);
    }
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
    let method_name_index = ctx.chunk.add_constant(Value::String(method.to_string()));
    ctx.chunk
        .write_with_line(OpCode::Constant(method_name_index), line);
    ctx.chunk.write_with_line(OpCode::GetArrayElement, line);
    ctx.chunk
        .write_with_line(OpCode::Call(1 + arg_slots.len()), line);
    Ok(())
}

fn compile_string_method(
    ctx: &mut CompilationContext,
    method: &str,
    args: &[Arg],
    temp_object_slot: usize,
    line: usize,
) -> Result<(), LangError> {
    // String methods: native receives (receiver, ...args) except join which expects (array, delim).
    // For "".join(chars): receiver is delim, arg is array; native_join(array, delim).
    // So for join we push arg first then receiver; stack [arg, receiver, fn], Call(2) -> args after reverse = [receiver, arg] -> we need [arg, receiver], so push arg, receiver.
    let n = args.len();
    if method == "join" {
        if n != 1 {
            return Err(LangError::ParseError {
                message: "string.join() takes exactly 1 argument (array)".to_string(),
                line,
                file: None,
            });
        }
        for arg in args {
            compile_call_arg(ctx, arg)?;
        }
        ctx.chunk
            .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
    } else {
        if matches!(
            method,
            "lower" | "upper" | "isupper" | "islower" | "trim" | "capitalize"
        ) && n != 0
        {
            return Err(LangError::ParseError {
                message: format!("string.{}() takes no arguments", method),
                line,
                file: None,
            });
        }
        if matches!(method, "split" | "contains") && n != 1 {
            return Err(LangError::ParseError {
                message: format!("string.{}() takes exactly 1 argument", method),
                line,
                file: None,
            });
        }
        if method == "replace" && n != 2 {
            return Err(LangError::ParseError {
                message: "string.replace() takes exactly 2 arguments (find, replacement)"
                    .to_string(),
                line,
                file: None,
            });
        }
        ctx.chunk
            .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
        for arg in args {
            compile_call_arg(ctx, arg)?;
        }
    }
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
    let method_name_index = ctx.chunk.add_constant(Value::String(method.to_string()));
    ctx.chunk
        .write_with_line(OpCode::Constant(method_name_index), line);
    ctx.chunk.write_with_line(OpCode::GetArrayElement, line);
    ctx.chunk.write_with_line(OpCode::Call(1 + n), line);
    Ok(())
}

/// `recv.method(a, *xs, k = v, **opts)` with an unknown signature: stack layout for CallVariadic is
/// `[recv, positional..., *spread..., (key, value)..., **spread..., method]`; the receiver is the
/// first positional (the VM drops it for module namespaces, binds it to `this` for methods).
fn compile_runtime_bound_method_call(
    ctx: &mut CompilationContext,
    method: &str,
    args: &[Arg],
    temp_object_slot: usize,
    line: usize,
) -> Result<(), LangError> {
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
    let mut n_pos = 1;
    for arg in args {
        if let Arg::Positional(e) = arg {
            expr::compile_expr(ctx, e)?;
            n_pos += 1;
        }
    }
    let mut n_star = 0;
    for arg in args {
        if let Arg::UnpackArray(e) = arg {
            expr::compile_expr(ctx, e)?;
            n_star += 1;
        }
    }
    let mut n_named = 0;
    for arg in args {
        if let Arg::Named { name, value } = arg {
            let key_idx = ctx.chunk.add_constant(Value::String(name.clone()));
            ctx.chunk.write_with_line(OpCode::Constant(key_idx), line);
            expr::compile_expr(ctx, value)?;
            n_named += 1;
        }
    }
    let mut n_starstar = 0;
    for arg in args {
        if let Arg::UnpackObject(e) = arg {
            expr::compile_expr(ctx, e)?;
            n_starstar += 1;
        }
    }
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
    let method_name_index = ctx.chunk.add_constant(Value::String(method.to_string()));
    ctx.chunk
        .write_with_line(OpCode::Constant(method_name_index), line);
    ctx.chunk.write_with_line(OpCode::GetArrayElement, line);
    let packed =
        crate::compiler::natives::pack_call_variadic_operand(n_pos, n_star, n_named, n_starstar);
    ctx.chunk
        .write_with_line(OpCode::CallVariadic(packed), line);
    Ok(())
}

fn compile_module_method(
    ctx: &mut CompilationContext,
    method: &str,
    args: &[Arg],
    temp_object_slot: usize,
    line: usize,
    override_native_param_names: Option<&[&str]>,
    method_receiver_ast: Option<&Expr>,
) -> Result<(), LangError> {
    // Generic method call (module functions or class instance methods): pass receiver as first arg so method receives (self, arg_1, ...).
    let normalized_args = crate::compiler::natives::normalize_method_kwargs(method, args);
    let method_param_owned = if override_native_param_names.is_none() {
        crate::compiler::natives::get_method_param_names(method)
    } else {
        None
    };
    let method_param_refs: Vec<&str> = method_param_owned
        .as_ref()
        .map(|v| v.iter().map(|s| s.as_str()).collect())
        .unwrap_or_default();
    let effective_override = match override_native_param_names {
        Some(names) => Some(names),
        None if method_param_refs.is_empty() => None,
        None => Some(method_param_refs.as_slice()),
    };

    let resolved_args = match args::resolve_function_args(
        method,
        &normalized_args,
        None,
        line,
        ctx.source_name,
        None,
        effective_override,
    ) {
        Ok(resolved) => resolved,
        Err(e) => {
            // Проверяем, является ли это ошибкой "not supported"
            let error_msg = match &e {
                LangError::ParseError { message, .. } => message,
                _ => "",
            };

            if (error_msg.contains("not supported")
                || error_msg.contains("Named arguments are not supported"))
                && args.iter().any(|a| !matches!(a, Arg::Positional(_)))
            {
                // `m.Point(x = 1)` too: the VM binds named arguments to the class's constructors.
                // Signature unknown here (module function, class method, ...): bind named and
                // spread arguments at runtime against the callee's parameter list.
                return compile_runtime_bound_method_call(
                    ctx,
                    method,
                    args,
                    temp_object_slot,
                    line,
                );
            } else if error_msg.contains("not supported")
                || error_msg.contains("Named arguments are not supported")
            {
                // Fallback: компилируем аргументы как есть
                args.iter()
                    .map(|a| match a {
                        Arg::Positional(e) => Arg::Positional(e.clone()),
                        Arg::Named { value, .. } => Arg::Positional(value.clone()),
                        Arg::UnpackObject(e) | Arg::UnpackArray(e) => Arg::Positional(e.clone()),
                    })
                    .collect()
            } else {
                return Err(e);
            }
        }
    };

    // Stack before Call: [receiver, arg_1, ..., arg_n, method]. Call(1 + n) so method receives (receiver, arg_1, ...).
    let start_ip = ctx.chunk.code.len();
    debug_println!("[DEBUG compile_module_method] Начало компиляции вызова метода '{}' на строке {}, начальный IP: {}", method, line, start_ip);

    let args_to_compile = if resolved_args.is_empty() {
        debug_println!(
            "[DEBUG compile_module_method] resolved_args пуст, используем исходные args"
        );
        args.iter()
            .map(|a| match a {
                Arg::Positional(e) => Arg::Positional(e.clone()),
                Arg::Named { value, .. } => Arg::Positional(value.clone()),
                Arg::UnpackObject(e) | Arg::UnpackArray(e) => Arg::Positional(e.clone()),
            })
            .collect::<Vec<_>>()
    } else {
        debug_println!("[DEBUG compile_module_method] используем resolved_args");
        resolved_args.clone()
    };
    debug_println!(
        "[DEBUG compile_module_method] args_to_compile.len() = {}",
        args_to_compile.len()
    );

    let use_intrinsic_prop_shortcut = args_to_compile.is_empty()
        && match builtin_methods::zero_arg_dispatch_for_method(method) {
            Some(ZeroArgDispatch::PropertyViaGetArrayElement(ReceiverFamily::PlainDictLike)) => {
                method_receiver_ast.is_some_and(expr_is_definitely_plain_dict_literal)
            }
            Some(ZeroArgDispatch::PropertyViaGetArrayElement(ReceiverFamily::DateLike)) => true,
            None => false,
        };

    // Date fields / plain-dict keys & values: VM exposes these via GetArrayElement (not NativeFunction).
    // Compile zero-arg `d.year()`, `{...}.keys()` like property access — same as `.year` / `.keys` — no Call.
    // Class instances (`HashMap()`) must keep `recv.keys()` as a real call so methods win over dict projection.
    // See [`crate::compiler::builtin_methods`] for the intrinsic name registry.
    if use_intrinsic_prop_shortcut {
        ctx.chunk
            .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
        let method_name_index = ctx.chunk.add_constant(Value::String(method.to_string()));
        ctx.chunk
            .write_with_line(OpCode::Constant(method_name_index), line);
        ctx.chunk.write_with_line(OpCode::GetArrayElement, line);
        return Ok(());
    }

    // Plain `set.add` / `set.discard` on a local variable — stack `[set, key]` (see `op_set_add_integral`).
    // To avoid miscompiling class methods named `add` (e.g. `Calc.add`), we skip this fast path
    // when the receiver variable looks like a class instance (UpperCamelCase constructor assignment).
    if matches!(method, "add" | "discard") && args_to_compile.len() == 1 {
        if let Some(Expr::Variable { name: recv, .. }) = method_receiver_ast {
            if !ctx.known_class_instance_vars.contains(recv) {
                if let Arg::Positional(key_expr) = &args_to_compile[0] {
                    if set_method_key_may_be_integral(key_expr) {
                        VariableResolver::resolve_and_load(ctx, recv, line)?;
                        expr::compile_expr(ctx, key_expr)?;
                        let op = if method == "add" {
                            OpCode::SetAddIntegral
                        } else {
                            OpCode::SetDiscardIntegral
                        };
                        ctx.chunk.write_with_line(op, line);
                        return Ok(());
                    }
                }
            }
        }
    }

    // Plain dict `.clear()` on a local variable — stack `[dict]` (stress-test reuse).
    if method == "clear"
        && args_to_compile.is_empty()
        && should_emit_plain_dict_method_fast_path(method_receiver_ast, ctx)
    {
        if let Some(Expr::Variable { name: recv, .. }) = method_receiver_ast {
            VariableResolver::resolve_and_load(ctx, recv, line)?;
            ctx.chunk.write_with_line(OpCode::ObjectClear, line);
            return Ok(());
        }
    }

    // Plain dict `.get(key [, default])` — no GetArrayElement + Call (A* g_score / f_score).
    if method == "get"
        && !args_to_compile.is_empty()
        && args_to_compile.len() <= 2
        && should_emit_plain_dict_method_fast_path(method_receiver_ast, ctx)
    {
        ctx.chunk
            .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
        compile_call_arg(ctx, &args_to_compile[0])?;
        if args_to_compile.len() == 2 {
            if !crate::compiler::expr::integral_peephole::try_compile_get_default_constant(
                ctx,
                &args_to_compile[1],
                line,
            )? {
                compile_call_arg(ctx, &args_to_compile[1])?;
            }
        } else {
            let null_idx = ctx.chunk.add_constant(Value::Null);
            ctx.chunk.write_with_line(OpCode::Constant(null_idx), line);
        }
        ctx.chunk.write_with_line(OpCode::ObjectGetIntegral, line);
        return Ok(());
    }

    // Set `.add` / `.discard` fast opcodes are NOT emitted here: any receiver with `.add(n)`
    // would be miscompiled (e.g. class method `Calc.add`). Runtime `try_set_integral_mut_early`
    // optimizes real set.add after GetArrayElement + Call resolves SET_ADD.

    // heapq.heappop(heap_var) as expression — two stack values, no native Call.
    if method == "heappop" && args_to_compile.len() == 1 {
        if let Arg::Positional(Expr::Variable {
            name: heap_name, ..
        }) = &args_to_compile[0]
        {
            VariableResolver::resolve_and_load(ctx, heap_name, line)?;
            ctx.chunk.write_with_line(OpCode::HeappopFlat, line);
            return Ok(());
        }
    }

    // A* peephole: heapq.heappush(open_heap, (f, node)) — stack `[heap, f, node]` → flat push without Call.
    // Skip tuples with string elements (lexicographic tie-break tests use nested heap via native).
    if method == "heappush" && args_to_compile.len() == 2 {
        if let (Arg::Positional(heap_expr), Arg::Positional(pair_expr)) =
            (&args_to_compile[0], &args_to_compile[1])
        {
            let elements = match pair_expr {
                Expr::TupleLiteral { elements, .. } => Some(elements.as_slice()),
                Expr::ArrayLiteral { .. } => None,
                _ => None,
            };
            if let Some(elements) = elements {
                let flat_ok = elements.len() == 2
                    && !elements.iter().any(|el| {
                        matches!(
                            el,
                            Expr::Literal {
                                value: Value::String(_),
                                ..
                            }
                        ) || matches!(el, Expr::TupleLiteral { .. })
                            || matches!(el, Expr::ArrayLiteral { .. })
                    });
                if flat_ok {
                    expr::compile_expr(ctx, heap_expr)?;
                    for el in elements {
                        expr::compile_expr(ctx, el)?;
                    }
                    ctx.chunk.write_with_line(OpCode::HeappushFlat, line);
                    return Ok(());
                }
            }
        }
    }

    // `grid.*` buffer / heap fast opcodes (A* on flat buffers).
    if is_grid_module(method_receiver_ast)
        && try_emit_grid_module_opcode(ctx, method, &args_to_compile, line)
    {
        return Ok(());
    }

    // 1. Push receiver first, then compile args → stack [receiver, arg_1, ..., arg_n]
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
    for arg in &args_to_compile {
        compile_call_arg(ctx, arg)?;
    }
    debug_println!("[DEBUG compile_module_method] После компиляции аргументов, IP: {}, стек: [receiver, arg_1, ..., arg_n]", ctx.chunk.code.len());

    // 2. Get method: LoadLocal object, Constant(method_name), GetArrayElement → stack [receiver, arg_1, ..., arg_n, method]
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(temp_object_slot), line);
    let method_name_index = ctx.chunk.add_constant(Value::String(method.to_string()));
    ctx.chunk
        .write_with_line(OpCode::Constant(method_name_index), line);
    ctx.chunk.write_with_line(OpCode::GetArrayElement, line);
    debug_println!("[DEBUG compile_module_method] После GetArrayElement для метода '{}', IP: {}, стек: [receiver, arg_1, ..., arg_n, method_function]", method, ctx.chunk.code.len());

    // 3. Call(1 + n): VM pops method then 1+n args → method receives (receiver, arg_1, ..., arg_n)
    let call_arity = 1 + args_to_compile.len();
    let call_ip = ctx.chunk.code.len();
    ctx.chunk.write_with_line(OpCode::Call(call_arity), line);
    debug_println!(
        "[DEBUG compile_module_method] Сгенерирован Call({}) на IP {} для метода '{}'",
        call_arity,
        call_ip,
        method
    );

    // ВАЖНО: После вызова метода Call должен извлечь функцию и аргументы со стека
    // и вызвать метод. Если Call не выполняется (например, из-за ошибки или раннего возврата),
    // функция может остаться на стеке. Это может вызвать проблемы в следующей итерации цикла.
    // Однако, мы не можем добавить Pop здесь, так как Call должен вернуть результат метода.
    // Вместо этого, мы полагаемся на то, что Call правильно обработает стек.

    // Логируем все инструкции, которые были сгенерированы
    debug_println!(
        "[DEBUG compile_module_method] Сгенерированные инструкции для метода '{}' (IP {} - {}):",
        method,
        start_ip,
        ctx.chunk.code.len()
    );
    for i in start_ip..ctx.chunk.code.len() {
        debug_println!(
            "[DEBUG compile_module_method]   IP {}: {:?}",
            i,
            ctx.chunk.code.get(i)
        );
    }

    Ok(())
}
