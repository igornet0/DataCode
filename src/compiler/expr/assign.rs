//! Compilation of assignments (`Assign`, `AssignOp`, `AssignArray`, `AssignArrayOp`,
//! `UnpackAssign`, `AssignTableColumn`).
//!
//! An assignment target is an [`AssignTargetExpr`]: a root expression (variable, `this`, or a call
//! result) followed by a chain of access steps (`.name` / `[...]`). Every assignment form compiles
//! to the same building blocks:
//!
//! * [`emit_target_plan`] — evaluates every sub-expression of the target exactly once, emitting the
//!   container loads and key pushes in target order and reporting the key-producing sub-expressions
//!   as [`StoreKey`]s. Containers and keys are memoised in hidden local slots instead of being
//!   copied, so reference semantics are preserved.
//! * [`emit_store_to_key`] — stores the value on top of the stack (below it: `[key, container]`)
//!   through `ObjectSetIntegral` (integral index fast path) or `SetArrayElement` (strings, objects,
//!   module namespaces, negative indices, errors).
//! * [`emit_load_from_key`] — loads the current element `[container, key] -> [value]`.
//!
//! The root variable of a plain `x = v` / `x += v` is resolved the same way as before (local slot,
//! explicit global, new local inside a function, global at top level).

use crate::bytecode::OpCode;
use crate::common::error::LangError;
use crate::common::value::Value;
use crate::compiler::context::CompilationContext;
use crate::compiler::defaults;
use crate::compiler::expr;
use crate::compiler::expr::array::emit_slice_bound;
use crate::compiler::stmt::for_stmt;
use crate::compiler::variable::VariableResolver;
use crate::lexer::TokenKind;
use crate::parser::ast::{Arg, AssignStep, AssignTarget, AssignTargetExpr, Expr, IndexExpr};

/// Slot key for a container that was already computed (the root of the target chain).
#[derive(Clone, Copy)]
struct ContainerRef {
    slot: usize,
}

/// What a key sub-expression produced, in target order.
enum StoreKey {
    Slot(usize),
    /// A fresh integer index: can take the `ObjectSetIntegral` fast path.
    IntegralSlot(usize),
    /// A slice (`a[i:j:k] = v`).
    Slice {
        start: usize,
        stop: usize,
        step: usize,
    },
}

struct TargetPlan {
    /// Slot holding the root value.
    root_slot: usize,
    /// Slots of the containers reached after each intermediate step (`steps.len() - 1` entries):
    /// `containers[i]` is the container that `keys[i]` indexes and `keys[i + 1]` is looked up in.
    containers: Vec<usize>,
    /// Every step key in target order (`steps.len()` entries; the last one is the final key).
    keys: Vec<StoreKey>,
}

impl TargetPlan {
    /// Container of the last step: the container the value is read from / written to.
    fn final_container(&self) -> ContainerRef {
        match self.containers.last() {
            Some(&slot) => ContainerRef { slot },
            None => ContainerRef {
                slot: self.root_slot,
            },
        }
    }

    fn final_key(&self) -> Option<&StoreKey> {
        self.keys.last()
    }
}

fn syntax_error(message: impl Into<String>, line: usize, ctx: &CompilationContext) -> LangError {
    LangError::ParseError {
        message: message.into(),
        line,
        file: ctx.source_name.map(|s| s.to_string()),
    }
}

fn is_this_root(ctx: &CompilationContext, target: &AssignTargetExpr) -> bool {
    target.is_bare_this()
        || (ctx.in_constructor
            && target.steps.is_empty()
            && matches!(target.root.as_ref(), Expr::Variable { name, .. } if name == "this"))
}

/// Load the root value of a target chain. A variable root is resolved with the same rules as the
/// legacy property path root: local slot, then global index, else a compile-time "Variable not
/// found" error. `this` (in a method or constructor) loads its local slot.
fn load_target_root(
    ctx: &mut CompilationContext,
    target: &AssignTargetExpr,
    line: usize,
) -> Result<(), LangError> {
    match target.root.as_ref() {
        Expr::This { .. } => {
            let slot = ctx.this_local_slot_with_fallback_for_member_access();
            ctx.chunk.write_with_line(OpCode::LoadLocal(slot), line);
            Ok(())
        }
        Expr::Variable {
            name,
            line: var_line,
        } if name == "this" && ctx.in_constructor => {
            let slot = ctx.this_local_slot_with_fallback_for_member_access();
            ctx.chunk
                .write_with_line(OpCode::LoadLocal(slot), *var_line);
            Ok(())
        }
        Expr::Variable {
            name,
            line: var_line,
        } => {
            if let Some(local_index) = ctx.scope.resolve_local(name) {
                ctx.chunk
                    .write_with_line(OpCode::LoadLocal(local_index), *var_line);
            } else if let Some(&global_index) = ctx.scope.globals.get(name) {
                ctx.chunk.global_names.insert(global_index, name.clone());
                ctx.chunk
                    .write_with_line(OpCode::LoadGlobal(global_index), *var_line);
            } else {
                return Err(LangError::ParseError {
                    message: format!("Variable '{}' not found", name),
                    line: *var_line,
                    file: None,
                });
            }
            Ok(())
        }
        // Call results and other value expressions: compile as a normal expression.
        other => expr::compile_expr(ctx, other),
    }
}

/// Evaluate the root and every access step of `target` exactly once.
///
/// Stack effect: none. The root, intermediate containers and keys are memoised in hidden local
/// slots (values are moved into the slots, never copied). In target order the plan records:
///
/// * `plan.keys[i]` — the key of step `i` (constant string for `.member`, the evaluated index for
///   `[expr]`, or slice bounds for `[a:b:c]`);
/// * the intermediate containers that hold the intermediate keys — when a plan is used both to
///   read (`GetArrayElement`) and to write (`SetArrayElement` / `ObjectSetIntegral`), the read has
///   to happen in the same container the key was computed from. The container of the last step is
///   `plan.final_container`.
///
/// `emit_store_to_key` / `emit_load_from_key` consume these slots in target order.
fn emit_target_plan(
    ctx: &mut CompilationContext,
    target: &AssignTargetExpr,
    line: usize,
) -> Result<TargetPlan, LangError> {
    if target.steps.is_empty() {
        // Only reachable for a bare `this` / variable (e.g. direct VM embedding); ordinary
        // assignments to a simple name never call the plan.
        let root_slot = ctx.scope.declare_local(&format!("__assign_root_{line}"));
        load_target_root(ctx, target, line)?;
        ctx.chunk
            .write_with_line(OpCode::StoreLocal(root_slot), line);
        return Ok(TargetPlan {
            root_slot,
            containers: Vec::new(),
            keys: Vec::new(),
        });
    }

    let steps = &target.steps;
    let root_is_string_like = matches!(
        target.root.as_ref(),
        Expr::Literal {
            value: Value::String(_) | Value::ColumnReference { .. },
            ..
        }
    );
    if root_is_string_like {
        return Err(syntax_error(
            "Cannot assign to an element of a string: strings are immutable; create a new string instead",
            line,
            ctx,
        ));
    }

    let root_slot = ctx.scope.declare_local(&format!("__assign_root_{line}"));
    load_target_root(ctx, target, line)?;
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(root_slot), line);
    // Intermediate steps: evaluate the key once, load the child container it points to.
    let mut containers = Vec::with_capacity(steps.len() - 1);
    let mut keys = Vec::with_capacity(steps.len());
    let mut current_slot = root_slot;
    for (i, step) in steps[..steps.len() - 1].iter().enumerate() {
        let key = eval_step_key(ctx, step, line)?;
        if matches!(key, StoreKey::Slice { .. }) {
            return Err(syntax_error(
                "Slice cannot be used as an intermediate assignment target",
                step.line(),
                ctx,
            ));
        }
        let child_slot = ctx
            .scope
            .declare_local(&format!("__assign_child_{line}_{i}"));
        load_slot(ctx, current_slot, line);
        emit_push_key(ctx, &key, line);
        ctx.chunk.write_with_line(OpCode::GetArrayElement, line);
        ctx.chunk
            .write_with_line(OpCode::StoreLocal(child_slot), line);
        keys.push(key);
        containers.push(child_slot);
        current_slot = child_slot;
    }

    let Some(final_step) = steps.last() else {
        return Err(syntax_error("Invalid assignment target", line, ctx));
    };
    keys.push(eval_step_key(ctx, final_step, line)?);

    Ok(TargetPlan {
        root_slot,
        containers,
        keys,
    })
}

/// Push a step key onto the stack, consuming nothing.
fn emit_push_key(ctx: &mut CompilationContext, key: &StoreKey, line: usize) {
    match key {
        StoreKey::Slot(slot) | StoreKey::IntegralSlot(slot) => load_slot(ctx, *slot, line),
        StoreKey::Slice { start, stop, step } => {
            load_slot(ctx, *start, line);
            load_slot(ctx, *stop, line);
            load_slot(ctx, *step, line);
        }
    }
}

/// Evaluate a step key into slots.
fn eval_step_key(
    ctx: &mut CompilationContext,
    step: &AssignStep,
    line: usize,
) -> Result<StoreKey, LangError> {
    match step {
        AssignStep::Member {
            name,
            line: step_line,
        } => {
            let slot = ctx.scope.declare_local(&format!("__assign_key_{line}"));
            let name_index = ctx.chunk.add_constant(Value::String(name.clone()));
            ctx.chunk
                .write_with_line(OpCode::Constant(name_index), *step_line);
            ctx.chunk
                .write_with_line(OpCode::StoreLocal(slot), *step_line);
            Ok(StoreKey::Slot(slot))
        }
        AssignStep::Index {
            index,
            line: step_line,
        } => match index {
            IndexExpr::Scalar(e) => {
                let slot = ctx.scope.declare_local(&format!("__assign_idx_{line}"));
                expr::compile_expr(ctx, e)?;
                ctx.chunk
                    .write_with_line(OpCode::StoreLocal(slot), *step_line);
                if expr_may_be_integral_key(e) {
                    Ok(StoreKey::IntegralSlot(slot))
                } else {
                    Ok(StoreKey::Slot(slot))
                }
            }
            IndexExpr::Slice {
                start,
                stop,
                step,
                line: slice_line,
            } => {
                let start_slot = ctx.scope.declare_local(&format!("__assign_slice_s{line}"));
                let stop_slot = ctx.scope.declare_local(&format!("__assign_slice_e{line}"));
                let step_slot = ctx.scope.declare_local(&format!("__assign_slice_k{line}"));
                emit_slice_bound(ctx, start.as_deref(), *slice_line)?;
                ctx.chunk
                    .write_with_line(OpCode::StoreLocal(start_slot), *slice_line);
                emit_slice_bound(ctx, stop.as_deref(), *slice_line)?;
                ctx.chunk
                    .write_with_line(OpCode::StoreLocal(stop_slot), *slice_line);
                emit_slice_bound(ctx, step.as_deref(), *slice_line)?;
                ctx.chunk
                    .write_with_line(OpCode::StoreLocal(step_slot), *slice_line);
                Ok(StoreKey::Slice {
                    start: start_slot,
                    stop: stop_slot,
                    step: step_slot,
                })
            }
        },
    }
}

/// `key_expr` can use the integral-index store fast path when it is statically an integer-ish
/// expression (`a[0]`, `a[i]`, `a[i + 1]`), matching the legacy `expr_may_be_integral` heuristic.
fn expr_may_be_integral_key(e: &Expr) -> bool {
    crate::compiler::expr::integral_peephole::expr_may_be_integral(e)
}

/// Emit instructions that load the slot's value on the stack.
fn load_slot(ctx: &mut CompilationContext, slot: usize, line: usize) {
    ctx.chunk.write_with_line(OpCode::LoadLocal(slot), line);
}

/// Store the value currently on top of the stack into `[key, container]` described by `key`,
/// consuming `[value, key, container]`. Leaves nothing on the stack.
fn emit_store_to_key(
    ctx: &mut CompilationContext,
    container: ContainerRef,
    key: &StoreKey,
    line: usize,
) -> Result<(), LangError> {
    match key {
        StoreKey::IntegralSlot(slot) => {
            load_slot(ctx, *slot, line);
            load_container(ctx, container, line);
            ctx.chunk.write_with_line(OpCode::ObjectSetIntegral, line);
        }
        StoreKey::Slot(slot) => {
            load_slot(ctx, *slot, line);
            load_container(ctx, container, line);
            ctx.chunk.write_with_line(OpCode::SetArrayElement, line);
        }
        StoreKey::Slice { start, stop, step } => {
            // Stack: [value]; SetArraySlice expects [value, start, stop, step, container].
            load_slot(ctx, *start, line);
            load_slot(ctx, *stop, line);
            load_slot(ctx, *step, line);
            load_container(ctx, container, line);
            ctx.chunk.write_with_line(OpCode::SetArraySlice, line);
        }
    }
    Ok(())
}

fn load_container(ctx: &mut CompilationContext, container: ContainerRef, line: usize) {
    let ContainerRef { slot } = container;
    load_slot(ctx, slot, line);
}

/// Push the final `[container, key]` pair onto the stack for a read (`GetArrayElement`).
/// `GetArrayElement` pops the key first, so the container is loaded before the key.
fn emit_push_container_and_key(
    ctx: &mut CompilationContext,
    container: ContainerRef,
    key: &StoreKey,
    line: usize,
) {
    load_container(ctx, container, line);
    emit_push_key(ctx, key, line);
}

/// Load the current value at a target's final key. Consumes `[container, key]`, produces
/// `[value]`.
fn emit_load_from_key(
    ctx: &mut CompilationContext,
    plan: &TargetPlan,
    line: usize,
) -> Result<(), LangError> {
    let mut container = ContainerRef {
        slot: plan.root_slot,
    };
    for (i, key) in plan.keys.iter().enumerate() {
        if matches!(key, StoreKey::Slice { .. }) {
            return Err(syntax_error(
                "Cannot read an element via a slice assignment target",
                line,
                ctx,
            ));
        }
        load_container(ctx, container, line);
        emit_push_key(ctx, key, line);
        ctx.chunk.write_with_line(OpCode::GetArrayElement, line);
        if i + 1 < plan.keys.len() {
            container = ContainerRef {
                slot: plan.containers[i],
            };
        }
    }
    Ok(())
}

/// Compile a compound operation `lhs <op> rhs` (lhs already on stack, rhs compiled next).
fn emit_compound_op(
    ctx: &mut CompilationContext,
    op: &TokenKind,
    line: usize,
) -> Result<(), LangError> {
    match op {
        TokenKind::PlusEqual => ctx.chunk.write_with_line(OpCode::Add, line),
        TokenKind::MinusEqual => ctx.chunk.write_with_line(OpCode::Sub, line),
        TokenKind::StarEqual => ctx.chunk.write_with_line(OpCode::Mul, line),
        TokenKind::StarStarEqual => ctx.chunk.write_with_line(OpCode::Pow, line),
        TokenKind::SlashEqual => ctx.chunk.write_with_line(OpCode::Div, line),
        TokenKind::SlashSlashEqual => ctx.chunk.write_with_line(OpCode::IntDiv, line),
        TokenKind::PercentEqual => ctx.chunk.write_with_line(OpCode::Mod, line),
        _ => {
            return Err(LangError::ParseError {
                message: format!("Unknown assignment operator: {:?}", op),
                line,
                file: None,
            });
        }
    }
    Ok(())
}

/// Resolve the root binding of a simple `name = value`.
#[allow(clippy::too_many_arguments)]
fn store_simple_binding(
    ctx: &mut CompilationContext,
    name: &str,
    line: usize,
    is_this: bool,
    reload: bool,
) {
    if is_this {
        let slot = ctx.this_local_slot_with_fallback_for_member_access();
        ctx.chunk.write_with_line(OpCode::StoreLocal(slot), line);
        if reload {
            ctx.chunk.write_with_line(OpCode::LoadLocal(slot), line);
        }
        return;
    }
    if let Some(local_index) = ctx.scope.resolve_local(name) {
        ctx.chunk
            .write_with_line(OpCode::StoreLocal(local_index), line);
        if reload {
            ctx.chunk
                .write_with_line(OpCode::LoadLocal(local_index), line);
        }
    } else if ctx.current_function.is_some()
        && VariableResolver::try_store_explicit_global(ctx, name, line, reload)
    {
        // explicit `global` binding updated from inside a function
    } else if ctx.current_function.is_some() {
        let index = ctx.declare_local_for_binding(name);
        ctx.chunk.write_with_line(OpCode::StoreLocal(index), line);
        if reload {
            ctx.chunk.write_with_line(OpCode::LoadLocal(index), line);
        }
    } else if let Some(&global_index) = ctx.scope.globals.get(name) {
        ctx.chunk
            .global_names
            .insert(global_index, name.to_string());
        ctx.chunk
            .write_with_line(OpCode::StoreGlobal(global_index), line);
        if reload {
            ctx.chunk
                .write_with_line(OpCode::LoadGlobal(global_index), line);
        }
    } else {
        let global_index = ctx.scope.globals.len();
        ctx.scope.globals.insert(name.to_string(), global_index);
        ctx.chunk
            .global_names
            .insert(global_index, name.to_string());
        ctx.chunk
            .write_with_line(OpCode::StoreGlobal(global_index), line);
        if reload {
            ctx.chunk
                .write_with_line(OpCode::LoadGlobal(global_index), line);
        }
    }
    ctx.record_bound_name(name);
}

/// Best-effort variable tracking used by set/class fast paths (`x = set()`, `o = Foo()`).
fn record_assign_value_knowledge(ctx: &mut CompilationContext, name: &str, value: &Expr) {
    let is_set_call = matches!(
        value,
        Expr::Call { name: callee, args, .. } if callee == "set" && args.is_empty()
    );
    if is_set_call {
        ctx.known_set_vars.insert(name.to_string());
    } else {
        ctx.known_set_vars.remove(name);
    }
    let is_ctor_like_call = matches!(
        value,
        Expr::Call { name: callee, .. }
            if callee.chars().next().is_some_and(|ch| ch.is_uppercase())
    );
    if is_ctor_like_call {
        ctx.known_class_instance_vars.insert(name.to_string());
    } else {
        ctx.known_class_instance_vars.remove(name);
    }
    if let Some(pairs) = for_stmt::try_const_tuple_of_pairs(value) {
        ctx.known_const_pair_tuples.insert(name.to_string(), pairs);
    } else {
        ctx.known_const_pair_tuples.remove(name);
    }
    if ctx.current_function.is_none() {
        defaults::update_compile_time_binding(ctx.compile_time_bindings, name, value);
    }
}

pub fn compile_assign(ctx: &mut CompilationContext, expr: &Expr) -> Result<(), LangError> {
    match expr {
        Expr::Assign {
            name,
            target,
            value,
            line,
        } => {
            *ctx.current_line = *line;
            if target.steps.is_empty() {
                let is_this = is_this_root(ctx, target);
                if !is_this && !name.is_empty() && !name.contains('.') {
                    record_assign_value_knowledge(ctx, name, value);
                }
                expr::compile_expr(ctx, value)?;
                store_simple_binding(ctx, name, *line, is_this, true);
                return Ok(());
            }
            compile_target_store(ctx, target, value, *line)
        }
        Expr::AssignOp {
            name,
            target,
            op,
            value,
            line,
        } => {
            *ctx.current_line = *line;
            compile_target_compound(ctx, target, name, op, value, *line)
        }
        Expr::AssignArray {
            array,
            index,
            value,
            line,
        } => {
            *ctx.current_line = *line;
            let target = match index {
                IndexExpr::Scalar(e) => AssignTargetExpr::new(
                    (**array).clone(),
                    vec![AssignStep::Index {
                        index: IndexExpr::Scalar(e.clone()),
                        line: *line,
                    }],
                ),
                IndexExpr::Slice { .. } => AssignTargetExpr::new(
                    (**array).clone(),
                    vec![AssignStep::Index {
                        index: index.clone(),
                        line: *line,
                    }],
                ),
            };
            compile_target_store(ctx, &target, value, *line)
        }
        Expr::AssignArrayOp {
            array,
            index,
            op,
            value,
            line,
        } => {
            *ctx.current_line = *line;
            let IndexExpr::Scalar(e) = index else {
                return Err(LangError::ParseError {
                    message: "Augmented assignment on array slice is not supported".to_string(),
                    line: *line,
                    file: None,
                });
            };
            let target = AssignTargetExpr::new(
                (**array).clone(),
                vec![AssignStep::Index {
                    index: IndexExpr::Scalar(e.clone()),
                    line: *line,
                }],
            );
            let display = target.display_name();
            compile_target_compound(ctx, &target, &display, op, value, *line)
        }
        Expr::UnpackAssign {
            targets,
            value,
            line,
        } => {
            *ctx.current_line = *line;
            compile_unpack_assign(ctx, targets, value, *line)
        }
        Expr::AssignTableColumn {
            table,
            column,
            value,
            line,
        } => {
            *ctx.current_line = *line;
            compile_assign_table_column(ctx, table, column, value, *line)
        }
        _ => Err(LangError::ParseError {
            message: "Expected Assign, AssignOp, or UnpackAssign expression".to_string(),
            line: expr.line(),
            file: None,
        }),
    }
}

/// `target = value` for a property/index chain.
///
/// Evaluation order: the RHS is compiled first (legacy property-path order — e.g.
/// `node.prev.next = make()` where `make()` creates `node`), then the target root and every
/// access step are evaluated exactly once, containers and keys are held in hidden locals (no
/// copies), and the final store reads the value back from its slot. The result of the assignment
/// expression is the assigned value.
fn compile_target_store(
    ctx: &mut CompilationContext,
    target: &AssignTargetExpr,
    value: &Expr,
    line: usize,
) -> Result<(), LangError> {
    let value_slot = ctx.scope.declare_local(&format!("__assign_value_{line}"));
    if target.steps.len() == 1 {
        // Single step: evaluate the RHS, then the key and the container, so the stack at the store
        // is the canonical `[value, key, container]` (the store specializations and their caches
        // expect that shape). Evaluation order is unchanged: RHS first.
        expr::compile_expr(ctx, value)?;
        ctx.chunk
            .write_with_line(OpCode::StoreLocal(value_slot), line);
        let plan = emit_target_plan(ctx, target, line)?;
        let Some(final_key) = plan.final_key() else {
            return Err(syntax_error("Invalid assignment target", line, ctx));
        };
        load_slot(ctx, value_slot, line);
        emit_store_to_key(ctx, plan.final_container(), final_key, line)?;
        load_slot(ctx, value_slot, line);
        return Ok(());
    }
    // Chain: the RHS is evaluated first (legacy order), then the whole target chain; the value
    // is reloaded right before the final store.
    expr::compile_expr(ctx, value)?;
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(value_slot), line);
    let plan = emit_target_plan(ctx, target, line)?;
    let Some(final_key) = plan.final_key() else {
        return Err(syntax_error("Invalid assignment target", line, ctx));
    };
    load_slot(ctx, value_slot, line);
    emit_store_to_key(ctx, plan.final_container(), final_key, line)?;
    load_slot(ctx, value_slot, line);
    Ok(())
}

/// `target op= value` for variables and property/index chains.
///
/// A simple variable / `this` keeps the legacy variable-resolution semantics (`resolve_for_assign_op`
/// + `store_after_operation`). For a chain, the target sub-expressions are evaluated exactly once:
///
/// the current value is read through `GetArrayElement`, the RHS is compiled, the operator is
/// applied, and the result is stored back through the same key and container.
fn compile_target_compound(
    ctx: &mut CompilationContext,
    target: &AssignTargetExpr,
    name: &str,
    op: &TokenKind,
    value: &Expr,
    line: usize,
) -> Result<(), LangError> {
    if target.steps.is_empty() {
        let is_this = is_this_root(ctx, target);
        let is_local = if is_this {
            let slot = ctx.this_local_slot_with_fallback_for_member_access();
            ctx.chunk.write_with_line(OpCode::LoadLocal(slot), line);
            true
        } else {
            VariableResolver::resolve_for_assign_op(ctx, name, line)?
        };
        expr::compile_expr(ctx, value)?;
        emit_compound_op(ctx, op, line)?;
        if is_this {
            let slot = ctx.this_local_slot_with_fallback_for_member_access();
            ctx.chunk.write_with_line(OpCode::StoreLocal(slot), line);
            ctx.chunk.write_with_line(OpCode::LoadLocal(slot), line);
        } else {
            VariableResolver::store_after_operation(ctx, name, is_local, line)?;
            if is_local {
                ctx.record_bound_name(name);
            }
        }
        return Ok(());
    }

    let Some(last_step) = target.steps.last() else {
        return Err(syntax_error("Invalid assignment target", line, ctx));
    };
    if let AssignStep::Index { index, .. } = last_step {
        if matches!(index, IndexExpr::Slice { .. }) {
            return Err(LangError::ParseError {
                message: "Augmented assignment on array slice is not supported".to_string(),
                line,
                file: None,
            });
        }
    }

    let plan = emit_target_plan(ctx, target, line)?;
    let Some(final_key) = plan.final_key() else {
        return Err(syntax_error("Invalid assignment target", line, ctx));
    };
    // Read the current value of the final step and compile the RHS before the operator runs.
    emit_push_container_and_key(ctx, plan.final_container(), final_key, line);
    ctx.chunk.write_with_line(OpCode::GetArrayElement, line);
    let current_slot = ctx.scope.declare_local(&format!("__assign_cur_{line}"));
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(current_slot), line);
    load_slot(ctx, current_slot, line);
    expr::compile_expr(ctx, value)?;
    emit_compound_op(ctx, op, line)?;
    let result_slot = ctx.scope.declare_local(&format!("__assign_res_{line}"));
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(result_slot), line);
    load_slot(ctx, result_slot, line);
    emit_store_to_key(ctx, plan.final_container(), final_key, line)?;
    load_slot(ctx, result_slot, line);
    Ok(())
}

/// `a, b = grid.heap_pop(heap_var)` — unpack without tuple temp.
fn try_compile_grid_heap_pop_unpack2(
    ctx: &mut CompilationContext,
    targets: &[AssignTarget],
    heap_name: &str,
    line: usize,
) -> Result<bool, LangError> {
    let (AssignTarget::Name(name0), AssignTarget::Name(name1)) = (&targets[0], &targets[1]) else {
        return Ok(false);
    };
    let f_slot = ctx
        .scope
        .resolve_local(name0)
        .unwrap_or_else(|| ctx.scope.declare_local(name0));
    let n_slot = ctx
        .scope
        .resolve_local(name1)
        .unwrap_or_else(|| ctx.scope.declare_local(name1));
    let heap_slot = ctx.scope.declare_local(&format!("__grid_heap_pop_{line}"));
    VariableResolver::resolve_and_load(ctx, heap_name, line)?;
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(heap_slot), line);
    ctx.chunk
        .write_with_line(OpCode::GridHeapPopUnpack2(f_slot, n_slot, heap_slot), line);
    if let Some(last_target) = targets.last() {
        compile_load_assign_target(ctx, last_target, line)?;
    }
    Ok(true)
}

/// `a, b = heapq.heappop(heap_var)` — unpack without tuple temp / GetArrayElement.
fn try_compile_heapq_heappop_unpack2(
    ctx: &mut CompilationContext,
    targets: &[AssignTarget],
    heap_name: &str,
    line: usize,
) -> Result<bool, LangError> {
    let (AssignTarget::Name(name0), AssignTarget::Name(name1)) = (&targets[0], &targets[1]) else {
        return Ok(false);
    };
    let f_slot = ctx
        .scope
        .resolve_local(name0)
        .unwrap_or_else(|| ctx.scope.declare_local(name0));
    let n_slot = ctx
        .scope
        .resolve_local(name1)
        .unwrap_or_else(|| ctx.scope.declare_local(name1));
    VariableResolver::resolve_and_load(ctx, heap_name, line)?;
    ctx.chunk
        .write_with_line(OpCode::HeappopUnpack2(f_slot, n_slot), line);
    if let Some(last_target) = targets.last() {
        compile_load_assign_target(ctx, last_target, line)?;
    }
    Ok(true)
}

/// Store the value on top of the stack into an unpack target, consuming it.
fn compile_store_assign_target(
    ctx: &mut CompilationContext,
    target: &AssignTarget,
    line: usize,
) -> Result<(), LangError> {
    // На стеке: [value]
    match target {
        AssignTarget::Name(name) => {
            store_unpack_name(ctx, name, line);
        }
        AssignTarget::Index { array, index } => {
            let target_path = AssignTargetExpr::new(
                (**array).clone(),
                vec![AssignStep::Index {
                    index: IndexExpr::Scalar(index.clone()),
                    line,
                }],
            );
            store_unpack_path(ctx, &target_path, line)?;
        }
        AssignTarget::Path(path) => {
            store_unpack_path(ctx, path, line)?;
        }
    }
    Ok(())
}

fn store_unpack_name(ctx: &mut CompilationContext, name: &str, line: usize) {
    if let Some(local_index) = ctx.scope.resolve_local(name) {
        ctx.chunk
            .write_with_line(OpCode::StoreLocal(local_index), line);
    } else if ctx.current_function.is_some()
        && VariableResolver::try_store_explicit_global(ctx, name, line, false)
    {
    } else if ctx.current_function.is_some() {
        let var_index = ctx.declare_local_for_binding(name);
        ctx.chunk
            .write_with_line(OpCode::StoreLocal(var_index), line);
    } else if let Some(&global_index) = ctx.scope.globals.get(name) {
        ctx.chunk
            .global_names
            .insert(global_index, name.to_string());
        ctx.chunk
            .write_with_line(OpCode::StoreGlobal(global_index), line);
    } else {
        let global_index = ctx.scope.globals.len();
        ctx.scope.globals.insert(name.to_string(), global_index);
        ctx.chunk
            .global_names
            .insert(global_index, name.to_string());
        ctx.chunk
            .write_with_line(OpCode::StoreGlobal(global_index), line);
    }
    ctx.record_bound_name(name);
}

/// Store the value on top of the stack into `target` (a property/index chain) without
/// re-evaluating the RHS: a single target step only (unpack targets have no chains).
fn store_unpack_path(
    ctx: &mut CompilationContext,
    target: &AssignTargetExpr,
    line: usize,
) -> Result<(), LangError> {
    let plan = emit_target_plan(ctx, target, line)?;
    let Some(final_key) = plan.final_key() else {
        return Err(syntax_error("Invalid assignment target", line, ctx));
    };
    emit_store_to_key(ctx, plan.final_container(), final_key, line)?;
    Ok(())
}

/// Load the current value of an unpack target (the assignment expression result).
fn compile_load_assign_target(
    ctx: &mut CompilationContext,
    target: &AssignTarget,
    line: usize,
) -> Result<(), LangError> {
    match target {
        AssignTarget::Name(name) => VariableResolver::resolve_and_load(ctx, name, line),
        AssignTarget::Index { array, index } => {
            expr::compile_expr(ctx, array)?;
            expr::compile_expr(ctx, index)?;
            ctx.chunk.write_with_line(OpCode::GetArrayElement, line);
            Ok(())
        }
        AssignTarget::Path(path) => {
            let plan = emit_target_plan(ctx, path, line)?;
            emit_load_from_key(ctx, &plan, line)
        }
    }
}

fn compile_unpack_assign(
    ctx: &mut CompilationContext,
    targets: &[AssignTarget],
    value: &Expr,
    line: usize,
) -> Result<(), LangError> {
    if targets.len() == 2 {
        if let (AssignTarget::Name(q_name), AssignTarget::Name(r_name)) = (&targets[0], &targets[1])
        {
            if let Expr::Call { name, args, .. } = value {
                if name == "divmod" && args.len() == 2 {
                    if let (Arg::Positional(a_expr), Arg::Positional(b_expr)) = (&args[0], &args[1])
                    {
                        expr::compile_expr(ctx, a_expr)?;
                        expr::compile_expr(ctx, b_expr)?;
                        let q_slot = ctx
                            .scope
                            .resolve_local(q_name)
                            .unwrap_or_else(|| ctx.declare_local_for_binding(q_name));
                        let r_slot = ctx
                            .scope
                            .resolve_local(r_name)
                            .unwrap_or_else(|| ctx.declare_local_for_binding(r_name));
                        ctx.chunk
                            .write_with_line(OpCode::DivmodUnpack2(q_slot, r_slot), line);
                        if let Some(last_target) = targets.last() {
                            compile_load_assign_target(ctx, last_target, line)?;
                        }
                        return Ok(());
                    }
                }
            }
        }
        if let (AssignTarget::Name(_), AssignTarget::Name(_)) = (&targets[0], &targets[1]) {
            if let Expr::CallValue { callee, args, .. } = value {
                if args.len() == 1 {
                    if let Arg::Positional(Expr::Variable {
                        name: heap_name, ..
                    }) = &args[0]
                    {
                        if let Expr::Property {
                            object,
                            name: method,
                            ..
                        } = callee.as_ref()
                        {
                            if let Expr::Variable { name: mod_name, .. } = object.as_ref() {
                                if mod_name == "heapq"
                                    && method == "heappop"
                                    && try_compile_heapq_heappop_unpack2(
                                        ctx, targets, heap_name, line,
                                    )?
                                {
                                    return Ok(());
                                }
                                if mod_name == "grid"
                                    && method == "heap_pop"
                                    && try_compile_grid_heap_pop_unpack2(
                                        ctx, targets, heap_name, line,
                                    )?
                                {
                                    return Ok(());
                                }
                            }
                        }
                    }
                }
            }
            if let Expr::MethodCall {
                object,
                method,
                args,
                ..
            } = value
            {
                if method == "heappop" && args.len() == 1 {
                    if let (
                        Expr::Variable { name: mod_name, .. },
                        Arg::Positional(Expr::Variable {
                            name: heap_name, ..
                        }),
                    ) = (object.as_ref(), &args[0])
                    {
                        if mod_name == "heapq"
                            && try_compile_heapq_heappop_unpack2(ctx, targets, heap_name, line)?
                        {
                            return Ok(());
                        }
                    }
                }
                if method == "heap_pop" && args.len() == 1 {
                    if let (
                        Expr::Variable { name: mod_name, .. },
                        Arg::Positional(Expr::Variable {
                            name: heap_name, ..
                        }),
                    ) = (object.as_ref(), &args[0])
                    {
                        if mod_name == "grid"
                            && try_compile_grid_heap_pop_unpack2(ctx, targets, heap_name, line)?
                        {
                            return Ok(());
                        }
                    }
                }
            }
        }
    }

    // `a, b = expr0, expr1` (TupleLiteral) — evaluate all RHS before any store (parallel assign).
    // Applies to nested targets as well (`a.x, a.y = 1, 2`).
    if let Expr::TupleLiteral { elements, .. } = value {
        if elements.len() == targets.len() {
            let all_names = targets.iter().all(|t| matches!(t, AssignTarget::Name(_)));
            if all_names {
                let mut rhs_temps = Vec::with_capacity(elements.len());
                for (i, elem) in elements.iter().enumerate() {
                    expr::compile_expr(ctx, elem)?;
                    let temp = ctx
                        .scope
                        .declare_local(&format!("__unpack_rhs_{}_{}", line, i));
                    ctx.chunk.write_with_line(OpCode::StoreLocal(temp), line);
                    rhs_temps.push(temp);
                }
                for (target, &temp) in targets.iter().zip(rhs_temps.iter()) {
                    ctx.chunk.write_with_line(OpCode::LoadLocal(temp), line);
                    compile_store_assign_target(ctx, target, line)?;
                }
                if let Some(last_target) = targets.last() {
                    compile_load_assign_target(ctx, last_target, line)?;
                }
                return Ok(());
            }
        }
    }

    // Распаковка: targets = tuple_expr (RHS вычисляется до присваиваний)
    expr::compile_expr(ctx, value)?;

    let tuple_temp = ctx.scope.declare_local(&format!("__tuple_temp_{}", line));
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(tuple_temp), line);

    for (index, target) in targets.iter().enumerate() {
        ctx.chunk
            .write_with_line(OpCode::LoadLocal(tuple_temp), line);
        let index_const = ctx.chunk.add_constant(Value::Number(index as f64));
        ctx.chunk
            .write_with_line(OpCode::Constant(index_const), line);
        ctx.chunk.write_with_line(OpCode::GetArrayElement, line);
        compile_store_assign_target(ctx, target, line)?;
    }

    if let Some(last_target) = targets.last() {
        compile_load_assign_target(ctx, last_target, line)?;
    }

    Ok(())
}

fn compile_assign_table_column(
    ctx: &mut CompilationContext,
    table: &Expr,
    column: &Expr,
    value: &Expr,
    line: usize,
) -> Result<(), LangError> {
    let Expr::Variable {
        name: table_name, ..
    } = table
    else {
        return Err(LangError::ParseError {
            message: "table column assignment (`orders![\"col\"] = ...`) requires a simple table variable on the left"
                .to_string(),
            line,
            file: ctx.source_name.map(|s| s.to_string()),
        });
    };

    let Some(&add_column_index) = ctx.scope.globals.get("table_add_column") else {
        return Err(LangError::ParseError {
            message: "Function 'table_add_column' not found".to_string(),
            line,
            file: None,
        });
    };

    VariableResolver::resolve_and_load(ctx, table_name, line)?;
    expr::compile_expr(ctx, column)?;
    expr::compile_expr(ctx, value)?;

    ctx.chunk
        .global_names
        .insert(add_column_index, "table_add_column".to_string());
    ctx.chunk
        .write_with_line(OpCode::LoadGlobal(add_column_index), line);
    ctx.chunk.write_with_line(OpCode::Call(3), line);

    if let Some(local_index) = ctx.scope.resolve_local(table_name) {
        ctx.chunk
            .write_with_line(OpCode::StoreLocal(local_index), line);
        ctx.chunk
            .write_with_line(OpCode::LoadLocal(local_index), line);
    } else if ctx.current_function.is_some()
        && VariableResolver::try_store_explicit_global(ctx, table_name, line, true)
    {
    } else if ctx.current_function.is_some() {
        let index = ctx.declare_local_for_binding(table_name);
        ctx.chunk.write_with_line(OpCode::StoreLocal(index), line);
        ctx.chunk.write_with_line(OpCode::LoadLocal(index), line);
    } else if let Some(&global_index) = ctx.scope.globals.get(table_name) {
        ctx.chunk
            .global_names
            .insert(global_index, table_name.clone());
        ctx.chunk
            .write_with_line(OpCode::StoreGlobal(global_index), line);
        ctx.chunk
            .write_with_line(OpCode::LoadGlobal(global_index), line);
    } else {
        let global_index = ctx.scope.globals.len();
        ctx.scope.globals.insert(table_name.clone(), global_index);
        ctx.chunk
            .global_names
            .insert(global_index, table_name.clone());
        ctx.chunk
            .write_with_line(OpCode::StoreGlobal(global_index), line);
        ctx.chunk
            .write_with_line(OpCode::LoadGlobal(global_index), line);
    }
    ctx.record_bound_name(table_name);

    Ok(())
}
