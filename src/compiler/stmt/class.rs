use crate::bytecode::{Function, OpCode};
use crate::common::error::LangError;
use crate::common::value::Value;
use crate::compiler::context::CompilationContext;
use crate::compiler::expr;
use crate::compiler::expr::call;
use crate::compiler::nested_chunk;
use crate::compiler::special_methods::{
    validate_init_matches_constructor, validate_special_method_signature,
};
use crate::compiler::stmt;
use crate::database_engine::sqenum;
/// Компиляция class statements
use crate::debug_println;
use crate::parser::ast::{Arg, ClassField, Expr, Method, Param, Stmt, TypePart};
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

/// Reserved global index used only for LoadGlobal when loading model_config in Settings subclasses.
/// Name is "__constructing_class__" so the VM can set it to the leaf class (e.g. DevSettings) before calling any constructor;
/// then intermediate classes (e.g. ConfigApp) load model_config from that slot, not from their own name.
pub const MODEL_CONFIG_CLASS_LOAD_INDEX: usize = 0x0FFF_FFFF;
/// Global name for the slot the VM sets to the class being constructed (leaf class).
pub const CONSTRUCTING_CLASS_GLOBAL_NAME: &str = "__constructing_class__";

/// Build `default_values` for a class method: leading `None` for `this` (and `@class` if present),
/// then compile-time constants for user parameters that have defaults.
/// `*args` / `**kwargs` positions of a method or constructor function: user parameter positions
/// shifted by the implicit leading parameters (`this`, `@class`).
fn set_variadic_indices(function: &mut Function, user_params: &[&Param], offset: usize) {
    use crate::parser::ast::ParamKind;
    function.variadic_pos_index = user_params
        .iter()
        .position(|p| p.kind == ParamKind::VariadicPositional)
        .map(|i| i + offset);
    function.variadic_kw_index = user_params
        .iter()
        .position(|p| p.kind == ParamKind::VariadicKeyword)
        .map(|i| i + offset);
}

/// Constructor function name. A constructor with `*args` / `**kwargs` is `Class::new_v<k>` (k regular
/// parameters): it serves calls with no exact `new_<n>` overload.
fn constructor_function_name(class_name: &str, params: &[Param]) -> String {
    use crate::parser::ast::ParamKind;
    if params.iter().any(|p| p.kind != ParamKind::Regular) {
        let fixed = params
            .iter()
            .filter(|p| p.kind == ParamKind::Regular)
            .count();
        return format!("{}::new_v{}", class_name, fixed);
    }
    let arity = params.len();
    match param_types_suffix(params) {
        Some(suffix) if !suffix.is_empty() => format!("{}::new_{}_{}", class_name, arity, suffix),
        _ => format!("{}::new_{}", class_name, arity),
    }
}

fn method_default_values(
    user_params: &[&Param],
    has_at_class: bool,
    bindings: &HashMap<String, Value>,
    source_name: Option<&str>,
) -> Result<Vec<Option<Value>>, LangError> {
    let signature_param_names: Vec<String> = user_params.iter().map(|p| p.name.clone()).collect();
    let mut default_values = Vec::with_capacity(1 + (has_at_class as usize) + user_params.len());
    default_values.push(None); // this
    if has_at_class {
        default_values.push(None); // @class (injected by VM)
    }
    for param in user_params {
        if let Some(ref default_expr) = param.default_value {
            let constant_value = crate::compiler::defaults::resolve_default_param_value(
                default_expr,
                &param.name,
                &signature_param_names,
                bindings,
                source_name,
            )?;
            default_values.push(Some(constant_value));
        } else {
            default_values.push(None);
        }
    }
    Ok(default_values)
}

fn emit_special_init_call(
    ctx: &mut CompilationContext,
    line: usize,
    this_slot: usize,
    param_count: usize,
    init_function_index: Option<usize>,
) {
    if init_function_index.is_none() {
        return;
    }
    ctx.chunk
        .write_with_line(OpCode::InvokeSpecialInit(this_slot, param_count), line);
}

fn emit_constructor_return(
    ctx: &mut CompilationContext,
    line: usize,
    this_slot: usize,
    param_count: usize,
    init_function_index: Option<usize>,
) {
    emit_special_init_call(ctx, line, this_slot, param_count, init_function_index);
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(this_slot), line);
    ctx.chunk.write_with_line(OpCode::Return, line);
}

/// Returns true if any field (private, protected, or public) has a default expression that is a call to "Column".
/// Used to distinguish ORM models (User with Column(int, ...)) from Settings subclasses (Config(...), Field(...)).
fn has_column_field(
    private_fields: &[ClassField],
    protected_fields: &[ClassField],
    public_fields: &[ClassField],
) -> bool {
    fn field_has_column_default(f: &ClassField) -> bool {
        f.default_value.as_ref().map_or(
            false,
            |e| matches!(e, Expr::Call { name, .. } if name == "Column"),
        )
    }
    private_fields.iter().any(field_has_column_default)
        || protected_fields.iter().any(field_has_column_default)
        || public_fields.iter().any(field_has_column_default)
}

/// True if any TypeName/base in the annotation satisfies the predicate.
fn type_parts_any(tys: Option<&Vec<TypePart>>, mut pred: impl FnMut(&str) -> bool) -> bool {
    tys.map(|parts| TypePart::slice_walk_type_names(parts, &mut pred))
        .unwrap_or(false)
}

/// Build type suffix for constructor/function overloading: "int_str_int" from params with type annotations.
/// Returns None if any param lacks type annotation (use arity-only naming).
fn param_types_suffix(params: &[Param]) -> Option<String> {
    let parts: Vec<String> = params
        .iter()
        .map(|p| {
            p.type_annotation
                .as_ref()
                .and_then(|tys| tys.first().map(|t| t.format_display()))
        })
        .collect::<Option<Vec<_>>>()?;
    if parts.is_empty() {
        return Some(String::new());
    }
    Some(parts.join("_"))
}

/// Emit bytecode to set this.__extends_table when the class extends Table (for isinstance(x, Table)).
fn emit_instance_extends_table(
    ctx: &mut CompilationContext,
    line: usize,
    this_slot: usize,
    class_name: &str,
) {
    if !ctx
        .class_extends_table
        .get(class_name)
        .copied()
        .unwrap_or(false)
    {
        return;
    }
    let extends_const = ctx.chunk.add_constant(Value::Bool(true));
    ctx.chunk
        .write_with_line(OpCode::Constant(extends_const), line);
    let key_const = ctx
        .chunk
        .add_constant(Value::String("__extends_table".to_string()));
    ctx.chunk.write_with_line(OpCode::Constant(key_const), line);
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(this_slot), line);
    ctx.chunk.write_with_line(OpCode::SetArrayElement, line);
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(this_slot), line);
}

/// String or integer literal allowed as `cls E(SQLEnum) { MEMBER = ... }`.
fn sqenum_class_variable_literal(expr: &Expr) -> Option<Value> {
    match expr {
        Expr::Literal { value, .. } => match value {
            Value::String(_) => Some(value.clone()),
            Value::Number(n) if n.is_finite() && n.fract() == 0.0 => Some(value.clone()),
            _ => None,
        },
        _ => None,
    }
}

fn emit_sqenum_add_member_call(
    ctx: &mut CompilationContext,
    line: usize,
    class_global_index: usize,
    member_name: &str,
    literal: &Value,
) -> Result<(), LangError> {
    let sqenum_slot = *ctx
        .scope
        .globals
        .get("SQLEnum")
        .ok_or_else(|| LangError::ParseError {
            message: "SQLEnum enum classes require: from database_engine import SQLEnum"
                .to_string(),
            line,
            file: ctx.source_name.map(|s| s.to_string()),
        })?;
    ctx.chunk
        .write_with_line(OpCode::LoadGlobal(class_global_index), line);
    let name_c = ctx
        .chunk
        .add_constant(Value::String(member_name.to_string()));
    ctx.chunk.write_with_line(OpCode::Constant(name_c), line);
    let val_c = ctx.chunk.add_constant(literal.clone());
    ctx.chunk.write_with_line(OpCode::Constant(val_c), line);
    ctx.chunk
        .write_with_line(OpCode::LoadGlobal(sqenum_slot), line);
    let add_c = ctx
        .chunk
        .add_constant(Value::String("add_member".to_string()));
    ctx.chunk.write_with_line(OpCode::Constant(add_c), line);
    ctx.chunk.write_with_line(OpCode::GetArrayElement, line);
    ctx.chunk.write_with_line(OpCode::Call(3), line);
    ctx.chunk.write_with_line(OpCode::Pop, line);
    Ok(())
}

fn emit_sqenum_finalize_call(
    ctx: &mut CompilationContext,
    line: usize,
    class_global_index: usize,
) -> Result<(), LangError> {
    let sqenum_slot = *ctx
        .scope
        .globals
        .get("SQLEnum")
        .ok_or_else(|| LangError::ParseError {
            message: "SQLEnum enum classes require: from database_engine import SQLEnum"
                .to_string(),
            line,
            file: ctx.source_name.map(|s| s.to_string()),
        })?;
    ctx.chunk
        .write_with_line(OpCode::LoadGlobal(class_global_index), line);
    ctx.chunk
        .write_with_line(OpCode::LoadGlobal(sqenum_slot), line);
    let fin_c = ctx
        .chunk
        .add_constant(Value::String("finalize".to_string()));
    ctx.chunk.write_with_line(OpCode::Constant(fin_c), line);
    ctx.chunk.write_with_line(OpCode::GetArrayElement, line);
    ctx.chunk.write_with_line(OpCode::Call(1), line);
    ctx.chunk.write_with_line(OpCode::Pop, line);
    Ok(())
}

/// Emit bytecode to set this.__private_fields, this.__private_field_defining_class, and this.__class_name on the instance (for VM privacy checks).
/// private_field_defining_class maps field name -> class that defined it (for subclass private access check).
fn emit_instance_private_metadata(
    ctx: &mut CompilationContext,
    line: usize,
    this_slot: usize,
    class_name: &str,
    merged_private_field_names: &[String],
    private_field_defining_class: &HashMap<String, String>,
) {
    // Set this.__private_fields = array of field name strings
    let private_names_value = Value::Array(Rc::new(RefCell::new(
        merged_private_field_names
            .iter()
            .map(|n| Value::String(n.clone()))
            .collect::<Vec<_>>(),
    )));
    let private_fields_const = ctx.chunk.add_constant(private_names_value);
    ctx.chunk
        .write_with_line(OpCode::Constant(private_fields_const), line);
    let key_const = ctx
        .chunk
        .add_constant(Value::String("__private_fields".to_string()));
    ctx.chunk.write_with_line(OpCode::Constant(key_const), line);
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(this_slot), line);
    ctx.chunk.write_with_line(OpCode::SetArrayElement, line);
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(this_slot), line);
    // Set this.__private_field_defining_class = map field -> defining class (for subclass private access check)
    let defining_class_map: HashMap<String, Value> = private_field_defining_class
        .iter()
        .map(|(k, v)| (k.clone(), Value::String(v.clone())))
        .collect();
    let defining_class_value = Value::legacy_object(defining_class_map);
    let defining_class_const = ctx.chunk.add_constant(defining_class_value);
    ctx.chunk
        .write_with_line(OpCode::Constant(defining_class_const), line);
    let defining_key_const = ctx
        .chunk
        .add_constant(Value::String("__private_field_defining_class".to_string()));
    ctx.chunk
        .write_with_line(OpCode::Constant(defining_key_const), line);
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(this_slot), line);
    ctx.chunk.write_with_line(OpCode::SetArrayElement, line);
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(this_slot), line);
    // Set this.__class_name = class name
    let class_name_const = ctx
        .chunk
        .add_constant(Value::String(class_name.to_string()));
    ctx.chunk
        .write_with_line(OpCode::Constant(class_name_const), line);
    let class_key_const = ctx
        .chunk
        .add_constant(Value::String("__class_name".to_string()));
    ctx.chunk
        .write_with_line(OpCode::Constant(class_key_const), line);
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(this_slot), line);
    ctx.chunk.write_with_line(OpCode::SetArrayElement, line);
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(this_slot), line);
}

/// Callable expression treated as `Field(...)` for descriptor extraction (parse/import lowering).
fn field_descriptor_call_args(expr: &Expr) -> Option<&Vec<Arg>> {
    match expr {
        Expr::Call { name, args, .. } if name == "Field" => Some(args),
        Expr::CallValue { callee, args, .. } => match callee.as_ref() {
            Expr::Variable { name, .. } if name == "Field" => Some(args),
            _ => None,
        },
        _ => None,
    }
}

/// Identifier used as `default_factory=...` (class name / callable reference).
fn default_factory_factory_name_from_expr(expr: &Expr) -> Option<String> {
    match expr {
        Expr::Variable { name, .. } => Some(name.clone()),
        Expr::Property { name, .. } => Some(name.clone()),
        _ => None,
    }
}

/// Extract default_factory identifier from a field's default_value if it is Field(default_factory=Name).
fn extract_default_factory_name(default_value: &Option<Expr>) -> Option<String> {
    let expr = default_value.as_ref()?;
    let args = field_descriptor_call_args(expr)?;
    for arg in args {
        if let Arg::Named { name: n, value } = arg {
            if n == "default_factory" {
                return default_factory_factory_name_from_expr(value);
            }
        }
    }
    None
}

/// Extract constant default from Field(default=<literal>) for instance field initialization.
fn extract_field_default_value(default_value: &Option<Expr>) -> Option<Value> {
    let expr = default_value.as_ref()?;
    let args = field_descriptor_call_args(expr)?;
    for arg in args {
        if let Arg::Named { name: n, value } = arg {
            if n == "default" {
                if let Some(v) = crate::compiler::constant_fold::evaluate_constant_expr(value)
                    .ok()
                    .flatten()
                {
                    return Some(v);
                }
                // Fallback: Variable("True")/Variable("False")
                if let Expr::Variable { name: var_name, .. } = value {
                    if var_name == "True" {
                        return Some(Value::Bool(true));
                    }
                    if var_name == "False" {
                        return Some(Value::Bool(false));
                    }
                }
                return None;
            }
        }
    }
    None
}

/// True if the field must be present in env (no default, or Field(...) required marker).
fn field_required_for_env(field: &ClassField) -> bool {
    match &field.default_value {
        None => true,
        Some(expr) => {
            if let Some(args) = field_descriptor_call_args(expr) {
                args.len() == 1 && matches!(&args[0], Arg::Positional(Expr::Ellipsis { .. }))
            } else {
                false
            }
        }
    }
}

/// True if superclass_name is "Settings" or has Settings as an ancestor (e.g. ConfigApp -> Settings).
fn is_settings_descendant(
    superclass_name: &str,
    class_superclass: &std::collections::HashMap<String, String>,
) -> bool {
    if superclass_name == "Settings" {
        return true;
    }
    class_superclass
        .get(superclass_name)
        .map(|parent| is_settings_descendant(parent, class_superclass))
        .unwrap_or(false)
}

/// Extract env_prefix from class variable model_config = Settings.config(env_prefix="APP__", ...).
fn extract_env_prefix_from_class_vars(
    public_variables: &[crate::parser::ast::ClassVariable],
    private_variables: &[crate::parser::ast::ClassVariable],
) -> Option<String> {
    for var in public_variables.iter().chain(private_variables.iter()) {
        if var.name == "model_config" {
            let args = match &var.value {
                Expr::Call { args, .. } => args,
                Expr::MethodCall { args, .. } => args,
                _ => {
                    break;
                }
            };
            for arg in args {
                if let Arg::Named { name, value } = arg {
                    if name == "env_prefix" {
                        if let Expr::Literal { value: v, .. } = value {
                            if let Value::String(s) = v {
                                return Some(s.clone());
                            }
                        }
                        break;
                    }
                }
            }
            break;
        }
    }
    None
}

/// Emit bytecode to set this.__protected_fields on the instance (for VM protected checks).
fn emit_instance_protected_metadata(
    ctx: &mut CompilationContext,
    line: usize,
    this_slot: usize,
    merged_protected_field_names: &[String],
) {
    let protected_names_value = Value::Array(Rc::new(RefCell::new(
        merged_protected_field_names
            .iter()
            .map(|n| Value::String(n.clone()))
            .collect::<Vec<_>>(),
    )));
    let protected_fields_const = ctx.chunk.add_constant(protected_names_value);
    ctx.chunk
        .write_with_line(OpCode::Constant(protected_fields_const), line);
    let key_const = ctx
        .chunk
        .add_constant(Value::String("__protected_fields".to_string()));
    ctx.chunk.write_with_line(OpCode::Constant(key_const), line);
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(this_slot), line);
    ctx.chunk.write_with_line(OpCode::SetArrayElement, line);
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(this_slot), line);
}

/// Emit bytecode to set this.__private_methods and this.__private_method_defining_class (for VM private method access checks).
fn emit_instance_private_methods_metadata(
    ctx: &mut CompilationContext,
    line: usize,
    this_slot: usize,
    merged_private_method_names: &[String],
    private_method_defining_class: &HashMap<String, String>,
) {
    if merged_private_method_names.is_empty() {
        return;
    }
    let private_names_value = Value::Array(Rc::new(RefCell::new(
        merged_private_method_names
            .iter()
            .map(|n| Value::String(n.clone()))
            .collect::<Vec<_>>(),
    )));
    let private_methods_const = ctx.chunk.add_constant(private_names_value);
    ctx.chunk
        .write_with_line(OpCode::Constant(private_methods_const), line);
    let key_const = ctx
        .chunk
        .add_constant(Value::String("__private_methods".to_string()));
    ctx.chunk.write_with_line(OpCode::Constant(key_const), line);
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(this_slot), line);
    ctx.chunk.write_with_line(OpCode::SetArrayElement, line);
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(this_slot), line);
    let defining_class_map: HashMap<String, Value> = private_method_defining_class
        .iter()
        .map(|(k, v)| (k.clone(), Value::String(v.clone())))
        .collect();
    let defining_class_value = Value::legacy_object(defining_class_map);
    let defining_class_const = ctx.chunk.add_constant(defining_class_value);
    ctx.chunk
        .write_with_line(OpCode::Constant(defining_class_const), line);
    let defining_key_const = ctx
        .chunk
        .add_constant(Value::String("__private_method_defining_class".to_string()));
    ctx.chunk
        .write_with_line(OpCode::Constant(defining_key_const), line);
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(this_slot), line);
    ctx.chunk.write_with_line(OpCode::SetArrayElement, line);
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(this_slot), line);
}

/// Emit bytecode to set this.__protected_methods on the instance (for VM protected method access checks).
fn emit_instance_protected_methods_metadata(
    ctx: &mut CompilationContext,
    line: usize,
    this_slot: usize,
    merged_protected_method_names: &[String],
) {
    if merged_protected_method_names.is_empty() {
        return;
    }
    let protected_names_value = Value::Array(Rc::new(RefCell::new(
        merged_protected_method_names
            .iter()
            .map(|n| Value::String(n.clone()))
            .collect::<Vec<_>>(),
    )));
    let protected_methods_const = ctx.chunk.add_constant(protected_names_value);
    ctx.chunk
        .write_with_line(OpCode::Constant(protected_methods_const), line);
    let key_const = ctx
        .chunk
        .add_constant(Value::String("__protected_methods".to_string()));
    ctx.chunk.write_with_line(OpCode::Constant(key_const), line);
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(this_slot), line);
    ctx.chunk.write_with_line(OpCode::SetArrayElement, line);
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(this_slot), line);
}

/// Emit bytecode to set this.__class on the instance (for @class parameter injection in methods).
fn emit_instance_class_reference(
    ctx: &mut CompilationContext,
    line: usize,
    this_slot: usize,
    class_global_index: usize,
) {
    ctx.chunk
        .write_with_line(OpCode::LoadGlobal(class_global_index), line);
    let key_const = ctx.chunk.add_constant(Value::String("__class".to_string()));
    ctx.chunk.write_with_line(OpCode::Constant(key_const), line);
    ctx.chunk
        .write_with_line(OpCode::LoadLocal(this_slot), line);
    ctx.chunk.write_with_line(OpCode::SetArrayElement, line);
    ctx.chunk
        .write_with_line(OpCode::StoreLocal(this_slot), line);
}

pub fn compile_class(
    ctx: &mut CompilationContext,
    stmt: &Stmt,
    pop_value: bool,
) -> Result<(), LangError> {
    if let Stmt::Class {
        name,
        superclass,
        is_abstract,
        private_fields,
        protected_fields,
        public_fields,
        private_variables,
        protected_variables,
        public_variables,
        constructors,
        methods,
        line,
    } = stmt
    {
        *ctx.current_line = *line;
        if *is_abstract {
            ctx.abstract_classes.insert(name.clone());
        }
        // Compute class_extends_table: true if superclass is Table or extends Table.
        // When superclass is from another module (not in class_extends_table), set extends_table = true
        // only if this class has Column-based fields (ORM model like User(Base)); otherwise false
        // so Settings subclasses (Security(Settings), etc.) with Config/Field don't get __col_*.
        let extends_table = superclass
            .as_ref()
            .map(|s| {
                if s == "Table" {
                    true
                } else if let Some(b) = ctx.class_extends_table.get(s) {
                    *b
                } else {
                    // Superclass from another module: only assume Table descendant if class uses Column
                    has_column_field(private_fields, protected_fields, public_fields)
                }
            })
            .unwrap_or(false);
        ctx.class_extends_table.insert(name.clone(), extends_table);

        let extends_sqenum = superclass
            .as_ref()
            .map(|s| {
                if s == "SQLEnum" {
                    true
                } else {
                    *ctx.class_extends_sqenum.get(s).unwrap_or(&false)
                }
            })
            .unwrap_or(false);
        ctx.class_extends_sqenum
            .insert(name.clone(), extends_sqenum);

        // Settings chain: set env_prefix early so we can add __nested_specs to class object (for subclasses in other modules to load at runtime).
        let is_settings_chain_early = superclass
            .as_ref()
            .map(|s| is_settings_descendant(s, &ctx.class_superclass))
            .unwrap_or(false);
        if is_settings_chain_early {
            let ep = extract_env_prefix_from_class_vars(public_variables, private_variables);
            ctx.class_settings_env_prefix
                .insert(name.clone(), ep.unwrap_or_else(String::new));
        }

        // Создаем класс-объект с метаданными
        let mut class_metadata = HashMap::new();

        // Сохраняем информацию о полях и методах
        let private_field_names: Vec<String> =
            private_fields.iter().map(|f| f.name.clone()).collect();
        let protected_field_names: Vec<String> =
            protected_fields.iter().map(|f| f.name.clone()).collect();
        // visibility: None = private, Some(false) = protected, Some(true) = public
        let private_method_names: Vec<String> = methods
            .iter()
            .filter(|m| m.visibility.is_none() && !m.is_special_method())
            .map(|m| m.name.clone())
            .collect();
        let protected_method_names: Vec<String> = methods
            .iter()
            .filter(|m| m.visibility == Some(false) && !m.is_special_method())
            .map(|m| m.name.clone())
            .collect();
        let public_field_names: Vec<String> =
            public_fields.iter().map(|f| f.name.clone()).collect();
        let class_private_var_names: Vec<String> =
            private_variables.iter().map(|v| v.name.clone()).collect();
        let class_protected_var_names: Vec<String> =
            protected_variables.iter().map(|v| v.name.clone()).collect();

        class_metadata.insert("__class_name".to_string(), Value::String(name.clone()));
        if *is_abstract {
            class_metadata.insert("__abstract".to_string(), Value::Bool(true));
        }
        if let Some(ref super_name) = superclass {
            class_metadata.insert(
                "__superclass".to_string(),
                Value::String(super_name.clone()),
            );
        }
        // Set early so `Value::Object` equality uses pointer identity before `SQLEnum.finalize`
        // (structural HashMap `==` would recurse through member ↔ `__enum_class` cycles).
        if extends_sqenum {
            class_metadata.insert(sqenum::KEY_EXTENDS_SQENUM.to_string(), Value::Bool(true));
        }
        class_metadata.insert(
            "__private_fields".to_string(),
            Value::Array(std::rc::Rc::new(std::cell::RefCell::new(
                private_field_names
                    .iter()
                    .map(|n| Value::String(n.clone()))
                    .collect(),
            ))),
        );
        class_metadata.insert(
            "__protected_fields".to_string(),
            Value::Array(std::rc::Rc::new(std::cell::RefCell::new(
                protected_field_names
                    .iter()
                    .map(|n| Value::String(n.clone()))
                    .collect(),
            ))),
        );
        class_metadata.insert(
            "__public_fields".to_string(),
            Value::Array(std::rc::Rc::new(std::cell::RefCell::new(
                public_field_names
                    .iter()
                    .map(|n| Value::String(n.clone()))
                    .collect(),
            ))),
        );
        class_metadata.insert(
            "__class_private_vars".to_string(),
            Value::Array(std::rc::Rc::new(std::cell::RefCell::new(
                class_private_var_names
                    .iter()
                    .map(|n| Value::String(n.clone()))
                    .collect(),
            ))),
        );
        class_metadata.insert(
            "__class_protected_vars".to_string(),
            Value::Array(std::rc::Rc::new(std::cell::RefCell::new(
                class_protected_var_names
                    .iter()
                    .map(|n| Value::String(n.clone()))
                    .collect(),
            ))),
        );
        // ORM: column names in declaration order (for CREATE TABLE column order). Include all column fields, not only those with default.
        if extends_table {
            let col_names: Vec<Value> = private_fields
                .iter()
                .chain(protected_fields.iter())
                .chain(public_fields.iter())
                .map(|f| Value::String(f.name.clone()))
                .collect();
            class_metadata.insert(
                "__col_names".to_string(),
                Value::Array(Rc::new(RefCell::new(col_names))),
            );
        }
        // API for @class parameter: identity, hierarchy, structure
        class_metadata.insert("name".to_string(), Value::String(name.clone()));
        class_metadata.insert("full_name".to_string(), Value::String(name.clone()));
        class_metadata.insert(
            "parent".to_string(),
            superclass
                .as_ref()
                .map(|s| Value::String(s.clone()))
                .unwrap_or(Value::Null),
        );
        if *is_abstract {
            class_metadata.insert("is_abstract".to_string(), Value::Bool(true));
        }
        let method_names_value = Value::Array(Rc::new(RefCell::new(
            methods
                .iter()
                .filter(|m| !m.is_special_method())
                .map(|m| Value::String(m.name.clone()))
                .collect(),
        )));
        class_metadata.insert("method_names".to_string(), method_names_value);
        // Settings chain: store __nested_specs on class so subclasses in other modules can load it at runtime.
        // Use all fields (private + protected + public); without "public:" section, fields go to private_fields.
        let all_fields_iter = || {
            private_fields
                .iter()
                .chain(protected_fields.iter())
                .chain(public_fields.iter())
        };
        let nested_specs_for_class_value: Option<Value> = if is_settings_chain_early {
            let nested_specs_for_class: Vec<Value> = all_fields_iter()
                .filter_map(|f| {
                    let factory_name = extract_default_factory_name(&f.default_value)?;
                    let env_prefix = ctx
                        .class_settings_env_prefix
                        .get(&factory_name)
                        .cloned()
                        .unwrap_or_default();
                    let mut obj = std::collections::HashMap::new();
                    obj.insert("field".to_string(), Value::String(f.name.clone()));
                    obj.insert("env_prefix".to_string(), Value::String(env_prefix));
                    obj.insert(
                        "class_name".to_string(),
                        Value::String(factory_name.clone()),
                    );
                    if let Some(private_names) = ctx.class_private_fields.get(&factory_name) {
                        obj.insert(
                            "private_fields".to_string(),
                            Value::Array(Rc::new(RefCell::new(
                                private_names
                                    .iter()
                                    .map(|s| Value::String(s.clone()))
                                    .collect(),
                            ))),
                        );
                        let defining: HashMap<String, Value> = private_names
                            .iter()
                            .map(|s| (s.clone(), Value::String(factory_name.clone())))
                            .collect();
                        obj.insert(
                            "private_field_defining_class".to_string(),
                            Value::legacy_object(defining),
                        );
                    }
                    Some(Value::legacy_object(obj))
                })
                .collect();
            let val = Value::Array(Rc::new(RefCell::new(nested_specs_for_class)));
            class_metadata.insert("__nested_specs".to_string(), val.clone());
            Some(val)
        } else {
            None
        };

        // ВАЖНО: Сначала объявляем все методы (forward declaration), чтобы их индексы были известны
        // при компиляции конструкторов (конструкторы должны добавлять методы в объект)
        let mut method_indices = std::collections::HashMap::new();
        let mut special_method_indices = std::collections::HashMap::new();

        let mut seen_special = std::collections::HashSet::new();
        for method in methods.iter().filter(|m| m.is_special_method()) {
            if !seen_special.insert(method.name.clone()) {
                return Err(LangError::ParseError {
                    message: format!(
                        "Duplicate special method `{}` in class `{}`",
                        method.name, name
                    ),
                    line: method.line,
                    file: ctx.source_name.map(|s| s.to_string()),
                });
            }
            validate_special_method_signature(method, name)?;
        }
        for method in methods.iter().filter(|m| m.is_special_method()) {
            let suffix = &method.name[1..];
            let method_name = format!("{}::special_{}", name, suffix);

            let user_params: Vec<_> = method
                .params
                .iter()
                .filter(|p| p.name != "@class")
                .collect();
            let arity = 1 + user_params.len();

            let mut method_function = Function::new(method_name.clone(), arity);
            let mut param_names = vec!["this".to_string()];
            let mut param_types = vec![None];
            for param in &user_params {
                param_names.push(param.name.clone());
                param_types.push(param.type_annotation.clone());
            }
            method_function.param_names = param_names;
            method_function.param_types = param_types;
            method_function.return_type = method.return_type.clone();
            method_function.default_values = method_default_values(
                &user_params,
                false,
                ctx.compile_time_bindings,
                ctx.source_name,
            )?;

            let function_index = ctx.functions.len();
            ctx.functions.push(method_function.clone());
            ctx.function_names.push(method_name.clone());
            special_method_indices.insert(method.name.clone(), function_index);
            let global_index = ctx.scope.globals.len();
            ctx.scope.globals.insert(method_name.clone(), global_index);
        }

        let init_function_index = special_method_indices.get("@init").copied();

        for method in methods.iter().filter(|m| !m.is_special_method()) {
            let method_name = format!("{}::method_{}", name, method.name);

            // Check if method has @class as first parameter (injected by VM at call time)
            let has_at_class = method
                .params
                .first()
                .map(|p| p.name == "@class")
                .unwrap_or(false);
            let user_params: Vec<_> = if has_at_class {
                method.params.iter().skip(1).collect()
            } else {
                method.params.iter().collect()
            };
            let arity = 1 + (if has_at_class { 1 } else { 0 }) + user_params.len();

            let mut method_function = Function::new(method_name.clone(), arity);

            // First parameter - this (implicit); second - @class if present (injected by VM)
            let mut param_names = vec!["this".to_string()];
            let mut param_types = vec![None];
            if has_at_class {
                param_names.push("@class".to_string());
                param_types.push(None);
            }
            for param in &user_params {
                param_names.push(param.name.clone());
                param_types.push(param.type_annotation.clone());
            }

            method_function.param_names = param_names;
            method_function.param_types = param_types;
            method_function.return_type = method.return_type.clone();
            method_function.default_values = method_default_values(
                &user_params,
                has_at_class,
                ctx.compile_time_bindings,
                ctx.source_name,
            )?;
            set_variadic_indices(
                &mut method_function,
                &user_params,
                1 + usize::from(has_at_class),
            );

            // Сохраняем функцию (forward declaration)
            let function_index = ctx.functions.len();
            ctx.functions.push(method_function.clone());
            ctx.function_names.push(method_name.clone());

            // Сохраняем индекс метода для использования в конструкторах
            method_indices.insert(method.name.clone(), function_index);

            // Регистрируем метод в глобальной области видимости
            let global_index = ctx.scope.globals.len();
            ctx.scope.globals.insert(method_name.clone(), global_index);
        }

        // Резервируем глобальный индекс для класса, чтобы конструктор мог загрузить класс (model_config)
        let class_global_index = ctx.scope.globals.len();
        ctx.scope.globals.insert(name.clone(), class_global_index);

        // Неявный конструктор при наследовании без явных конструкторов
        let constructors_to_compile: Vec<&crate::parser::ast::Constructor> =
            if superclass.is_some() && constructors.is_empty() {
                // Синтетический конструктор с одним параметром (path) — генерируем вручную ниже
                vec![]
            } else {
                constructors.iter().collect()
            };

        for constructor in &constructors_to_compile {
            if let Some(init) = methods.iter().find(|m| m.name == "@init") {
                validate_init_matches_constructor(init, &constructor.params, constructor.line)?;
            }
        }
        if constructors_to_compile.is_empty() {
            if let Some(init) = methods.iter().find(|m| m.name == "@init") {
                if !init
                    .params
                    .iter()
                    .filter(|p| p.name != "@class")
                    .collect::<Vec<_>>()
                    .is_empty()
                {
                    return Err(LangError::ParseError {
                        message:
                            "`@init` parameter count must match constructor parameter count (0)"
                                .to_string(),
                        line: init.line,
                        file: ctx.source_name.map(|s| s.to_string()),
                    });
                }
            }
        }

        if superclass.is_some() && constructors.is_empty() {
            // For extends_table: generate implicit constructor that takes one param per instance field (ORM-style).
            // Use all instance fields (private + protected + public) so classes without "public:" still get the constructor.
            let all_instance_fields: Vec<&crate::parser::ast::ClassField> = private_fields
                .iter()
                .chain(protected_fields.iter())
                .chain(public_fields.iter())
                .collect();
            if extends_table && !all_instance_fields.is_empty() {
                let params: Vec<Param> = all_instance_fields
                    .iter()
                    .map(|f| Param {
                        name: f.name.clone(),
                        kind: crate::parser::ast::ParamKind::Regular,
                        type_annotation: f.type_annotation.clone(),
                        default_value: f.default_value.clone(),
                    })
                    .collect();
                let n = params.len();
                let constructor_name = format!("{}::new_{}", name, n);
                let mut constructor_function = Function::new(constructor_name.clone(), n);
                constructor_function.param_names = params.iter().map(|p| p.name.clone()).collect();
                constructor_function.param_types =
                    params.iter().map(|p| p.type_annotation.clone()).collect();
                // ORM constructor: params without constant default get Null when omitted (per plan); use false for bool columns
                let mut default_values = Vec::with_capacity(n);
                for param in &params {
                    let default = match param.default_value.as_ref().and_then(|e| {
                        crate::compiler::constant_fold::evaluate_constant_expr(e)
                            .ok()
                            .flatten()
                    }) {
                        Some(v) => Some(v),
                        None => {
                            let default = if param.name == "id"
                                && type_parts_any(param.type_annotation.as_ref(), |s| {
                                    s.to_lowercase().contains("int")
                                }) {
                                Value::Null
                            } else if type_parts_any(param.type_annotation.as_ref(), |s| {
                                s.contains("bool")
                            }) {
                                Value::Bool(false)
                            } else if type_parts_any(param.type_annotation.as_ref(), |s| {
                                s.contains("int")
                                    || s.contains("float")
                                    || s.contains("number")
                                    || s.contains("num")
                            }) {
                                Value::Number(0.0)
                            } else if type_parts_any(param.type_annotation.as_ref(), |s| {
                                s.contains("str") || s.contains("string")
                            }) {
                                Value::String(String::new())
                            } else {
                                Value::Null
                            };
                            Some(default)
                        }
                    };
                    default_values.push(default);
                }
                constructor_function.default_values = default_values;

                // Allow null for params that have default Null (e.g. id with autoincrement)
                let null_part = TypePart::TypeName("null".to_string());
                for (i, default_val) in constructor_function.default_values.iter().enumerate() {
                    if default_val.as_ref() == Some(&Value::Null) {
                        if let Some(ref mut types) = constructor_function.param_types[i] {
                            if !types.iter().any(|t| t == &null_part) {
                                types.push(null_part.clone());
                            }
                        } else {
                            constructor_function.param_types[i] = Some(vec![null_part.clone()]);
                        }
                    }
                }

                // ORM constructor receives row values (str, int, etc.), not Column refs; skip type check
                constructor_function.param_types = vec![None; n];

                let function_index = ctx.functions.len();
                ctx.functions.push(constructor_function.clone());
                ctx.function_names.push(constructor_name.clone());

                let global_index = ctx.scope.globals.len();
                ctx.scope
                    .globals
                    .insert(constructor_name.clone(), global_index);
                ctx.chunk
                    .global_names
                    .insert(global_index, constructor_name.clone());

                let saved_chunk =
                    std::mem::replace(&mut *ctx.chunk, constructor_function.chunk.clone());
                let label_ckpt_extends_table = nested_chunk::checkpoint_labels(&ctx.labels);
                nested_chunk::enter_nested_label_scope(&mut ctx.labels);
                ctx.chunk.set_source_name(ctx.source_name);
                ctx.chunk.set_source_name(ctx.source_name);
                let saved_function = ctx.current_function;
                let saved_local_count = ctx.scope.local_count;
                let saved_method_object_temps = ctx.scope.snapshot_method_object_temps();

                ctx.current_function = Some(function_index);
                ctx.scope.local_count = 0;
                ctx.scope.reset_method_object_temps();
                ctx.scope.begin_scope();

                for param in &params {
                    ctx.scope.declare_local(&param.name);
                }
                let this_slot = ctx.scope.declare_local("this");
                ctx.chunk
                    .global_names
                    .insert(class_global_index, name.clone());

                let table_global_index = *ctx.scope.globals.get("Table").ok_or_else(|| LangError::ParseError {
                    message: "Table not found in scope (required for extends_table class with implicit field constructor)".to_string(),
                    line: *line,
                    file: None,
                })?;
                ctx.chunk
                    .write_with_line(OpCode::LoadGlobal(table_global_index), *line);
                ctx.chunk.write_with_line(OpCode::Call(0), *line);
                ctx.chunk
                    .write_with_line(OpCode::StoreLocal(this_slot), *line);

                let class_name_const = ctx.chunk.add_constant(Value::String(name.clone()));
                let class_key_const = ctx
                    .chunk
                    .add_constant(Value::String("__class_name".to_string()));
                ctx.chunk
                    .write_with_line(OpCode::Constant(class_name_const), *line);
                ctx.chunk
                    .write_with_line(OpCode::Constant(class_key_const), *line);
                ctx.chunk
                    .write_with_line(OpCode::LoadLocal(this_slot), *line);
                ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                ctx.chunk
                    .write_with_line(OpCode::StoreLocal(this_slot), *line);

                let extends_true_const = ctx.chunk.add_constant(Value::Bool(true));
                let extends_key_const = ctx
                    .chunk
                    .add_constant(Value::String("__extends_table".to_string()));
                ctx.chunk
                    .write_with_line(OpCode::Constant(extends_true_const), *line);
                ctx.chunk
                    .write_with_line(OpCode::Constant(extends_key_const), *line);
                ctx.chunk
                    .write_with_line(OpCode::LoadLocal(this_slot), *line);
                ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                ctx.chunk
                    .write_with_line(OpCode::StoreLocal(this_slot), *line);

                for (i, field) in all_instance_fields.iter().enumerate() {
                    ctx.chunk.write_with_line(OpCode::LoadLocal(i), *line);
                    let field_name_const =
                        ctx.chunk.add_constant(Value::String(field.name.clone()));
                    ctx.chunk
                        .write_with_line(OpCode::Constant(field_name_const), *line);
                    ctx.chunk
                        .write_with_line(OpCode::LoadLocal(this_slot), *line);
                    ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                    ctx.chunk
                        .write_with_line(OpCode::StoreLocal(this_slot), *line);
                }

                emit_instance_class_reference(ctx, *line, this_slot, class_global_index);

                for (_, method) in methods
                    .iter()
                    .filter(|m| !m.is_special_method())
                    .enumerate()
                {
                    if let Some(&method_function_index) = method_indices.get(&method.name) {
                        let method_function_const = ctx
                            .chunk
                            .add_constant(Value::Function(method_function_index));
                        ctx.chunk
                            .write_with_line(OpCode::Constant(method_function_const), *line);
                        let method_name_const =
                            ctx.chunk.add_constant(Value::String(method.name.clone()));
                        ctx.chunk
                            .write_with_line(OpCode::Constant(method_name_const), *line);
                        ctx.chunk
                            .write_with_line(OpCode::LoadLocal(this_slot), *line);
                        ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                        ctx.chunk
                            .write_with_line(OpCode::StoreLocal(this_slot), *line);
                    }
                }

                emit_constructor_return(ctx, *line, this_slot, n, init_function_index);

                nested_chunk::finalize_nested_chunk(
                    &mut ctx.labels,
                    label_ckpt_extends_table,
                    ctx.chunk,
                    *line,
                )?;

                ctx.functions[function_index].chunk =
                    std::mem::replace(&mut *ctx.chunk, saved_chunk);
                ctx.scope.end_scope();
                ctx.current_function = saved_function;
                ctx.scope.local_count = saved_local_count;
                ctx.scope
                    .restore_method_object_temps(saved_method_object_temps);

                ctx.chunk
                    .global_names
                    .insert(global_index, constructor_name.clone());
                let constructor_constant_index =
                    ctx.chunk.add_constant(Value::Function(function_index));
                ctx.chunk
                    .write_with_line(OpCode::Constant(constructor_constant_index), *line);
                ctx.chunk
                    .write_with_line(OpCode::StoreGlobal(global_index), *line);

                ctx.class_constructor
                    .insert(name.clone(), (constructor_name.clone(), function_index));
            } else {
                let superclass_name = superclass.as_ref().unwrap();
                // Если суперкласс — класс, вызываем его конструктор (Parent::new_1); иначе — функцию (Base)
                // Если суперкласс не имеет конструктора с 1 аргументом — пропускаем генерацию неявного конструктора
                // и помечаем в class_superclass; ошибка будет выдана при компиляции вызова (строка вызова).
                let super_callable = {
                    let constructor_name = format!("{}::new_1", superclass_name);
                    if let Some(&idx) = ctx.scope.globals.get(&constructor_name) {
                        Some((constructor_name, idx))
                    } else {
                        let has_constructor = (1..=10).any(|n| {
                            ctx.scope
                                .globals
                                .contains_key(&format!("{}::new_{}", superclass_name, n))
                        });
                        if has_constructor {
                            ctx.class_superclass
                                .insert(name.clone(), superclass_name.clone());
                            None
                        } else {
                            let idx = *ctx.scope.globals.get(superclass_name).ok_or_else(|| {
                                LangError::ParseError {
                                    message: format!(
                                        "Superclass '{}' not found in scope",
                                        superclass_name
                                    ),
                                    line: *line,
                                    file: None,
                                }
                            })?;
                            Some((superclass_name.clone(), idx))
                        }
                    }
                };
                if let Some((super_callable_name, supercall_global_index)) = super_callable {
                    let is_settings_chain =
                        is_settings_descendant(superclass_name, &ctx.class_superclass);
                    if is_settings_chain {
                        ctx.class_superclass
                            .insert(name.clone(), superclass_name.clone());
                        let ep =
                            extract_env_prefix_from_class_vars(public_variables, private_variables);
                        ctx.class_settings_env_prefix
                            .insert(name.clone(), ep.clone().unwrap_or_else(String::new));
                        // Store default required_keys for call-site expansion: Config(path) -> Call(3) with (path, required_keys, model_config).
                        // Include private/protected/public fields so required env keys are checked for all (e.g. Security with private code: str = Field(...)).
                        let required_env_keys: Vec<String> = all_fields_iter()
                            .filter(|f| field_required_for_env(f))
                            .map(|f| {
                                if ep.is_some() {
                                    f.name.to_lowercase()
                                } else {
                                    format!(
                                        "{}{}",
                                        ep.as_ref()
                                            .map(|p| p.as_str())
                                            .unwrap_or("")
                                            .to_lowercase(),
                                        f.name.to_lowercase()
                                    )
                                }
                            })
                            .collect();
                        let required_keys_value = Value::Array(Rc::new(RefCell::new(
                            required_env_keys
                                .iter()
                                .map(|k| Value::String(k.clone()))
                                .collect(),
                        )));
                        ctx.class_required_keys_value
                            .insert(name.clone(), required_keys_value);
                    }
                    let constructor_name = format!("{}::new_1", name);
                    let (param_count, param_names) = if is_settings_chain {
                        (
                            4,
                            vec![
                                "path".to_string(),
                                "required_keys".to_string(),
                                "model_config".to_string(),
                                "parent_field_name".to_string(),
                            ],
                        )
                    } else {
                        (1, vec!["path".to_string()])
                    };
                    let mut constructor_function =
                        Function::new(constructor_name.clone(), param_count);
                    constructor_function.param_names = param_names;
                    constructor_function.param_types = vec![None; param_count];
                    let function_index = ctx.functions.len();
                    ctx.functions.push(constructor_function.clone());
                    ctx.function_names.push(constructor_name.clone());
                    let global_index = ctx.scope.globals.len();
                    ctx.scope
                        .globals
                        .insert(constructor_name.clone(), global_index);
                    ctx.chunk
                        .global_names
                        .insert(global_index, constructor_name.clone());
                    let saved_chunk =
                        std::mem::replace(&mut *ctx.chunk, constructor_function.chunk.clone());
                    let label_ckpt_settings_ctor = nested_chunk::checkpoint_labels(&ctx.labels);
                    nested_chunk::enter_nested_label_scope(&mut ctx.labels);
                    ctx.chunk.set_source_name(ctx.source_name);
                    let saved_function = ctx.current_function;
                    let saved_local_count = ctx.scope.local_count;
                    ctx.current_function = Some(function_index);
                    ctx.scope.begin_scope();
                    for p in &["path", "required_keys", "model_config", "parent_field_name"]
                        [..param_count]
                    {
                        ctx.scope.declare_local(p);
                    }
                    let this_slot = ctx.scope.declare_local("this");
                    // Ensure class name is in chunk.global_names first so update_chunk_indices_from_names can patch LoadGlobal(class_global_index) correctly when the module is imported.
                    ctx.chunk
                        .global_names
                        .insert(class_global_index, name.clone());
                    ctx.chunk
                        .global_names
                        .insert(supercall_global_index, super_callable_name.clone());
                    // Nested specs for load_env are read at runtime from this class object's "__nested_specs"
                    // (populated during class init) so bytecode always matches the live class metadata.
                    // When superclass is Settings: super call is always load_env(path, required_keys, model_config, nested_specs, parent_field_name). If model_config (arg 2) is Null, load from __constructing_class__ (e.g. default_factory).
                    if superclass_name == "Settings" {
                        ctx.chunk.write_with_line(OpCode::LoadLocal(0), *line);
                        ctx.chunk.write_with_line(OpCode::LoadLocal(1), *line);
                        // Third arg: use LoadLocal(2) unless it is Null, then use __constructing_class__["model_config"]
                        ctx.chunk.write_with_line(OpCode::LoadLocal(2), *line);
                        let null_const = ctx.chunk.add_constant(Value::Null);
                        ctx.chunk
                            .write_with_line(OpCode::Constant(null_const), *line);
                        ctx.chunk.write_with_line(OpCode::Equal, *line);
                        let use_arg_label = ctx.labels.create_label();
                        ctx.labels
                            .emit_jump(ctx.chunk, *line, true, use_arg_label)?; // JumpIfFalse: when model_config != Null, jump to use LoadLocal(2)
                        ctx.chunk.global_names.insert(
                            MODEL_CONFIG_CLASS_LOAD_INDEX,
                            CONSTRUCTING_CLASS_GLOBAL_NAME.to_string(),
                        );
                        ctx.chunk.write_with_line(
                            OpCode::LoadGlobal(MODEL_CONFIG_CLASS_LOAD_INDEX),
                            *line,
                        );
                        let model_config_name_const = ctx
                            .chunk
                            .add_constant(Value::String("model_config".to_string()));
                        ctx.chunk
                            .write_with_line(OpCode::Constant(model_config_name_const), *line);
                        ctx.chunk.write_with_line(OpCode::GetArrayElement, *line);
                        let after_label = ctx.labels.create_label();
                        ctx.labels.emit_jump(ctx.chunk, *line, false, after_label)?;
                        ctx.labels.mark_label(use_arg_label, ctx.chunk.code.len());
                        ctx.chunk.write_with_line(OpCode::LoadLocal(2), *line);
                        ctx.labels.mark_label(after_label, ctx.chunk.code.len());
                        // Settings.__call__/load_env: (path, rk, mc, nested_specs, parent_field_name).
                        let nested_specs_key_const = ctx
                            .chunk
                            .add_constant(Value::String("__nested_specs".to_string()));
                        ctx.chunk
                            .write_with_line(OpCode::LoadGlobal(class_global_index), *line);
                        ctx.chunk
                            .write_with_line(OpCode::Constant(nested_specs_key_const), *line);
                        ctx.chunk.write_with_line(OpCode::GetArrayElement, *line);
                        ctx.chunk.write_with_line(OpCode::LoadLocal(3), *line);
                        ctx.chunk
                            .write_with_line(OpCode::LoadGlobal(supercall_global_index), *line);
                        ctx.chunk.write_with_line(OpCode::Call(5), *line);
                    } else if is_settings_chain {
                        // Same third-arg logic as super(Settings): use LoadLocal(2) when non-Null, else __constructing_class__["model_config"] (so module call-site expansion and single-file default_factory both work).
                        ctx.chunk.write_with_line(OpCode::LoadLocal(0), *line);
                        // Parent ctor validates env against the *superclass's* required keys (not the subclass's).
                        let parent_required_keys_val = ctx
                            .class_required_keys_value
                            .get(superclass_name)
                            .cloned()
                            .unwrap_or_else(|| Value::Array(Rc::new(RefCell::new(Vec::new()))));
                        let parent_rk_const = ctx.chunk.add_constant(parent_required_keys_val);
                        ctx.chunk
                            .write_with_line(OpCode::Constant(parent_rk_const), *line);
                        ctx.chunk.write_with_line(OpCode::LoadLocal(2), *line);
                        let null_const_sc = ctx.chunk.add_constant(Value::Null);
                        ctx.chunk
                            .write_with_line(OpCode::Constant(null_const_sc), *line);
                        ctx.chunk.write_with_line(OpCode::Equal, *line);
                        let use_arg_label_sc = ctx.labels.create_label();
                        ctx.labels
                            .emit_jump(ctx.chunk, *line, true, use_arg_label_sc)?;
                        ctx.chunk.global_names.insert(
                            MODEL_CONFIG_CLASS_LOAD_INDEX,
                            CONSTRUCTING_CLASS_GLOBAL_NAME.to_string(),
                        );
                        ctx.chunk.write_with_line(
                            OpCode::LoadGlobal(MODEL_CONFIG_CLASS_LOAD_INDEX),
                            *line,
                        );
                        let model_config_name_const_sc = ctx
                            .chunk
                            .add_constant(Value::String("model_config".to_string()));
                        ctx.chunk
                            .write_with_line(OpCode::Constant(model_config_name_const_sc), *line);
                        ctx.chunk.write_with_line(OpCode::GetArrayElement, *line);
                        let after_label_sc = ctx.labels.create_label();
                        ctx.labels
                            .emit_jump(ctx.chunk, *line, false, after_label_sc)?;
                        ctx.labels
                            .mark_label(use_arg_label_sc, ctx.chunk.code.len());
                        ctx.chunk.write_with_line(OpCode::LoadLocal(2), *line);
                        ctx.labels.mark_label(after_label_sc, ctx.chunk.code.len());
                        ctx.chunk.write_with_line(OpCode::LoadLocal(3), *line);
                        ctx.chunk
                            .write_with_line(OpCode::LoadGlobal(supercall_global_index), *line);
                        ctx.chunk.write_with_line(OpCode::Call(4), *line);
                    } else {
                        // VM Call pops callee first (top), then args: stack must be [arg, callee]
                        ctx.chunk.write_with_line(OpCode::LoadLocal(0), *line);
                        ctx.chunk
                            .write_with_line(OpCode::LoadGlobal(supercall_global_index), *line);
                        ctx.chunk.write_with_line(OpCode::Call(1), *line);
                    }
                    ctx.chunk
                        .write_with_line(OpCode::StoreLocal(this_slot), *line);
                    // Update __class_name, name, and __superclass when subclassing (e.g. Base(Table)); parent may return object with its own __class_name
                    if superclass_name != "Settings" {
                        let class_name_const = ctx.chunk.add_constant(Value::String(name.clone()));
                        ctx.chunk
                            .write_with_line(OpCode::Constant(class_name_const), *line);
                        let class_key_const = ctx
                            .chunk
                            .add_constant(Value::String("__class_name".to_string()));
                        ctx.chunk
                            .write_with_line(OpCode::Constant(class_key_const), *line);
                        ctx.chunk
                            .write_with_line(OpCode::LoadLocal(this_slot), *line);
                        ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                        ctx.chunk
                            .write_with_line(OpCode::StoreLocal(this_slot), *line);
                        // Also set "name" so @class.name returns the subclass name (e.g. for __tablename__)
                        let name_key_const =
                            ctx.chunk.add_constant(Value::String("name".to_string()));
                        ctx.chunk
                            .write_with_line(OpCode::Constant(class_name_const), *line);
                        ctx.chunk
                            .write_with_line(OpCode::Constant(name_key_const), *line);
                        ctx.chunk
                            .write_with_line(OpCode::LoadLocal(this_slot), *line);
                        ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                        ctx.chunk
                            .write_with_line(OpCode::StoreLocal(this_slot), *line);
                        let super_const = ctx
                            .chunk
                            .add_constant(Value::String(superclass_name.clone()));
                        ctx.chunk
                            .write_with_line(OpCode::Constant(super_const), *line);
                        let super_key_const = ctx
                            .chunk
                            .add_constant(Value::String("__superclass".to_string()));
                        ctx.chunk
                            .write_with_line(OpCode::Constant(super_key_const), *line);
                        ctx.chunk
                            .write_with_line(OpCode::LoadLocal(this_slot), *line);
                        ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                        ctx.chunk
                            .write_with_line(OpCode::StoreLocal(this_slot), *line);
                        emit_instance_extends_table(ctx, *line, this_slot, name);
                    }
                    emit_instance_class_reference(ctx, *line, this_slot, class_global_index);
                    // For Settings subclasses: fill missing fields that have default_factory (e.g. db: DatabaseConfig = Field(default_factory=DatabaseConfig))
                    // Must match nested_specs/all_fields_iter: fields without `public:` live in private_fields; they still need default_factory emission.
                    if is_settings_chain {
                        for f in private_fields
                            .iter()
                            .chain(protected_fields.iter())
                            .chain(public_fields.iter())
                        {
                            if let Some(factory_name) =
                                extract_default_factory_name(&f.default_value)
                            {
                                let factory_global_index = *ctx.scope.globals.get(&factory_name).ok_or_else(|| LangError::ParseError {
                            message: format!("default_factory '{}' not found in scope for field '{}'", factory_name, f.name),
                    line: *line,
                    file: None,
                })?;
                                ctx.chunk
                                    .global_names
                                    .insert(factory_global_index, factory_name.clone());
                                let skip_label = ctx.labels.create_label();
                                let field_name_const =
                                    ctx.chunk.add_constant(Value::String(f.name.clone()));
                                // if result[field] is null, set result[field] = factory(path). LoadLocal(0) = path; after merge, LoadGlobal(factory_global_index) resolves to caller's class slot.
                                ctx.chunk
                                    .write_with_line(OpCode::LoadLocal(this_slot), *line);
                                ctx.chunk
                                    .write_with_line(OpCode::Constant(field_name_const), *line);
                                ctx.chunk.write_with_line(OpCode::GetArrayElement, *line);
                                let null_const = ctx.chunk.add_constant(Value::Null);
                                ctx.chunk
                                    .write_with_line(OpCode::Constant(null_const), *line);
                                ctx.chunk.write_with_line(OpCode::Equal, *line);
                                ctx.labels.emit_jump(ctx.chunk, *line, true, skip_label)?;
                                ctx.chunk.write_with_line(OpCode::LoadLocal(0), *line);
                                // Nested Settings ctor: pass nested class model_config from its class object so load_env uses the correct env_prefix (e.g. DB__), not outer __constructing_class__ (APP__).
                                let factory_required_keys =
                                    ctx.class_required_keys_value.get(&factory_name).cloned();
                                let factory_ctor_name = format!("{}::new_1", factory_name);
                                let factory_ctor_global =
                                    ctx.scope.globals.get(&factory_ctor_name).copied();
                                if let (Some(required_keys_value), Some(_real_ctor_global)) =
                                    (factory_required_keys, factory_ctor_global)
                                {
                                    // Dedicated slot for this LoadGlobal so chunk.global_names does not collide
                                    // with the enclosing class constructor's index. Do not re-key
                                    // `factory_ctor_name` in scope.globals — that orphaned the real ctor slot.
                                    let ctor_slot = ctx
                                        .scope
                                        .globals
                                        .values()
                                        .copied()
                                        .max()
                                        .unwrap_or(0)
                                        .saturating_add(1);
                                    ctx.scope.globals.insert(
                                        format!(
                                            "__settings_default_factory__{}__{}",
                                            factory_ctor_name.replace("::", "_"),
                                            ctor_slot
                                        ),
                                        ctor_slot,
                                    );
                                    ctx.chunk
                                        .global_names
                                        .insert(ctor_slot, factory_ctor_name.clone());
                                    let req_const = ctx.chunk.add_constant(required_keys_value);
                                    ctx.chunk
                                        .write_with_line(OpCode::Constant(req_const), *line);
                                    let mc_key_const = ctx
                                        .chunk
                                        .add_constant(Value::String("model_config".to_string()));
                                    ctx.chunk.write_with_line(
                                        OpCode::LoadGlobal(factory_global_index),
                                        *line,
                                    );
                                    ctx.chunk
                                        .write_with_line(OpCode::Constant(mc_key_const), *line);
                                    ctx.chunk.write_with_line(OpCode::GetArrayElement, *line);
                                    ctx.chunk
                                        .write_with_line(OpCode::Constant(field_name_const), *line);
                                    ctx.chunk
                                        .write_with_line(OpCode::LoadGlobal(ctor_slot), *line);
                                    ctx.chunk.write_with_line(OpCode::Call(4), *line);
                                } else {
                                    ctx.chunk.write_with_line(
                                        OpCode::LoadGlobal(factory_global_index),
                                        *line,
                                    );
                                    ctx.chunk.write_with_line(OpCode::Call(1), *line);
                                }
                                ctx.chunk
                                    .write_with_line(OpCode::Constant(field_name_const), *line);
                                ctx.chunk
                                    .write_with_line(OpCode::LoadLocal(this_slot), *line);
                                ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                                // SetArrayElement leaves the container on the stack; StoreLocal matches
                                // Field(default=...) init below so nested default_factory loops cannot corrupt stack depth.
                                ctx.chunk
                                    .write_with_line(OpCode::StoreLocal(this_slot), *line);
                                ctx.labels.mark_label(skip_label, ctx.chunk.code.len());
                            }
                        }
                    }
                    // Settings subclasses: init private/protected/public fields that have Field(default=<literal>) so s.debug etc. get the value.
                    if is_settings_chain {
                        for field in private_fields
                            .iter()
                            .chain(protected_fields.iter())
                            .chain(public_fields.iter())
                        {
                            if let Some(ref _default_expr) = field.default_value {
                                if let Some(constant_value) =
                                    extract_field_default_value(&field.default_value)
                                {
                                    let const_index = ctx.chunk.add_constant(constant_value);
                                    ctx.chunk
                                        .write_with_line(OpCode::Constant(const_index), *line);
                                    let field_name_index =
                                        ctx.chunk.add_constant(Value::String(field.name.clone()));
                                    ctx.chunk
                                        .write_with_line(OpCode::Constant(field_name_index), *line);
                                    ctx.chunk
                                        .write_with_line(OpCode::LoadLocal(this_slot), *line);
                                    ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                                    ctx.chunk
                                        .write_with_line(OpCode::StoreLocal(this_slot), *line);
                                }
                            }
                        }
                    }
                    // Settings subclasses: set __private_fields and __private_field_defining_class so VM can enforce private field access (e.g. Security with private code).
                    if is_settings_chain && !private_fields.is_empty() {
                        let private_field_names: Vec<String> =
                            private_fields.iter().map(|f| f.name.clone()).collect();
                        let defining_class_map: HashMap<String, String> = private_fields
                            .iter()
                            .map(|f| (f.name.clone(), name.clone()))
                            .collect();
                        emit_instance_private_metadata(
                            ctx,
                            *line,
                            this_slot,
                            name,
                            &private_field_names,
                            &defining_class_map,
                        );
                    }
                    // Re-insert class name after default_factory loop. Keep MODEL_CONFIG_CLASS_LOAD_INDEX as "__constructing_class__" so constructor loads from executor-set slot (same slot for all Settings subclasses).
                    ctx.chunk
                        .global_names
                        .insert(class_global_index, name.clone());
                    for (_, method) in methods
                        .iter()
                        .filter(|m| !m.is_special_method())
                        .enumerate()
                    {
                        if let Some(&method_function_index) = method_indices.get(&method.name) {
                            let method_function_const = ctx
                                .chunk
                                .add_constant(Value::Function(method_function_index));
                            ctx.chunk
                                .write_with_line(OpCode::Constant(method_function_const), *line);
                            let method_name_const =
                                ctx.chunk.add_constant(Value::String(method.name.clone()));
                            ctx.chunk
                                .write_with_line(OpCode::Constant(method_name_const), *line);
                            ctx.chunk
                                .write_with_line(OpCode::LoadLocal(this_slot), *line);
                            ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                            ctx.chunk
                                .write_with_line(OpCode::StoreLocal(this_slot), *line);
                        }
                    }
                    emit_constructor_return(
                        ctx,
                        *line,
                        this_slot,
                        param_count,
                        init_function_index,
                    );
                    nested_chunk::finalize_nested_chunk(
                        &mut ctx.labels,
                        label_ckpt_settings_ctor,
                        ctx.chunk,
                        *line,
                    )?;
                    // Final guarantee: class name in chunk.global_names so update_chunk_indices_from_names patches LoadGlobal(class_global_index) correctly.
                    ctx.chunk
                        .global_names
                        .insert(class_global_index, name.clone());
                    ctx.functions[function_index].chunk =
                        std::mem::replace(&mut *ctx.chunk, saved_chunk);
                    ctx.scope.end_scope();
                    ctx.current_function = saved_function;
                    ctx.scope.local_count = saved_local_count;
                    ctx.chunk
                        .global_names
                        .insert(global_index, constructor_name.clone());
                    let constructor_constant_index =
                        ctx.chunk.add_constant(Value::Function(function_index));
                    ctx.chunk
                        .write_with_line(OpCode::Constant(constructor_constant_index), *line);
                    ctx.chunk
                        .write_with_line(OpCode::StoreGlobal(global_index), *line);

                    // Всегда генерируем неявный new_0 для подкласса.
                    // Для подклассов Settings: new_0 вызывает свой new_1("") (settings_env не экспортирует Settings::new_0).
                    // Для остальных: new_0 вызывает parent::new_0(); parent::new_0 добавляем в scope при необходимости для merge.
                    let constructor_name_0 = format!("{}::new_0", name);
                    let global_index_0 = ctx.scope.globals.len();
                    ctx.scope
                        .globals
                        .insert(constructor_name_0.clone(), global_index_0);
                    ctx.chunk
                        .global_names
                        .insert(global_index_0, constructor_name_0.clone());
                    let constructor_function_0 = Function::new(constructor_name_0.clone(), 0);
                    let function_index_0 = ctx.functions.len();
                    ctx.functions.push(constructor_function_0.clone());
                    ctx.function_names.push(constructor_name_0.clone());
                    let saved_chunk_0 =
                        std::mem::replace(&mut *ctx.chunk, constructor_function_0.chunk.clone());
                    let label_ckpt_new_0_implicit = nested_chunk::checkpoint_labels(&ctx.labels);
                    nested_chunk::enter_nested_label_scope(&mut ctx.labels);
                    ctx.chunk.set_source_name(ctx.source_name);
                    let saved_function_0 = ctx.current_function;
                    ctx.current_function = Some(function_index_0);
                    ctx.scope.begin_scope();
                    let this_slot_0 = ctx.scope.declare_local("this");
                    if is_settings_chain {
                        // ConfigApp::new_0() => ConfigApp::new_1("", required_keys, model_config)
                        let env_prefix_0 =
                            extract_env_prefix_from_class_vars(public_variables, private_variables);
                        let required_env_keys_0: Vec<String> = all_fields_iter()
                            .filter(|f| field_required_for_env(f))
                            .map(|f| {
                                if env_prefix_0.is_some() {
                                    f.name.to_lowercase()
                                } else {
                                    format!(
                                        "{}{}",
                                        env_prefix_0
                                            .as_ref()
                                            .map(|p| p.as_str())
                                            .unwrap_or("")
                                            .to_lowercase(),
                                        f.name.to_lowercase()
                                    )
                                }
                            })
                            .collect();
                        let required_keys_value_0 = Value::Array(Rc::new(RefCell::new(
                            required_env_keys_0
                                .iter()
                                .map(|k| Value::String(k.clone()))
                                .collect(),
                        )));
                        let required_keys_const_0 = ctx.chunk.add_constant(required_keys_value_0);
                        let model_config_name_const_0 = ctx
                            .chunk
                            .add_constant(Value::String("model_config".to_string()));
                        ctx.chunk.global_names.insert(
                            MODEL_CONFIG_CLASS_LOAD_INDEX,
                            CONSTRUCTING_CLASS_GLOBAL_NAME.to_string(),
                        );
                        let empty_str_const_0 =
                            ctx.chunk.add_constant(Value::String(String::new()));
                        ctx.chunk
                            .write_with_line(OpCode::Constant(empty_str_const_0), *line);
                        ctx.chunk
                            .write_with_line(OpCode::Constant(required_keys_const_0), *line);
                        ctx.chunk.write_with_line(
                            OpCode::LoadGlobal(MODEL_CONFIG_CLASS_LOAD_INDEX),
                            *line,
                        );
                        ctx.chunk
                            .write_with_line(OpCode::Constant(model_config_name_const_0), *line);
                        ctx.chunk.write_with_line(OpCode::GetArrayElement, *line);
                        let null_const_0 = ctx.chunk.add_constant(Value::Null);
                        ctx.chunk
                            .write_with_line(OpCode::Constant(null_const_0), *line);
                        ctx.chunk
                            .global_names
                            .insert(global_index, constructor_name.clone());
                        ctx.chunk
                            .write_with_line(OpCode::LoadGlobal(global_index), *line);
                        ctx.chunk.write_with_line(OpCode::Call(4), *line);
                    } else {
                        let parent_new_0_name = format!("{}::new_0", superclass_name);
                        let parent_new_0_idx =
                            if let Some(&idx) = ctx.scope.globals.get(&parent_new_0_name) {
                                idx
                            } else {
                                let idx = ctx.scope.globals.len();
                                ctx.scope.globals.insert(parent_new_0_name.clone(), idx);
                                ctx.chunk
                                    .global_names
                                    .insert(idx, parent_new_0_name.clone());
                                idx
                            };
                        ctx.chunk
                            .global_names
                            .insert(parent_new_0_idx, parent_new_0_name.clone());
                        ctx.chunk
                            .write_with_line(OpCode::LoadGlobal(parent_new_0_idx), *line);
                        ctx.chunk.write_with_line(OpCode::Call(0), *line);
                    }
                    ctx.chunk
                        .write_with_line(OpCode::StoreLocal(this_slot_0), *line);
                    let class_name_const_0 = ctx.chunk.add_constant(Value::String(name.clone()));
                    let class_key_const_0 = ctx
                        .chunk
                        .add_constant(Value::String("__class_name".to_string()));
                    ctx.chunk
                        .write_with_line(OpCode::Constant(class_name_const_0), *line);
                    ctx.chunk
                        .write_with_line(OpCode::Constant(class_key_const_0), *line);
                    ctx.chunk
                        .write_with_line(OpCode::LoadLocal(this_slot_0), *line);
                    ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                    ctx.chunk
                        .write_with_line(OpCode::StoreLocal(this_slot_0), *line);
                    ctx.chunk
                        .global_names
                        .insert(class_global_index, name.clone());
                    emit_instance_class_reference(ctx, *line, this_slot_0, class_global_index);
                    emit_constructor_return(ctx, *line, this_slot_0, 0, init_function_index);
                    nested_chunk::finalize_nested_chunk(
                        &mut ctx.labels,
                        label_ckpt_new_0_implicit,
                        ctx.chunk,
                        *line,
                    )?;
                    ctx.functions[function_index_0].chunk =
                        std::mem::replace(&mut *ctx.chunk, saved_chunk_0);
                    ctx.scope.end_scope();
                    ctx.current_function = saved_function_0;
                    ctx.chunk
                        .global_names
                        .insert(global_index_0, constructor_name_0.clone());
                    let constructor_constant_index_0 =
                        ctx.chunk.add_constant(Value::Function(function_index_0));
                    ctx.chunk
                        .write_with_line(OpCode::Constant(constructor_constant_index_0), *line);
                    ctx.chunk
                        .write_with_line(OpCode::StoreGlobal(global_index_0), *line);
                    ctx.class_constructor
                        .insert(name.clone(), (constructor_name_0.clone(), function_index_0));
                } // end if let Some(super_callable)
            } // end else (path-based implicit constructor)
        } else if superclass.is_none() && constructors.is_empty() {
            // Неявный параметрный конструктор C::new_0 для классов без суперкласса и без явных конструкторов
            let constructor_name = format!("{}::new_0", name);
            let mut constructor_function = Function::new(constructor_name.clone(), 0);
            constructor_function.param_names = vec![];
            constructor_function.param_types = vec![];

            let function_index = ctx.functions.len();
            ctx.functions.push(constructor_function.clone());
            ctx.function_names.push(constructor_name.clone());

            let global_index = ctx.scope.globals.len();
            ctx.scope
                .globals
                .insert(constructor_name.clone(), global_index);
            ctx.chunk
                .global_names
                .insert(global_index, constructor_name.clone());

            let saved_chunk =
                std::mem::replace(&mut *ctx.chunk, constructor_function.chunk.clone());
            let label_ckpt_implicit_new_0 = nested_chunk::checkpoint_labels(&ctx.labels);
            nested_chunk::enter_nested_label_scope(&mut ctx.labels);
            ctx.chunk.set_source_name(ctx.source_name);
            let saved_function = ctx.current_function;
            let saved_local_count = ctx.scope.local_count;
            let saved_method_object_temps = ctx.scope.snapshot_method_object_temps();

            ctx.current_function = Some(function_index);
            ctx.scope.local_count = 0;
            ctx.scope.reset_method_object_temps();
            ctx.scope.begin_scope();

            let this_slot = ctx.scope.declare_local("this");
            ctx.chunk
                .global_names
                .insert(class_global_index, name.clone());

            // Создать пустой объект экземпляра
            ctx.chunk.write_with_line(OpCode::MakeObject(0), *line);
            ctx.chunk
                .write_with_line(OpCode::StoreLocal(this_slot), *line);

            // __class_name
            let class_name_const = ctx.chunk.add_constant(Value::String(name.clone()));
            let class_key_const = ctx
                .chunk
                .add_constant(Value::String("__class_name".to_string()));
            ctx.chunk
                .write_with_line(OpCode::Constant(class_name_const), *line);
            ctx.chunk
                .write_with_line(OpCode::Constant(class_key_const), *line);
            ctx.chunk
                .write_with_line(OpCode::LoadLocal(this_slot), *line);
            ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
            ctx.chunk
                .write_with_line(OpCode::StoreLocal(this_slot), *line);

            // __class — ссылка на объект класса
            emit_instance_class_reference(ctx, *line, this_slot, class_global_index);

            // Скопировать переменные уровня класса с объекта класса на экземпляр
            for var in private_variables
                .iter()
                .chain(protected_variables.iter())
                .chain(public_variables.iter())
            {
                ctx.chunk
                    .write_with_line(OpCode::LoadGlobal(class_global_index), *line);
                let var_name_const = ctx.chunk.add_constant(Value::String(var.name.clone()));
                ctx.chunk
                    .write_with_line(OpCode::Constant(var_name_const), *line);
                ctx.chunk.write_with_line(OpCode::GetArrayElement, *line);
                ctx.chunk
                    .write_with_line(OpCode::Constant(var_name_const), *line);
                ctx.chunk
                    .write_with_line(OpCode::LoadLocal(this_slot), *line);
                ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                ctx.chunk
                    .write_with_line(OpCode::StoreLocal(this_slot), *line);
            }

            // Привязать методы к экземпляру
            for (_, method) in methods
                .iter()
                .filter(|m| !m.is_special_method())
                .enumerate()
            {
                if let Some(&method_function_index) = method_indices.get(&method.name) {
                    let method_function_const = ctx
                        .chunk
                        .add_constant(Value::Function(method_function_index));
                    ctx.chunk
                        .write_with_line(OpCode::Constant(method_function_const), *line);
                    let method_name_const =
                        ctx.chunk.add_constant(Value::String(method.name.clone()));
                    ctx.chunk
                        .write_with_line(OpCode::Constant(method_name_const), *line);
                    ctx.chunk
                        .write_with_line(OpCode::LoadLocal(this_slot), *line);
                    ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                    ctx.chunk
                        .write_with_line(OpCode::StoreLocal(this_slot), *line);
                }
            }

            emit_constructor_return(ctx, *line, this_slot, 0, init_function_index);

            nested_chunk::finalize_nested_chunk(
                &mut ctx.labels,
                label_ckpt_implicit_new_0,
                ctx.chunk,
                *line,
            )?;

            ctx.functions[function_index].chunk = std::mem::replace(&mut *ctx.chunk, saved_chunk);
            ctx.scope.end_scope();
            ctx.current_function = saved_function;
            ctx.scope.local_count = saved_local_count;
            ctx.scope
                .restore_method_object_temps(saved_method_object_temps);

            ctx.chunk
                .global_names
                .insert(global_index, constructor_name.clone());
            let constructor_constant_index =
                ctx.chunk.add_constant(Value::Function(function_index));
            ctx.chunk
                .write_with_line(OpCode::Constant(constructor_constant_index), *line);
            ctx.chunk
                .write_with_line(OpCode::StoreGlobal(global_index), *line);

            ctx.class_constructor
                .insert(name.clone(), (constructor_name.clone(), function_index));
        }

        // Build constructor names: use type suffix when all params have types, to support overloading by type
        for constructor in constructors_to_compile {
            let constructor_name = constructor_function_name(name, &constructor.params);

            // Создаем функцию для конструктора
            let mut constructor_function =
                Function::new(constructor_name.clone(), constructor.params.len());
            constructor_function.param_names =
                constructor.params.iter().map(|p| p.name.clone()).collect();
            constructor_function.param_types = constructor
                .params
                .iter()
                .map(|p| p.type_annotation.clone())
                .collect();

            let signature_param_names: Vec<String> =
                constructor.params.iter().map(|p| p.name.clone()).collect();
            let mut default_values = Vec::with_capacity(constructor.params.len());
            for param in &constructor.params {
                if let Some(ref default_expr) = param.default_value {
                    let constant_value = crate::compiler::defaults::resolve_default_param_value(
                        default_expr,
                        &param.name,
                        &signature_param_names,
                        ctx.compile_time_bindings,
                        ctx.source_name,
                    )?;
                    default_values.push(Some(constant_value));
                } else {
                    default_values.push(None);
                }
            }
            constructor_function.default_values = default_values;
            let ctor_params: Vec<&Param> = constructor.params.iter().collect();
            set_variadic_indices(&mut constructor_function, &ctor_params, 0);

            // Сохраняем функцию
            let function_index = ctx.functions.len();
            ctx.functions.push(constructor_function.clone());
            ctx.function_names.push(constructor_name.clone());

            // Регистрируем конструктор в глобальной области видимости
            let global_index = ctx.scope.globals.len();
            ctx.scope
                .globals
                .insert(constructor_name.clone(), global_index);
            // Также регистрируем в chunk.global_names для экспорта из модулей
            ctx.chunk
                .global_names
                .insert(global_index, constructor_name.clone());

            // Компилируем тело конструктора
            let saved_chunk =
                std::mem::replace(&mut *ctx.chunk, constructor_function.chunk.clone());
            let label_ckpt_explicit_ctor = nested_chunk::checkpoint_labels(&ctx.labels);
            nested_chunk::enter_nested_label_scope(&mut ctx.labels);
            ctx.chunk.set_source_name(ctx.source_name);
            let saved_function = ctx.current_function;
            let saved_local_count = ctx.scope.local_count;
            let saved_method_object_temps = ctx.scope.snapshot_method_object_temps();

            ctx.current_function = Some(function_index);
            ctx.scope.local_count = 0;
            ctx.scope.reset_method_object_temps();
            ctx.scope.begin_scope();

            // Параметры конструктора будут в локальных слотах, начиная с 0
            for param in &constructor.params {
                ctx.scope.declare_local(&param.name);
            }

            let this_slot = ctx.scope.declare_local("this");
            assert_eq!(
                this_slot,
                constructor.params.len(),
                "constructor '{}': this_slot ({}) must equal arity ({})",
                constructor_name,
                this_slot,
                constructor.params.len()
            );
            // Ensure class name is in chunk.global_names so update_chunk_indices_from_names can patch LoadGlobal(class_global_index) correctly when the module is imported.
            ctx.chunk
                .global_names
                .insert(class_global_index, name.clone());

            // Track how many statements to skip when compiling body
            // (1 when explicit super() in body was already compiled)
            let mut body_skip_count: usize = 0;
            let mut same_class_delegated = false;

            if let Some(ref super_name) = superclass {
                if let Some(ref delegate_args) = constructor.delegate_args {
                    let arity = delegate_args.len();
                    // Если суперкласс — класс, вызываем его конструктор (Parent::new_N); иначе — функцию (Base)
                    let (super_callable_name, supercall_global_index) = {
                        let parent_constructor = format!("{}::new_{}", super_name, arity);
                        if let Some(&idx) = ctx.scope.globals.get(&parent_constructor) {
                            (parent_constructor, idx)
                        } else {
                            let idx = *ctx.scope.globals.get(super_name).ok_or_else(|| {
                                LangError::ParseError {
                                    message: format!(
                                        "Superclass '{}' not found in scope",
                                        super_name
                                    ),
                                    line: *line,
                                    file: None,
                                }
                            })?;
                            (super_name.clone(), idx)
                        }
                    };
                    ctx.chunk
                        .global_names
                        .insert(supercall_global_index, super_callable_name);
                    // VM Call pops callee first (top), then args: stack must be [arg1, ..., argN, callee]
                    for arg_expr in delegate_args.iter() {
                        expr::compile_expr(ctx, arg_expr)?;
                    }
                    ctx.chunk
                        .write_with_line(OpCode::LoadGlobal(supercall_global_index), *line);
                    ctx.chunk.write_with_line(OpCode::Call(arity), *line);
                    ctx.chunk
                        .write_with_line(OpCode::StoreLocal(this_slot), *line);
                    // Instance created by parent; set __class_name and __private_fields (merged with parent)
                    let parent_private = ctx
                        .class_private_fields
                        .get(super_name)
                        .cloned()
                        .unwrap_or_default();
                    let merged_private: Vec<String> = parent_private
                        .iter()
                        .chain(private_field_names.iter())
                        .cloned()
                        .collect();
                    let mut defining_class: HashMap<String, String> = HashMap::new();
                    for f in &parent_private {
                        defining_class.insert(f.clone(), super_name.clone());
                    }
                    for f in &private_field_names {
                        defining_class.insert(f.clone(), name.clone());
                    }
                    emit_instance_private_metadata(
                        ctx,
                        *line,
                        this_slot,
                        name,
                        &merged_private,
                        &defining_class,
                    );
                    emit_instance_extends_table(ctx, *line, this_slot, name);
                    let parent_protected = ctx
                        .class_protected_fields
                        .get(super_name)
                        .cloned()
                        .unwrap_or_default();
                    let merged_protected: Vec<String> = parent_protected
                        .iter()
                        .chain(protected_field_names.iter())
                        .cloned()
                        .collect();
                    emit_instance_protected_metadata(ctx, *line, this_slot, &merged_protected);
                    let parent_private_methods = ctx
                        .class_private_methods
                        .get(super_name)
                        .cloned()
                        .unwrap_or_default();
                    let merged_private_methods: Vec<String> = parent_private_methods
                        .iter()
                        .chain(private_method_names.iter())
                        .cloned()
                        .collect();
                    let mut method_defining_class: HashMap<String, String> = HashMap::new();
                    for m in &parent_private_methods {
                        method_defining_class.insert(m.clone(), super_name.clone());
                    }
                    for m in &private_method_names {
                        method_defining_class.insert(m.clone(), name.clone());
                    }
                    emit_instance_private_methods_metadata(
                        ctx,
                        *line,
                        this_slot,
                        &merged_private_methods,
                        &method_defining_class,
                    );
                    let parent_protected_methods = ctx
                        .class_protected_methods
                        .get(super_name)
                        .cloned()
                        .unwrap_or_default();
                    let merged_protected_methods: Vec<String> = parent_protected_methods
                        .iter()
                        .chain(protected_method_names.iter())
                        .cloned()
                        .collect();
                    emit_instance_protected_methods_metadata(
                        ctx,
                        *line,
                        this_slot,
                        &merged_protected_methods,
                    );
                    emit_instance_class_reference(ctx, *line, this_slot, class_global_index);
                } else {
                    // No delegate_args - check for explicit super(args) in body
                    // The first statement MUST be super(args) when extending a class
                    let super_args: Vec<Arg> = if !constructor.body.is_empty() {
                        if let Stmt::Expr {
                            expr: Expr::SuperCall { args, .. },
                            ..
                        } = &constructor.body[0]
                        {
                            // First statement is super(args) - extract args and skip it in body
                            body_skip_count = 1;
                            args.clone()
                        } else {
                            // First statement is NOT super() - error
                            return Err(LangError::ParseError {
                                message: format!("Class '{}' extends '{}' but does not call super(...) as the first statement in constructor", name, super_name),
                                line: constructor.line,
                                file: None,
                            });
                        }
                    } else {
                        // Empty body - no super() call
                        return Err(LangError::ParseError {
                            message: format!(
                                "Class '{}' extends '{}' but does not call super(...)",
                                name, super_name
                            ),
                            line: constructor.line,
                            file: None,
                        });
                    };

                    // Check for duplicate super() calls in the rest of the body
                    for stmt in constructor.body.iter().skip(1) {
                        if let Stmt::Expr {
                            expr: Expr::SuperCall { .. },
                            line: stmt_line,
                        } = stmt
                        {
                            return Err(LangError::ParseError {
                                message: "super() must be called exactly once and as the first statement in constructor".to_string(),
                                line: *stmt_line,
                                file: None,
                            });
                        }
                    }

                    let arity = super_args.len();
                    // Resolve parent constructor
                    let (super_callable_name, supercall_global_index) = {
                        let parent_constructor = format!("{}::new_{}", super_name, arity);
                        if let Some(&idx) = ctx.scope.globals.get(&parent_constructor) {
                            (parent_constructor, idx)
                        } else {
                            let idx = *ctx.scope.globals.get(super_name).ok_or_else(|| {
                                LangError::ParseError {
                                    message: format!(
                                        "Superclass '{}' not found in scope",
                                        super_name
                                    ),
                                    line: *line,
                                    file: None,
                                }
                            })?;
                            (super_name.clone(), idx)
                        }
                    };
                    ctx.chunk
                        .global_names
                        .insert(supercall_global_index, super_callable_name);

                    // Compile super() arguments
                    for arg in super_args.iter() {
                        match arg {
                            Arg::Positional(arg_expr) => expr::compile_expr(ctx, arg_expr)?,
                            Arg::Named { value, .. } => expr::compile_expr(ctx, value)?,
                            Arg::UnpackObject(expr) | Arg::UnpackArray(expr) => {
                                expr::compile_expr(ctx, expr)?
                            }
                        }
                    }
                    ctx.chunk
                        .write_with_line(OpCode::LoadGlobal(supercall_global_index), *line);
                    ctx.chunk.write_with_line(OpCode::Call(arity), *line);
                    ctx.chunk
                        .write_with_line(OpCode::StoreLocal(this_slot), *line);

                    // Emit metadata (merged with parent)
                    let parent_private = ctx
                        .class_private_fields
                        .get(super_name)
                        .cloned()
                        .unwrap_or_default();
                    let merged_private: Vec<String> = parent_private
                        .iter()
                        .chain(private_field_names.iter())
                        .cloned()
                        .collect();
                    let mut defining_class: HashMap<String, String> = HashMap::new();
                    for f in &parent_private {
                        defining_class.insert(f.clone(), super_name.clone());
                    }
                    for f in &private_field_names {
                        defining_class.insert(f.clone(), name.clone());
                    }
                    emit_instance_private_metadata(
                        ctx,
                        *line,
                        this_slot,
                        name,
                        &merged_private,
                        &defining_class,
                    );
                    emit_instance_extends_table(ctx, *line, this_slot, name);
                    let parent_protected = ctx
                        .class_protected_fields
                        .get(super_name)
                        .cloned()
                        .unwrap_or_default();
                    let merged_protected: Vec<String> = parent_protected
                        .iter()
                        .chain(protected_field_names.iter())
                        .cloned()
                        .collect();
                    emit_instance_protected_metadata(ctx, *line, this_slot, &merged_protected);
                    let parent_private_methods = ctx
                        .class_private_methods
                        .get(super_name)
                        .cloned()
                        .unwrap_or_default();
                    let merged_private_methods: Vec<String> = parent_private_methods
                        .iter()
                        .chain(private_method_names.iter())
                        .cloned()
                        .collect();
                    let mut method_defining_class: HashMap<String, String> = HashMap::new();
                    for m in &parent_private_methods {
                        method_defining_class.insert(m.clone(), super_name.clone());
                    }
                    for m in &private_method_names {
                        method_defining_class.insert(m.clone(), name.clone());
                    }
                    emit_instance_private_methods_metadata(
                        ctx,
                        *line,
                        this_slot,
                        &merged_private_methods,
                        &method_defining_class,
                    );
                    let parent_protected_methods = ctx
                        .class_protected_methods
                        .get(super_name)
                        .cloned()
                        .unwrap_or_default();
                    let merged_protected_methods: Vec<String> = parent_protected_methods
                        .iter()
                        .chain(protected_method_names.iter())
                        .cloned()
                        .collect();
                    emit_instance_protected_methods_metadata(
                        ctx,
                        *line,
                        this_slot,
                        &merged_protected_methods,
                    );
                    emit_instance_class_reference(ctx, *line, this_slot, class_global_index);
                }
            } else if let Some(ref delegate_args) = constructor.delegate_args {
                same_class_delegated = true;
                call::emit_same_class_delegate(
                    ctx,
                    name,
                    &constructor_name,
                    class_global_index,
                    delegate_args,
                    this_slot,
                    *line,
                )?;
            } else {
                // Создаем пустой объект-экземпляр
                ctx.chunk.write_with_line(OpCode::MakeObject(0), *line);
                ctx.chunk
                    .write_with_line(OpCode::StoreLocal(this_slot), *line);
                let defining_class: HashMap<String, String> = private_field_names
                    .iter()
                    .map(|f| (f.clone(), name.clone()))
                    .collect();
                emit_instance_private_metadata(
                    ctx,
                    *line,
                    this_slot,
                    name,
                    &private_field_names,
                    &defining_class,
                );
                emit_instance_extends_table(ctx, *line, this_slot, name);
                emit_instance_protected_metadata(ctx, *line, this_slot, &protected_field_names);
                let method_defining_class: HashMap<String, String> = private_method_names
                    .iter()
                    .map(|m| (m.clone(), name.clone()))
                    .collect();
                emit_instance_private_methods_metadata(
                    ctx,
                    *line,
                    this_slot,
                    &private_method_names,
                    &method_defining_class,
                );
                emit_instance_protected_methods_metadata(
                    ctx,
                    *line,
                    this_slot,
                    &protected_method_names,
                );
                emit_instance_class_reference(ctx, *line, this_slot, class_global_index);
            }

            if !same_class_delegated {
                // Инициализируем поля значениями по умолчанию
                // Сначала private поля
                for field in private_fields.iter() {
                    if let Some(ref default_expr) = field.default_value {
                        // Вычисляем значение по умолчанию во время компиляции
                        match crate::compiler::constant_fold::evaluate_constant_expr(default_expr) {
                            Ok(Some(constant_value)) => {
                                // Загружаем значение по умолчанию
                                let const_index = ctx.chunk.add_constant(constant_value);
                                ctx.chunk
                                    .write_with_line(OpCode::Constant(const_index), *line);
                                // Загружаем имя поля
                                let field_name_index =
                                    ctx.chunk.add_constant(Value::String(field.name.clone()));
                                ctx.chunk
                                    .write_with_line(OpCode::Constant(field_name_index), *line);
                                // Загружаем this
                                ctx.chunk
                                    .write_with_line(OpCode::LoadLocal(this_slot), *line);
                                // Устанавливаем поле: SetArrayElement ожидает [value, field_name, object] на стеке
                                ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                                // SetArrayElement возвращает обновленный объект, сохраняем его обратно в this
                                ctx.chunk
                                    .write_with_line(OpCode::StoreLocal(this_slot), *line);
                            }
                            Ok(None) => {
                                // Field(default=<literal>) — извлекаем константу и инициализируем поле
                                if let Some(constant_value) =
                                    extract_field_default_value(&field.default_value)
                                {
                                    let const_index = ctx.chunk.add_constant(constant_value);
                                    ctx.chunk
                                        .write_with_line(OpCode::Constant(const_index), *line);
                                    let field_name_index =
                                        ctx.chunk.add_constant(Value::String(field.name.clone()));
                                    ctx.chunk
                                        .write_with_line(OpCode::Constant(field_name_index), *line);
                                    ctx.chunk
                                        .write_with_line(OpCode::LoadLocal(this_slot), *line);
                                    ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                                    ctx.chunk
                                        .write_with_line(OpCode::StoreLocal(this_slot), *line);
                                }
                            }
                            Err(e) => {
                                return Err(e);
                            }
                        }
                    }
                }
                // Затем protected поля
                for field in protected_fields.iter() {
                    if let Some(ref default_expr) = field.default_value {
                        match crate::compiler::constant_fold::evaluate_constant_expr(default_expr) {
                            Ok(Some(constant_value)) => {
                                let const_index = ctx.chunk.add_constant(constant_value);
                                ctx.chunk
                                    .write_with_line(OpCode::Constant(const_index), *line);
                                let field_name_index =
                                    ctx.chunk.add_constant(Value::String(field.name.clone()));
                                ctx.chunk
                                    .write_with_line(OpCode::Constant(field_name_index), *line);
                                ctx.chunk
                                    .write_with_line(OpCode::LoadLocal(this_slot), *line);
                                ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                                ctx.chunk
                                    .write_with_line(OpCode::StoreLocal(this_slot), *line);
                            }
                            Ok(None) => {
                                if let Some(constant_value) =
                                    extract_field_default_value(&field.default_value)
                                {
                                    let const_index = ctx.chunk.add_constant(constant_value);
                                    ctx.chunk
                                        .write_with_line(OpCode::Constant(const_index), *line);
                                    let field_name_index =
                                        ctx.chunk.add_constant(Value::String(field.name.clone()));
                                    ctx.chunk
                                        .write_with_line(OpCode::Constant(field_name_index), *line);
                                    ctx.chunk
                                        .write_with_line(OpCode::LoadLocal(this_slot), *line);
                                    ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                                    ctx.chunk
                                        .write_with_line(OpCode::StoreLocal(this_slot), *line);
                                }
                            }
                            Err(e) => return Err(e),
                        }
                    }
                }
                // Затем public поля
                for field in public_fields.iter() {
                    if let Some(ref default_expr) = field.default_value {
                        // Вычисляем значение по умолчанию во время компиляции
                        match crate::compiler::constant_fold::evaluate_constant_expr(default_expr) {
                            Ok(Some(constant_value)) => {
                                // Загружаем значение по умолчанию
                                let const_index = ctx.chunk.add_constant(constant_value);
                                ctx.chunk
                                    .write_with_line(OpCode::Constant(const_index), *line);
                                // Загружаем имя поля
                                let field_name_index =
                                    ctx.chunk.add_constant(Value::String(field.name.clone()));
                                ctx.chunk
                                    .write_with_line(OpCode::Constant(field_name_index), *line);
                                // Загружаем this
                                ctx.chunk
                                    .write_with_line(OpCode::LoadLocal(this_slot), *line);
                                // Устанавливаем поле: SetArrayElement ожидает [value, field_name, object] на стеке
                                ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                                // SetArrayElement возвращает обновленный объект, сохраняем его обратно в this
                                ctx.chunk
                                    .write_with_line(OpCode::StoreLocal(this_slot), *line);
                            }
                            Ok(None) => {
                                // Field(default=<literal>) — извлекаем константу и инициализируем поле
                                if let Some(constant_value) =
                                    extract_field_default_value(&field.default_value)
                                {
                                    let const_index = ctx.chunk.add_constant(constant_value);
                                    ctx.chunk
                                        .write_with_line(OpCode::Constant(const_index), *line);
                                    let field_name_index =
                                        ctx.chunk.add_constant(Value::String(field.name.clone()));
                                    ctx.chunk
                                        .write_with_line(OpCode::Constant(field_name_index), *line);
                                    ctx.chunk
                                        .write_with_line(OpCode::LoadLocal(this_slot), *line);
                                    ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                                    ctx.chunk
                                        .write_with_line(OpCode::StoreLocal(this_slot), *line);
                                }
                            }
                            Err(e) => {
                                return Err(e);
                            }
                        }
                    }
                }
            } // !same_class_delegated

            // Set context for class compilation (used by super.method() resolution)
            ctx.current_class = Some(name.clone());
            ctx.current_superclass = superclass.clone();
            ctx.in_constructor = true;

            // Ensure "this" is in scope when compiling body (otherwise resolve_local("this") would return None and we'd emit LoadLocal(0))
            match ctx.scope.resolve_local("this") {
                Some(slot) if slot == this_slot => {}
                other => {
                    return Err(LangError::ParseError {
                        message: format!(
                            "constructor '{}': 'this' must be in scope for body (resolve_local(\"this\") = {:?}, this_slot = {})",
                            constructor_name, other, this_slot
                        ),
                        line: constructor.line,
                        file: None,
                    });
                }
            }
            // So that assign/this compilers always use the correct slot for "this" in constructor body.
            // Use arity explicitly so "this" is always at slot [param_count] (params at 0..arity-1, this at arity).
            ctx.constructor_this_slot = Some(constructor.params.len());

            // Bind methods on `this` before the constructor body so `this.method(...)` works during init.
            for method in methods.iter().filter(|m| !m.is_special_method()) {
                if let Some(&method_function_index) = method_indices.get(&method.name) {
                    let method_function_const = ctx
                        .chunk
                        .add_constant(Value::Function(method_function_index));
                    ctx.chunk
                        .write_with_line(OpCode::Constant(method_function_const), *line);
                    let method_name_const =
                        ctx.chunk.add_constant(Value::String(method.name.clone()));
                    ctx.chunk
                        .write_with_line(OpCode::Constant(method_name_const), *line);
                    ctx.chunk
                        .write_with_line(OpCode::LoadLocal(this_slot), *line);
                    ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                    ctx.chunk
                        .write_with_line(OpCode::StoreLocal(this_slot), *line);
                }
            }

            // Компилируем тело конструктора (this доступен как локальная переменная)
            // Skip first statement(s) if they were already compiled (e.g., explicit super())
            for stmt in constructor.body.iter().skip(body_skip_count) {
                stmt::compile_stmt(ctx, stmt, true)?;
            }

            // Reset constructor context
            ctx.in_constructor = false;
            ctx.constructor_this_slot = None;

            // Methods were bound before the body; keep debug parity with legacy ordering.
            debug_println!(
                "[DEBUG compile_class] Методы ({}) уже привязаны к this в конструкторе '{}'",
                methods.len(),
                constructor_name
            );
            for (idx, method) in methods
                .iter()
                .filter(|m| !m.is_special_method())
                .enumerate()
            {
                if method_indices.contains_key(&method.name) {
                    debug_println!(
                        "[DEBUG compile_class] Метод #{}: '{}' на this",
                        idx,
                        method.name
                    );
                } else {
                    debug_println!(
                        "[ERROR compile_class] Метод '{}' не найден в method_indices!",
                        method.name
                    );
                }
            }

            // В конце конструктора возвращаем this
            emit_constructor_return(
                ctx,
                *line,
                this_slot,
                constructor.params.len(),
                init_function_index,
            );

            nested_chunk::finalize_nested_chunk(
                &mut ctx.labels,
                label_ckpt_explicit_ctor,
                ctx.chunk,
                *line,
            )?;

            // Логируем сгенерированный байткод конструктора
            let compiled_chunk = &ctx.chunk;
            debug_println!("[DEBUG compile_class] Сгенерированный байткод для конструктора '{}' ({} инструкций):", constructor_name, compiled_chunk.code.len());
            for (i, opcode) in compiled_chunk.code.iter().enumerate() {
                let line_num = compiled_chunk.get_line(i);
                let is_set_array = matches!(opcode, OpCode::SetArrayElement);
                let is_get_array = matches!(opcode, OpCode::GetArrayElement);
                let marker = if is_set_array {
                    " <-- SetArrayElement"
                } else if is_get_array {
                    " <-- GetArrayElement"
                } else {
                    ""
                };
                debug_println!(
                    "[DEBUG compile_class]   IP {} (строка {}): {:?}{}",
                    i,
                    line_num,
                    opcode,
                    marker
                );
            }

            // Подсчитываем количество SetArrayElement в байткоде
            let set_array_count = compiled_chunk
                .code
                .iter()
                .filter(|op| matches!(op, OpCode::SetArrayElement))
                .count();
            debug_println!("[DEBUG compile_class] Всего инструкций SetArrayElement в байткоде конструктора '{}': {}", constructor_name, set_array_count);

            // Обновляем функцию с скомпилированным телом
            ctx.functions[function_index].chunk = std::mem::replace(&mut *ctx.chunk, saved_chunk);

            ctx.scope.end_scope();
            ctx.current_function = saved_function;
            ctx.scope.local_count = saved_local_count;
            ctx.scope
                .restore_method_object_temps(saved_method_object_temps);

            // Сохраняем конструктор в глобальную переменную (аналогично обычным функциям)
            let constructor_global_index = *ctx.scope.globals.get(&constructor_name).unwrap();
            ctx.chunk
                .global_names
                .insert(constructor_global_index, constructor_name.clone());
            let constructor_constant_index =
                ctx.chunk.add_constant(Value::Function(function_index));
            ctx.chunk
                .write_with_line(OpCode::Constant(constructor_constant_index), *line);
            ctx.chunk
                .write_with_line(OpCode::StoreGlobal(constructor_global_index), *line);
        }

        // Компилируем тела методов (функции уже объявлены в первом проходе, используем их индексы)
        let all_method_entries: Vec<(&Method, usize)> = methods
            .iter()
            .filter_map(|method| {
                method_indices
                    .get(&method.name)
                    .map(|&idx| (method, idx))
                    .or_else(|| {
                        special_method_indices
                            .get(&method.name)
                            .map(|&idx| (method, idx))
                    })
            })
            .collect();
        for (method, function_index) in all_method_entries {
            let method_function = &ctx.functions[function_index];
            let has_at_class = method
                .params
                .first()
                .map(|p| p.name == "@class")
                .unwrap_or(false);
            let user_params: Vec<_> = if has_at_class {
                method.params.iter().skip(1).collect()
            } else {
                method.params.iter().collect()
            };

            // Компилируем тело метода в chunk этой функции (уже объявленной)
            let saved_chunk = std::mem::replace(&mut *ctx.chunk, method_function.chunk.clone());
            let label_ckpt_method = nested_chunk::checkpoint_labels(&ctx.labels);
            nested_chunk::enter_nested_label_scope(&mut ctx.labels);
            let saved_function = ctx.current_function;
            let saved_local_count = ctx.scope.local_count;
            let saved_method_object_temps = ctx.scope.snapshot_method_object_temps();

            ctx.current_function = Some(function_index);
            ctx.scope.local_count = 0;
            ctx.scope.reset_method_object_temps();
            ctx.scope.begin_scope();

            // Method bodies belong to separate functions; ctor-only state must never leak here.
            ctx.constructor_this_slot = None;

            // First parameter - this; second - @class if method has it (injected by VM at call time)
            ctx.scope.declare_local("this");
            if has_at_class {
                ctx.scope.declare_local("@class");
            }
            for param in &user_params {
                ctx.scope.declare_local(&param.name);
            }

            // Set context for method compilation (used by super.method() resolution)
            ctx.current_class = Some(name.clone());
            ctx.current_superclass = superclass.clone();
            ctx.in_constructor = false;

            // Компилируем тело метода
            for stmt in &method.body {
                stmt::compile_stmt(ctx, stmt, true)?;
            }

            // Если нет return, добавляем return null
            ctx.chunk.write_with_line(OpCode::Return, *line);

            nested_chunk::finalize_nested_chunk(
                &mut ctx.labels,
                label_ckpt_method,
                ctx.chunk,
                *line,
            )?;

            // Обновляем функцию с скомпилированным телом
            ctx.functions[function_index].chunk = std::mem::replace(&mut *ctx.chunk, saved_chunk);

            ctx.scope.end_scope();
            ctx.current_function = saved_function;
            ctx.scope.local_count = saved_local_count;
            ctx.scope
                .restore_method_object_temps(saved_method_object_temps);

            if method.is_special_method() {
                let global_name = ctx.functions[function_index].name.clone();
                if let Some(&global_index) = ctx.scope.globals.get(&global_name) {
                    ctx.chunk
                        .global_names
                        .insert(global_index, global_name.clone());
                    let fn_const = ctx.chunk.add_constant(Value::Function(function_index));
                    ctx.chunk.write_with_line(OpCode::Constant(fn_const), *line);
                    ctx.chunk
                        .write_with_line(OpCode::StoreGlobal(global_index), *line);
                }
            }
        }

        // Reset class context
        ctx.current_class = None;
        ctx.current_superclass = None;

        // Конструкторы (new_0, new_1, ...) в объекте класса, чтобы Call(arity) в рантайме разрешался по ключу "new_{arity}".
        // Добавляем в class_metadata до создания константы; при мерже модуля Value::Function заменятся на ModuleFunction.
        let ctor_prefix_meta = format!("{}::new_", name);
        for global_name in ctx.scope.globals.keys() {
            if let Some(suffix) = global_name.strip_prefix(&ctor_prefix_meta) {
                // `new_v<k>`: constructor with *args / **kwargs, key kept as is.
                if let Some(fixed) = suffix.strip_prefix('v') {
                    if !fixed.is_empty() && fixed.chars().all(|c| c.is_ascii_digit()) {
                        if let Some(fn_idx) =
                            ctx.function_names.iter().position(|n| n == global_name)
                        {
                            class_metadata
                                .entry(format!("new_{}", suffix))
                                .or_insert_with(|| Value::Function(fn_idx));
                        }
                    }
                    continue;
                }
                let digit_len = suffix.chars().take_while(|c| c.is_ascii_digit()).count();
                if digit_len == 0 {
                    continue;
                }
                if let Some(fn_idx) = ctx.function_names.iter().position(|n| n == global_name) {
                    let arity_key = format!("new_{}", &suffix[..digit_len]);
                    class_metadata
                        .entry(arity_key)
                        .or_insert_with(|| Value::Function(fn_idx));
                }
            }
        }
        // Methods on class object so GetArrayElement fallback (instance missing method) can resolve from class.
        for (method_name, &fn_idx) in &method_indices {
            class_metadata.insert(method_name.clone(), Value::Function(fn_idx));
        }
        let mut special_methods_map = HashMap::new();
        for (key, &fn_idx) in &special_method_indices {
            special_methods_map.insert(key.clone(), Value::Function(fn_idx));
        }
        class_metadata.insert(
            "__special_methods".to_string(),
            Value::legacy_object(special_methods_map),
        );
        class_metadata.insert(
            "__special_method_names".to_string(),
            Value::Array(Rc::new(RefCell::new(
                special_method_indices
                    .keys()
                    .map(|k| Value::String(k.clone()))
                    .collect(),
            ))),
        );

        // Сохраняем класс-объект в глобальной области видимости (слот зарезервирован в начале как class_global_index)
        let class_value = Value::legacy_object(class_metadata);
        let class_index = ctx.chunk.add_constant(class_value);
        ctx.chunk
            .write_with_line(OpCode::Constant(class_index), *line);

        ctx.chunk
            .global_names
            .insert(class_global_index, name.clone());
        ctx.chunk
            .write_with_line(OpCode::StoreGlobal(class_global_index), *line);

        // Для extends_table: добавляем Column-дескрипторы ДО переменных класса (metadata), чтобы при
        // metadata = MetaData() класс уже имел __col_* и run_create_all мог собрать col_specs.
        if extends_table {
            for field in private_fields
                .iter()
                .chain(protected_fields.iter())
                .chain(public_fields.iter())
            {
                if let Some(ref default_expr) = field.default_value {
                    expr::compile_expr(ctx, default_expr)?;
                    let col_key = format!("__col_{}", field.name);
                    let name_const = ctx.chunk.add_constant(Value::String(col_key));
                    ctx.chunk
                        .write_with_line(OpCode::Constant(name_const), *line);
                    ctx.chunk
                        .write_with_line(OpCode::LoadGlobal(class_global_index), *line);
                    ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                }
            }
        }

        // Вычисляем и записываем переменные уровня класса в объект класса (стек: value, name, class -> SetArrayElement)
        for var in private_variables
            .iter()
            .chain(protected_variables.iter())
            .chain(public_variables.iter())
        {
            if extends_sqenum {
                if let Some(lit) = sqenum_class_variable_literal(&var.value) {
                    emit_sqenum_add_member_call(ctx, *line, class_global_index, &var.name, &lit)?;
                } else {
                    return Err(LangError::ParseError {
                        message: format!(
                            "SQLEnum class variable '{}' must be a string or integer literal",
                            var.name
                        ),
                        line: *line,
                        file: ctx.source_name.map(|s| s.to_string()),
                    });
                }
            } else {
                expr::compile_expr(ctx, &var.value)?;
                let name_const = ctx.chunk.add_constant(Value::String(var.name.clone()));
                ctx.chunk
                    .write_with_line(OpCode::Constant(name_const), *line);
                ctx.chunk
                    .write_with_line(OpCode::LoadGlobal(class_global_index), *line);
                ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
            }
        }
        if extends_sqenum {
            emit_sqenum_finalize_call(ctx, *line, class_global_index)?;
        }
        // Settings: set __nested_specs on class object at runtime so it's present after merge/export.
        if let Some(ref val) = nested_specs_for_class_value {
            let nested_const = ctx.chunk.add_constant(val.clone());
            ctx.chunk
                .write_with_line(OpCode::Constant(nested_const), *line);
            let key_const = ctx
                .chunk
                .add_constant(Value::String("__nested_specs".to_string()));
            ctx.chunk
                .write_with_line(OpCode::Constant(key_const), *line);
            ctx.chunk
                .write_with_line(OpCode::LoadGlobal(class_global_index), *line);
            ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
        }
        // Settings: set __required_keys on class object so 0-arg call sites in other modules can load it.
        if is_settings_chain_early {
            if let Some(required_keys_value) = ctx.class_required_keys_value.get(name) {
                let req_const = ctx.chunk.add_constant(required_keys_value.clone());
                ctx.chunk
                    .write_with_line(OpCode::Constant(req_const), *line);
                let key_const = ctx
                    .chunk
                    .add_constant(Value::String("__required_keys".to_string()));
                ctx.chunk
                    .write_with_line(OpCode::Constant(key_const), *line);
                ctx.chunk
                    .write_with_line(OpCode::LoadGlobal(class_global_index), *line);
                ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
            }
        }

        // Дублируем слоты конструкторов в объект класса в рантайме (на случай, если класс из константы не попал в экспорт).
        let ctor_prefix = format!("{}::new_", name);
        for (global_name, &ctor_global_index) in ctx.scope.globals.iter() {
            if let Some(suffix) = global_name.strip_prefix(&ctor_prefix) {
                if suffix.chars().all(|c| c.is_ascii_digit()) {
                    let key_const = ctx
                        .chunk
                        .add_constant(Value::String(format!("new_{}", suffix)));
                    ctx.chunk
                        .global_names
                        .insert(ctor_global_index, global_name.clone());
                    ctx.chunk
                        .write_with_line(OpCode::LoadGlobal(ctor_global_index), *line);
                    ctx.chunk
                        .write_with_line(OpCode::Constant(key_const), *line);
                    ctx.chunk
                        .write_with_line(OpCode::LoadGlobal(class_global_index), *line);
                    ctx.chunk.write_with_line(OpCode::SetArrayElement, *line);
                }
            }
        }

        // Store this class's private and protected field/method names for subclass constructors (merge with parent)
        ctx.class_private_fields
            .insert(name.clone(), private_field_names.clone());
        ctx.class_protected_fields
            .insert(name.clone(), protected_field_names.clone());
        ctx.class_private_methods
            .insert(name.clone(), private_method_names.clone());
        ctx.class_protected_methods
            .insert(name.clone(), protected_method_names.clone());

        // Оставляем класс на стеке только если это последний statement (результат программы); иначе снимаем один элемент (VM Pop безопасен при пустом стеке).
        if pop_value {
            ctx.chunk.write_with_line(OpCode::Pop, *line);
        } else {
            ctx.chunk
                .write_with_line(OpCode::LoadGlobal(class_global_index), *line);
        }

        Ok(())
    } else {
        Err(LangError::ParseError {
            message: "Expected Class statement".to_string(),
            line: stmt.line(),
            file: None,
        })
    }
}
