// Native functions for settings_env module

use crate::common::value::{ObjectKind, Value};
use regex::Regex;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

/// Parse a single .env line; returns (key_lowercase, value) or None if line should be skipped.
fn parse_env_line(line: &str) -> Option<(String, String)> {
    let line = line.trim();
    if line.is_empty() || line.starts_with('#') {
        return None;
    }
    let eq_pos = line.find('=')?;
    let key = line[..eq_pos].trim().to_string();
    let value = line[eq_pos + 1..].trim_start();
    // Remove optional surrounding quotes from value
    let value = value.trim_matches(|c| c == '"' || c == '\'');
    if key.is_empty() {
        return None;
    }
    Some((key.to_lowercase(), value.to_string()))
}

/// Coerce string value to Value: "true"/"false" -> Bool, numeric -> Number, else String.
fn coerce_value(s: &str) -> Value {
    let lower = s.to_lowercase();
    if lower == "true" {
        return Value::Bool(true);
    }
    if lower == "false" {
        return Value::Bool(false);
    }
    if let Ok(n) = s.parse::<f64>() {
        return Value::Number(n);
    }
    Value::String(s.to_string())
}

/// Resolve path: if relative, resolve against base_path from file_import or current VM or cwd; else use as-is.
/// For "settings/*" paths (project-level env files), prefer project_root so nested modules (e.g. core.config)
/// find settings/ at project root, not relative to their own dir (core/config/settings/).
fn resolve_env_path(path_str: &str) -> std::path::PathBuf {
    let path_str = path_str.trim();
    let path_str = path_str.strip_prefix("./").unwrap_or(path_str);
    let path = Path::new(path_str);
    if path.is_absolute() {
        return path.to_path_buf();
    }
    // Project-level settings: try project_root first so nested modules (core.config) find settings/
    if path_str.starts_with("settings") {
        if let Some(proj) = crate::vm::run_context::RunContext::get_project_root() {
            let candidate = proj.join(path);
            if candidate.exists() {
                return candidate;
            }
        }
        if let Some(proj) = crate::vm::vm::current_vm_ptr()
            .and_then(|ptr| unsafe { (*ptr).get_project_root().clone() })
        {
            let candidate = proj.join(path);
            if candidate.exists() {
                return candidate;
            }
        }
    }
    if let Some(base) = crate::vm::file_import::get_base_path() {
        return base.join(path);
    }
    if let Some(base) =
        crate::vm::vm::current_vm_ptr().and_then(|ptr| unsafe { (*ptr).get_base_path().clone() })
    {
        return base.join(path);
    }
    if let Some(base) =
        crate::vm::vm::current_vm_ptr().and_then(|ptr| unsafe { (*ptr).get_project_root().clone() })
    {
        return base.join(path);
    }
    // Last resort: relative to cwd (e.g. test sets cwd to project base so settings/dev.env is found).
    if let Ok(cwd) = std::env::current_dir() {
        return cwd.join(path);
    }
    path.to_path_buf()
}

/// Helper: get string from model_config Object, or default.
fn get_config_str(map: &ObjectKind, key: &str, default: &str) -> String {
    map.str_key_get(key)
        .and_then(|v| {
            if let Value::String(s) = v {
                Some(s.clone())
            } else {
                None
            }
        })
        .unwrap_or_else(|| default.to_string())
}

/// Helper: get bool from model_config Object, or default.
fn get_config_bool(map: &ObjectKind, key: &str, default: bool) -> bool {
    map.str_key_get(key)
        .and_then(|v| {
            if let Value::Bool(b) = v {
                Some(*b)
            } else {
                None
            }
        })
        .unwrap_or(default)
}

/// Extended load_env args beyond `(path, required_keys?, model_config?)`:
/// `(path, rk, mc, nested_specs?, parent_field_name?)`.
///
/// Prefer **5** args so `nested_specs` (array) always occupies `[3]` and parent field name `[4]` (optional string).
/// **4-arg** legacy: `[3]` is either `nested_specs` (Array, no parent prefix) **or**
/// **`parent_field_name` (String)** with no specs — compilers used to confuse these.
fn nested_specs_rc_and_parent_field(args: &[Value]) -> (Rc<RefCell<Vec<Value>>>, Option<String>) {
    match args.len() {
        n if n >= 5 => {
            let specs = match args.get(3) {
                Some(Value::Array(a)) => a.clone(),
                _ => Rc::new(RefCell::new(Vec::new())),
            };
            let parent = args.get(4).and_then(|v| {
                if let Value::String(s) = v {
                    Some(s.clone())
                } else {
                    None
                }
            });
            (specs, parent)
        }
        4 => match args.get(3) {
            Some(Value::Array(a)) => (a.clone(), None),
            Some(Value::String(s)) => (Rc::new(RefCell::new(Vec::new())), Some(s.clone())),
            _ => (Rc::new(RefCell::new(Vec::new())), None),
        },
        _ => (Rc::new(RefCell::new(Vec::new())), None),
    }
}

/// Flatten `nested_specs` into `map`: nested env prefixes become merged keys or `Null` placeholders for `default_factory`.
fn merge_nested_settings_specs_into_map(
    _args: &[Value],
    map: &mut HashMap<String, Value>,
    nested_specs_rc: &Rc<RefCell<Vec<Value>>>,
) {
    let specs = nested_specs_rc.borrow();
    for spec_val in specs.iter() {
        if let Value::Object(spec_rc) = spec_val {
            let spec = spec_rc.borrow();
            let field_name = get_config_str(&spec, "field", "");
            let nested_prefix = get_config_str(&spec, "env_prefix", "");
            let class_name = get_config_str(&spec, "class_name", "");
            if field_name.is_empty() || class_name.is_empty() {
                continue;
            }
            let prefix_lower = nested_prefix.to_lowercase();
            let mut nested_map = HashMap::new();
            let keys_to_remove: Vec<String> = map
                .keys()
                .filter(|k| !prefix_lower.is_empty() && k.starts_with(&prefix_lower))
                .cloned()
                .collect();
            for k in &keys_to_remove {
                if let Some(v) = map.get(k) {
                    let inner_key = if prefix_lower.is_empty() {
                        k.clone()
                    } else {
                        k[prefix_lower.len()..].to_lowercase()
                    };
                    nested_map.insert(inner_key, v.clone());
                }
            }
            for k in keys_to_remove {
                map.remove(&k);
            }
            nested_map.insert(
                "__class_name".to_string(),
                Value::String(class_name.clone()),
            );
            let nested_value = if nested_map.len() == 1 {
                Value::Null
            } else {
                if let Some(priv_f) = spec.str_key_get("private_fields") {
                    nested_map.insert("__private_fields".to_string(), priv_f.clone());
                }
                if let Some(priv_def) = spec.str_key_get("private_field_defining_class") {
                    nested_map.insert(
                        "__private_field_defining_class".to_string(),
                        priv_def.clone(),
                    );
                }
                Value::legacy_object(nested_map)
            };
            map.insert(field_name.to_string(), nested_value);
        }
    }
}

/// load_env(path: str [, required_keys: array [, model_config: Object]]) -> Object
/// Reads .env file, returns object with keys (lowercase unless case_sensitive) and coerced values.
/// If required_keys is passed, each key must be present; otherwise error.
/// If model_config (SettingsConfigDict) is passed: env_prefix filters keys, env_file overrides path,
/// extra, case_sensitive, env_nested_delimiter are applied.
pub fn native_settings_env_load_env(args: &[Value]) -> Value {
    if args.is_empty() {
        return Value::Null;
    }
    let (nested_specs_rc, parent_field_name) = nested_specs_rc_and_parent_field(args);
    let path_str = match &args[0] {
        Value::String(s) => s.clone(),
        Value::Path(p) => p.to_string_lossy().to_string(),
        _ => return Value::Null,
    };

    // Prefer model_config.env_file when present (String or Path); otherwise use path argument.
    let env_file_from_config = if args.len() >= 3 {
        if let Value::Object(config_rc) = &args[2] {
            config_rc
                .borrow()
                .str_key_get("env_file")
                .and_then(|v| match v {
                    Value::String(s) => Some(s.clone()),
                    Value::Path(p) => Some(p.to_string_lossy().to_string()),
                    _ => None,
                })
        } else {
            if crate::common::debug::verbose_constructor_debug() {
                let ty = match &args[2] {
                    Value::Null => "Null",
                    Value::Bool(_) => "Bool",
                    Value::Number(_) => "Number",
                    Value::String(_) => "String",
                    Value::Object(_) => "Object",
                    Value::Array(_) => "Array",
                    Value::Function(_) | Value::ModuleFunction { .. } => "Function",
                    _ => "Other",
                };
                eprintln!(
                    "[settings_env load_env] args[2] (model_config) is {} (path_str={:?})",
                    ty, path_str
                );
            }
            None
        }
    } else {
        None
    };
    let effective_path = env_file_from_config.unwrap_or_else(|| path_str.clone());

    let (env_prefix, case_sensitive, _extra) = if args.len() >= 3 {
        if let Value::Object(config_rc) = &args[2] {
            let config = config_rc.borrow();
            let prefix = get_config_str(&*config, "env_prefix", "");
            let case_sens = get_config_bool(&*config, "case_sensitive", false);
            let ext = get_config_str(&*config, "extra", "ignore");
            (prefix, case_sens, ext)
        } else {
            (String::new(), false, "ignore".to_string())
        }
    } else {
        (String::new(), false, "ignore".to_string())
    };

    // When path and model_config.env_file are both empty we do not search for files; return empty env.
    // For env selection, Settings subclasses must set env_file in model_config.
    // If required_keys are passed, still validate: empty map => all required keys missing.
    // Last-resort: when effective_path is empty but required_keys given, infer from argv if available
    // (argv[0] = "prod" => prod.env, "dev" => dev.env) to avoid loading wrong env. Otherwise try dev.env.
    let mut effective_path = effective_path;
    if effective_path.is_empty() && args.len() >= 2 {
        let required_keys = match &args[1] {
            Value::Array(arr_rc) => {
                let arr = arr_rc.borrow();
                arr.iter()
                    .filter_map(|v| {
                        if let Value::String(s) = v {
                            Some(s.clone())
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>()
            }
            _ => vec![],
        };
        if !required_keys.is_empty() {
            // Prefer model_config.env_file when present (handles Path which env_file_from_config may miss).
            let env_file_from_model: Option<String> = if args.len() >= 3 {
                if let Value::Object(config_rc) = &args[2] {
                    config_rc
                        .borrow()
                        .str_key_get("env_file")
                        .and_then(|v| match v {
                            Value::String(s) if !s.is_empty() => Some(s.clone()),
                            Value::Path(p) => Some(p.to_string_lossy().to_string()),
                            _ => None,
                        })
                } else {
                    None
                }
            } else {
                None
            };
            effective_path = env_file_from_model.unwrap_or_else(|| {
                // Fallback: argv[0] when available so ProdSettings() with args=["prod"] loads prod.env
                crate::vm::run_context::RunContext::get_argv_value_id()
                    .and_then(|id| {
                        crate::vm::vm::with_current_stores(|store, heap| {
                            let v = crate::vm::store_convert::load_value(id, store, heap);
                            if let Value::Array(arr_rc) = &v {
                                arr_rc.borrow().first().and_then(|e| {
                                    if let Value::String(s) = e {
                                        Some(s.clone())
                                    } else {
                                        None
                                    }
                                })
                            } else {
                                None
                            }
                        })
                    })
                    .as_deref()
                    .map(|e| format!("settings/{}.env", e))
                    .unwrap_or_else(|| "settings/dev.env".to_string())
            });
        }
    }

    if effective_path.is_empty() {
        if crate::common::debug::verbose_constructor_debug() && args.len() >= 3 {
            if let Value::Object(config_rc) = &args[2] {
                let has_env_file = config_rc.borrow().str_key_contains("env_file");
                if !has_env_file {
                    eprintln!("[settings_env load_env] model_config has no env_file; path_str is empty; returning empty env");
                }
            }
        }
        if args.len() >= 2 {
            let required_keys = match &args[1] {
                Value::Array(arr_rc) => {
                    let arr = arr_rc.borrow();
                    let mut keys = Vec::new();
                    for v in arr.iter() {
                        if let Value::String(s) = v {
                            keys.push(s.clone());
                        }
                    }
                    keys
                }
                _ => vec![],
            };
            if !required_keys.is_empty() {
                let first_key = &required_keys[0];
                let display_key = parent_field_name
                    .as_ref()
                    .map(|p| format!("{}__{}", p.to_lowercase(), first_key))
                    .unwrap_or_else(|| {
                        if env_prefix.is_empty() {
                            first_key.clone()
                        } else {
                            format!("{}{}", env_prefix.to_lowercase(), first_key)
                        }
                    });
                crate::infra::runtime_state::set_native_error(format!(
                    "Missing required env variable: {}",
                    display_key
                ));
                return Value::Null;
            }
        }
        let mut map = HashMap::new();
        merge_nested_settings_specs_into_map(args, &mut map, &nested_specs_rc);
        return Value::legacy_object(map);
    }

    // Relative path with no base path set (e.g. thread-local not set in this thread) would
    // resolve to cwd and cause non-deterministic behaviour. Fail explicitly.
    let path_is_relative = !Path::new(&effective_path).is_absolute();
    if path_is_relative && crate::vm::file_import::get_base_path().is_none() {
        crate::infra::runtime_state::set_native_error(format!(
            "Relative path '{}' used but base path not set (e.g. run from script file so path is resolved relative to script directory)",
            effective_path
        ));
        return Value::Null;
    }

    let resolved = resolve_env_path(&effective_path);
    crate::debug_println!(
        "[datacode load_env] path = {:?}, resolved = {:?}",
        effective_path,
        resolved
    );
    let content = match std::fs::read_to_string(&resolved) {
        Ok(c) => c,
        Err(_) => {
            // Return Null without setting native error so callers get Null for missing file (no throw)
            return Value::Null;
        }
    };

    let prefix_lower = env_prefix.to_lowercase();
    let mut map = HashMap::new();
    for line in content.lines() {
        if let Some((key, raw_value)) = parse_env_line(line) {
            let key_for_map = if case_sensitive {
                let line_trimmed = line.trim();
                let eq_pos = line_trimmed.find('=').unwrap_or(0);
                line_trimmed[..eq_pos].trim().to_string()
            } else {
                key.clone()
            };
            if !prefix_lower.is_empty() && !key_for_map.starts_with(&prefix_lower) {
                continue;
            }
            let key_final = if !prefix_lower.is_empty() && key_for_map.starts_with(&prefix_lower) {
                key_for_map[prefix_lower.len()..].to_lowercase()
            } else {
                key_for_map.to_lowercase()
            };
            map.insert(key_final, coerce_value(&raw_value));
        }
    }

    if args.len() >= 2 {
        let required_keys = match &args[1] {
            Value::Array(arr_rc) => {
                let arr = arr_rc.borrow();
                let mut keys = Vec::new();
                for v in arr.iter() {
                    if let Value::String(s) = v {
                        keys.push(s.clone());
                    }
                }
                keys
            }
            _ => vec![],
        };
        // When env_prefix was empty (e.g. fallback path), map may have "db__url" but required_keys ["url"]; derive missing keys from prefixed keys.
        if env_prefix.is_empty() {
            if !required_keys.is_empty() {
                let to_add: Vec<(String, Value)> = required_keys
                    .iter()
                    .filter(|key| !map.contains_key(*key))
                    .filter_map(|key| {
                        let suffix = format!("__{}", key);
                        map.iter()
                            .find(|(k, _)| k.ends_with(&suffix) || k.as_str() == key)
                            .map(|(_, v)| (key.clone(), v.clone()))
                    })
                    .collect();
                for (k, v) in to_add {
                    map.insert(k, v);
                }
            }
        }
        for key in &required_keys {
            if !map.contains_key(key) {
                let display_key = parent_field_name
                    .as_ref()
                    .map(|p| format!("{}__{}", p.to_lowercase(), key))
                    .unwrap_or_else(|| {
                        if prefix_lower.is_empty() {
                            key.clone()
                        } else {
                            format!("{}{}", prefix_lower, key)
                        }
                    });
                crate::infra::runtime_state::set_native_error(format!(
                    "Missing required env variable: {}",
                    display_key
                ));
                return Value::Null;
            }
        }
        // Опциональная отладка: если model_config с префиксом DB__ вернул только "url", а required_keys больше —
        // возможно в конструктор Config подставился класс DatabaseConfig (ошибка разрешения sentinel).
        if env_prefix == "DB__"
            && map.len() == 1
            && map.contains_key("url")
            && required_keys.len() > 1
        {
            crate::debug_println!(
                "[settings_env load_env] DB__ prefix returned only 'url' but required_keys has {} keys; \
                 if caller was Config constructor, check model_config class resolution (sentinel should map to Config)",
                required_keys.len()
            );
        }
    }

    merge_nested_settings_specs_into_map(args, &mut map, &nested_specs_rc);

    Value::legacy_object(map)
}

/// config(env_prefix?, extra?, env_file?, env_file_encoding?, case_sensitive?, env_nested_delimiter?) -> Object (SettingsConfigDict)
/// Returns an object with keys: env_prefix, extra, env_file, env_file_encoding, case_sensitive, env_nested_delimiter.
/// Args in order (named args compiled as positional): env_prefix (str), extra (str), env_file (str/null), env_file_encoding (str), case_sensitive (bool), env_nested_delimiter (str).
/// When called with first argument an Object (e.g. Config(**obj), possibly followed by Nulls), merges that object's keys with defaults.
pub fn native_settings_env_config(args: &[Value]) -> Value {
    if let Some(Value::Object(config_rc)) = args.get(0) {
        let config = config_rc.borrow();
        let mut map = HashMap::new();
        map.insert(
            "env_prefix".to_string(),
            Value::String(get_config_str(&*config, "env_prefix", "")),
        );
        map.insert(
            "extra".to_string(),
            Value::String(get_config_str(&*config, "extra", "ignore")),
        );
        map.insert(
            "env_file".to_string(),
            config
                .str_key_get("env_file")
                .cloned()
                .unwrap_or(Value::Null),
        );
        map.insert(
            "env_file_encoding".to_string(),
            Value::String(get_config_str(&*config, "env_file_encoding", "utf-8")),
        );
        map.insert(
            "case_sensitive".to_string(),
            Value::Bool(get_config_bool(&*config, "case_sensitive", false)),
        );
        map.insert(
            "env_nested_delimiter".to_string(),
            Value::String(get_config_str(&*config, "env_nested_delimiter", "__")),
        );
        return Value::legacy_object(map);
    }
    let env_prefix = args
        .get(0)
        .and_then(|v| {
            if let Value::String(s) = v {
                Some(s.clone())
            } else {
                None
            }
        })
        .unwrap_or_default();
    let extra = args
        .get(1)
        .and_then(|v| {
            if let Value::String(s) = v {
                Some(s.clone())
            } else {
                None
            }
        })
        .unwrap_or_else(|| "ignore".to_string());
    let env_file = args.get(2).cloned().filter(|v| !matches!(v, Value::Null));
    let env_file_val = env_file.unwrap_or(Value::Null);
    let env_file_encoding = args
        .get(3)
        .and_then(|v| {
            if let Value::String(s) = v {
                Some(s.clone())
            } else {
                None
            }
        })
        .unwrap_or_else(|| "utf-8".to_string());
    let case_sensitive = args
        .get(4)
        .and_then(|v| {
            if let Value::Bool(b) = v {
                Some(*b)
            } else {
                None
            }
        })
        .unwrap_or(false);
    let env_nested_delimiter = args
        .get(5)
        .and_then(|v| {
            if let Value::String(s) = v {
                Some(s.clone())
            } else {
                None
            }
        })
        .unwrap_or_else(|| "__".to_string());

    let mut map = HashMap::new();
    map.insert("env_prefix".to_string(), Value::String(env_prefix));
    map.insert("extra".to_string(), Value::String(extra));
    map.insert("env_file".to_string(), env_file_val);
    map.insert(
        "env_file_encoding".to_string(),
        Value::String(env_file_encoding),
    );
    map.insert("case_sensitive".to_string(), Value::Bool(case_sensitive));
    map.insert(
        "env_nested_delimiter".to_string(),
        Value::String(env_nested_delimiter),
    );
    Value::legacy_object(map)
}

/// Settings() -> Object (file from model_config) or Settings(path: str) -> Object (use path as env file).
/// Overload: no args — env file from __constructing_class__["model_config"] (compiler expands to pass it); if Null, empty env.
/// One arg str — path to .env; one arg Object (model_config) — use env_file from it.
pub fn native_settings_env_settings(args: &[Value]) -> Value {
    if args.is_empty() {
        return Value::legacy_object(HashMap::new());
    }
    if args.len() == 1 {
        if matches!(&args[0], Value::Null) {
            return Value::legacy_object(HashMap::new());
        }
        if let Value::Object(config_rc) = &args[0] {
            let config = config_rc.borrow();
            if config.str_key_contains("env_file")
                || config.str_key_contains("env_prefix")
                || config.str_key_contains("extra")
            {
                let path = get_config_str(&*config, "env_file", "");
                let required = Value::Array(Rc::new(RefCell::new(vec![])));
                return native_settings_env_load_env(&[
                    Value::String(path),
                    required,
                    args[0].clone(),
                ]);
            }
        }
    }
    native_settings_env_load_env(args)
}

/// Order of parameters for Field; must match get_native_function_params("Field") in compiler/natives.rs.
const FIELD_PARAM_NAMES: &[&str] = &[
    "default",
    "default_factory",
    "alias",
    "title",
    "description",
    "examples",
    "exclude",
    "include",
    "const",
    "gt",
    "ge",
    "lt",
    "le",
    "multiple_of",
    "min_length",
    "max_length",
    "regex",
    "deprecated",
    "repr",
    "json_schema_extra",
    "validate_default",
    "frozen",
];

/// Field(default?, default_factory?, alias?, ...) -> Object (field descriptor)
/// Returns a field descriptor object for use in class field syntax, e.g. env: str = Field(default="dev").
/// Supports full Pydantic-style arguments: default, default_factory, alias, title, description,
/// examples, exclude, include, const, gt, ge, lt, le, multiple_of, min_length, max_length, regex,
/// deprecated, repr, json_schema_extra, validate_default, frozen.
/// Backward compat: single positional arg (non-Object) is treated as default.
pub fn native_settings_env_field(args: &[Value]) -> Value {
    let mut map = HashMap::new();

    // Backward compat: Field(x) or Field(default=x) — single arg as default. Field(...) = required.
    if args.len() == 1 {
        match &args[0] {
            Value::Ellipsis => {
                map.insert("required".to_string(), Value::Bool(true));
                return Value::legacy_object(map);
            }
            Value::Object(map_rc) => {
                let obj = map_rc.borrow();
                // If it looks like a descriptor (has known keys), use as full descriptor
                let has_descriptor_keys = obj
                    .str_key_pairs()
                    .iter()
                    .any(|(k, _)| FIELD_PARAM_NAMES.contains(&k.as_str()));
                if has_descriptor_keys {
                    for (k, v) in obj.str_key_entries_cloned() {
                        if !matches!(v, Value::Null) {
                            map.insert(k, v);
                        }
                    }
                    return Value::legacy_object(map);
                }
                // Else treat as legacy: object with "default" key -> return just default value for old compat?
                // Plan says: "Field(default=...)" — keep compat. So object with only "default" -> descriptor with default.
                if let Some(v) = obj.str_key_get("default") {
                    map.insert("default".to_string(), v.clone());
                }
                return Value::legacy_object(map);
            }
            other => {
                // Single non-Object: treat as default (backward compat)
                map.insert("default".to_string(), other.clone());
                return Value::legacy_object(map);
            }
        }
    }

    // Full positional args: args[i] corresponds to FIELD_PARAM_NAMES[i]; Null = not provided
    for (i, &name) in FIELD_PARAM_NAMES.iter().enumerate() {
        let val = args.get(i).cloned().unwrap_or(Value::Null);
        if !matches!(val, Value::Null) {
            map.insert(name.to_string(), val);
        }
    }

    // If no default and no default_factory, mark as required (Ellipsis semantics)
    if !map.contains_key("default") && !map.contains_key("default_factory") && !map.is_empty() {
        map.insert("required".to_string(), Value::Bool(true));
    }

    Value::legacy_object(map)
}

/// Helper: get optional Number from descriptor map.
fn descriptor_number(map: &HashMap<String, Value>, key: &str) -> Option<f64> {
    map.get(key).and_then(|v| {
        if let Value::Number(n) = v {
            Some(*n)
        } else {
            None
        }
    })
}

/// Helper: get optional String from descriptor map.
fn descriptor_string(map: &HashMap<String, Value>, key: &str) -> Option<String> {
    map.get(key).and_then(|v| {
        if let Value::String(s) = v {
            Some(s.clone())
        } else {
            None
        }
    })
}

/// Validates a value against a Field descriptor (gt, ge, lt, le, multiple_of, min_length, max_length, regex).
/// On failure sets native error via set_native_error and returns None; on success returns Some(value).
/// Call this when applying a field value (e.g. from env or default) before storing in the Settings object.
pub fn apply_field_descriptor(
    field_name: &str,
    descriptor: &HashMap<String, Value>,
    value: Value,
) -> Option<Value> {
    let n = match &value {
        Value::Number(x) => Some(*x),
        _ => None,
    };
    if let Some(n) = n {
        if let Some(gt) = descriptor_number(descriptor, "gt") {
            if n <= gt {
                crate::infra::runtime_state::set_native_error(format!(
                    "Field '{}': value {} must be > {}",
                    field_name, n, gt
                ));
                return None;
            }
        }
        if let Some(ge) = descriptor_number(descriptor, "ge") {
            if n < ge {
                crate::infra::runtime_state::set_native_error(format!(
                    "Field '{}': value {} must be >= {}",
                    field_name, n, ge
                ));
                return None;
            }
        }
        if let Some(lt) = descriptor_number(descriptor, "lt") {
            if n >= lt {
                crate::infra::runtime_state::set_native_error(format!(
                    "Field '{}': value {} must be < {}",
                    field_name, n, lt
                ));
                return None;
            }
        }
        if let Some(le) = descriptor_number(descriptor, "le") {
            if n > le {
                crate::infra::runtime_state::set_native_error(format!(
                    "Field '{}': value {} must be <= {}",
                    field_name, n, le
                ));
                return None;
            }
        }
        if let Some(mo) = descriptor_number(descriptor, "multiple_of") {
            if mo == 0.0 {
                crate::infra::runtime_state::set_native_error(format!(
                    "Field '{}': multiple_of must be non-zero",
                    field_name
                ));
                return None;
            }
            let remainder = (n / mo).round().mul_add(mo, -n).abs();
            if remainder > 1e-10 {
                crate::infra::runtime_state::set_native_error(format!(
                    "Field '{}': value {} must be a multiple of {}",
                    field_name, n, mo
                ));
                return None;
            }
        }
    }

    let len = match &value {
        Value::String(s) => Some(s.len()),
        Value::Array(arr) => Some(arr.borrow().len()),
        Value::Tuple(t) => Some(t.borrow().len()),
        _ => None,
    };
    if let Some(len) = len {
        if let Some(min_len) = descriptor_number(descriptor, "min_length") {
            let min_len = min_len as usize;
            if len < min_len {
                crate::infra::runtime_state::set_native_error(format!(
                    "Field '{}': length {} must be >= {}",
                    field_name, len, min_len
                ));
                return None;
            }
        }
        if let Some(max_len) = descriptor_number(descriptor, "max_length") {
            let max_len = max_len as usize;
            if len > max_len {
                crate::infra::runtime_state::set_native_error(format!(
                    "Field '{}': length {} must be <= {}",
                    field_name, len, max_len
                ));
                return None;
            }
        }
    }

    if let Some(pattern) = descriptor_string(descriptor, "regex") {
        if let Value::String(s) = &value {
            if let Ok(re) = Regex::new(&pattern) {
                if !re.is_match(s) {
                    crate::infra::runtime_state::set_native_error(format!(
                        "Field '{}': value does not match regex '{}'",
                        field_name, pattern
                    ));
                    return None;
                }
            }
        }
    }

    Some(value)
}
