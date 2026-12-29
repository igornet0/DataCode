//! Runtime validation of `net.schema` descriptors (returns a structured 422 error detail).

use crate::common::value::Value;
use crate::common::web_host;
use std::collections::HashMap;

/// Validate `value` against a schema descriptor; returns an error message on failure.
pub fn validate(schema: &Value, value: &Value) -> Result<(), String> {
    let Value::Object(rc) = schema else {
        return Ok(());
    };
    let obj = rc.borrow();
    let kind = obj.str_key_get("kind").and_then(|v| match v {
        Value::String(s) => Some(s.clone()),
        _ => None,
    });
    match kind.as_deref() {
        Some("int") => {
            let ok = matches!(
                value,
                Value::Number(n) if n.fract() == 0.0
            ) || matches!(value, Value::Int(_));
            if !ok {
                return Err("value is not a valid integer".to_string());
            }
            check_bounds(&obj, value)?;
        }
        Some("float") => {
            if !matches!(value, Value::Number(_) | Value::Int(_) | Value::Float(_)) {
                return Err("value is not a valid number".to_string());
            }
            check_bounds(&obj, value)?;
        }
        Some("str") => {
            let Value::String(s) = value else {
                return Err("value is not a valid string".to_string());
            };
            if let Some(min) = bound_usize(&obj, "min_len") {
                if s.chars().count() < min {
                    return Err(format!("string too short (min {})", min));
                }
            }
            if let Some(max) = bound_usize(&obj, "max_len") {
                if s.chars().count() > max {
                    return Err(format!("string too long (max {})", max));
                }
            }
            if let Some(Value::String(pattern)) = obj.str_key_get("pattern") {
                match regex::Regex::new(pattern) {
                    Ok(re) => {
                        if !re.is_match(s) {
                            return Err(format!("string does not match pattern '{}'", pattern));
                        }
                    }
                    Err(e) => return Err(format!("invalid string pattern '{}': {}", pattern, e)),
                }
            }
        }
        Some("bool") => {
            if !matches!(value, Value::Bool(_)) {
                return Err("value is not a valid boolean".to_string());
            }
        }
        Some("optional") => {
            if matches!(value, Value::Null) {
                return Ok(());
            }
            if let Some(inner) = obj.str_key_get("inner") {
                validate(inner, value)?;
            }
        }
        Some("list") => {
            let Value::Array(items) = value else {
                return Err("value is not a valid array".to_string());
            };
            if let Some(inner) = obj.str_key_get("inner") {
                for (idx, item) in items.borrow().iter().enumerate() {
                    if let Err(msg) = validate(inner, item) {
                        return Err(format!("item {}: {}", idx, msg));
                    }
                }
            }
        }
        Some("dict") => {
            if !matches!(value, Value::Object(_)) {
                return Err("value is not a valid object".to_string());
            }
            if let Some(Value::Object(hrc)) = obj.str_key_get("properties") {
                if let Value::Object(value_rc) = value {
                    let value_obj = value_rc.borrow();
                    let required = obj
                        .str_key_get("required")
                        .map(|r| r.is_truthy())
                        .unwrap_or(false);
                    for (field, field_schema) in hrc.borrow().str_key_pairs() {
                        match value_obj.str_key_get(field.as_str()) {
                            Some(field_value) => {
                                if let Err(msg) = validate(field_schema, field_value) {
                                    return Err(format!("field '{}': {}", field, msg));
                                }
                            }
                            None if required => {
                                return Err(format!("field '{}' is required", field));
                            }
                            None => {}
                        }
                    }
                }
            }
            if let Some(Value::String(value_kind)) = obj.str_key_get("value_kind") {
                if let Value::Object(value_rc) = value {
                    for (field, field_value) in value_rc.borrow().str_key_pairs() {
                        let nested = obj
                            .str_key_get("properties")
                            .and_then(|p| match p {
                                Value::Object(prc) => {
                                    prc.borrow().str_key_get(field.as_str()).cloned()
                                }
                                _ => None,
                            })
                            .unwrap_or_else(|| {
                                let mut map = HashMap::new();
                                map.insert(
                                    web_host::HOST_MARKER.to_string(),
                                    Value::String(web_host::SCHEMA_HOST.to_string()),
                                );
                                map.insert("kind".to_string(), Value::String(value_kind.clone()));
                                Value::legacy_object(map)
                            });
                        if let Err(msg) = validate(&nested, field_value) {
                            return Err(format!("field '{}': {}", field, msg));
                        }
                    }
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn bound_usize(obj: &crate::common::value::ObjectKind, key: &str) -> Option<usize> {
    let v = obj.str_key_get(key)?;
    let n = match v {
        Value::Number(n) => *n,
        Value::Int(crate::common::numeric::IntValue::Finite(n)) => *n as f64,
        Value::Float(crate::common::numeric::FloatValue::Finite(n)) => *n,
        _ => return None,
    };
    if n >= 0.0 {
        Some(n as usize)
    } else {
        None
    }
}

fn check_bounds(obj: &crate::common::value::ObjectKind, value: &Value) -> Result<(), String> {
    let n = match value {
        Value::Number(n) => *n,
        Value::Int(crate::common::numeric::IntValue::Finite(n)) => *n as f64,
        Value::Float(crate::common::numeric::FloatValue::Finite(n)) => *n,
        _ => return Ok(()),
    };
    if let Some(Value::Number(min)) = obj.str_key_get("min") {
        if n < *min {
            return Err(format!("value must be >= {}", *min));
        }
    }
    if let Some(Value::Number(max)) = obj.str_key_get("max") {
        if n > *max {
            return Err(format!("value must be <= {}", *max));
        }
    }
    Ok(())
}
