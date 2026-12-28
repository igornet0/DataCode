//! Global builtin `input([prompt])` — read a line from the standard input.
//!
//! Semantics mirror Python's `input()`:
//! * `input()` reads a line without a prompt.
//! * `input("prompt")` writes the prompt to stdout, flushes it, and only then
//!   blocks on the read.
//! * The returned value is `Value::String` without the trailing line
//!   terminator (`\n` / `\r\n`). All other whitespace is preserved.
//! * EOF returns an empty string.
//! * A non-string prompt is a `TypeError`; more than one argument is a
//!   `TypeError`; I/O failures surface as `IOError`.

use crate::common::value::Value;
use crate::infra::runtime_state::set_native_error;
use crate::vm::io;

pub fn native_input(args: &[Value]) -> Value {
    if args.len() > 1 {
        set_native_error(format!(
            "TypeError: input() expected at most 1 argument, got {}",
            args.len()
        ));
        return Value::Null;
    }

    let prompt = match args.first() {
        None => "",
        Some(Value::String(s)) => s.as_str(),
        Some(other) => {
            set_native_error(format!(
                "TypeError: input() prompt must be a string, got {}",
                value_type_name(other)
            ));
            return Value::Null;
        }
    };

    match io::read_line(prompt) {
        Ok(line) => Value::String(line),
        Err(e) => {
            set_native_error(format!("IOError: input() failed: {}", e));
            Value::Null
        }
    }
}

fn value_type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Int(_) => "int",
        Value::Float(_) => "float",
        Value::Number(_) => "number",
        Value::Bool(_) => "bool",
        Value::String(_) => "string",
        Value::Array(_) | Value::ArrayView(_) => "array",
        Value::Object(_) => "object",
        Value::Table(_) => "table",
        Value::Set(_) => "set",
        Value::Tuple(_) => "tuple",
        Value::Function(_) | Value::NativeFunction(_) | Value::ModuleFunction { .. } => "function",
        Value::Path(_) => "path",
        Value::Date(_) => "date",
        Value::Duration(_) => "duration",
        Value::ByteBuffer(_) => "bytes",
        _ => "object",
    }
}
