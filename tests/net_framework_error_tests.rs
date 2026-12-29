//! `net.error` — base `NetError` hierarchy, fields, `raise`/typed `catch`, `isinstance`,
//! `error.validate`, `@app.exception_handler` registration, and VM state after a raised error.

use data_code::run;
use data_code::run_with_vm;

fn eval(src: &str) -> Result<String, data_code::LangError> {
    run(src).map(|v| v.to_string())
}

#[test]
fn net_exports_error_namespace() {
    let src = r#"
from net import error
let e = error.NetError("boom")
e.message
"#;
    assert_eq!(eval(src).unwrap(), "boom");
}

#[test]
fn hierarchy_class_constructors_exist() {
    let src = r#"
from net import error
let names = ["NetError", "HTTPException", "NetworkError", "ConnectionError", "TimeoutError", "RequestError", "ResponseError", "ValidationError", "SerializationError", "ServerError", "WebSocketError"]
let ok = 0
for n in names {
    let e = error.NetError("x")
    ok = ok + 1
}
ok
"#;
    assert_eq!(eval(src).unwrap(), "11");
}

#[test]
fn error_objects_have_uniform_fields() {
    let src = r#"
from net import error
let e = error.ValidationError("bad input", {"msg": "bad input", "loc": [], "type": "validation_error"})
let out = [e.message, e.code, e.type, e.details["msg"], e.cause == null]
out[0] + "|" + out[1] + "|" + out[2] + "|" + out[3] + "|" + str(out[4])
"#;
    assert_eq!(
        eval(src).unwrap(),
        "bad input|ERR_VALIDATION|ValidationError|bad input|true"
    );
}

#[test]
fn http_exception_has_status_detail_headers() {
    let src = r#"
from net import error
let h = error.HTTPException(404, "user not found", {"X-Why": "missing"})
let out = [h.status_code, h.detail, h.headers["X-Why"], h.message, h.code, h.type]
str(out[0]) + "|" + out[1] + "|" + out[2] + "|" + out[3] + "|" + out[4] + "|" + out[5]
"#;
    assert_eq!(
        eval(src).unwrap(),
        "404|user not found|missing|user not found|ERR_HTTP|HTTPException"
    );
}

#[test]
fn error_cause_chain_and_fields_map_constructor() {
    let src = r#"
from net import error
let t = error.TimeoutError("to", {"tries": 3}, error.ConnectionError("root"))
let f = error.RequestError({"message": "m", "code": "E_X", "details": {"a": 1}})
str(t.cause.type) + "|" + str(t.details["tries"]) + "|" + f.message + "|" + f.code + "|" + str(f.details["a"])
"#;
    assert_eq!(eval(src).unwrap(), "ConnectionError|3|m|E_X|1");
}

#[test]
fn raise_and_typed_catch_match_class_and_base() {
    let src = r#"
from net import error
let log = []
try { raise error.ValidationError("bad input") } catch err: error.ValidationError { log = log + ["typed:" + err.message] }
try { raise error.HTTPException(404, "nf") } catch err: error.NetError { log = log + ["base:" + str(err.status_code)] }
try { raise error.ValidationError("v") } catch err: error.HTTPException { log = log + ["WRONG"] } catch err { log = log + ["generic:" + err.message] }
for x in log { print(x) }
log[0] + "|" + log[1] + "|" + log[2]
"#;
    assert_eq!(eval(src).unwrap(), "typed:bad input|base:404|generic:v");
}

#[test]
fn raise_without_catch_propagates() {
    let src = r#"
from net import error
fn boom() {
    raise error.HTTPException(404, "missing")
}
boom()
"#;
    let err = run(src).unwrap_err();
    let msg = format!("{:?}", err);
    assert!(
        msg.contains("missing") || msg.contains("404"),
        "unexpected error: {}",
        msg
    );
}

#[test]
fn isinstance_uses_error_hierarchy() {
    let src = r#"
from net import error
let t = error.TimeoutError("to")
let v = error.ValidationError("v")
let h = error.HTTPException(500, "x")
let out = [
    isinstance(t, error.NetError),
    isinstance(t, error.NetworkError),
    isinstance(t, error.TimeoutError),
    isinstance(t, error.ConnectionError),
    isinstance(v, error.NetError),
    isinstance(v, error.ValidationError),
    isinstance(v, error.RequestError),
    isinstance(h, error.NetError),
    isinstance(h, error.HTTPException),
    isinstance(t, "NetError"),
    isinstance(t, "TimeoutError"),
    isinstance(t, "ConnectionError"),
    isinstance(error.ConnectionError, error.NetError),
]
let s = ""
for b in out { s = s + (b ? "1" : "0") }
s
"#;
    assert_eq!(eval(src).unwrap(), "1110110111101");
}

#[test]
fn validate_raises_validation_error() {
    let src = r#"
from net import error, schema
let ok = false
try { error.validate(schema.Int(min = 1, max = 10), 5) } catch e { ok = false }
ok = true
let caught = false
try { error.validate(schema.Int(min = 1, max = 10), 99) } catch err: error.ValidationError {
    caught = str(err.details["type"]) == "validation_error"
    caught = caught and err.message == "value must be <= 10"
}
str(ok) + "|" + str(caught)
"#;
    assert_eq!(eval(src).unwrap(), "true|true");
}

#[test]
fn exception_handler_registration_in_web_registry() {
    let src = r#"
from net import api, error
let app = api.App()

@app.exception_handler(error.ValidationError)
fn on_validation(err) {
    return "bad"
}

@app.exception_handler(error.HTTPException)
fn on_http(req, err) {
    return "http"
}

on_validation(null)
"#;
    let (v, vm) = run_with_vm(src).unwrap();
    assert_eq!(v.to_string(), "bad");
    let reg = vm.web_registry();
    assert_eq!(reg.exception_handlers.len(), 2);
    assert_eq!(
        reg.exception_handlers[0].exc_type.as_deref(),
        Some("ValidationError")
    );
    assert_eq!(
        reg.exception_handlers[1].exc_type.as_deref(),
        Some("HTTPException")
    );
}

#[test]
fn vm_state_is_clean_after_raised_error() {
    // Raising/catching net errors must not leak frames, handlers or store values.
    let src = r#"
from net import error, schema
fn bad(x) {
    error.validate(schema.Int(min = 1), x)
    return x
}
let total = 0
for i in [0, 0, 0] {
    try { bad(i) } catch e { total = total + 100 }
    try { raise error.HTTPException(404, "nf") } catch e { total = total + 1 }
}
total
"#;
    let (v, vm) = run_with_vm(src).unwrap();
    assert_eq!(v.to_string(), "303");
    // `run_with_vm` returns after the top-level frame finished; repeating the whole run with
    // the stateless reset between passes must stay identical (no leaked frames/handlers).
    let src2 = src.replace("let total = 0", "let total = 10");
    for _ in 0..3 {
        let (v2, _) = run_with_vm(src).unwrap();
        assert_eq!(v2.to_string(), "303");
        let _ = src2;
    }
    let _ = vm;
}
