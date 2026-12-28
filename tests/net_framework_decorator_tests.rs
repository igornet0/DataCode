//! Stage 0 — generic decorators (parser/AST/compiler), `@ws_route`, and removed legacy `route`.

use data_code::run;

fn eval(src: &str) -> Result<String, data_code::LangError> {
    run(src).map(|v| v.to_string())
}

#[test]
fn decorator_identity_returns_same_fn() {
    let src = r#"
fn identity(f) {
    return f
}

@identity
fn add(a) {
    return a + 1
}

add(3)
"#;
    assert_eq!(eval(src).unwrap(), "4");
}

#[test]
fn decorator_replaces_fn() {
    let src = r#"
fn replace(f) {
    fn other(a) {
        return a + 100
    }
    return other
}

@replace
fn add(a) {
    return a + 1
}

add(3)
"#;
    assert_eq!(eval(src).unwrap(), "103");
}

#[test]
fn multiple_decorators_apply_bottom_up() {
    let src = r#"
fn first(f) {
    fn a(x) { return x + 1 }
    return a
}
fn second(f) {
    fn b(x) { return x * 10 }
    return b
}

@first
@second
fn base(a) {
    return a
}

base(2)
"#;
    // bottom-up: second(base) -> b (x*10); first(b) -> a (x+1). a(2)=3
    assert_eq!(eval(src).unwrap(), "3");
}

#[test]
fn decorator_factory_call_expression() {
    let src = r#"
fn make(k) {
    fn dec(f) {
        fn w(a) { return a + 1 }
        return w
    }
    return dec
}

@make(5)
fn id(a) {
    return a
}

id(1)
"#;
    // make(5) -> dec; dec(id) -> w (a+1); w(1)=2
    assert_eq!(eval(src).unwrap(), "2");
}

#[test]
fn decorator_attribute_access() {
    let src = r#"
fn wrap(f) {
    fn w(a) { return a + 7 }
    return w
}
let registry = { "wrap": wrap }

@registry.wrap
fn f(a) {
    return a
}

f(1)
"#;
    assert_eq!(eval(src).unwrap(), "8");
}

#[test]
fn legacy_cache_still_works() {
    let src = r#"
@cache
fn add(a, b) {
    return a + b
}

add(2, 3)
"#;
    assert_eq!(eval(src).unwrap(), "5");
}

#[test]
fn ws_route_decorator_from_websocket_stamps_metadata() {
    let src = r#"
from websocket import ws_route

@ws_route("ping")
fn ping(req) {
    return "pong"
}

ping({})
"#;
    let (text, vm) = data_code::run_with_vm(src).expect("run");
    assert_eq!(text.to_string(), "pong");
    let f = vm
        .get_functions()
        .iter()
        .find(|f| f.name == "ping")
        .expect("ping function");
    assert_eq!(f.ws_route_type.as_deref(), Some("ping"));
}

#[test]
fn ws_route_decorator_validates_arguments() {
    let bad_ws = r#"
from websocket import ws_route
ws_route("")
"#;
    let err = eval(bad_ws).unwrap_err().to_string();
    assert!(err.contains("ws_route()"), "unexpected error: {err}");
}

#[test]
fn removed_route_import_from_net_fails_with_missing_export() {
    let err = eval("from net import route\n").unwrap_err().to_string();
    assert!(
        err.contains("has no attribute 'route'"),
        "expected missing export error mentioning route, got: {err}"
    );
    assert!(
        err.contains("Available: api, data, error, http, schema"),
        "expected available exports without route, got: {err}"
    );
}

#[test]
fn legacy_route_decorator_is_undefined_without_import() {
    let src = r#"
@route("GET", "/")
fn index() {
    return "ok"
}

index()
"#;
    let err = eval(src).unwrap_err().to_string();
    assert!(
        err.contains("route") || err.contains("null"),
        "expected error mentioning route, got: {err}"
    );
}

#[test]
fn route_is_not_exported_from_net_star_import() {
    let src = r#"
from net import *

@route("GET", "/star")
fn star(req) {
    return "starred"
}

star({})
"#;
    let err = eval(src).unwrap_err().to_string();
    assert!(
        err.contains("null") || err.contains("route"),
        "expected star import to omit route, got: {err}"
    );
}

#[test]
fn route_is_not_exported_from_websocket() {
    let err = eval("from websocket import route\n")
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("has no attribute 'route'"),
        "expected missing export error mentioning route, got: {err}"
    );
}

#[test]
fn removed_datacode_server_module_cannot_be_imported() {
    let src = r#"
from datacode_server import route
route("GET", "/")
"#;
    let err = eval(src).unwrap_err().to_string();
    assert!(
        err.contains("datacode_server") || err.contains("Unknown module"),
        "expected import error mentioning datacode_server, got: {err}"
    );
}

#[test]
fn removed_ws_module_cannot_be_imported() {
    let src = r#"
from ws import source_table
source_table("orders")
"#;
    let err = eval(src).unwrap_err().to_string();
    assert!(
        err.contains("ws") || err.contains("Unknown module"),
        "expected import error mentioning ws, got: {err}"
    );
}

#[test]
fn newline_at_is_not_matmul() {
    let src = r#"
fn dec(f) {
    fn w(a) { return a + 10 }
    return w
}

let x = 1

@dec
fn g(a) {
    return a
}

g(1)
"#;
    assert_eq!(eval(src).unwrap(), "11");
}

#[test]
fn decorated_fn_is_not_cached_static_call() {
    // A decorated function's name is rebound; calling it must load the rebound value,
    // not a stale constant of the raw function.
    let src = r#"
fn replace(f) {
    fn other(a) {
        return a + 50
    }
    return other
}

@replace
fn compute(a) {
    return a
}

compute(1)
"#;
    assert_eq!(eval(src).unwrap(), "51");
}
