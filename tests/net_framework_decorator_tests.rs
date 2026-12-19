//! Stage 0 — generic decorators (parser/AST/compiler) and legacy decorator compatibility.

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
fn route_decorator_from_datacode_server_stamps_metadata_and_returns_callable() {
    // `route` is not a keyword: it is imported from `datacode_server`, stamps route
    // metadata on the function, and returns the function itself (still callable).
    let src = r#"
from datacode_server import route

@route("GET", "/items/{id}")
fn index() {
    return "ok"
}

index()
"#;
    assert_eq!(eval(src).unwrap(), "ok");
}

#[test]
fn route_decorator_stamps_metadata_via_vm() {
    let src = r#"
from datacode_server import route

@route("POST", "/items")
fn create(req) {
    return "created"
}

create({})
"#;
    let out = data_code::run_with_vm(src).expect("run");
    let (text, vm) = out;
    assert_eq!(text.to_string(), "created");
    let f = vm
        .get_functions()
        .iter()
        .find(|f| f.name == "create")
        .expect("create function");
    assert_eq!(f.route_method.as_deref(), Some("POST"));
    assert_eq!(f.route_path.as_deref(), Some("/items"));
}

#[test]
fn route_decorator_is_ordinary_variable_after_import() {
    // Decorator applied in variable form: `let deco = route(...); let wrapped = deco(fn)`.
    let src = r#"
from datacode_server import route

let deco = route("GET", "/x")
let handler = fn(req) => "hi " + req
let wrapped = deco(handler)
typeof(wrapped) + ":" + wrapped("bob")
"#;
    assert_eq!(eval(src).unwrap(), "function:hi bob");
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
fn route_decorator_requires_import_from_datacode_server() {
    let src = r#"
@route("GET", "/")
fn index() {
    return "ok"
}

index()
"#;
    let err = eval(src).unwrap_err().to_string();
    assert!(
        err.contains("route"),
        "expected error mentioning route, got: {err}"
    );
}

#[test]
fn route_decorator_not_exported_from_websocket() {
    // `ws_route` lives in `websocket`, not `datacode_server`; `route` is not in `websocket` either.
    let src = r#"
from websocket import route
route("GET", "/")
"#;
    let err = eval(src).unwrap_err().to_string();
    assert!(
        err.contains("route"),
        "expected import error mentioning route, got: {err}"
    );
}

#[test]
fn route_decorator_validates_arguments() {
    let bad_method = r#"
from datacode_server import route
route(1, "/")
"#;
    let err = eval(bad_method).unwrap_err().to_string();
    assert!(err.contains("route()"), "unexpected error: {err}");

    let bad_path = r#"
from datacode_server import route
route("GET", 2)
"#;
    let err = eval(bad_path).unwrap_err().to_string();
    assert!(err.contains("route()"), "unexpected error: {err}");

    let bad_ws = r#"
from websocket import ws_route
ws_route("")
"#;
    let err = eval(bad_ws).unwrap_err().to_string();
    assert!(err.contains("ws_route()"), "unexpected error: {err}");
}

#[test]
fn route_decorator_star_import_from_datacode_server() {
    let src = r#"
from datacode_server import *

@route("GET", "/star")
fn star(req) {
    return "starred"
}

star({})
"#;
    assert_eq!(eval(src).unwrap(), "starred");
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
