//! Stage 1 — `net.api` / `net.schema` host objects, decorators, and responses.

use data_code::run;
use data_code::run_with_vm;

fn eval(src: &str) -> Result<String, data_code::LangError> {
    run(src).map(|v| v.to_string())
}

#[test]
fn net_exports_api_and_schema() {
    let src = r#"
from net import api, schema, http, data
let a = api.App(title = "t", version = "1.2")
a.title
"#;
    assert_eq!(eval(src).unwrap(), "t");
}

#[test]
fn app_named_args_bind_to_properties() {
    // Named args to App bind by declared param names and are exposed as properties.
    let src = r#"
from net import api
let app = api.App(title = "My App", version = "1.0", debug = true)
app.title + ":" + app.version
"#;
    assert_eq!(eval(src).unwrap(), "My App:1.0");
}

#[test]
fn router_named_args_bind_to_properties() {
    let src = r#"
from net import api
let r = api.Router(prefix = "/users", tags = "users")
r.prefix
"#;
    assert_eq!(eval(src).unwrap(), "/users");
}

#[test]
fn schema_named_args_bind_positionally() {
    // Int(min=, max=) / Str(min_len=, max_len=, pattern=) bind by declared names.
    let src = r#"
from net import schema
let i = schema.Int(min = 1, max = 100)
let s = schema.Str(min_len = 1, max_len = 32)
let o = schema.Optional(schema.Int(), default = 0)
typeof(i)
"#;
    assert_eq!(eval(src).unwrap(), "object");
}

#[test]
fn app_constructor_returns_host_object() {
    let src = r#"
from net import api
let app = api.App(title = "My App", version = "1.0")
typeof(app)
"#;
    // Host object has `typeof` = "object".
    assert_eq!(eval(src).unwrap(), "object");
}

#[test]
fn app_get_returns_decorator_and_registers_route() {
    // `@app.get("/x")` must register a route in the VM's web registry.
    let src = r#"
from net import api
let app = api.App()

@app.get("/hello")
fn hello() {
    return "hi"
}

hello()
"#;
    let (v, vm) = run_with_vm(src).unwrap();
    assert_eq!(v.to_string(), "hi");
    let reg = vm.web_registry();
    assert_eq!(reg.routes.len(), 1);
    assert_eq!(reg.routes[0].method, "GET");
    assert_eq!(reg.routes[0].template, "/hello");
}

#[test]
fn app_route_with_method() {
    let src = r#"
from net import api
let app = api.App()

@app.route("POST", "/submit")
fn submit() {
    return "ok"
}

submit()
"#;
    let (v, vm) = run_with_vm(src).unwrap();
    assert_eq!(v.to_string(), "ok");
    let reg = vm.web_registry();
    assert_eq!(reg.routes.len(), 1);
    assert_eq!(reg.routes[0].method, "POST");
    assert_eq!(reg.routes[0].template, "/submit");
}

#[test]
fn schema_validators_return_host_objects() {
    let src = r#"
from net import schema
let i = schema.Int(min = 0, max = 10)
let s = schema.Str(min_len = 1)
let b = schema.Bool()
let o = schema.Optional(schema.Int())
typeof(i)
"#;
    assert_eq!(eval(src).unwrap(), "object");
}

#[test]
fn response_objects_are_host_objects() {
    let src = r#"
from net import api
let r = api.JSONResponse({ "a": 1 })
let h = api.HTMLResponse("<b>hi</b>")
let rd = api.RedirectResponse("/other")
typeof(r)
"#;
    assert_eq!(eval(src).unwrap(), "object");
}

#[test]
fn http_exception_is_host_object() {
    let src = r#"
from net import error
let e = error.HTTPException(404, "not found")
typeof(e)
"#;
    assert_eq!(eval(src).unwrap(), "object");
}
