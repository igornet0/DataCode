//! Tests for the built-in `net` module (HTTP / data) and the optional external
//! `web` module (DataWeb browser automation).

use data_code::run;
use data_code::run_with_vm_with_policy;
use data_code::vm::PermissionPolicy;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

/// Serializes tests that mutate process-wide native-module loader env vars.
static ENV_LOCK: Mutex<()> = Mutex::new(());

fn spawn_tiny_http_server() -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let url = format!("http://{}/", addr);
    let handle = thread::spawn(move || {
        if let Ok((mut stream, _)) = listener.accept() {
            let mut buf = [0u8; 1024];
            let _ = stream.read(&mut buf);
            let body = r#"{"users":[{"id":1,"name":"Alex"},{"id":2,"name":"Sam"}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    thread::sleep(Duration::from_millis(20));
    (url, handle)
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Loopback server that echoes method, path, query, one header and body as JSON.
/// Serves exactly `requests` connections; paths containing `missing` return 404.
fn spawn_echo_server(requests: usize) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let addr = listener.local_addr().expect("addr");
    let url = format!("http://{}", addr);
    let handle = thread::spawn(move || {
        for _ in 0..requests {
            let Ok((mut stream, _)) = listener.accept() else {
                return;
            };
            let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
            let mut data = Vec::new();
            let mut buf = [0u8; 4096];
            let header_end = loop {
                match stream.read(&mut buf) {
                    Ok(0) => break None,
                    Ok(n) => {
                        data.extend_from_slice(&buf[..n]);
                        if let Some(pos) = find_subslice(&data, b"\r\n\r\n") {
                            break Some(pos + 4);
                        }
                    }
                    Err(_) => break None,
                }
            };
            let Some(header_end) = header_end else {
                continue;
            };
            let head = String::from_utf8_lossy(&data[..header_end]).to_string();
            let mut lines = head.lines();
            let request_line = lines.next().unwrap_or_default();
            let mut parts = request_line.split_whitespace();
            let method = parts.next().unwrap_or_default().to_string();
            let target = parts.next().unwrap_or("/").to_string();
            let (path, query) = match target.split_once('?') {
                Some((path, query)) => (path.to_string(), query.to_string()),
                None => (target, String::new()),
            };
            let mut header_value = String::new();
            let mut content_length = 0usize;
            for line in lines {
                if let Some((name, value)) = line.split_once(':') {
                    let name = name.trim().to_ascii_lowercase();
                    let value = value.trim();
                    if name == "x-test" {
                        header_value = value.to_string();
                    } else if name == "content-length" {
                        content_length = value.parse().unwrap_or(0);
                    }
                }
            }
            let mut body = data[header_end..].to_vec();
            while body.len() < content_length {
                match stream.read(&mut buf) {
                    Ok(0) => break,
                    Ok(n) => body.extend_from_slice(&buf[..n]),
                    Err(_) => break,
                }
            }
            let body_str =
                String::from_utf8_lossy(&body[..body.len().min(content_length)]).to_string();
            let status = if path.contains("missing") { 404 } else { 200 };
            let reason = if status == 404 { "Not Found" } else { "OK" };
            let payload = serde_json::json!({
                "method": method,
                "path": path,
                "query": query,
                "x_test": header_value,
                "body": body_str,
            })
            .to_string();
            let resp = format!(
                "HTTP/1.1 {} {}\r\nContent-Type: application/json\r\nX-Reply: yes\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                status,
                reason,
                payload.len(),
                payload
            );
            let _ = stream.write_all(resp.as_bytes());
        }
    });
    thread::sleep(Duration::from_millis(20));
    (url, handle)
}

fn dataweb_lib_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "libdataweb.dylib"
    } else if cfg!(target_os = "windows") {
        "dataweb.dll"
    } else {
        "libdataweb.so"
    }
}

fn browser_exe_name() -> &'static str {
    if cfg!(windows) {
        "rust-browser.exe"
    } else {
        "rust-browser"
    }
}

fn find_module_dir() -> Option<PathBuf> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut dirs = vec![
        root.join("DataWeb").join("target").join("release"),
        root.join("DataWeb").join("target").join("debug"),
        std::env::current_dir().unwrap_or_default(),
    ];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.to_path_buf());
            dirs.push(dir.join("native"));
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(PathBuf::from(home).join(".datacode").join("native"));
    }
    if let Some(extra) = std::env::var_os("DATACODE_NATIVE_PATH") {
        dirs.extend(std::env::split_paths(&extra));
    }
    dirs.into_iter()
        .find(|dir| dir.join(dataweb_lib_name()).is_file())
}

fn find_browser_exe() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("DATAWEB_BROWSER_BIN") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let mut candidates = Vec::new();
    for profile in ["release", "debug"] {
        candidates.push(
            root.join("DataWeb")
                .join("target")
                .join(profile)
                .join(browser_exe_name()),
        );
        candidates.push(
            std::env::temp_dir()
                .join("opencode")
                .join("RustBrowser")
                .join("target")
                .join(profile)
                .join(browser_exe_name()),
        );
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(browser_exe_name()));
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(
            PathBuf::from(home)
                .join(".datacode")
                .join("dataweb")
                .join(browser_exe_name()),
        );
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            candidates.push(dir.join(browser_exe_name()));
        }
    }
    candidates.into_iter().find(|path| path.is_file())
}

/// Holds the env lock and restores the loader variables when the test ends, so
/// tests that expect DataWeb to be absent are not affected by browser tests.
struct BrowserEnvGuard {
    _lock: MutexGuard<'static, ()>,
    prev_native_path: Option<std::ffi::OsString>,
    prev_browser_bin: Option<std::ffi::OsString>,
}

impl Drop for BrowserEnvGuard {
    fn drop(&mut self) {
        match self.prev_native_path.take() {
            Some(value) => std::env::set_var("DATACODE_NATIVE_PATH", value),
            None => std::env::remove_var("DATACODE_NATIVE_PATH"),
        }
        match self.prev_browser_bin.take() {
            Some(value) => std::env::set_var("DATAWEB_BROWSER_BIN", value),
            None => std::env::remove_var("DATAWEB_BROWSER_BIN"),
        }
    }
}

/// `Some` only when both DataWeb and `rust-browser` are installed; the guard
/// serializes the loader env vars for the duration of the test.
fn browser_fixture() -> Option<BrowserEnvGuard> {
    let lock = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let module_dir = find_module_dir()?;
    let browser = find_browser_exe()?;
    let guard = BrowserEnvGuard {
        _lock: lock,
        prev_native_path: std::env::var_os("DATACODE_NATIVE_PATH"),
        prev_browser_bin: std::env::var_os("DATAWEB_BROWSER_BIN"),
    };
    std::env::set_var("DATACODE_NATIVE_PATH", &module_dir);
    std::env::set_var("DATAWEB_BROWSER_BIN", &browser);
    Some(guard)
}

fn dataweb_installed() -> bool {
    let lib = if cfg!(target_os = "macos") {
        "libdataweb.dylib"
    } else if cfg!(target_os = "windows") {
        "dataweb.dll"
    } else {
        "libdataweb.so"
    };
    let mut dirs: Vec<std::path::PathBuf> = vec![std::env::current_dir().unwrap_or_default()];
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.to_path_buf());
            dirs.push(dir.join("native"));
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        dirs.push(
            std::path::PathBuf::from(home)
                .join(".datacode")
                .join("native"),
        );
    }
    if let Some(extra) = std::env::var_os("DATACODE_NATIVE_PATH") {
        dirs.extend(std::env::split_paths(&extra));
    }
    dirs.iter().any(|dir| dir.join(lib).is_file())
}

#[test]
fn net_import_binds_http_and_data() {
    let code = r#"
from net import http, data
1
"#;
    run(code).expect("import net namespaces");
}

#[test]
fn net_does_not_expose_browser() {
    // Must fail with or without DataWeb: browser automation belongs to the
    // external `web` module, never to built-in `net`.
    let code = r#"
from net import browser
1
"#;
    match run(code) {
        Err(e) => {
            let msg = format!("{:?}", e);
            assert!(
                msg.contains("no attribute") && msg.contains("browser"),
                "expected net to have no browser attribute, got: {}",
                msg
            );
        }
        Ok(_) => panic!("from net import browser must never work"),
    }
}

#[test]
fn web_does_not_expose_builtin_http_or_data() {
    // Without DataWeb `web` is unavailable; with DataWeb it only has `browser`.
    // In both cases the old built-in `web.http` / `web.data` paths must fail.
    for import in ["from web import http\n1\n", "from web import data\n1\n"] {
        match run(import) {
            Err(e) => {
                let msg = format!("{:?}", e);
                assert!(
                    msg.contains("DataWeb")
                        || (msg.contains("no attribute")
                            && (msg.contains("'http'") || msg.contains("'data'"))),
                    "expected old built-in web import to fail, got: {}",
                    msg
                );
            }
            Ok(_) => panic!(
                "old built-in web import must not resolve: {}",
                import.trim()
            ),
        }
    }
}

#[test]
fn web_without_dataweb_reports_optional_module() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if dataweb_installed() {
        eprintln!("skipping: DataWeb is installed in this environment");
        return;
    }
    let code = r#"
from web import browser
1
"#;
    match run(code) {
        Err(e) => {
            let msg = format!("{:?}", e);
            assert!(
                msg.contains("Optional external module 'web'")
                    && msg.contains("DataWeb")
                    && msg.contains("github.com/igornet0/DataWeb"),
                "expected a missing-optional-module error with DataWeb install hint, got: {}",
                msg
            );
        }
        Ok(_) => panic!("web.browser must be unavailable without DataWeb"),
    }
}

#[test]
fn net_import_inside_dc_module_works() {
    let dir = std::env::temp_dir().join(format!(
        "datacode_net_module_{}_{}",
        std::process::id(),
        "net_import_inside_dc_module_works"
    ));
    let _ = std::fs::create_dir_all(&dir);
    std::fs::write(
        dir.join("usesnet.dc"),
        "from net import http, data\nlet ok = 1\n",
    )
    .expect("write usesnet.dc");
    let result = data_code::run_with_base_path("import usesnet\nusesnet.ok\n", &dir);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        result.expect("built-in net must be importable from a .dc module"),
        data_code::Value::Number(1.0)
    );
}

#[test]
fn web_import_inside_dc_module_reports_optional_module() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    if dataweb_installed() {
        eprintln!("skipping: DataWeb is installed in this environment");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "datacode_web_module_{}_{}",
        std::process::id(),
        "web_import_inside_dc_module_reports_optional_module"
    ));
    let _ = std::fs::create_dir_all(&dir);
    std::fs::write(dir.join("usesweb.dc"), "from web import browser\n1\n")
        .expect("write usesweb.dc");
    let result = data_code::run_with_base_path("import usesweb\n1\n", &dir);
    let _ = std::fs::remove_dir_all(&dir);
    match result {
        Err(e) => {
            let msg = format!("{:?}", e);
            assert!(
                msg.contains("Optional external module 'web'")
                    && msg.contains("github.com/igornet0/DataWeb"),
                "expected optional-module error from inside a .dc module, got: {}",
                msg
            );
        }
        Ok(_) => panic!("web.browser must be unavailable without DataWeb"),
    }
}

#[test]
fn data_table_and_extract_from_html_string() {
    let code = r##"
from net import data
html = """
<table id="products">
  <tr><th>name</th><th>price</th></tr>
  <tr><td>Widget</td><td>1200</td></tr>
  <tr><td>Gadget</td><td>800</td></tr>
</table>
<div class="product"><span class="name">Alpha</span><span class="price">100</span><a href="/p/1">x</a></div>
<div class="product"><span class="name">Beta</span><span class="price">200</span><a href="/p/2">x</a></div>
"""
t = data.table(html, "#products")
if len(t) != 2 {
    throw "expected 2 table rows"
}
items = data.extract(html, ".product", {
    "name": ".name",
    "price": ".price",
    "url": { "selector": "a", "attribute": "href" }
})
if len(items) != 2 {
    throw "expected 2 items"
}
if items[0]["name"] != "Alpha" {
    throw "bad name"
}
if items[0]["url"] != "/p/1" {
    throw "bad url"
}
"##;
    run(code).expect("data extract/table");
}

#[test]
fn http_get_local_server() {
    let (base, handle) = spawn_tiny_http_server();
    let code = format!(
        r##"
from net import http
response = http.get("{}")
if response.ok != true {{
    throw "not ok"
}}
if response.status != 200 {{
    throw "bad status"
}}
data = response.json
if data["users"][0]["name"] != "Alex" {{
    throw "bad json"
}}
"##,
        base
    );
    run(&code).expect("http.get");
    let _ = handle.join();
}

#[test]
fn http_methods_headers_params_and_status() {
    let (base, handle) = spawn_echo_server(5);
    let code = format!(
        r##"
from net import http
base = "{base}"

r = http.get(base + "/get", {{ params: {{ q: "a b" }}, headers: {{ "X-Test": "yes" }} }})
if r.status != 200 {{ throw "get status" }}
if r.ok != true {{ throw "get ok" }}
if r.status_text != "OK" {{ throw "get status_text" }}
if r.headers["x-reply"] != "yes" {{ throw "response headers" }}
j = r.json
if j["method"] != "GET" {{ throw "get method" }}
if j["path"] != "/get" {{ throw "get path" }}
if j["query"] != "q=a%20b" {{ throw "query params" }}
if j["x_test"] != "yes" {{ throw "request headers" }}
if j["body"] != "" {{ throw "get body" }}

r = http.post(base + "/post", {{ json: {{ "a": 1 }} }})
j = r.json
if j["method"] != "POST" {{ throw "post method" }}
if len(j["body"]) == 0 {{ throw "post body" }}

r = http.put(base + "/put", {{ body: "payload" }})
j = r.json
if j["method"] != "PUT" {{ throw "put method" }}
if j["body"] != "payload" {{ throw "put body" }}

r = http.delete(base + "/delete")
j = r.json
if j["method"] != "DELETE" {{ throw "delete method" }}

r = http.get(base + "/missing")
if r.status != 404 {{ throw "404 status" }}
if r.ok != false {{ throw "404 ok" }}
j = r.json
if j["method"] != "GET" {{ throw "404 body" }}
"##,
        base = base
    );
    run(&code).expect("http methods regression");
    let _ = handle.join();
}

#[test]
fn http_invalid_url_errors() {
    let code = r#"
from net import http
try {
    http.get("file:///etc/passwd")
    throw "should have failed"
} catch e {
    1
}
"#;
    run(code).expect("invalid url");
}

#[test]
fn data_table_from_array_of_objects() {
    let code = r#"
from net import data
rows = [
    { "name": "A", "price": "10" },
    { "name": "B", "price": "20" }
]
t = data.table(rows)
if len(t) != 2 {
    throw "expected 2 rows"
}
"#;
    run(code).expect("data.table from array");
}

#[test]
fn data_handles_missing_values_and_nulls() {
    let code = r##"
from net import data
html = """
<div class="item"><span class="name">A</span></div>
<div class="item"><span class="name">B</span></div>
"""
items = data.extract(html, ".item", {
    "name": ".name",
    "missing": ".does-not-exist"
})
if len(items) != 2 {
    throw "expected 2 items"
}
if items[0]["name"] != "A" {
    throw "bad name"
}
if items[0]["missing"] != "" {
    throw "missing selector must produce an empty string"
}

rows = [
    { "name": "A", "score": 1 },
    { "name": "B", "score": null }
]
t = data.table(rows)
if len(t) != 2 {
    throw "expected 2 rows with null values"
}
"##;
    run(code).expect("data missing/null handling");
}

#[test]
fn data_invalid_input_raises() {
    let code = r#"
from net import data
try {
    data.table(42)
    throw "data.table(42) should have failed"
} catch e {
    1
}
try {
    data.extract("<div></div>", ".item", {"name": 123})
    throw "invalid field schema should have failed"
} catch e {
    1
}
"#;
    run(code).expect("invalid data input raises");
}

#[test]
fn restricted_policy_denies_http() {
    let code = r#"
from net import http
http.get("https://example.com")
"#;
    match run_with_vm_with_policy(code, PermissionPolicy::Restricted) {
        Err(e) => {
            let msg = format!("{:?}", e);
            assert!(
                msg.contains("permission denied")
                    || msg.contains("net.http")
                    || msg.contains("IOError"),
                "unexpected error: {}",
                msg
            );
        }
        Ok(_) => panic!("expected permission denial"),
    }
}

#[test]
fn browser_stealth_options_parse() {
    let Some(_guard) = browser_fixture() else {
        eprintln!("skipping: DataWeb module or rust-browser runtime not found");
        return;
    };
    // Compile/runtime: stealth=true and options={...} must bind without type errors.
    // Does not launch a browser — invalid URL fails after options parse.
    let code = r#"
from web import browser
try {
    browser.open("file:///stealth-options-check", stealth=true)
    throw "should reject file url"
} catch e {
    1
}
try {
    browser.open("file:///stealth-options-check", options={
        stealth: true,
        profile: "./.tmp_web_profile_test"
    })
    throw "should reject file url"
} catch e {
    1
}
"#;
    run(code).expect("stealth options parse");
}

#[test]
fn browser_open_example_com() {
    let Some(_guard) = browser_fixture() else {
        eprintln!("skipping: DataWeb module or rust-browser runtime not found");
        return;
    };
    // Name kept from the Chromium-era test; the URL is now a local server.
    let (base, handle) = spawn_tiny_http_server();
    let code = format!(
        r#"
from web import browser
page = browser.open("{base}", true)
text = page.text()
page.close()
if len(text) < 1 {{
    throw "empty page text"
}}
"#
    );
    run(&code).expect("browser open");
    let _ = handle.join();
}

#[test]
fn browser_stealth_open_example_com() {
    let Some(_guard) = browser_fixture() else {
        eprintln!("skipping: DataWeb module or rust-browser runtime not found");
        return;
    };
    // Name kept from the Chromium-era test; the URL is now a local server.
    let (base, handle) = spawn_tiny_http_server();
    let code = format!(
        r#"
from web import browser
page = browser.open("{base}", stealth=true, headless=true)
text = page.text()
page.close()
if len(text) < 1 {{
    throw "empty page text"
}}
"#
    );
    run(&code).expect("stealth browser open");
    let _ = handle.join();
}

#[test]
fn http_response_typeof() {
    let (base, handle) = spawn_tiny_http_server();
    let code = format!(
        r##"
from net import http
response = http.get("{}")
if typeof(response) != "http_response" {{
    throw "bad typeof"
}}
"##,
        base
    );
    run(&code).expect("typeof");
    let _ = handle.join();
}
