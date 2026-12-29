//! End-to-end tests for `web.browser` provided by the optional DataWeb module.
//!
//! They never touch the public internet: every test serves its own page from a
//! loopback HTTP server. The tests skip when the DataWeb library or the
//! `rust-browser` runtime cannot be found, so a plain `cargo test` still works
//! on machines without the optional module installed.
//!
//! Auto-discovery order mirrors DataCode's own loader:
//! - module: `DataWeb/target/{debug,release}`, cwd, exe dir/native,
//!   `~/.datacode/native`, `DATACODE_NATIVE_PATH`
//! - runtime: `DATAWEB_BROWSER_BIN`, `DataWeb/target/{debug,release}`,
//!   `~/.datacode/dataweb`, `PATH`, and a build tree next to the temp dir
//!
//! Set `DATAWEB_NATIVE_PATH` / `DATAWEB_BROWSER_BIN` explicitly to override.

use data_code::run;
use data_code::run_with_base_path;
use data_code::run_with_vm_with_policy;
use data_code::vm::PermissionPolicy;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::Duration;

/// Serializes tests: they mutate process-wide env vars used by the loader.
static ENV_LOCK: Mutex<()> = Mutex::new(());

const PAGE: &str = r##"<!doctype html>
<html><head><title>DataWeb Test</title></head>
<body>
  <h1 id="title">DataWeb Test</h1>
  <div class="item" data-id="1"><span class="name">Alpha</span><a href="/a">A</a></div>
  <div class="item" data-id="2"><span class="name">Beta</span><a href="/b">B</a></div>
  <input id="name"><input id="pass">
  <select id="sel"><option value="one">One</option><option value="two">Two</option></select>
  <button id="btn" onclick="document.getElementById('out').textContent = document.getElementById('name').value + ':' + document.getElementById('sel').value + ':' + document.getElementById('pass').value">Go</button>
  <div id="out">idle</div>
</body></html>"##;

const SECOND_PAGE: &str = r##"<!doctype html>
<html><head><title>Second</title></head><body><h1 id="second">Second</h1></body></html>"##;

struct TestServer {
    url: String,
    stop: Arc<AtomicBool>,
    handle: Option<thread::JoinHandle<()>>,
}

impl TestServer {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback server");
        listener
            .set_nonblocking(true)
            .expect("loopback server nonblocking");
        let addr = listener.local_addr().expect("loopback addr");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = Arc::clone(&stop);
        let handle = thread::spawn(move || {
            while !stop_thread.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        let _ = serve(stream);
                    }
                    Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });
        Self {
            url: format!("http://{}/", addr),
            stop,
            handle: Some(handle),
        }
    }

    fn second_url(&self) -> String {
        format!("{}second", self.url)
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

fn serve(mut stream: TcpStream) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
    let mut buf = [0u8; 4096];
    let n = stream.read(&mut buf)?;
    let request = String::from_utf8_lossy(&buf[..n]);
    let path = request
        .lines()
        .next()
        .and_then(|line| line.split_whitespace().nth(1))
        .unwrap_or("/");
    let body = if path.starts_with("/second") {
        SECOND_PAGE
    } else {
        PAGE
    };
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    stream.write_all(response.as_bytes())?;
    let _ = stream.flush();
    Ok(())
}

fn lib_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "libdataweb.dylib"
    } else if cfg!(target_os = "windows") {
        "dataweb.dll"
    } else {
        "libdataweb.so"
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
    dirs.into_iter().find(|dir| dir.join(lib_name()).is_file())
}

fn exe_name() -> &'static str {
    if cfg!(windows) {
        "rust-browser.exe"
    } else {
        "rust-browser"
    }
}

fn find_browser_exe() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("DATAWEB_BROWSER_BIN") {
        let path = PathBuf::from(path);
        if path.is_file() {
            return Some(path);
        }
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let profiles = ["release", "debug"];
    let mut candidates = Vec::new();
    for profile in profiles {
        candidates.push(
            root.join("DataWeb")
                .join("target")
                .join(profile)
                .join(exe_name()),
        );
        candidates.push(
            std::env::temp_dir()
                .join("opencode")
                .join("RustBrowser")
                .join("target")
                .join(profile)
                .join(exe_name()),
        );
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(exe_name()));
        }
    }
    if let Some(home) = std::env::var_os("HOME") {
        candidates.push(
            PathBuf::from(home)
                .join(".datacode")
                .join("dataweb")
                .join(exe_name()),
        );
    }
    if let Some(path_var) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path_var) {
            candidates.push(dir.join(exe_name()));
        }
    }
    candidates.into_iter().find(|path| path.is_file())
}

/// Prepare the process-wide loader environment, or `None` when the optional
/// module/runtime is unavailable.
fn fixture() -> Option<MutexGuard<'static, ()>> {
    let guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let module_dir = find_module_dir()?;
    let browser = find_browser_exe()?;
    std::env::set_var("DATACODE_NATIVE_PATH", &module_dir);
    std::env::set_var("DATAWEB_BROWSER_BIN", &browser);
    Some(guard)
}

fn skip() {
    eprintln!("skipping: DataWeb module or rust-browser runtime not found");
}

#[test]
fn browser_dom_operations_and_close() {
    let Some(_guard) = fixture() else {
        skip();
        return;
    };
    let server = TestServer::start();
    let code = r##"
from web import browser
from net import data
page = browser.open("__URL__", true)
page.wait_for("#title")
if page.find("#title").text() != "DataWeb Test" {
    throw "unexpected title"
}
items = data.extract(page, ".item", { "name": ".name" })
if len(items) != 2 or items[0]["name"] != "Alpha" {
    throw "data.extract(page)"
}
if len(page.text()) < 20 {
    throw "page text too short"
}
if len(page.find_all(".item")) != 2 {
    throw "find_all count"
}
if page.find(".item").attr("data-id") != "1" {
    throw "attr"
}
attrs = page.find(".item").attributes
if attrs["data-id"] != "1" {
    throw "attributes"
}
page.type("#name", "Bob")
page.fill("#pass", "secret")
page.select("#sel", "two")
page.click("#btn")
page.wait_for("#out")
out = page.find("#out").text()
if out != "Bob:two:secret" {
    throw "form result: " + out
}
page.set_cookie("session", "abc")
found = false
for c in page.cookies {
    if c["name"] == "session" and c["value"] == "abc" {
        found = true
    }
}
if !found {
    throw "cookie not set"
}
page.delete_cookie("session")
page.close()
page.close()
"##
    .replace("__URL__", &server.url);
    run(&code).expect("browser DOM operations");
}

#[test]
fn browser_goto_navigates() {
    let Some(_guard) = fixture() else {
        skip();
        return;
    };
    let server = TestServer::start();
    let code = r##"
from web import browser
page = browser.open("__URL__", true)
page.goto("__SECOND__")
page.wait_for_navigation()
if page.find("#second").text() != "Second" {
    throw "goto did not navigate"
}
page.close()
"##
    .replace("__URL__", &server.url)
    .replace("__SECOND__", &server.second_url());
    run(&code).expect("browser goto");
}

#[test]
fn browser_screenshot_writes_file() {
    let Some(_guard) = fixture() else {
        skip();
        return;
    };
    let server = TestServer::start();
    let path = std::env::temp_dir().join(format!(
        "dataweb-test-shot-{}-{}.png",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let code = r##"
from web import browser
page = browser.open("__URL__", true)
page.wait_for("#title")
page.screenshot("__SHOT__")
page.close()
"##
    .replace("__URL__", &server.url)
    .replace("__SHOT__", &path.to_string_lossy());
    run(&code).expect("browser screenshot");
    let meta = std::fs::metadata(&path).expect("screenshot file");
    assert!(meta.len() > 0, "screenshot is empty");
    let _ = std::fs::remove_file(&path);
}

#[test]
fn browser_restricted_policy_denies_open() {
    let Some(_guard) = fixture() else {
        skip();
        return;
    };
    let server = TestServer::start();
    let code = r##"
from web import browser
page = browser.open("__URL__", true)
page.close()
"##
    .replace("__URL__", &server.url);
    match run_with_vm_with_policy(&code, PermissionPolicy::Restricted) {
        Err(e) => {
            let msg = format!("{:?}", e);
            assert!(
                msg.contains("permission denied")
                    || msg.contains("net.browser")
                    || msg.contains("PermissionError"),
                "unexpected error: {}",
                msg
            );
        }
        Ok(_) => panic!("Restricted policy must deny web.browser"),
    }
}

#[test]
fn browser_repeated_runs_and_implicit_cleanup() {
    let Some(_guard) = fixture() else {
        skip();
        return;
    };
    let server = TestServer::start();
    let code = r##"
from web import browser
from net import data
page = browser.open("__URL__", true)
page.wait_for("#title")
if page.find("#title").text() != "DataWeb Test" {
    throw "unexpected title"
}
items = data.extract(page, ".item", { "name": ".name" })
if len(items) != 2 or items[0]["name"] != "Alpha" {
    throw "data.extract(page)"
}
"##
    .replace("__URL__", &server.url);
    for attempt in 0..3 {
        run(&code).unwrap_or_else(|e| panic!("run {} failed: {:?}", attempt, e));
    }
}

#[test]
fn browser_error_path_cleans_up() {
    let Some(_guard) = fixture() else {
        skip();
        return;
    };
    let server = TestServer::start();
    let failing = r##"
from web import browser
page = browser.open("__URL__", true)
page.wait_for("#title")
throw "intentional failure"
"##
    .replace("__URL__", &server.url);
    let err = run(&failing).expect_err("script must fail");
    let msg = format!("{:?}", err);
    assert!(
        msg.contains("intentional failure"),
        "unexpected error: {}",
        msg
    );

    // A fresh run must still be able to start a browser after the failed one.
    let ok = r##"
from web import browser
page = browser.open("__URL__", true)
if page.find("#title").text() != "DataWeb Test" {
    throw "unexpected title"
}
page.close()
"##
    .replace("__URL__", &server.url);
    run(&ok).expect("run after error");
}

#[test]
fn browser_stealth_and_options_parse() {
    let Some(_guard) = fixture() else {
        skip();
        return;
    };
    let server = TestServer::start();
    // `stealth=true` and the nested options bag must be accepted; the local
    // server proves that open/close still work with those arguments.
    let code = r##"
from web import browser
page = browser.open("__URL__", stealth=true, headless=true, options={
    profile: "__PROFILE__",
    locale: "en-US",
    viewport: [800, 600]
})
page.wait_for("#title")
if page.find("#title").text() != "DataWeb Test" {
    throw "unexpected title"
}
page.close()
"##
    .replace("__URL__", &server.url)
    .replace("__PROFILE__", &{
        let dir = std::env::temp_dir().join(format!("dataweb-profile-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("profile dir");
        dir.to_string_lossy().into_owned()
    });
    run(&code).expect("stealth options");
}

#[test]
fn browser_import_inside_dc_module() {
    let Some(_guard) = fixture() else {
        skip();
        return;
    };
    // `web` is an optional module prebound in the main VM table. Verify that a
    // `.dc` program module (which gets its own global table) can still import
    // `web.browser` after DataWeb registers it at startup.
    let dir = std::env::temp_dir().join(format!("dataweb-dcmodule-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("module dir");
    std::fs::write(
        dir.join("browsermod.dc"),
        "from web import browser\nlet has_browser = browser.open != null\n",
    )
    .expect("write browsermod.dc");
    let result = run_with_base_path("import browsermod\nbrowsermod.has_browser\n", &dir);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(
        result.expect("web.browser must resolve inside a .dc module"),
        data_code::Value::Bool(true)
    );
}
