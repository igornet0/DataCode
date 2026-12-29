//! End-to-end checks that `datacode --http` and `datacode-server` serve routes
//! registered through `net.api` `App`/`Router` (including `app.include_router`).

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};
use tempfile::TempDir;

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn free_port() -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral port");
    listener.local_addr().expect("local addr").port()
}

fn wait_for_port(port: u16, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if TcpStream::connect(("127.0.0.1", port)).is_ok() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
    false
}

fn http_request(port: u16, method: &str, path: &str) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect");
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read timeout");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Length: 0\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).expect("send request");
    let mut response = String::new();
    stream.read_to_string(&mut response).expect("read response");
    response
}

fn spawn_http_server(bin: &str, http_flag: bool, script: &Path, port: u16) -> ChildGuard {
    let mut cmd = Command::new(bin);
    if http_flag {
        cmd.arg("--http");
    }
    cmd.arg(script)
        .args(["--host", "127.0.0.1", "--port", &port.to_string()])
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    let child = cmd.spawn().expect("spawn HTTP server");
    ChildGuard(child)
}

fn binaries() -> [(&'static str, &'static str, bool); 2] {
    [
        ("datacode", env!("CARGO_BIN_EXE_datacode"), true),
        (
            "datacode-server",
            env!("CARGO_BIN_EXE_datacode-server"),
            false,
        ),
    ]
}

#[test]
fn datacode_and_datacode_server_serve_net_api_router_with_prefix_and_params() {
    let dir = TempDir::new().expect("tempdir");
    let script = dir.path().join("app.dc");
    std::fs::write(
        &script,
        r#"
from net import api
app = api.App()
router = api.Router(prefix = "/users", tags = "users")
@router.get("/{id}")
fn get_user(id) {
    return {"id": id, "name": "Алекс"}
}
@router.post("/{id}")
fn update_user(id) {
    return {"id": id, "updated": true}
}
app.include_router(router, prefix = "/api")
"#,
    )
    .expect("write app script");

    for (label, bin, http_flag) in binaries() {
        let port = free_port();
        let _guard = spawn_http_server(bin, http_flag, &script, port);
        assert!(
            wait_for_port(port, Duration::from_secs(15)),
            "{label}: HTTP server did not start on port {port}"
        );

        let response = http_request(port, "GET", "/api/users/42");
        assert!(
            response.starts_with("HTTP/1.1 200"),
            "{label}: unexpected GET status line: {response}"
        );
        assert!(
            response.contains("\"id\":\"42\""),
            "{label}: missing id: {response}"
        );
        assert!(
            response.contains("\"name\":\"Алекс\""),
            "{label}: missing name: {response}"
        );

        let response = http_request(port, "POST", "/api/users/7");
        assert!(
            response.starts_with("HTTP/1.1 200"),
            "{label}: unexpected POST status line: {response}"
        );
        assert!(
            response.contains("\"id\":\"7\""),
            "{label}: missing id: {response}"
        );
        assert!(
            response.contains("\"updated\":true"),
            "{label}: missing updated flag: {response}"
        );

        // The router prefix alone and the router-relative path are not routes.
        let response = http_request(port, "GET", "/users/42");
        assert!(
            response.starts_with("HTTP/1.1 404"),
            "{label}: expected 404 for unprefixed path: {response}"
        );
        let response = http_request(port, "GET", "/42");
        assert!(
            response.starts_with("HTTP/1.1 404"),
            "{label}: expected 404 for router-relative path: {response}"
        );
    }
}

#[test]
fn datacode_and_datacode_server_serve_net_api_default_params() {
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/ru/19-web/03-api/01-app.dc");

    for (label, bin, http_flag) in binaries() {
        let port = free_port();
        let _guard = spawn_http_server(bin, http_flag, &script, port);
        assert!(
            wait_for_port(port, Duration::from_secs(15)),
            "{label}: HTTP server did not start on port {port}"
        );

        let response = http_request(port, "GET", "/hello");
        assert!(
            response.starts_with("HTTP/1.1 200"),
            "{label}: GET /hello failed: {response}"
        );
        assert!(
            response.contains("Привет, мир!"),
            "{label}: default parameter value was not used: {response}"
        );
    }
}
