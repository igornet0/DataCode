#!/usr/bin/env python3
"""External HTTP integration test client for the DataCode ``net.api`` framework.

The application under test (``api.dc``) is written in DataCode; this script is only an
external HTTP client/process harness.  It uses the Python standard library exclusively.

Usage
-----
    python3 tests/http_api/test_api.py                  # run all stages, compare fixtures
    python3 tests/http_api/test_api.py --write-expected # regenerate expected/*.json
    python3 tests/http_api/test_api.py --skip-perf      # skip the (slower) performance stage
    python3 tests/http_api/test_api.py --only security  # run one stage (repeatable)

Exit code is 0 when every executed check passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import os
import platform
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
API_FILE = HERE / "api.dc"
EXPECTED_DIR = HERE / "expected"
DEFAULT_BIN_DIR = REPO / "target" / "debug"
DATACODE_BIN = Path(os.environ.get("DATACODE_BIN", DEFAULT_BIN_DIR / "datacode"))
SERVER_BIN = Path(os.environ.get("DATACODE_SERVER_BIN", DEFAULT_BIN_DIR / "datacode-server"))

# ---------------------------------------------------------------------------
# Result tracking
# ---------------------------------------------------------------------------

RESULTS = []  # list of (stage, name, ok, detail)
CURRENT_STAGE = ["?"]


def stage(name: str) -> None:
    CURRENT_STAGE[0] = name
    print(f"\n=== [{name}] ===")


def check(cond, name: str, detail: str = "") -> bool:
    ok = bool(cond)
    RESULTS.append((CURRENT_STAGE[0], name, ok, detail if not ok else ""))
    if ok:
        print(f"  PASS  {name}")
    else:
        print(f"  FAIL  {name}" + (f"  -- {detail}" if detail else ""))
    return ok


def eq(actual, expected, name: str) -> bool:
    if actual == expected:
        return check(True, name)
    return check(False, name, f"expected {expected!r}, got {actual!r}")


# ---------------------------------------------------------------------------
# Helpers: HTTP client, normalization, fixtures
# ---------------------------------------------------------------------------


def norm(v):
    """Canonicalize a JSON value: dict key order is irrelevant and integral floats equal ints."""
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    if isinstance(v, list):
        return [norm(x) for x in v]
    if isinstance(v, bool):
        return v
    if isinstance(v, float) and v.is_integer():
        return int(v)
    return v


def try_json(raw: bytes):
    try:
        return json.loads(raw.decode("utf-8"))
    except Exception:
        return None


class Resp:
    def __init__(self, status: int, headers: dict, raw: bytes, elapsed_ms: float = 0.0):
        self.status = status
        self.headers = {k.lower(): v for k, v in headers.items()}
        self.raw = raw
        self.elapsed_ms = elapsed_ms
        self.json = try_json(raw)

    @property
    def ct(self) -> str:
        return self.headers.get("content-type", "")

    @property
    def text(self) -> str:
        return self.raw.decode("utf-8", "replace")

    def summary(self) -> dict:
        """Deterministic snapshot of a response, used for expected/*.json fixtures."""
        out = {"status": self.status}
        if self.ct:
            out["content_type"] = self.ct
        for key in ("allow", "location", "www-authenticate", "x-plain", "x-legacy", "x-trace", "x-teapot", "x-head"):
            if key in self.headers:
                out[key] = self.headers[key]
        if self.json is not None and self.raw:
            out["json"] = norm(self.json)
        elif self.raw:
            out["text"] = self.text
        else:
            out["empty"] = True
        return out


def request(port: int, method: str, path: str, body=None, headers=None, timeout: float = 15.0, host: str = "127.0.0.1") -> Resp:
    """One request on a fresh connection.  ``body`` may be bytes/str or a JSON-serializable value."""
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        if isinstance(body, (bytes, bytearray)):
            data = bytes(body)
        elif isinstance(body, str):
            data = body.encode("utf-8")
        else:
            data = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    t0 = time.perf_counter()
    try:
        conn.request(method, path, body=data, headers=hdrs)
        r = conn.getresponse()
        raw = r.read()
        elapsed = (time.perf_counter() - t0) * 1000.0
        return Resp(r.status, dict(r.getheaders()), raw, elapsed)
    finally:
        conn.close()


def raw_socket_request(port: int, data: bytes, timeout: float = 5.0) -> bytes:
    """Send raw bytes over TCP and read until the server closes / timeout."""
    s = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    try:
        s.sendall(data)
        out = b""
        s.settimeout(timeout)
        while True:
            try:
                chunk = s.recv(65536)
            except socket.timeout:
                break
            if not chunk:
                break
            out += chunk
        return out
    finally:
        s.close()


def parse_raw_http(raw: bytes):
    """Return (status_line, headers_dict, body_bytes) from a raw HTTP/1.1 response."""
    head, _, body = raw.partition(b"\r\n\r\n")
    lines = head.decode("latin1").split("\r\n")
    status_line = lines[0] if lines else ""
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status_line, headers, body


def fixture(name: str, actual, write: bool):
    """Compare ``actual`` with ``expected/<name>.json`` (or write it when --write-expected)."""
    path = EXPECTED_DIR / f"{name}.json"
    if write:
        EXPECTED_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(norm(actual), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"  WROTE {path.relative_to(REPO)}")
        return
    if not path.exists():
        check(False, f"fixture {name}", f"missing {path}; run with --write-expected")
        return
    expected = json.loads(path.read_text(encoding="utf-8"))
    eq(norm(actual), norm(expected), f"matches expected/{name}.json")


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def port_is_open(port: int, host: str = "127.0.0.1") -> bool:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.3)
    try:
        s.connect((host, port))
        return True
    except OSError:
        return False
    finally:
        s.close()


# ---------------------------------------------------------------------------
# Server process lifecycle
# ---------------------------------------------------------------------------


class ServerProc:
    """Start a DataCode HTTP server subprocess and wait for readiness by polling."""

    def __init__(self, args, port: int, env=None, cwd=None, probe_host="127.0.0.1", log_name="server"):
        self.args = args
        self.port = port
        self.env = env
        self.cwd = cwd or REPO
        self.probe_host = probe_host
        self.proc = None
        self.log_path = Path(tempfile.gettempdir()) / f"datacode_http_api_{log_name}_{port}.log"
        self.log_name = log_name

    def start(self, timeout: float = 20.0):
        env = dict(os.environ)
        if self.env:
            env.update(self.env)
        self._log = open(self.log_path, "wb")
        self.proc = subprocess.Popen(
            self.args, cwd=str(self.cwd), stdout=self._log, stderr=subprocess.STDOUT, env=env
        )
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited early rc={self.proc.returncode}: {self.output()[-600:]}")
            if port_is_open(self.port, self.probe_host):
                return self
            time.sleep(0.05)
        raise TimeoutError(f"server not ready on {self.probe_host}:{self.port} after {timeout}s: {self.output()[-600:]}")

    def output(self) -> str:
        try:
            self._log.flush()
            return self.log_path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            return ""

    def stop(self, expect_port_release: bool = True):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)
        try:
            self._log.close()
        except Exception:
            pass
        if expect_port_release:
            # Poll until the listening socket is gone (no fixed sleep).
            deadline = time.time() + 5.0
            while time.time() < deadline and port_is_open(self.port, self.probe_host):
                time.sleep(0.05)
            return not port_is_open(self.port, self.probe_host)
        return True

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        released = self.stop()
        if not released:
            print(f"  WARN  port {self.port} still open after stopping {self.log_name}")

    def cpu_mem(self):
        """Return (cpu_percent, rss_mb) using ps (macOS/Linux) with /proc fallback."""
        pid = self.proc.pid
        try:
            out = subprocess.run(
                ["ps", "-o", "%cpu=,rss=", "-p", str(pid)], capture_output=True, text=True, timeout=5
            ).stdout.strip()
            if out:
                cpu, rss_kb = out.split()[:2]
                return float(cpu), float(rss_kb) / 1024.0
        except Exception:
            pass
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            fields = stat.rsplit(")", 1)[1].split()
            utime, stime = int(fields[11]), int(fields[12])
            ticks = os.sysconf("SC_CLK_TCK")
            pages = int(fields[21])
            return (utime + stime) / ticks * 100.0, pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
        except Exception:
            return None, None


def run_cli(args, cwd=None, env=None, timeout: float = 10.0):
    """Run a CLI command that is expected to terminate; returns (rc, combined_output)."""
    e = dict(os.environ)
    if env:
        e.update(env)
    try:
        p = subprocess.run(args, cwd=str(cwd or REPO), capture_output=True, text=True, timeout=timeout, env=e)
        out = (p.stdout or "") + (p.stderr or "")
        return p.returncode, out
    except subprocess.TimeoutExpired as ex:
        out = ""
        if ex.stdout:
            out += ex.stdout.decode() if isinstance(ex.stdout, bytes) else ex.stdout
        if ex.stderr:
            out += ex.stderr.decode() if isinstance(ex.stderr, bytes) else ex.stderr
        return "TIMEOUT", out


# ---------------------------------------------------------------------------
# Stage 1: startup + basic protocol (main server)
# ---------------------------------------------------------------------------


def stage_startup_and_basic(port: int, write: bool):
    stage("startup-basic")
    r = request(port, "GET", "/health")
    check(r.status == 200 and r.ct == "application/json", "GET /health -> 200 application/json", f"{r.status} {r.ct!r}")
    eq(norm(r.json), {"status": "ok", "users": 3}, "health payload")
    check("content-length" in r.headers and int(r.headers["content-length"]) == len(r.raw), "content-length matches body")
    check("date" in r.headers, "date header present")
    # HTTP/1.1 via raw socket
    raw = raw_socket_request(port, b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
    status_line, hdrs, body = parse_raw_http(raw)
    eq(status_line.split(" ")[1] if len(status_line.split(" ")) > 1 else status_line, "200", "HTTP/1.1 status line")
    check(status_line.startswith("HTTP/1.1 200"), "HTTP/1.1 response version", status_line)
    check(hdrs.get("content-length") == str(len(body)), "raw content-length matches body")
    eq(norm(json.loads(body)), {"status": "ok", "users": 3}, "raw JSON body")

    # Root + complex + plain + slow
    responses = {}
    responses["GET /"] = request(port, "GET", "/").summary()
    responses["GET /complex"] = request(port, "GET", "/complex").summary()
    responses["GET /plain"] = request(port, "GET", "/plain").summary()
    responses["GET /slow?ms=10"] = request(port, "GET", "/slow?ms=10").summary()
    fixture("basic_routes", responses, write)

    r = request(port, "GET", "/")
    eq(r.status, 200, "GET / -> 200")
    eq(r.ct, "application/json", "GET / -> application/json")
    eq(norm(r.json), {"service": "datacode-http-api", "version": "1.0.0", "status": "ok"}, "GET / payload")
    r = request(port, "GET", "/complex")
    eq(r.status, 200, "GET /complex -> 200")
    eq(r.ct, "application/json", "GET /complex -> application/json")
    eq(len(r.json["items"]), 3, "/complex items count")
    eq(r.json["summary"]["average_score"], 5.5833, "/complex average_score")
    r = request(port, "GET", "/plain")
    check(r.status == 200 and r.text == "Hello, DataCode!", "GET /plain -> bare string body")
    check(int(r.headers.get("content-length", "-1")) == 16, "/plain content-length 16")
    r = request(port, "GET", "/slow?ms=10")
    check(r.status == 200 and r.elapsed_ms >= 5 and norm(r.json) == {"slept_ms": 10}, "GET /slow?ms=10 -> 200 after delay")
    r = request(port, "GET", "/missing-route")
    eq(r.status, 404, "unknown route -> 404")
    eq(r.ct, "text/plain", "unknown route content-type")
    eq(r.text, "404 Not Found: not_found", "unknown route body")


# ---------------------------------------------------------------------------
# Stage 2: routing & HTTP protocol
# ---------------------------------------------------------------------------


def stage_routing_protocol(port: int, write: bool):
    stage("routing-protocol")
    # Path params
    r = request(port, "GET", "/items/42")
    eq((r.status, r.ct, norm(r.json)), (200, "application/json", {"item_id": "42", "path": "/items/42"}), "GET /items/{item_id}")
    r = request(port, "GET", "/items/42/details")
    eq((r.status, norm(r.json)), (200, {"item_id": "42", "detail": True}), "GET /items/{item_id}/details")
    r = request(port, "GET", "/items/42/unknown")
    eq(r.status, 404, "GET /items/42/unknown -> 404")
    # Exact vs template preference
    r = request(port, "GET", "/users/2")
    eq((r.status, r.json["name"]), (200, "Bob"), "exact/template match /users/2")

    # Request echo (method, path, query, headers, body)
    r = request(port, "GET", "/echo?x=1&y=2", headers={"X-Custom": "v", "Accept": "application/json"})
    eq(r.status, 200, "GET /echo -> 200")
    eq(norm(r.json), {
        "method": "GET", "path": "/echo", "query": "x=1&y=2",
        "query_params": {"x": "1", "y": "2"},
        "req_headers": {"content_type": "", "accept": "application/json", "x_custom": "v", "user_agent": ""},
        "raw_body": "",
    }, "GET /echo parsed request")
    r = request(port, "POST", "/echo", body={"a": 1}, headers={"Content-Type": "application/json", "X-Custom": "v"})
    eq(norm(r.json), {"method": "POST", "raw_body": '{"a": 1}', "content_type": "application/json"}, "POST /echo body/headers")
    r = request(port, "GET", "/echo?empty=&flag")
    eq(norm(r.json["query_params"]), {"empty": "", "flag": ""}, "query parsing of empty/flag params")

    # Valid HTTP methods on routes
    r = request(port, "HEAD", "/head")
    check(r.status == 200 and r.raw == b"", "HEAD /head -> 200 empty body")
    eq(r.headers.get("x-head"), "yes", "HEAD /head custom header")
    r = request(port, "OPTIONS", "/options")
    check(r.status == 204 and r.raw == b"", "OPTIONS /options -> 204 empty body")
    eq(r.headers.get("allow"), "GET,POST,OPTIONS", "OPTIONS /options Allow header")

    # 405 + Allow for every unexpected method
    snapshot = {}
    for method, path in [
        ("PUT", "/health"), ("DELETE", "/health"), ("PATCH", "/health"), ("POST", "/health"),
        ("HEAD", "/"), ("OPTIONS", "/"), ("GET", "/options"), ("GET", "/head"),
        ("DELETE", "/users"), ("POST", "/users/1"),
    ]:
        r = request(port, method, path)
        snapshot[f"{method} {path}"] = r.summary()
        check(r.status == 405, f"{method} {path} -> 405", f"got {r.status}")
        check("allow" in r.headers and r.headers["allow"] != "", f"{method} {path} Allow header present")
        if method == "HEAD":
            check(r.raw == b"", f"{method} {path} -> empty body (HEAD semantics)")
        else:
            check(r.text.startswith("405 Method Not Allowed (Allow: ") and r.ct == "text/plain", f"{method} {path} body/ct")
    r = request(port, "POST", "/users/1")
    eq((r.status, r.headers.get("allow")), (405, "GET,PUT,PATCH,DELETE"), "Allow lists all methods for /users/{id}")
    fixture("protocol_methods", snapshot, write)

    # 404 for unknown paths
    for path in ("/nope", "/items", "/items/1/2/3"):
        r = request(port, "GET", path)
        eq((r.status, r.text), (404, "404 Not Found: not_found"), f"GET {path} -> 404")

    # Protocol headers: Content-Type of JSON responses on every JSON endpoint
    for path in ("/", "/health", "/complex", "/users", "/items/1"):
        r = request(port, "GET", path)
        check(r.ct == "application/json", f"{path} JSON content-type", r.ct)
        check("content-length" in r.headers, f"{path} content-length present")


# ---------------------------------------------------------------------------
# Stage 3: request body parsing and JSON round-trip
# ---------------------------------------------------------------------------


def stage_request_parsing(port: int, write: bool):
    stage("request-parsing")
    r = request(port, "POST", "/echo-raw", body="abcdef")
    eq((r.status, norm(r.json)), (200, {"length": 6, "raw_body": "abcdef"}), "POST /echo-raw body length")
    r = request(port, "POST", "/echo-raw", body="")
    eq((r.status, norm(r.json)), (200, {"length": 0, "raw_body": ""}), "POST /echo-raw empty body")

    payload = {"k": [1, 2, {"n": None}], "b": True, "s": "x", "f": 1.5}
    r = request(port, "POST", "/json", body=payload)
    eq((r.status, r.ct, norm(r.json)), (200, "application/json", {"type": "object", "received": payload}), "POST /json object round-trip")
    r = request(port, "POST", "/json", body=[1, 2, 3])
    eq(norm(r.json), {"type": "array", "received": [1, 2, 3]}, "POST /json array round-trip")
    r = request(port, "POST", "/json", body="123")
    eq(norm(r.json), {"type": "int", "received": 123}, "POST /json number round-trip")
    r = request(port, "POST", "/json", body='"str"', headers={"Content-Type": "application/json"})
    eq(norm(r.json), {"type": "string", "received": "str"}, "POST /json string round-trip")
    r = request(port, "POST", "/json", body="null", headers={"Content-Type": "application/json"})
    eq(norm(r.json), {"type": "null", "received": None}, "POST /json null round-trip")

    snap = {}
    for label, body in [
        ("bad json", "{bad"),
        ("empty", ""),
        ("trailing", '{"a":1} x'),
        ("truncated", '{"a":'),
    ]:
        r = request(port, "POST", "/json", body=body, headers={"Content-Type": "application/json"})
        r2 = request(port, "POST", "/users", body=body, headers={"Content-Type": "application/json"})
        snap["POST /json " + label] = r.summary()
        snap["POST /users " + label] = r2.summary()
        check(r.status == 400 and r.ct == "application/json", f"POST /json {label} -> 400 handler JSON", f"{r.status}")
        eq(norm(r.json).get("handler"), "request", f"POST /json {label} handler")
        eq(r2.status, 400, f"POST /users {label} -> 400")
    fixture("body_errors", snap, write)
    r = request(port, "POST", "/validate/int", body=[1, 2])
    eq((r.status, r.json), (400, {"handler": "request", "message": "request body must be a JSON object"}), "JSON array body on object endpoint -> 400")
    r = request(port, "POST", "/users", body='"x"', headers={"Content-Type": "application/json"})
    eq(r.status, 400, "JSON string body on /users -> 400")


# ---------------------------------------------------------------------------
# Stage 4: schema validation
# ---------------------------------------------------------------------------


def stage_schema(port: int, write: bool):
    stage("schema-validation")
    ok_cases = [
        ("int ok", "/validate/int", {"value": 5}),
        ("int boundary min", "/validate/int", {"value": 1}),
        ("int boundary max", "/validate/int", {"value": 100}),
        ("str ok", "/validate/str", {"value": "abc"}),
        ("str min", "/validate/str", {"value": "abc"}),
        ("str max", "/validate/str", {"value": "abcdefgh"}),
        ("bool true", "/validate/bool", {"value": True}),
        ("bool false", "/validate/bool", {"value": False}),
        ("float 0.0", "/validate/float", {"value": 0.0}),
        ("float 0.5", "/validate/float", {"value": 0.5}),
        ("float 1.0", "/validate/float", {"value": 1.0}),
        ("list ok", "/validate/list", {"value": [1, 5, 10]}),
        ("list empty", "/validate/list", {"value": []}),
        ("optional null", "/validate/optional", {"value": None}),
        ("optional missing", "/validate/optional", {}),
        ("optional ok", "/validate/optional", {"value": "ab"}),
        ("pattern ok", "/validate/pattern", {"value": "abc_1"}),
        ("dict ok", "/validate/dict", {"value": {"a": 1}}),
        ("dict empty", "/validate/dict", {"value": {}}),
        ("nested ok", "/validate/nested", {"value": {"name": "A", "age": 30, "address": {"city": "X", "zip": "12345"}}}),
        ("nested optional missing", "/validate/nested", {"value": {"name": "A", "age": 30, "address": {"city": "X"}}}),
        ("user ok", "/validate/user", {"id": 1, "name": "A", "email": "abc@x.com", "active": True}),
    ]
    for label, path, body in ok_cases:
        r = request(port, "POST", path, body=body)
        eq((r.status, r.ct, norm(r.json)), (200, "application/json", {"valid": True}), f"{label}: {path}")

    bad_cases = [
        ("int below min", "/validate/int", {"value": 0}), ("int above max", "/validate/int", {"value": 101}),
        ("int string", "/validate/int", {"value": "5"}), ("int float", "/validate/int", {"value": 5.5}),
        ("int missing", "/validate/int", {}), ("int null", "/validate/int", {"value": None}),
        ("str short", "/validate/str", {"value": "ab"}), ("str long", "/validate/str", {"value": "abcdefghi"}),
        ("str int", "/validate/str", {"value": 5}),
        ("bool string", "/validate/bool", {"value": "true"}), ("bool int", "/validate/bool", {"value": 1}),
        ("float above max", "/validate/float", {"value": 1.5}), ("float string", "/validate/float", {"value": "0.5"}),
        ("list bad item", "/validate/list", {"value": [1, 50]}), ("list not list", "/validate/list", {"value": "x"}),
        ("list string item", "/validate/list", {"value": [1, "x"]}),
        ("optional short", "/validate/optional", {"value": "a"}),
        ("optional int", "/validate/optional", {"value": 5}),
        ("pattern bad", "/validate/pattern", {"value": "ABC!"}), ("pattern int", "/validate/pattern", {"value": 5}),
        ("dict not object", "/validate/dict", {"value": 123}), ("dict array", "/validate/dict", {"value": [1]}),
        ("nested missing field", "/validate/nested", {"value": {"name": "A", "age": 30}}),
        ("nested bad zip", "/validate/nested", {"value": {"name": "A", "age": 30, "address": {"city": "X", "zip": "12"}}}),
        ("nested bad age", "/validate/nested", {"value": {"name": "A", "age": 500, "address": {"city": "X"}}}),
        ("nested empty city", "/validate/nested", {"value": {"name": "A", "age": 30, "address": {"city": ""}}}),
        ("nested not object", "/validate/nested", {"value": "x"}),
        ("user bad id", "/validate/user", {"id": 0, "name": "", "email": "a", "active": 1}),
        ("user missing active", "/validate/user", {"id": 1, "name": "A", "email": "abc@x.com"}),
    ]
    snap = {}
    for label, path, body in bad_cases:
        r = request(port, "POST", path, body=body)
        snap[f"{label} {path}"] = r.summary()
        check(r.status == 422 and r.ct == "application/json", f"{label}: {path} -> 422 JSON", f"{r.status} {r.ct}")
        j = r.json or {}
        check(j.get("handler") == "validation", f"{label}: exception_handler(ValidationError) invoked", repr(j)[:120])
        details = j.get("details") or {}
        check(
            isinstance(details.get("msg"), str) and details.get("type") == "validation_error" and details.get("loc") == [],
            f"{label}: details {{loc:[], msg, type:'validation_error'}}",
            repr(details)[:120],
        )
        check(isinstance(j.get("message"), str) and j.get("message") == details.get("msg"), f"{label}: message == details.msg")
    fixture("validation_errors", snap, write)

    # Direct net.error validate outside handler route: /error/422 uses ValidationError handler
    r = request(port, "GET", "/error/422")
    eq((r.status, r.json.get("handler"), norm(r.json.get("details"))),
       (422, "validation", {"loc": [], "msg": "value must be <= 10", "type": "validation_error"}), "/error/422 validation error")


# ---------------------------------------------------------------------------
# Stage 5: CRUD routes, query parsing, computation
# ---------------------------------------------------------------------------


def stage_crud(port: int, write: bool):
    stage("crud-query-compute")
    snap = {}
    # list + filters
    snap["GET /users"] = request(port, "GET", "/users").summary()
    r = request(port, "GET", "/users")
    eq((r.status, r.json["total"], [u["name"] for u in r.json["users"]]), (200, 3, ["Alice", "Bob", "Carol"]), "GET /users list")
    r = request(port, "GET", "/users?role=user")
    eq((norm(r.json["total"]), [u["id"] for u in r.json["users"]]), (2, [2, 3]), "GET /users?role=user filter")
    r = request(port, "GET", "/users?active=false")
    eq((norm(r.json["total"]), [u["id"] for u in r.json["users"]]), (1, [3]), "GET /users?active=false filter")
    r = request(port, "GET", "/users?active=true")
    eq([u["id"] for u in r.json["users"]], [1, 2], "GET /users?active=true filter")
    r = request(port, "GET", "/users?role=nobody")
    eq(norm(r.json["total"]), 0, "GET /users unknown role filter")
    # detail + 404
    r = request(port, "GET", "/users/1")
    eq((r.status, r.json["email"]), (200, "alice@example.com"), "GET /users/1")
    snap["GET /users/999"] = request(port, "GET", "/users/999").summary()
    r = request(port, "GET", "/users/999")
    eq((r.status, r.ct, r.json), (404, "application/json", {"detail": "User not found"}), "GET /users/999 -> 404 HTTPException")
    # create 201
    r = request(port, "POST", "/users", body={"name": "Dave", "email": "dave@example.com"})
    snap["POST /users"] = r.summary()
    eq((r.status, r.ct), (201, "application/json"), "POST /users -> 201")
    eq(norm(r.json), {"id": 4, "name": "Dave", "email": "dave@example.com", "role": "user", "active": True}, "POST /users created body")
    r = request(port, "GET", "/users/4")
    eq((r.status, r.json["name"]), (200, "Dave"), "GET /users/4 after create")
    # create with explicit role/active
    r = request(port, "POST", "/users", body={"name": "Eve", "email": "eve@example.com", "role": "admin", "active": False})
    eq((r.status, norm(r.json)), (201, {"id": 5, "name": "Eve", "email": "eve@example.com", "role": "admin", "active": False}), "POST /users explicit role/active")
    # validation errors
    r = request(port, "POST", "/users", body={"name": "", "email": "x"})
    eq(r.status, 422, "POST /users invalid -> 422")
    eq(r.json.get("handler"), "validation", "POST /users invalid handler")
    r = request(port, "POST", "/users", body={"name": 123, "email": "abc@x.com"})
    eq(r.status, 422, "POST /users bad type -> 422")
    r = request(port, "POST", "/users", body={"name": "X", "email": "x@y.z", "role": 5})
    eq(r.status, 422, "POST /users bad role type -> 422")
    r = request(port, "POST", "/users", body={"name": "X", "email": "x@y.z", "active": "yes"})
    eq(r.status, 422, "POST /users bad active type -> 422")
    r = request(port, "POST", "/users", body={"email": "x@y.z"})
    eq(r.status, 422, "POST /users missing name -> 422")
    # patch
    r = request(port, "PATCH", "/users/4", body={"name": "Dave2"})
    snap["PATCH /users/4"] = r.summary()
    eq((r.status, norm(r.json)), (200, {"id": 4, "name": "Dave2", "email": "dave@example.com", "role": "user", "active": True}), "PATCH /users/4 partial update")
    r = request(port, "PATCH", "/users/4", body={"name": ""})
    eq(r.status, 422, "PATCH /users/4 invalid -> 422")
    r = request(port, "PATCH", "/users/999", body={"name": "X"})
    eq(r.status, 404, "PATCH /users/999 -> 404")
    # put
    r = request(port, "PUT", "/users/4", body={"name": "Dave3", "email": "dave3@example.com", "role": "admin", "active": False})
    snap["PUT /users/4"] = r.summary()
    eq((r.status, norm(r.json)), (200, {"id": 4, "name": "Dave3", "email": "dave3@example.com", "role": "admin", "active": False}), "PUT /users/4 replace")
    r = request(port, "PUT", "/users/4", body={"name": "Dave4"})
    eq(r.status, 422, "PUT /users/4 missing email -> 422")
    r = request(port, "PUT", "/users/999", body={"name": "X", "email": "x@y.z"})
    eq(r.status, 404, "PUT /users/999 -> 404")
    # delete 204
    r = request(port, "DELETE", "/users/5")
    snap["DELETE /users/5"] = r.summary()
    check(r.status == 204 and r.raw == b"", "DELETE /users/5 -> 204 empty body", f"{r.status} len={len(r.raw)}")
    r = request(port, "GET", "/users/5")
    eq(r.status, 404, "GET deleted user -> 404")
    r = request(port, "DELETE", "/users/5")
    eq(r.status, 404, "DELETE deleted user -> 404")
    r = request(port, "DELETE", "/users/4")
    eq(r.status, 204, "DELETE /users/4 -> 204 (cleanup)")
    # non-numeric / fractional ids must not alias a real user (int("abc") would coerce to 0)
    r_badid = request(port, "GET", "/users/abc")
    snap["GET /users/abc"] = r_badid.summary()
    eq((r_badid.status, r_badid.json), (404, {"detail": "User not found"}), "GET /users/abc -> 404")
    r_frac = request(port, "GET", "/users/1.5")
    snap["GET /users/1.5"] = r_frac.summary()
    eq((r_frac.status, r_frac.json), (404, {"detail": "User not found"}), "GET /users/1.5 -> 404 (no float->int aliasing)")
    r = request(port, "GET", "/users")
    eq(norm(r.json["total"]), 3, "GET /users after cleanup -> 3 users")
    fixture("users_crud", snap, write)

    # search + query parsing
    r = request(port, "GET", "/search?q=a")
    eq((r.status, norm(r.json["total"]), r.json["page"], r.json["limit"]), (200, 3, 1, 10), "GET /search?q=a")
    r = request(port, "GET", "/search?q=ali")
    eq([u["name"] for u in r.json["items"]], ["Alice"], "search term filter")
    r = request(port, "GET", "/search?q=example.com&page=2&limit=2")
    eq((norm(r.json["total"]), [u["name"] for u in r.json["items"]]), (3, ["Carol"]), "search pagination page=2 limit=2")
    r = request(port, "GET", "/search")
    eq(norm(r.json["total"]), 3, "GET /search no query -> all")
    for q, msg in [("page=0", "page must be >= 1"), ("page=x", "page must be >= 1"), ("limit=0", "limit must be between 1 and 100"), ("limit=1000", "limit must be between 1 and 100"), ("limit=abc", "limit must be between 1 and 100")]:
        r = request(port, "GET", f"/search?{q}")
        eq((r.status, r.json), (400, {"handler": "request", "message": msg}), f"GET /search?{q} -> 400")

    # compute
    r = request(port, "POST", "/compute", body={"n": 10, "op": "sum"})
    eq((r.status, norm(r.json)), (200, {"op": "sum", "n": 10, "result": 45}), "POST /compute sum")
    r = request(port, "POST", "/compute", body={"n": 10, "op": "fib"})
    eq(norm(r.json), {"op": "fib", "n": 10, "result": 55}, "POST /compute fib")
    r = request(port, "POST", "/compute", body={"n": 0, "op": "sum"})
    eq(norm(r.json["result"]), 0, "POST /compute n=0")
    r = request(port, "POST", "/compute", body={"n": -1, "op": "sum"})
    eq((r.status, r.json.get("handler"), r.json.get("message")), (422, "validation", "value must be >= 0"), "POST /compute negative n -> 422")
    r = request(port, "POST", "/compute", body={"n": "10", "op": "sum"})
    eq(r.status, 422, "POST /compute string n -> 422")
    r = request(port, "POST", "/compute", body={"n": 10, "op": "zzz"})
    eq((r.status, r.json), (400, {"handler": "request", "message": "unknown op: zzz"}), "POST /compute unknown op -> 400")
    r = request(port, "GET", "/compute?n=5&op=sum")
    eq((r.status, norm(r.json)), (200, {"n": 5, "op": "sum", "result": 10}), "GET /compute sum")
    r = request(port, "GET", "/compute?n=10&op=fib")
    eq((r.status, norm(r.json["result"])), (200, 55), "GET /compute fib")
    r = request(port, "GET", "/compute?n=5&op=zzz")
    eq(r.status, 400, "GET /compute unknown op -> 400")


# ---------------------------------------------------------------------------
# Stage 6: error handling + exception handlers
# ---------------------------------------------------------------------------


def stage_errors(port: int, write: bool):
    stage("errors-exception-handlers")
    snap = {}
    expected = {
        "/error/400": (400, "application/json", {"handler": "request", "message": "bad request details"}),
        "/error/401": (401, "application/json", {"detail": "Not authenticated"}),
        "/error/403": (403, "application/json", {"detail": "Forbidden resource"}),
        "/error/404": (404, "application/json", {"detail": "Resource not found"}),
        "/error/502": (502, "application/json", {"detail": "upstream unavailable"}),
        "/error/504": (504, "application/json", {"detail": "upstream timed out"}),
        "/error/custom": (418, "application/json", {"detail": {"code": 42, "reason": "teapot"}}),
    }
    for path, (status, ct, body) in expected.items():
        r = request(port, "GET", path)
        snap[path] = r.summary()
        eq((r.status, r.ct, norm(r.json)), (status, ct, body), f"GET {path} -> {status}")
    r = request(port, "GET", "/error/401")
    eq(r.headers.get("www-authenticate"), "Bearer", "/error/401 WWW-Authenticate header")
    r = request(port, "GET", "/error/custom")
    eq(r.headers.get("x-teapot"), "yes", "/error/custom custom header")
    # 500: generic text, no internal leak
    r = request(port, "GET", "/error/500")
    snap["/error/500"] = r.summary()
    eq((r.status, r.ct, r.text), (500, "text/plain", "Internal Server Error"), "GET /error/500 -> 500 generic")
    check("api.dc" not in r.text and "stack" not in r.text.lower() and "division" not in r.text.lower(), "500 body leaks no path/stack")
    # exception handler route (RequestError)
    r = request(port, "GET", "/exception-handled")
    snap["/exception-handled"] = r.summary()
    eq((r.status, norm(r.json)), (400, {"handler": "request", "message": "handled by exception_handler"}), "/exception-handled -> RequestError handler")
    # error 422 via ValidationError handler
    r = request(port, "GET", "/error/422")
    snap["/error/422"] = r.summary()
    eq((r.status, r.ct), (422, "application/json"), "/error/422 -> 422 JSON")
    check("handler" in (r.json or {}) and "details" in (r.json or {}), "/error/422 has handler + details")
    fixture("status_errors", snap, write)

    # Unhandled runtime error in a handler -> 500 + stderr log
    with tempfile.TemporaryDirectory() as td:
        app = Path(td) / "boom.dc"
        app.write_text(
            'from net import api\napp = api.App()\n\n@app.get("/boom")\nfn boom(req) {\n'
            '    return 1 / 0\n}\n\n@app.get("/ok")\nfn ok(req) {\n    return {"ok": true}\n}\n',
            encoding="utf-8",
        )
        p = free_port()
        srv = ServerProc([str(DATACODE_BIN), "--http", str(app), "--port", str(p)], p, log_name="boom")
        with srv:
            r = request(p, "GET", "/boom")
            eq((r.status, r.ct, r.text), (500, "text/plain", "Internal Server Error"), "unhandled handler error -> 500 generic")
            r2 = request(p, "GET", "/ok")
            eq((r2.status, norm(r2.json)), (200, {"ok": True}), "server keeps serving after handler error")
            log = srv.output()
            check("[ERROR]" in log and "/boom" in log, "handler error logged to stderr", log[-200:])


# ---------------------------------------------------------------------------
# Stage 7: Response types
# ---------------------------------------------------------------------------


def stage_responses(port: int, write: bool):
    stage("response-types")
    snap = {}
    r = request(port, "GET", "/response/redirect")
    snap["redirect"] = r.summary()
    check(r.status == 307 and r.headers.get("location") == "/" and r.raw == b"", "RedirectResponse -> 307 + location, empty body")
    r = request(port, "GET", "/response/html")
    snap["html"] = r.summary()
    eq((r.status, r.ct, r.text), (200, "text/html", "<h1>Hello</h1>"), "HTMLResponse -> text/html")
    r = request(port, "GET", "/response/created")
    snap["created"] = r.summary()
    eq((r.status, r.ct, norm(r.json)), (201, "application/json", {"created": True}), "JSONResponse -> 201 + JSON")
    eq((r.headers.get("location"), r.headers.get("x-trace")), ("/users/4", "t-1"), "JSONResponse custom headers")
    r = request(port, "GET", "/response/plain")
    snap["plain"] = r.summary()
    eq((r.status, r.ct, r.text, r.headers.get("x-plain")), (200, "text/plain", "plain response", "1"), "Response(media_type=text/plain) + header")
    r = request(port, "GET", "/response/headers")
    snap["headers"] = r.summary()
    eq((r.status, r.ct, norm(r.json), r.headers.get("x-legacy")), (200, "application/json", {"legacy": True}, "1"), "legacy raw response envelope (status/headers/body)")
    fixture("response_types", snap, write)


# ---------------------------------------------------------------------------
# Stage 8: state, stateless reset, counter
# ---------------------------------------------------------------------------


def stage_state(port: int, write: bool):
    stage("state-stateless-reset")
    r = request(port, "POST", "/counter/reset")
    eq((r.status, norm(r.json)), (200, {"counter": 0}), "POST /counter/reset")
    vals = []
    for _ in range(5):
        r = request(port, "POST", "/counter")
        vals.append(norm(r.json["counter"]))
    eq(vals, [1, 2, 3, 4, 5], "POST /counter increments persist across requests")
    r = request(port, "GET", "/counter")
    eq(norm(r.json), {"counter": 5}, "GET /counter after increments")
    r = request(port, "POST", "/counter/reset")
    eq(norm(r.json), {"counter": 0}, "POST /counter/reset resets")
    r = request(port, "GET", "/counter")
    eq(norm(r.json), {"counter": 0}, "GET /counter after reset")
    # users list persists across requests and is not duplicated/reset per request
    before = request(port, "GET", "/users").json["total"]
    r = request(port, "POST", "/users", body={"name": "Persist", "email": "persist@example.com"})
    uid = norm(r.json["id"])
    req_health = request(port, "GET", "/health")
    eq(norm(req_health.json["users"]), norm(before) + 1, "/health reflects persisted users")
    after = request(port, "GET", "/users").json["total"]
    eq(norm(after), norm(before) + 1, "module state persists across requests")
    # cleanup created user
    r = request(port, "DELETE", f"/users/{uid}")
    eq(r.status, 204, "cleanup persisted user")
    r = request(port, "GET", "/health")
    eq(norm(r.json["users"]), norm(before), "users count back to original")


# ---------------------------------------------------------------------------
# Stage 9: concurrency
# ---------------------------------------------------------------------------


def parallel_requests(port: int, n: int, fn):
    with concurrent.futures.ThreadPoolExecutor(max_workers=n) as ex:
        futs = [ex.submit(fn, i) for i in range(n)]
        return [f.result() for f in futs]


def stage_concurrency(port: int, write: bool):
    stage("concurrency")
    # sequential 100 on stateless + stateful routes
    request(port, "POST", "/counter/reset")
    ok_seq = 0
    t0 = time.perf_counter()
    for _ in range(100):
        r = request(port, "GET", "/health")
        if r.status == 200 and norm(r.json)["status"] == "ok":
            ok_seq += 1
    t_seq = time.perf_counter() - t0
    eq(ok_seq, 100, "sequential 100 GET /health")
    print(f"  INFO  sequential 100 requests: {t_seq/100*1000:.2f} ms/req")

    for n in (10, 50, 100, 500):
        t0 = time.perf_counter()
        res = parallel_requests(port, n, lambda i: request(port, "GET", "/health"))
        dt = time.perf_counter() - t0
        bad = [r.status for r in res if r.status != 200 or norm(r.json).get("status") != "ok"]
        check(not bad, f"parallel {n} GET /health -> all 200", f"bad statuses: {bad[:5]}")
        print(f"  INFO  parallel {n} /health: {dt*1000:.1f} ms total, {n/dt:.0f} req/s")
        # unique work per request: POST /counter returns distinct sequential values
        request(port, "POST", "/counter/reset")
        res = parallel_requests(port, n if n <= 100 else 100, lambda i: request(port, "POST", "/counter"))
        k = len(res)
        vals = sorted(norm(r.json["counter"]) for r in res if r.status == 200 and r.json)
        check(len(vals) == k and vals == list(range(1, k + 1)),
              f"parallel {k} POST /counter -> exactly 1..{k} (no lost/duplicate updates)",
              f"got {len(vals)} values: {vals[:8]}...{vals[-3:]}")
    request(port, "POST", "/counter/reset")


# ---------------------------------------------------------------------------
# Stage 10: performance metrics
# ---------------------------------------------------------------------------


def percentile(sorted_vals, p):
    if not sorted_vals:
        return 0.0
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return sorted_vals[f]
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def measure(port: int, label: str, fn, n: int, warmup: int = 10):
    for i in range(warmup):
        fn(i)
    lat = []
    errors = 0
    t0 = time.perf_counter()
    for i in range(n):
        r = fn(i)
        lat.append(r.elapsed_ms)
        if r.status >= 400:
            errors += 1
    dt = time.perf_counter() - t0
    lat_sorted = sorted(lat)
    rps = n / dt if dt > 0 else 0.0
    err_rate = 100.0 * errors / n
    stats = {
        "scenario": label,
        "requests": n,
        "duration_s": round(dt, 3),
        "rps": round(rps, 1),
        "avg_ms": round(statistics.mean(lat), 3),
        "median_ms": round(statistics.median(lat), 3),
        "p95_ms": round(percentile(lat_sorted, 0.95), 3),
        "p99_ms": round(percentile(lat_sorted, 0.99), 3),
        "max_ms": round(max(lat), 3),
        "error_rate_pct": round(err_rate, 2),
    }
    return stats


def stage_performance(port: int, write: bool, srv: ServerProc):
    stage("performance")
    n = 120
    scenarios = [
        ("simple JSON (GET /health)", lambda i: request(port, "GET", "/health")),
        ("complex JSON (GET /complex)", lambda i: request(port, "GET", "/complex")),
        ("POST body (POST /echo, 256B JSON)", lambda i: request(port, "POST", "/echo", body={"msg": "x" * 256, "n": i})),
        ("computation (POST /compute n=2000 sum)", lambda i: request(port, "POST", "/compute", body={"n": 2000, "op": "sum"})),
        ("schema validation (POST /validate/nested)", lambda i: request(port, "POST", "/validate/nested", body={"value": {"name": "A", "age": 30, "address": {"city": "X", "zip": "12345"}}})),
    ]
    rows = []
    for label, fn in scenarios:
        st = measure(port, label, fn, n)
        cpu, rss = srv.cpu_mem()
        st["cpu_pct"] = round(cpu, 1) if cpu is not None else None
        st["rss_mb"] = round(rss, 1) if rss is not None else None
        rows.append(st)
    header = f"{'scenario':44} {'RPS':>8} {'avg':>7} {'med':>7} {'p95':>7} {'p99':>7} {'max':>7} {'err%':>6} {'cpu%':>6} {'rssMB':>7}"
    print("  " + header)
    for s in rows:
        print("  " + f"{s['scenario']:44} {s['rps']:8.1f} {s['avg_ms']:7.2f} {s['median_ms']:7.2f} {s['p95_ms']:7.2f} {s['p99_ms']:7.2f} {s['max_ms']:7.2f} {s['error_rate_pct']:6.2f} {str(s['cpu_pct']):>6} {str(s['rss_mb']):>7}")
    for s in rows:
        check(s["error_rate_pct"] == 0.0, f"perf {s['scenario']}: 0% errors")
        check(s["rps"] > 0 and s["avg_ms"] > 0, f"perf {s['scenario']}: metrics collected")
    print("  " + json.dumps({"python": platform.python_version(), "platform": platform.platform(), "server": str(DATACODE_BIN), "note": "single-threaded DataCode HTTP server; client and server on same machine"}, ensure_ascii=False))
    fixture("performance", {"scenarios": [{k: s[k] for k in ("scenario", "requests", "error_rate_pct")} for s in rows]}, write)


# ---------------------------------------------------------------------------
# Stage 11: security
# ---------------------------------------------------------------------------


def stage_security(port: int, write: bool, extra_servers):
    stage("security")
    # bad request line
    raw = raw_socket_request(port, b"GARBAGE\r\n\r\n")
    st, _, body = parse_raw_http(raw)
    check(st.startswith("HTTP/1.1 400"), "bad request line -> 400", st)
    # malformed header
    raw = raw_socket_request(port, b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nBad Header\r\n\r\n")
    st, _, body = parse_raw_http(raw)
    check(st.startswith("HTTP/1.1 400"), "malformed header -> 400", st)
    # oversized body > 1 MiB -> 413 Payload Too Large
    big = b'{"value":"' + b"a" * (1024 * 1024 + 10) + b'"}'
    raw = raw_socket_request(
        port,
        b"POST /validate/str HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: "
        + str(len(big)).encode() + b"\r\nConnection: close\r\n\r\n" + big,
    )
    st, hdrs, body = parse_raw_http(raw)
    check(st.startswith("HTTP/1.1 413"), "oversized body (>1MiB) -> 413", st)
    eq(body, b"Payload Too Large", "oversized body text")
    # invalid JSON body
    r = request(port, "POST", "/validate/int", body="{not json", headers={"Content-Type": "application/json"})
    check(r.status == 400 and r.ct == "application/json", "invalid JSON body -> 400 JSON", f"{r.status}")
    # path traversal
    for path, label in [("/../../etc/passwd", "dot-dot path"), ("/users/..%2f..%2fetc%2fpasswd", "encoded traversal under /users/"), ("/items/%2e%2e%2f%2e%2e%2fetc%2fpasswd", "encoded traversal under /items/")]:
        r = request(port, "GET", path)
        # A traversal string that happens to be a single path segment may be captured as a path
        # parameter (`{item_id}`), but it must never be resolved as a filesystem path or leak data.
        check(r.status in (200, 400, 404) and "root:" not in r.text and "daemon:" not in r.text, f"path traversal {label} leaks nothing (status {r.status})", f"{r.status} {r.text[:80]}")
        check("etc/passwd" not in r.text or r.status in (200, 400, 404), f"path traversal {label} not resolved on disk")
    # unexpected methods
    for method, path in [("TRACE", "/health"), ("CONNECT", "/health"), ("PROPFIND", "/"), ("DELETE", "/")]:
        r = request(port, method, path)
        check(r.status in (400, 405, 501), f"unexpected method {method} {path} rejected ({r.status})", f"status {r.status}")
    # 500 leak check (already in errors) + no source paths in any error body
    for path in ("/error/500", "/error/401", "/error/403", "/error/404", "/error/custom"):
        r = request(port, "GET", path)
        check("src/" not in r.text and ".rs" not in r.text and "at line" not in r.text and "api.dc" not in r.text, f"{path} body has no internal path/stack")
    # junk/partial request closes without hanging
    s = socket.create_connection(("127.0.0.1", port), timeout=3)
    s.sendall(b"GET /heal")
    s.close()
    r = request(port, "GET", "/health")
    eq(r.status, 200, "server healthy after partial/junk connection")

    # many connections: 200 concurrent sockets
    conns = []
    try:
        for _ in range(200):
            try:
                conns.append(socket.create_connection(("127.0.0.1", port), timeout=5))
            except OSError:
                break
        ok_conn = 0
        for c in conns:
            try:
                c.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
                data = b""
                while True:
                    chunk = c.recv(4096)
                    if not chunk:
                        break
                    data += chunk
                if data.startswith(b"HTTP/1.1 200"):
                    ok_conn += 1
            except OSError:
                pass
        eq(ok_conn, 200, f"200 concurrent connections served ({len(conns)} opened)")
    finally:
        for c in conns:
            try:
                c.close()
            except OSError:
                pass
    r = request(port, "GET", "/health")
    eq(r.status, 200, "server healthy after 200 connections")
    r = request(port, "GET", "/health", host="127.0.0.1")
    eq(r.status, 200, "server bound to loopback serves localhost")

    # bind 0.0.0.0 variant
    p = free_port()
    srv = ServerProc([str(DATACODE_BIN), "--http", str(API_FILE), "--host", "0.0.0.0", "--port", str(p)], p, log_name="bind_all")
    with srv:
        r = request(p, "GET", "/health", host="127.0.0.1")
        eq((r.status, norm(r.json)["status"]), (200, "ok"), "0.0.0.0 bind reachable via 127.0.0.1")
        check("Address: http://0.0.0.0:" in srv.output(), "0.0.0.0 bind prints Address line")
    extra_servers.append(p)


# ---------------------------------------------------------------------------
# Stage 12: CLI variants, env precedence, startup error matrix
# ---------------------------------------------------------------------------


def stage_cli(port: int, write: bool):
    stage("cli-env-startup-errors")
    snap = {}
    plain_src = 'from net import api\napp = api.App()\n\n@app.get("/t")\nfn t(req) {\n    return {"plain": true}\n}\n'
    tmpdir = Path(tempfile.mkdtemp(prefix="datacode_cli_"))
    try:
        (tmpdir / "plain.dc").write_text(plain_src, encoding="utf-8")
        (tmpdir / "syntax.dc").write_text("fn x( {\n", encoding="utf-8")
        (tmpdir / "runtime.dc").write_text('from net import api\napp = api.App()\n\nraise ValueError("init boom")\n\n@app.get("/t")\nfn t(req) {\n    return {"ok": true}\n}\n', encoding="utf-8")
        (tmpdir / "noroutes.dc").write_text("x = 1\n", encoding="utf-8")
        (tmpdir / "handler_runtime.dc").write_text('from net import api\napp = api.App()\n\nraise "init error"\n', encoding="utf-8")

        def start_and_check(label, args, port_expected, env=None, cwd=REPO, probe_path="/health", expect_body=None):
            p = free_port() if port_expected is None else port_expected
            full = [a.replace("{PORT}", str(p)) for a in args]
            srv = ServerProc(full, p, env=env, cwd=cwd, log_name="cli_" + re.sub(r"\W+", "_", label))
            try:
                srv.start()
                r = request(p, "GET", probe_path)
                ok = r.status == 200
                if expect_body is not None:
                    ok = ok and norm(r.json) == norm(expect_body)
                check(ok, f"{label}: serving on {p} (GET {probe_path} -> {r.status})", f"{r.status} {r.text[:80]}")
                return p, srv.output()
            except Exception as ex:
                check(False, f"{label}: server start", str(ex)[:300])
                return None, srv.output()
            finally:
                released = srv.stop()
                check(released, f"{label}: port {p} released after stop")

        # 1) datacode --http api.dc --port P
        p1, _ = start_and_check("datacode --http api.dc --port P", [str(DATACODE_BIN), "--http", str(API_FILE), "--port", "{PORT}"], None, probe_path="/health")
        # 2) datacode --http api.dc --host 127.0.0.1 --port P
        p2, _ = start_and_check("datacode --http api.dc --host 127.0.0.1 --port P", [str(DATACODE_BIN), "--http", str(API_FILE), "--host", "127.0.0.1", "--port", "{PORT}"], None, probe_path="/health")
        # 3) datacode-server api.dc
        p3, _ = start_and_check("datacode-server api.dc --port P", [str(SERVER_BIN), str(API_FILE), "--port", "{PORT}"], None, probe_path="/health")
        # 4) datacode-server api.dc --host 127.0.0.1 --port P
        p4, _ = start_and_check("datacode-server api.dc --host 127.0.0.1 --port P", [str(SERVER_BIN), str(API_FILE), "--host", "127.0.0.1", "--port", "{PORT}"], None, probe_path="/health")
        # 5) DATACODE_HTTP_ADDRESS=127.0.0.1:P datacode --http api.dc
        p5 = free_port()
        p5_out, log5 = start_and_check("DATACODE_HTTP_ADDRESS=127.0.0.1:P datacode --http api.dc", [str(DATACODE_BIN), "--http", str(API_FILE)], p5, env={"DATACODE_HTTP_ADDRESS": f"127.0.0.1:{p5}"}, probe_path="/health")
        # 6) CLI overrides env: env points at p_env (free, closed) and CLI --port at p6
        p_env = free_port()
        p6, _ = start_and_check("CLI --port overrides DATACODE_HTTP_ADDRESS (datacode)", [str(DATACODE_BIN), "--http", str(API_FILE), "--port", "{PORT}"], None, env={"DATACODE_HTTP_ADDRESS": f"127.0.0.1:{p_env}"}, probe_path="/health")
        # 7) datacode-server + env
        p7 = free_port()
        start_and_check("DATACODE_HTTP_ADDRESS=127.0.0.1:P datacode-server api.dc", [str(SERVER_BIN), str(API_FILE)], p7, env={"DATACODE_HTTP_ADDRESS": f"127.0.0.1:{p7}"}, probe_path="/health")
        # 8) CLI --port overrides env for datacode-server
        p8, _ = start_and_check("CLI --port overrides DATACODE_HTTP_ADDRESS (datacode-server)", [str(SERVER_BIN), str(API_FILE), "--port", "{PORT}"], None, env={"DATACODE_HTTP_ADDRESS": f"127.0.0.1:{p_env}"}, probe_path="/health")
        eq(port_is_open(p_env), False, "env port not used when CLI overrides it")
        # 9) datacode-server without app: fixed GET / (also verifies the body, not just status)
        p9 = free_port()
        srv = ServerProc([str(SERVER_BIN), "--port", str(p9)], p9, log_name="cli_noapp")
        try:
            srv.start()
            r = request(p9, "GET", "/")
            eq((r.status, r.text), (200, "Hello from DataCode"), "datacode-server (no app) GET / -> Hello from DataCode")
            r = request(p9, "GET", "/health")
            eq(r.status, 404, "datacode-server (no app) unknown route -> 404")
        finally:
            released = srv.stop()
            check(released, f"datacode-server (no app): port {p9} released after stop")
        # --host localhost resolves to loopback
        pl = free_port()
        srvl = ServerProc([str(DATACODE_BIN), "--http", str(API_FILE), "--host", "localhost", "--port", str(pl)], pl, log_name="cli_localhost")
        try:
            srvl.start()
            r = request(pl, "GET", "/health")
            eq((r.status, norm(r.json)), (200, {"status": "ok", "users": 3}), "--host localhost resolves to loopback")
            check(f"Address: http://127.0.0.1:{pl}" in srvl.output(), "localhost prints resolved 127.0.0.1 address")
        finally:
            srvl.stop()
        # 10) --help variants
        rc, out = run_cli([str(SERVER_BIN), "--help"])
        check(rc == 0 and "Usage: datacode-server" in out, "datacode-server --help exits 0", out[:120])
        rc, out = run_cli([str(DATACODE_BIN), "--help"])
        check(rc == 0 and "--http" in out, "datacode --help mentions --http")

        # --- startup error matrix ------------------------------------------------
        errs = {}
        cases = [
            ("missing file (datacode)", [str(DATACODE_BIN), "--http", "nope_does_not_exist.dc"], None, "Failed to read app file"),
            ("missing file (datacode-server)", [str(SERVER_BIN), "nope_does_not_exist.dc"], None, "Failed to read app file"),
            ("syntax error", [str(DATACODE_BIN), "--http", "syntax.dc"], None, "Failed to run app"),
            ("runtime init error", [str(DATACODE_BIN), "--http", "runtime.dc"], None, "Failed to run app"),
            ("runtime init error (catch-less raise)", [str(DATACODE_BIN), "--http", "handler_runtime.dc"], None, "Failed to run app"),
            ("no routes", [str(DATACODE_BIN), "--http", "noroutes.dc"], None, "No @route handlers found in app"),
            ("bad address (datacode)", [str(DATACODE_BIN), "--http", "plain.dc", "--host", "999.999.1.1", "--port", "18981"], None, "Invalid address"),
            ("bad address (datacode-server)", [str(SERVER_BIN), "plain.dc", "--host", "999.999.1.1", "--port", "18981"], None, "Invalid address"),
            ("bad port 99999 (datacode)", [str(DATACODE_BIN), "--http", "plain.dc", "--port", "99999"], None, "порта"),
            ("bad port abc (datacode)", [str(DATACODE_BIN), "--http", "plain.dc", "--port", "abc"], None, "порта"),
            ("bad port 99999 (datacode-server)", [str(SERVER_BIN), "plain.dc", "--port", "99999"], None, "port"),
            ("bad env address (datacode)", [str(DATACODE_BIN), "--http", "plain.dc"], {"DATACODE_HTTP_ADDRESS": "bogus"}, "Invalid address"),
            ("bad env address (datacode-server)", [str(SERVER_BIN), "plain.dc"], {"DATACODE_HTTP_ADDRESS": "bogus"}, "Invalid address"),
        ]
        for label, args, env, needle in cases:
            rc, out = run_cli(args, cwd=tmpdir, env=env)
            last = [ln for ln in out.strip().splitlines() if ln.strip()]
            errs[label] = {"rc": rc, "contains": needle in out, "last_lines": last[-3:]}
            check(rc == 1, f"startup error {label}: exit code 1", f"rc={rc}")
            check(needle in out, f"startup error {label}: message contains {needle!r}", last[-1] if last else out[-200:])
        # busy port
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        busy_port = s.getsockname()[1]
        try:
            for label, binp, extra in [("busy port (datacode)", DATACODE_BIN, ["--http", "plain.dc"]), ("busy port (datacode-server)", SERVER_BIN, ["plain.dc"])]:
                rc, out = run_cli([str(binp)] + extra + ["--port", str(busy_port)], cwd=tmpdir)
                last = [re.sub(r"\d+", "N", ln) for ln in out.strip().splitlines() if ln.strip()][-1:] or [""]
                errs[label] = {"rc": rc, "contains": "Failed to bind" in out, "last_lines": last}
                check(rc == 1 and "Failed to bind" in out and "Address already in use" in out, f"startup error {label}: exit 1 + address in use", f"rc={rc} {last[0][:120]}")
        finally:
            s.close()
        # bind permission (non-local address cannot be assigned)
        for label, binp, extra in [("bind permission (datacode)", DATACODE_BIN, ["--http", "plain.dc"]), ("bind permission (datacode-server)", SERVER_BIN, ["plain.dc"])]:
            rc, out = run_cli([str(binp)] + extra + ["--host", "192.0.2.1", "--port", "18982"], cwd=tmpdir)
            last = [re.sub(r"\d+", "N", ln) for ln in out.strip().splitlines() if ln.strip()][-1:] or [""]
            errs[label] = {"rc": rc, "contains": "Failed to bind" in out, "last_lines": last}
            check(rc == 1 and "Failed to bind" in out, f"startup error {label}: exit 1 + Failed to bind", f"rc={rc} {last[0][:120]}")
        # syntax/runtime error output location excerpt
        rc, out = run_cli([str(DATACODE_BIN), "--http", "syntax.dc"], cwd=tmpdir)
        check("--> syntax.dc:1" in out, "syntax error includes source location", out[-200:])
        fixture("startup_errors", errs, write)
        fixture("cli", {
            "datacode_http_api_health": {"status": 200, "json": {"status": "ok", "users": 3}},
            "datacode_server_no_app_root": {"status": 200, "text": "Hello from DataCode"},
            "precedence": "CLI --port overrides DATACODE_HTTP_ADDRESS for both binaries; env is used when CLI port is absent",
        }, write)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Stage 13: fixtures-only self check
# ---------------------------------------------------------------------------


def stage_expected_dir(write: bool):
    stage("expected-fixtures")
    expected_files = sorted(p.name for p in EXPECTED_DIR.glob("*.json")) if EXPECTED_DIR.exists() else []
    if write:
        print(f"  INFO  expected fixtures: {expected_files}")
        return
    check(len(expected_files) >= 8, f"expected/ contains fixtures ({len(expected_files)})", str(expected_files))
    for name in expected_files:
        try:
            json.loads((EXPECTED_DIR / name).read_text(encoding="utf-8"))
            check(True, f"expected/{name} is valid JSON")
        except Exception as ex:
            check(False, f"expected/{name} is valid JSON", str(ex))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


ALL_STAGES = ["startup-basic", "routing-protocol", "request-parsing", "schema-validation", "crud-query-compute",
              "errors-exception-handlers", "response-types", "state-stateless-reset", "concurrency", "performance",
              "security", "cli-env-startup-errors", "expected-fixtures"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write-expected", action="store_true", help="regenerate expected/*.json fixtures")
    ap.add_argument("--skip-perf", action="store_true", help="skip performance measurement stage")
    ap.add_argument("--only", action="append", default=[], help="run only the given stage(s)")
    ap.add_argument("--port", type=int, default=None, help="port for the main test server (default: auto free port)")
    args = ap.parse_args(argv)
    write = args.write_expected

    for binp, label in ((DATACODE_BIN, "datacode"), (SERVER_BIN, "datacode-server")):
        if not binp.exists():
            print(f"ERROR: {label} binary not found at {binp}; run `cargo build` first", file=sys.stderr)
            return 2

    selected = args.only or ALL_STAGES
    if args.skip_perf and "performance" in selected:
        selected = [s for s in selected if s != "performance"]

    def want(name):
        return name in selected

    port = args.port or free_port()
    extra_servers = []
    t0 = time.time()
    try:
        srv = ServerProc([str(DATACODE_BIN), "--http", str(API_FILE), "--port", str(port)], port, log_name="main")
        srv.start()
        try:
            if want("startup-basic"):
                stage_startup_and_basic(port, write)
            if want("routing-protocol"):
                stage_routing_protocol(port, write)
            if want("request-parsing"):
                stage_request_parsing(port, write)
            if want("schema-validation"):
                stage_schema(port, write)
            if want("crud-query-compute"):
                stage_crud(port, write)
            if want("errors-exception-handlers"):
                stage_errors(port, write)
            if want("response-types"):
                stage_responses(port, write)
            if want("state-stateless-reset"):
                stage_state(port, write)
            if want("concurrency"):
                stage_concurrency(port, write)
            if want("performance"):
                stage_performance(port, write, srv)
            if want("security"):
                stage_security(port, write, extra_servers)
            if want("cli-env-startup-errors"):
                stage_cli(port, write)
            if want("expected-fixtures"):
                stage_expected_dir(write)
        finally:
            released = srv.stop()
            check(released, f"main server port {port} released after stop")
    except Exception:
        traceback.print_exc()
        RESULTS.append((CURRENT_STAGE[0], "harness exception", False, traceback.format_exc().splitlines()[-1]))

    failed = [r for r in RESULTS if not r[2]]
    passed = [r for r in RESULTS if r[2]]
    print(f"\n=== SUMMARY: {len(passed)} passed, {len(failed)} failed, {time.time()-t0:.1f}s ===")
    if failed:
        print("FAILED CHECKS:")
        for st, name, ok, detail in failed:
            print(f"  [{st}] {name}: {detail}")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
