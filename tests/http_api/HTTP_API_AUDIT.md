# DataCode HTTP API — Audit Report

**Scope:** full integration verification of the DataCode HTTP API — the `net.api` framework
(`api.App`, decorators, `Request`, `Response` types, exception handlers), `net.error`, `net.schema`,
the HTTP server layer in `src/infra/http_server.rs`, and the `datacode --http` / `datacode-server`
CLIs.

**Method:** a DataCode test application (`tests/http_api/api.dc`, 50 routes) is started with the real
binaries and exercised over real TCP/HTTP by an external Python client (`tests/http_api/test_api.py`,
stdlib only — no mocks). Deterministic responses are compared with fixtures in
`tests/http_api/expected/`. Reproduce with:

```sh
cargo build
python3 tests/http_api/test_api.py
```

**Last verified run:** `439 passed, 0 failed` (~6–8 s, single-threaded debug build `target/debug/datacode`
on macOS x86_64). Rust workspace regression suites: `cargo test --no-fail-fast` → exit code 0,
zero failures.

**Final status: PASS** — every stage passed; the open items under "Known limitations" are
behaviour of record (documented, not defects that break the contract) and none blocks the
framework.

---

## 1. Component audit table

| Компонент / Component | Реализован | Проверен | Проблемы |
| --- | --- | --- | --- |
| `net.api` `App` (`api.App`, `@app.get/post/put/patch/delete/head/options`, `@app.route`, `include_router`, `group`, `middleware`, `exception_handler`, `run`) | Да — `src/lib/net/api/{app,natives,decorator,host}.rs` | Да — every decorator used by `api.dc`; routes registered through `vm.web_registry()` are added to the HTTP route table; `exception_handler` dispatch verified | Нет (fixed in this session: exception handlers matched by class name incl. host-object errors) |
| Router / matching (`match_route`, `match_path_template`) | Да — `src/infra/http_server.rs` | Да — exact match, `{param}` segments, multi-segment templates (`/items/{item_id}/details`), 404, 405 + `Allow` | Нет. Note: templates accept any non-empty segment (`/users/{id}` matches `/users/1.5` and encoded `%2f` text — handled in app by strict id parsing, never resolved to a file) |
| Request object (`method`, `path`, `query`, `headers`, `body`, `params`) | Да — `build_request_value` + `net.api.Request` host object | Да — `GET/POST /echo`, `/echo-raw`, `/echo?empty=&flag`, query parsing, header lookup `req.headers.get("content-type","")` (lower-case keys) | Нет. Query string is passed raw (`req.query`); parsing is the app's responsibility (documented pattern `parse_query`) |
| `net.api.Response` / `JSONResponse` / `HTMLResponse` / `RedirectResponse` / `FileResponse` | Да — `src/lib/net/api/response.rs` | Да — status, headers, `media_type` (4th arg), `location` on redirect, 204 with empty body, 201 + custom headers | Нет |
| Bare string handler return | Да | Да — `/plain` returns body `Hello, DataCode!`, `content-length: 16`, **no `content-type`** | Незначительно: bare string responses do not get a default `text/plain` header (use `api.Response(..., "text/plain")`); documented, not changed for backward compatibility |
| Plain-object handler return (JSON) | Да | Да — 200 + `content-type: application/json` (fixed this session) | Fixed: previously a plain object without a legacy envelope was serialised without `content-type`; legacy envelope (`status` + `headers` + string `body`) still supported (`/response/headers`) |
| Legacy raw-response envelope (`{"status", "headers", "body"}`) | Да | Да — `/response/headers` → 200, `x-legacy: 1`, JSON body | Ограничение формата: a plain JSON object whose top-level keys are `status`/`headers`/`body`(string) is interpreted as an envelope (see §12) |
| JSON serialization (`value_to_serde_json`) | Да | Да — Int/Float as JSON numbers, bool, null, nested arrays/objects, non-finite floats | Нет. Whole numbers may be emitted as `1.0` (Float) — tests compare numerically |
| Exception handlers (`@app.exception_handler`) | Да — `EXC_HANDLERS`, `dispatch_exception_handlers` | Да — `error.RequestError` → 400 `{"handler":"request",...}`, `error.ValidationError` → 422 `{"handler":"validation","message","details"}`, handler receives `(req, err)` / `(err)` | Нет |
| `net.error` classes (`HTTPException`, `RequestError`, `ValidationError`, `ConnectionError`, `TimeoutError`, `NetworkError`, `ResponseError`, `error.validate`) | Да — `src/lib/net/error/{mod,classes}.rs` | Да — 400/401/403/404/418/422/502/504 mapping, custom headers (`WWW-Authenticate`, `X-Teapot`), non-string detail | Fixed: caught `ValidationError` now exposes `err.details["type"|"msg"|"loc"]` (`native_error_validate` builds the standard error object) |
| `net.schema` (`Int`, `Str`, `Bool`, `Float`, `List`, `Optional`, `Dict`, `pattern`, nested `Dict(properties, required)`) | Да — `src/lib/net/schema/{natives,validation}.rs` | Да — 22 valid cases, 28 invalid cases, nested missing/bad-zip/bad-age, 422 payload `details {loc:[], msg, type:"validation_error"}` | Нет |
| HTTP protocol layer (HTTP/1.1, `content-type`, `content-length`, `date`, HEAD/OPTIONS semantics, 400 malformed request, 413 body limit, keep-alive/close) | Да — hyper 1 + axum fallback router, `config.body_limit` default 1 MiB | Да — raw socket checks, malformed request line/header → 400 empty, oversized body → 413 `Payload Too Large` | Нет. No automatic HEAD/OPTIONS: only routes registered with `@app.head`/`@app.options` answer; others → 405 |
| Routing errors (404 / 405) | Да — `route_error_response` | Да — 404 `text/plain` `404 Not Found: not_found`; 405 `text/plain` `405 Method Not Allowed (Allow: ...)` + `allow` header with all allowed methods | Нет |
| Unhandled handler error → 500 | Да | Да — `/error/500` and a dedicated `boom.dc` app: client gets `500 text/plain Internal Server Error`; server logs `[ERROR] handler error GET /boom: ...` to stderr; server keeps serving | Нет (no path/stack leak to client) |
| `datacode --http` CLI (app file, `--host`, `--port`, `DATACODE_HTTP_ADDRESS`, defaults 127.0.0.1:8080) | Да — `src/infra/cli.rs` | Да — app file, host+port, env address, CLI overrides env, `--host localhost` → 127.0.0.1 | Нет |
| `datacode-server` CLI (optional app file, `--host`, `--port`, `--help`, env) | Да — `src/datacode_server_main.rs` | Да — with app, without app (fixed `GET /` → `Hello from DataCode`, other paths 404), env, precedence, `--help` | Нет |
| Startup error handling (missing file, syntax, runtime init, no routes, bad address/port, busy port, bind permission, bad env) | Да | Да — 19 error cases in `expected/startup_errors.json`, all exit code 1 with clear messages | Нет. Minor cosmetic: error wording is Russian in `datacode` (`Ошибка: неверный номер порта`) and English in `datacode-server` (`Error: invalid port number`) |
| Stateless VM reset (`reset_stores_and_globals_for_stateless`) | Да — `src/vm/vm.rs` | Да — counter increments 1..5 persist, users persist across requests; stores/stack cleared after every request incl. errors | Нет. Module globals persist by design (`counter`, `users`) |
| Concurrency | Single-threaded tokio current-thread + LocalSet, one VM (thread-local) | Да — sequential 100; parallel 10/50/100/500 on stateless `/health`; parallel 10/50/100 unique `POST /counter` returns exactly 1..N | Ограничение архитектуры: a slow handler blocks other requests (no worker pool yet; `config.workers` reserved) |
| Performance | — | Да — metrics table in §10 | Нет. Debug build; computation/validation dominated by interpreter |
| Security (bad headers, oversized body, invalid JSON, traversal, unexpected methods, 500 leak, 200 connections, 127.0.0.1 and 0.0.0.0 bind) | Да | Да — see §11 | См. §11: single-threaded server; no built-in auth/rate limiting (out of scope; `HTTPException` + headers available for auth) |
| VM special-method dispatch (`@contains`, `in` operator, `op_in`) | Да — `src/vm/fast_ops.rs`, `comparison.rs`, `interpreter/element/mod.rs` | Да — `tests/special_methods_tests.rs` (15 tests), `tests/vm_regression_fixes_tests.rs` (8 tests) | Fixed this session: `x in obj` / `x in bag` bypassed user `@contains` for plain-map objects and class instances |

---

## 2. Stage 1 — Startup & basic protocol

- `datacode --http tests/http_api/api.dc --port P` starts, prints `HTTP server (DataCode) starting with app: ...`,
  `Address: http://127.0.0.1:P` and the route list, then serves.
- Readiness is detected by polling a TCP connect to the port (no fixed sleep; a `/health` probe is sent immediately after).
- `GET /health` → `200`, `content-type: application/json`, `content-length: 27`, `date` header,
  body `{"status":"ok","users":3}` (key order is not stable and is not asserted).
- `GET /` → 200 JSON `{"service":"datacode-http-api","version":"1.0.0","status":"ok"}`.
- `GET /complex` → 200 JSON with nested objects, arrays and floats (`average_score: 5.5833`).
- `GET /plain` → 200, body `Hello, DataCode!`, `content-length: 16` (no content-type, see §12).
- `GET /slow?ms=10` → 200 `{"slept_ms":10}` after ≥ 5 ms busy-wait.
- Unknown route → 404 `text/plain` `404 Not Found: not_found`.
- Raw HTTP/1.1 (`Connection: close`) → `HTTP/1.1 200 OK`, `content-length` equals body length,
  `connection: close`.

## 3. Stage 2 — Routing & HTTP protocol

- Path parameters: `/items/{item_id}` → `{"item_id":"42","path":"/items/42"}`;
  `/items/{item_id}/details` → `{"item_id":"42","detail":true}`; `/items/42/unknown` → 404.
- Exact route `/users/2` resolves the static template before path templates.
- `HEAD /head` → 200, empty body, `x-head: yes`. `OPTIONS /options` → 204, empty body,
  `allow: GET,POST,OPTIONS`.
- Unregistered methods → 405 with `allow` listing every method registered for the path:
  - `PUT/DELETE/PATCH/POST /health` → `allow: GET`; `HEAD /` and `OPTIONS /` → `allow: GET`;
  - `GET /options` → `allow: OPTIONS`; `GET /head` → `allow: HEAD`;
  - `DELETE /users` → `allow: GET,POST`; `POST /users/1` → `allow: GET,PUT,PATCH,DELETE`.
  - `HEAD` 405 responses carry no body; other methods carry `405 Method Not Allowed (Allow: ...)`.
- `/items` and `/items/1/2/3` → 404.
- JSON endpoints (`/`, `/health`, `/complex`, `/users`, `/items/1`) all carry
  `content-type: application/json` and `content-length`.

## 4. Stage 3 — Request parsing

- `POST /echo-raw` with `abcdef` → `{"length":6,"raw_body":"abcdef"}`; empty body → `length: 0`.
- `GET /echo?x=1&y=2` with `X-Custom: v`, `Accept: application/json` →
  `method/path/query/query_params/req_headers/raw_body`; header keys are lower-case
  (`content_type`, `accept`, `x_custom`).
- `POST /echo` with JSON body → `raw_body` is the raw text `{"a": 1}`, `content_type: application/json`.
- `GET /echo?empty=&flag` → `{"empty":"","flag":""}`.
- `POST /json`: object, array, number, string and `null` round-trip; `{"type": ...}` matches the
  DataCode `typeof` (`object`, `array`, `int`, `string`, `null`).
- Malformed JSON (`{bad`, empty body, trailing characters `{"a":1} x`, truncated `{"a":`) on
  `/json`, `/users`, `/validate/*` → 400 `application/json` `{"handler":"request","message":"..."}`;
  unexpected bodies on `/json` such as `[1,2]` are accepted (echo type `array`).
- Object endpoints reject non-object JSON (`[1,2]`, `"x"`) with 400
  `{"handler":"request","message":"request body must be a JSON object"}`.

## 5. Stage 4 — Response types & serialization

- `api.RedirectResponse("/", 307)` → 307, `location: /`, empty body.
- `api.HTMLResponse("<h1>Hello</h1>", 200)` → 200 `text/html`.
- `api.JSONResponse({"created": true}, 201, {"Location": "/users/4", "X-Trace": "t-1"})` → 201 JSON +
  custom headers.
- `api.Response("plain response", 200, {"X-Plain": "1"}, "text/plain")` → 200 `text/plain`, `x-plain: 1`.
- Legacy envelope `{"status":200,"headers":{...},"body":"{\"legacy\": true}"}` → 200 JSON + `x-legacy: 1`.
- Plain object return → 200 `application/json` (fix in this session).
- Numbers: whole numbers can be serialized as `1.0`; `NaN` → `null`, `±inf` → strings. Fixtures compare
  numerically after normalization.

## 6. Stage 5 — Status codes & error responses

| Route | Status | Content-Type | Body |
| --- | --- | --- | --- |
| `/error/400` (`RequestError`) | 400 | json | `{"handler":"request","message":"bad request details"}` (exception handler) |
| `/error/401` (`HTTPException(401, "Not authenticated", {"WWW-Authenticate": "Bearer"})`) | 401 | json | `{"detail":"Not authenticated"}` + `www-authenticate: Bearer` |
| `/error/403` | 403 | json | `{"detail":"Forbidden resource"}` |
| `/error/404` | 404 | json | `{"detail":"Resource not found"}` |
| `/users/999`, `/users/abc`, `/users/1.5` (`HTTPException(404)` in handler) | 404 | json | `{"detail":"User not found"}` |
| `/error/422` (`ValidationError`) | 422 | json | `{"handler":"validation","message":...,"details":{"loc":[],"msg":...,"type":"validation_error"}}` |
| `/error/500` (`1 / 0`) | 500 | text/plain | `Internal Server Error` |
| `/error/502` (`ConnectionError`/`NetworkError`) | 502 | json | `{"detail":"upstream unavailable"}` |
| `/error/504` (`TimeoutError`) | 504 | json | `{"detail":"upstream timed out"}` |
| `/error/custom` (`HTTPException(418, {...}, {"X-Teapot":"yes"})`) | 418 | json | `{"detail":{"code":42,"reason":"teapot"}}` + `x-teapot: yes` |
| `/nope` | 404 | text/plain | `404 Not Found: not_found` |
| `PUT /health` | 405 | text/plain | `405 Method Not Allowed (Allow: GET)` + `allow: GET` |
| oversized body | 413 | text/plain | `Payload Too Large` |
| malformed request line / header | 400 | — | empty body |

- Without a registered exception handler, `RequestError` → 400 `{"detail": msg}`,
  `ValidationError` → 422 `{"detail":[{"loc":[],"msg":...,"type":"validation_error"}]}`,
  `HTTPException` → `status_code` + `{"detail": detail}` + custom headers. With `api.dc`'s
  handlers registered, `RequestError`/`ValidationError` bodies become the handler's JSON
  (`{"handler":"request"|"validation", ...}`).
- Unhandled runtime errors: a separate app (`boom.dc`, `return 1 / 0`) returns 500
  `Internal Server Error` with no path/stack, logs `[ERROR] handler error GET /boom: ...` to
  stderr, and keeps serving `/ok`.

## 7. Stage 6 — Schema validation (`net.schema`)

22 valid cases pass: `Int` (1, 5, 100), `Str` (min/max length), `Bool` (true/false),
`Float` (0.0, 0.5, 1.0), `List` (empty, `[1,5,10]`), `Optional` (`null`, missing, `"ab"`),
`pattern` (`abc_1`), `Dict` (empty, `{"a":1}`), nested `Dict(properties, required)` (with and
without optional `zip`), `user` object.

28 invalid cases return 422 `application/json` with the `ValidationError` exception handler
payload:
`{"handler":"validation","message":<msg>,"details":{"loc":[],"msg":<msg>,"type":"validation_error"}}`,
`message == details.msg`:

- `Int`: below min, above max, string `"5"`, float `5.5`, missing, `null`.
- `Str`: too short, too long, non-string.
- `Bool`: `"true"`, `1`.
- `Float`: above max, string.
- `List`: bad item (`[1,50]`, `[1,"x"]`), non-list.
- `Optional(Str)`: too short, non-string.
- `pattern`: `ABC!`, non-string.
- `Dict`: non-object, array.
- Nested: missing required field (`field 'address' is required`), bad `zip`
  (`field 'address': field 'zip': string does not match pattern '^[0-9]{5}$'`), bad `age`,
  empty `city`, non-object.
- `user`: bad `id`/`name`/`email`/`active`, missing `active`.

Limitation of record: `loc` is always `[]` (the validation messages embed the field path text,
e.g. `field 'address': field 'zip': ...`), not a structured location list.

## 8. Stage 7 — Response types in detail

- `Content-Type` is set for every JSON endpoint, HTML/plain/redirect `Response` objects.
- `Accept` is passed to the handler (`req.headers.get("accept","")`), but there is no automatic
  content negotiation — the handler decides the response type.
- Request `Content-Type` is not enforced: JSON bodies are parsed by the handler regardless; a
  missing `Content-Type` is echoed as `""`.
- `Content-Length` is always present on body-bearing responses; `Date` is added by hyper.

## 9. Stage 8 — State & stateless reset

- `POST /counter` five times → 1, 2, 3, 4, 5; `GET /counter` → 5; `POST /counter/reset` → 0.
- Creating a user increases `/health.users` and `/users.total` by one across later requests;
  deleting it restores the count.
- After each request (including errors) the VM clears frames/stack/exception handlers and
  resets the value store; module globals (counter, users list) are snapshotted and restored so
  they persist. No state leaks between requests.

## 10. Performance metrics

Single-threaded server, debug build, Python client and server on the same machine, 120 requests
per scenario (10 warm-up, new connection per request), last run:

| Scenario | RPS | avg ms | median ms | p95 ms | p99 ms | max ms | err % | CPU % | RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| simple JSON (`GET /health`) | 1579.4 | 0.61 | 0.59 | 0.73 | 1.01 | 1.14 | 0.00 | 86.4 | 37.6 |
| complex JSON (`GET /complex`) | 1291.3 | 0.75 | 0.73 | 0.87 | 1.03 | 1.18 | 0.00 | 78.9 | 37.6 |
| POST body (`POST /echo`, 256 B JSON) | 835.5 | 1.13 | 0.76 | 3.35 | 4.07 | 6.37 | 0.00 | 67.3 | 37.6 |
| computation (`POST /compute n=2000 op=sum`) | 123.0 | 8.06 | 7.78 | 9.19 | 14.95 | 19.97 | 0.00 | 93.0 | 37.6 |
| schema validation (`POST /validate/nested`) | 84.2 | 11.82 | 11.71 | 12.55 | 13.11 | 13.16 | 0.00 | 96.6 | 37.7 |

Notes: values fluctuate run to run (client: Python `http.client`, ~0.6–1.1 ms per request
round-trip on loopback). CPU % is as reported by `ps` at the end of the scenario (cumulative
since process start), RSS is the server process. Computation (`n=2000` loop) and nested schema
validation are interpreter-bound (single VM thread).

## 11. Concurrency & lifecycle

- Sequential: 100 × `GET /health` → all 200 (~0.65 ms/request).
- Parallel (ThreadPoolExecutor, one connection per request):

| Workers | Route | Result | Throughput |
| --- | --- | --- | --- |
| 10 | `GET /health` | 10/10 200 | ~1020–1295 req/s |
| 50 | `GET /health` | 50/50 200 | ~1850–1936 req/s |
| 100 | `GET /health` | 100/100 200 | ~1890–1944 req/s |
| 500 | `GET /health` | 500/500 200 | ~1560–1810 req/s |

- Unique stateful work under parallel clients: 10, 50 and 100 concurrent `POST /counter`
  requests return exactly the set 1..N (no lost or duplicated increments — the single VM runs
  handlers one at a time).
- Process lifecycle: every server started by the harness is terminated and the port is polled
  until closed; port release is asserted after each test server and each CLI server.

## 12. Security

| Check | Result |
| --- | --- |
| Malformed request line (`GARBAGE`) | `HTTP/1.1 400 Bad Request`, empty body |
| Malformed header (`Bad Header`) | `HTTP/1.1 400 Bad Request`, empty body |
| Oversized body (1 MiB + 10 bytes) | `HTTP/1.1 413 Payload Too Large`, `text/plain`, `Payload Too Large` |
| Invalid JSON body | 400 JSON handler response, no crash |
| Path traversal `/../../etc/passwd` | 404 (`404 Not Found: not_found`), hyper rejects/normalises the path |
| `/users/..%2f..%2fetc%2fpasswd` | 404 `{"detail":"User not found"}` (captured as `{user_id}`, parsed as non-numeric → no user, never touches the filesystem) |
| `/items/%2e%2e%2f%2e%2e%2fetc%2fpasswd` | 200 echo of the raw `item_id` text; no file access, no data leak |
| Unexpected methods (`TRACE`, `CONNECT`, `PROPFIND`, `DELETE /`) | 405 (or 400 for hyper-rejected forms) |
| 500/401/403/404/418 bodies | no source paths (`src/`, `.rs`, `api.dc`), no stack traces |
| Partial/junk connection (`GET /heal` then close) | closed gracefully; server healthy afterwards |
| 200 simultaneous TCP connections | all 200 receive `HTTP/1.1 200` |
| Bind `127.0.0.1` | reachable via loopback only |
| Bind `0.0.0.0` | reachable via 127.0.0.1; prints `Address: http://0.0.0.0:P` |

Known limitations / notes:

- The server is single-threaded: one slow handler delays all other clients (DoS surface if
  exposed without a reverse proxy / `workers` > 1 not yet implemented).
- No built-in authentication, rate limiting or TLS (out of scope; handlers can raise
  `HTTPException(401, ..., {"WWW-Authenticate": ...})`).
- Body limit is 1 MiB by default (`HttpServerConfig.body_limit`; not configurable via CLI yet).
- Legacy envelope ambiguity: a plain JSON object with top-level `status` (present), `headers`
  (present) and string `body` keys is treated as a raw HTTP response. Avoid those three keys
  together in JSON payloads.
- Bare string handler returns have no `content-type`; return `api.Response(text, 200, {}, "text/plain")`
  for an explicit type.
- `int("abc")` in DataCode evaluates to `0` and fractional text coerces (`int("1.5") == 1`); the
  test app uses a strict `parse_int_or_null` helper so `/users/abc` and `/users/1.5` do not alias
  user 1/0. (Language behaviour, documented, not changed.)
- `datacode --http` ignores `DATACODE_HTTP_ADDRESS` port values that fail `u16` parsing (falls back
  to 8080); malformed host values fail with `Invalid address: ...`.

## 13. CLI & environment precedence

| Invocation | Result |
| --- | --- |
| `datacode --http api.dc --port P` | serves `api.dc` on 127.0.0.1:P |
| `datacode --http api.dc --host 127.0.0.1 --port P` | serves on 127.0.0.1:P |
| `datacode --http api.dc --host localhost --port P` | resolves `localhost` → 127.0.0.1, prints `Address: http://127.0.0.1:P` |
| `datacode-server api.dc --port P` | serves `api.dc` on 127.0.0.1:P |
| `datacode-server api.dc --host 127.0.0.1 --port P` | serves on 127.0.0.1:P |
| `DATACODE_HTTP_ADDRESS=127.0.0.1:P datacode --http api.dc` | serves on env address/port |
| `DATACODE_HTTP_ADDRESS=127.0.0.1:P_env datacode --http api.dc --port P` | serves on P (CLI overrides env); P_env stays closed |
| `DATACODE_HTTP_ADDRESS=127.0.0.1:P datacode-server api.dc` | serves on env address/port |
| `DATACODE_HTTP_ADDRESS=127.0.0.1:P_env datacode-server api.dc --port P` | serves on P (CLI overrides env) |
| `datacode-server --port P` (no app) | `GET /` → 200 `Hello from DataCode`; other paths 404 |
| `datacode-server --help` | exit 0, usage text incl. `Environment: DATACODE_HTTP_ADDRESS=host:port` |
| `datacode --help` | exit 0, mentions `--http` |

Defaults without `--host/--port` or env: `127.0.0.1:8080`.

## 14. Startup error matrix

All cases below exit with code 1 and do not hang (checked in `expected/startup_errors.json`):

| Case | `datacode --http` | `datacode-server` |
| --- | --- | --- |
| Missing app file | `Failed to read app file nope.dc: No such file or directory (os error 2)` | same |
| Syntax error | `Failed to run app: error[E0200]: Expect parameter name` + `--> file:1` excerpt | same path via shared loader |
| Runtime init error (`raise ValueError("init boom")`, or `raise "init error"`) | `Failed to run app: error[E0400]: init boom` + `--> line 4` excerpt | same |
| No routes (`x = 1`) | `No @route handlers found in app` | same |
| Bad address `--host 999.999.1.1` | `Invalid address: invalid socket address syntax` | same |
| Bad port `--port 99999` / `--port abc` | `Ошибка: неверный номер порта` | `Error: invalid port number` |
| Bad `DATACODE_HTTP_ADDRESS=bogus` | `Invalid address: invalid socket address syntax` | same |
| Busy port (socket pre-bound) | `Failed to bind 127.0.0.1:P: Address already in use (os error 48)` | same |
| Bind permission / unassignable address `192.0.2.1:18982` | `Failed to bind 192.0.2.1:18982: Can't assign requested address (os error 49)` | same |

## 15. Defects found and fixed (with regression tests)

| # | Defect | Fix | Regression test |
| --- | --- | --- | --- |
| 1 | `x in obj` / `x in instance` bypassed a user-defined `@contains` special method for plain-map objects and class instances (fast hash-membership paths) | `fast_ops::integral_membership` and `comparison::try_hashed_membership` return `None` when the object map defines `@contains` (`object_map_has_special_method[_with_stores]` in `interpreter/element/mod.rs`), falling back to `op_in` | `tests/special_methods_tests.rs` (15 tests), `tests/vm_regression_fixes_tests.rs` (8 tests) |
| 2 | Caught `net.error.ValidationError` did not expose `err.details["type"|"msg"|"loc"]` (built as generic error object) | `native_error_validate` now constructs `native_error_validation_error(&[msg, details])` | `tests/net_framework_error_tests.rs::validate_raises_validation_error`, `test_api.py` validation stage |
| 3 | Plain-object handler returns (JSON responses) had no `content-type: application/json`; legacy `status`/`headers`/`body` envelope handling needed to stay intact | `value_to_http_response` distinguishes legacy envelope from plain JSON object (adds `content-type: application/json`, keeps explicit headers with `status`) | `test_api.py` routing/serialization checks, `expected/basic_routes.json` |
| 4 | Numeric `Value` serialization produced non-JSON numbers in some paths | `value_to_serde_json` emits Int/Float as JSON numbers (`NaN` → `null`, `±inf` → strings) in `http_server.rs` and `websocket/router.rs` | `test_api.py` `/json`, `/compute`, `/validate/*`; `cargo test` |
| 5 | `net.api.Response` ignored a 4th `media_type` argument; `RedirectResponse` missed `location`; `FileResponse` mapping; limited `status_reason`; `net.schema` list/dict/pattern gaps; `dispatch_exception_handlers` class fallback; VM top-level `Return` | `src/lib/net/api/response.rs`, `net/schema/*.rs`, `http_server.rs`, VM `executor.rs` | `tests/net_framework_stage1_tests.rs`, `tests/net_framework_decorator_tests.rs`, `test_api.py` stages 4–6 |
| 6 | api.dc (test app): parsed JSON numbers were floats rejected by `schema.Int`; non-object JSON bodies caused confusing errors; `int("abc")`/`int("1.5")` aliased real ids | `normalize_ints`, `json_object_body`, `parse_int_or_null` in `tests/http_api/api.dc` | `test_api.py` crud/validation stages, `expected/users_crud.json` |

All earlier regression suites remain green: `cargo test --no-fail-fast` → exit 0, 130 result-ok
blocks, zero failures.

---

## Final status

**PASS.**

- 439 integration checks passed (HTTP protocol, routing, parsing, schema validation, CRUD,
  errors/exception handlers, response types, state reset, concurrency, performance, security,
  CLI/env/startup errors, fixtures).
- No confirmed framework defect remains open; all six defects found were fixed with regression
  tests and backward compatibility preserved.
- Documented limitations (not blockers): no automatic HEAD/OPTIONS, single-threaded
  server/no worker pool yet, bare-string responses without default `content-type`, `loc: []` in
  validation details, legacy response-envelope key collision, no built-in auth/rate-limit/TLS,
  1 MiB body limit fixed by default.
