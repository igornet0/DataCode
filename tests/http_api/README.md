# DataCode HTTP API — README

Integration test suite for the `net.api` HTTP framework of DataCode.

Everything that runs on the server is written in DataCode (`api.dc`). Python is used **only** as
an external HTTP client / process harness (`test_api.py`, standard library only, no extra
dependencies). The suite starts real `datacode` / `datacode-server` processes, talks to them over
real TCP/HTTP, and verifies responses, error handling, concurrency, performance and security.

## Prerequisites

- Rust toolchain (build once: `cargo build`, producing `target/debug/datacode` and
  `target/debug/datacode-server`).
- Python 3.8+ (stdlib only).

Binaries can be overridden with `DATACODE_BIN` / `DATACODE_SERVER_BIN` environment variables.

## Running the application manually

From the repository root:

```sh
./target/debug/datacode --http tests/http_api/api.dc --host 127.0.0.1 --port 8081
./target/debug/datacode-server tests/http_api/api.dc --host 127.0.0.1 --port 8082
DATACODE_HTTP_ADDRESS=127.0.0.1:8083 ./target/debug/datacode --http tests/http_api/api.dc
```

Then e.g.:

```sh
curl http://127.0.0.1:8081/health
curl http://127.0.0.1:8081/users
curl -X POST http://127.0.0.1:8081/users -H 'content-type: application/json' \
     -d '{"name":"Dave","email":"dave@example.com"}'
curl -X POST http://127.0.0.1:8081/validate/nested -H 'content-type: application/json' \
     -d '{"value":{"name":"A","age":30,"address":{"city":"X","zip":"12345"}}}'
```

`api.dc` exposes 50 routes: basic JSON/plain/complex responses, request echo (`method`, `path`,
`query`, `headers`, `body`, `params`), users CRUD, query parsing, JSON round-trip, computation,
schema validation (`Int`, `Str`, `Bool`, `Float`, `List`, `Optional`, `Dict`, `pattern`, nested),
HTTP status/error endpoints, response types (`JSONResponse`, `HTMLResponse`, `RedirectResponse`,
`Response` with `media_type`, legacy raw envelope), exception handlers, a stateful counter,
`HEAD`/`OPTIONS`, and a slow endpoint.

## Running the integration tests

```sh
python3 tests/http_api/test_api.py
```

The script picks free ports automatically, starts the server, polls `/health` until it answers
(no fixed sleeps), runs all stages on a real HTTP server, and stops every server it started,
verifying that the port is released afterwards.

Options:

| Option | Meaning |
| --- | --- |
| `--write-expected` | Regenerate `expected/*.json` fixtures from the current run (review the diff!). |
| `--skip-perf` | Skip the performance measurement stage. |
| `--only <stage>` | Run only the given stage (repeatable). Stage names: `startup-basic`, `routing-protocol`, `request-parsing`, `schema-validation`, `crud-query-compute`, `errors-exception-handlers`, `response-types`, `state-stateless-reset`, `concurrency`, `performance`, `security`, `cli-env-startup-errors`, `expected-fixtures`. |
| `--port <n>` | Use a fixed port for the main server instead of an auto-selected free port. |

Exit code is `0` when every check passes, `1` otherwise — including any mismatch with
`expected/*.json`.

### Expected fixtures

`expected/` holds deterministic snapshots (status code, selected headers, parsed JSON body or
text) for the route groups: `basic_routes`, `protocol_methods`, `body_errors`,
`validation_errors`, `users_crud`, `status_errors`, `response_types`, `cli`, `startup_errors` and
`performance` (scenario names / request counts / error rate). JSON values are compared after
normalization (object key order is irrelevant and integral floats compare equal to ints, since
the server emits `1.0` for whole numbers). Fixtures are asserted on every normal run.

## Layout

```
tests/http_api/
├── api.dc                 # DataCode test application (the server-side code under test)
├── test_api.py            # External HTTP client + process harness (stdlib only)
├── expected/              # JSON fixtures compared by test_api.py
├── HTTP_API_AUDIT.md      # Audit report (components table, stages 1–15, final status)
└── README.md              # This file
```

## Notes

- The server is single-threaded (one VM, tokio current-thread runtime); a slow handler delays
  other requests. See `HTTP_API_AUDIT.md` for details and known limitations.
- Each request resets the VM store/stack but preserves module globals (the counter and the user
  list persist across requests).
- Startup error probes for "bind permission" use `192.0.2.1` (TEST-NET-1, not assigned locally)
  and expect `Failed to bind ...` with exit code 1.
