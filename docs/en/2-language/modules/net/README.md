# Module `net`

Built-in module for network operations, HTTP requests, a native web framework
(`net.api`), request validation (`net.schema`), network errors (`net.error`),
and converting HTML/JSON data into DataCode structures.

```datacode
from net import http, data, api, schema, error
```

`net` ships with DataCode: it is always available and needs no external
module or installation. It never exposes browser automation — `from net import
browser` is invalid by design.

## Namespaces

| Namespace | Description |
|-----------|-------------|
| `http` | HTTP client (`get`, `post`, …) → `HttpResponse` |
| `data` | HTML / JSON / HTTP response → tables or arrays of records |
| `api` | Web framework — `App`, `Router`, responses, middleware |
| `schema` | Validator descriptors (`Int`, `Str`, `List`, …) for params and bodies |
| `error` | Network error hierarchy (`NetError`, `HTTPException`, `ValidationError`, …) and `error.validate` |

`http` and `data` are independent of the optional external `web` module
provided by DataWeb. Installing or removing DataWeb does not affect them.

All errors raised by built-in network modules (`net.http`, `net.api`,
`net.schema`, `net.data`, WebSocket server) are instances of the `net.error`
hierarchy. Errors from the VM, filesystem and compiler stay in their own
subsystems.

## HTTP

```datacode
from net import http

response = http.get(
    "https://api.example.com/users",
    { params: { page: 1 }, headers: { Authorization: "Bearer TOKEN" }, timeout: 30 }
)

if response.ok {
    print(response.status)
    print(response.json)
}

# Shortcut: GET + JSON → Table
users = http.get_table("https://api.example.com/users")
```

Methods: `get`, `post`, `put`, `patch`, `delete`, `head`, `options`, `get_table`.

The optional second argument may be an options object with keys `params`,
`headers`, `body`, `json`, `timeout`, or the same values as positional
arguments after `url` (in that order).

### `HttpResponse` properties

| Property | Description |
|----------|-------------|
| `status` | HTTP status code |
| `status_text` | Reason phrase |
| `ok` | `true` if status is 2xx |
| `headers` | Object of header strings |
| `body` | Response body as UTF-8 string |
| `json` | Parsed JSON value (cached) |
| `url` | Final URL after redirects |
| `size` | Body size in bytes |

Only `http://` and `https://` URLs are allowed. Under
`PermissionPolicy::Restricted`, `net.http` is denied.

4xx and 5xx responses are returned as `HttpResponse` values with `ok == false`;
transport failures (invalid URL, timeout, connection error) raise an error.

## Data

```datacode
from net import data

html = """
<table id="products">
  <tr><th>name</th><th>price</th></tr>
  <tr><td>Widget</td><td>1200</td></tr>
</table>
"""

table products = data.table(html, "#products")
```

- `data.table(source, selector?)` — HTML `<table>`, `HttpResponse` (JSON body or
  HTML body), array of objects, or an object → `Table`
- `data.extract(source, schema)` — one record (wrapped in an array)
- `data.extract(source, item_selector, schema)` — all matching items

Sources may be an HTML string, an `HttpResponse`, an object/array of tabular
data, or — when DataWeb is installed — a `web.browser` page/element. The data
helpers live in `net`; browser automation itself does not.

Missing selectors produce empty strings for the corresponding fields.

## Web framework (`api` and `schema`)

`net.api` is a native web framework: `App` and `Router` host objects register
routes with decorators, and `net.schema` builds validator descriptors for
parameters and request bodies. Route handlers return plain values (objects,
strings, numbers) which the framework serializes, or an explicit response
object.

```datacode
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
```

- `App` — the HTTP application: stores server settings and accepts routers via `include_router`.
- `Router` — the router: groups routes under a shared prefix (`prefix = "/users"`) and tags (`tags = "users"`).
- `@router.get("/{id}")` and `@router.post("/{id}")` — register `GET` and `POST` handlers; the `{id}` path segment is passed to the handler as its first argument `id`.
- `app.include_router(router, prefix = "/api")` — attaches the router to the application; the resulting routes are `GET /api/users/{id}` and `POST /api/users/{id}`.

A handler returns a plain value (object, string, number), which the framework serializes as JSON, or an explicit response object. Parameter/body validators come from `net.schema`, and error classes come from `net.error`. `app.run(...)` records the startup intent only; the HTTP server is started by the CLI wrapper (`datacode-server` or `datacode --http`). When a script is run directly with `datacode`, `app.run` is a no-op so the file stays runnable as a plain script.

### `App` and `Router`

| Object | Purpose |
|--------|---------|
| `api.App(title, description, version, host, port, workers, body_limit, timeout, debug)` | The application: route registry and server config |
| `api.Router(prefix, tags)` | A route group with a shared prefix; attach with `app.include_router(router, prefix)` |

Route methods on both `App` and `Router`: `get`, `post`, `put`, `patch`,
`delete`, `head`, `options`, and the generic `route(method, path)`. Each returns
a decorator, so they are used as `@app.get("/path")` above a `fn`.

```datacode
router = api.Router(prefix = "/users", tags = "users")

@router.get("/{id}")
fn get_user(id) { return { "id": id } }

app.include_router(router, prefix = "/api")
```

### Response objects

Handlers may return a plain value (serialized as JSON) or one of these:

| Constructor | Description |
|-------------|-------------|
| `api.Response(content, status_code, headers, media_type)` | Generic response |
| `api.JSONResponse(content, status_code, headers)` | JSON body |
| `api.HTMLResponse(content, status_code, headers)` | HTML body |
| `api.RedirectResponse(url, status_code)` | Redirect |
| `api.FileResponse(path, filename, media_type, headers)` | File body |

### `net.error` — network error hierarchy

`net.error` is the single error namespace of the network subsystem. Every error
class inherits from `NetError` and shares the fields `message`, `code`, `type`,
`details`, `cause`; `HTTPException` additionally has `status_code`, `detail`
and `headers`.

| Class | Description |
|-------|-------------|
| `NetError` | Base class for all network errors |
| `HTTPException(status_code, detail, headers?)` | HTTP error: the framework turns it into a response with that status and headers |
| `NetworkError` | Transport-level network failure |
| `ConnectionError` | Connection could not be established or was lost (subtype of `NetworkError`) |
| `TimeoutError` | Operation timed out (subtype of `NetworkError`) |
| `RequestError` | Invalid or malformed request |
| `ResponseError` | Invalid or unusable response |
| `ValidationError` | Validation failure (`net.schema`, `error.validate`) |
| `SerializationError` | JSON/serialization failure |
| `ServerError` | Server-side failure raised by the framework |
| `WebSocketError` | WebSocket handshake/session/frame error |

Constructors:

- `error.HTTPException(status_code, detail, headers?)` — `detail` is a string
  or a plain object (which also becomes `details`); `message` is the detail
  string.
- Other classes: `error.Class(message, details?, cause?, code?, type?)`, or
  pass a single fields object `{ message, code, type, details, cause }` in the
  first position.

Raise and catch with `raise` / `catch` and check types with `isinstance`:

```datacode
from net import error

try {
    raise error.TimeoutError("request timed out")
} catch err: error.NetworkError {
    print(err.type, err.code, err.message)   # TimeoutError ERR_TIMEOUT request timed out
}

print(isinstance(error.ConnectionError("x"), error.NetworkError))  # true
```

```datacode
try {
    error.validate(schema.Int(min = 1), "abc")
} catch e: error.ValidationError {
    print("validation:", e.message, e.details)
}
```

`error.validate(schema, value)` validates `value` against a `net.schema`
descriptor and raises a structured `ValidationError` with
`details = { loc, msg, type }`; it returns `true` on success.

#### Handling errors in the web framework

`@app.exception_handler(error.Class)` registers a handler that runs before the
default error mapping. A one-argument handler receives the error object; a
two-argument handler receives `(request, error)`. It may return a response
object or plain value to replace the default response.

```datacode
from net import api, error

@app.exception_handler(error.ValidationError)
fn on_validation(err) {
    return api.JSONResponse({ "message": err.message, "details": err.details }, 422)
}

@app.exception_handler(error.HTTPException)
fn on_http(req, err) {
    return api.JSONResponse({ "path": req.path, "status": err.status_code }, err.status_code)
}
```

Default mapping when no handler matches:

| Error | Response |
|-------|----------|
| `HTTPException` | Its own `status_code` and `headers`; body `{"detail": detail}` |
| `ValidationError` | `422` with `{"detail": [details]}` |
| `ConnectionError` / `NetworkError` | `502 Bad Gateway` |
| `TimeoutError` | `504 Gateway Timeout` |
| `RequestError` | `400 Bad Request` |
| Other errors / unexpected failures | Logged on the server, client gets a generic `500 Internal Server Error` (no internals leaked) |

Client/transport failures (e.g. `ConnectionError`) are never reported as an
HTTP `500`; HTTP errors are only produced by `HTTPException` or the framework's
own mapping.

### `net.schema` validators

Descriptors are plain host objects that describe a value's shape; they can be
reused as runtime validators or passed as route parameter/body annotations.

| Constructor | Description |
|-------------|-------------|
| `schema.Int(min, max)` | Integer in `[min, max]` |
| `schema.Float(min, max)` | Float in `[min, max]` |
| `schema.Str(min_len, max_len, pattern)` | String with length / regex constraints |
| `schema.Bool()` | Boolean |
| `schema.List(schema)` | Array of `schema` |
| `schema.Optional(schema, default)` | Optional value |
| `schema.Dict()` | Object |

### Generic decorators

`@app.get(...)` builds on DataCode's generic decorators: a decorator is a
function that takes a function and returns a function, and several decorators
apply bottom-up (the closest wraps first). See
`examples/en/16-web/03-api/04-decorators.dc`.

## External browser module (`web`)

Browser automation is not part of `net` and is never available as
`net.browser`. It is provided by the optional external module `web`, backed by
DataWeb:

```datacode
from web import browser
```

DataWeb must be installed separately. See the
[external `web` module documentation](../web/README.md) and the
[DataWeb README](https://github.com/igornet0/DataWeb). Without DataWeb, this
import fails with a missing-optional-module error while `net.http` and
`net.data` keep working.

## Examples

- [examples/en/16-web/](../../../../../examples/en/16-web/)
- RU: [examples/ru/16-web/](../../../../../examples/ru/16-web/)
