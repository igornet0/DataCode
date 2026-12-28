# DataCode Web API

Example and library for building HTTP APIs with DataCode and `datacode-server`.

## Quick start

1. From the DataCode repo root:
   ```bash
   cargo run --bin datacode-server -- sandbox/web_api/app.dc --port 8080
   ```
   Or with the main binary:
   ```bash
   cargo run --bin datacode -- --http sandbox/web_api/app.dc --port 8080
   ```

2. Try the routes:
   - `GET http://127.0.0.1:8080/` → "Hello from DataCode"
   - `GET http://127.0.0.1:8080/health` → `{"status":"ok"}`
   - `GET http://127.0.0.1:8080/api/hello` → `{"message":"Hello API"}`
   - `GET http://127.0.0.1:8080/api/users/42` → `{"id":"42","name":"User 42"}`
   - `POST http://127.0.0.1:8080/api/users/42` → `{"id":"42","updated":true}`

## Writing handlers

HTTP routes are declared only through `net.api`. Create an `api.App()`, optionally create an
`api.Router(prefix = ..., tags = ...)` for a group of routes, decorate handlers with
`@router.get(...)`, `@router.post(...)` (or `put`/`patch`/`delete`/`head`/`options`/`route`), and
attach the router with `app.include_router(router, prefix = ...)`:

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

- `App` is the HTTP application; `Router` groups routes under a shared prefix.
- `@router.get()` / `@router.post()` register handlers; `{id}` path parameters are passed to the
  handler by name (`fn get_user(id)`).
- `include_router()` mounts the router under an additional prefix, producing
  `/api/users/{id}` here.

Handlers may also accept one `req` parameter (Request) with:

- `req.method` – HTTP method
- `req.path` – request path
- `req.query` – query string
- `req.headers` – object of header names to values
- `req.body` – request body as string
- `req.params` – path params for routes like `/users/{id}` (e.g. `req.params.id`)

Return a string for a plain 200 response, or an object (serialized as JSON):
- `{"id": "42", "name": "User 42"}` – JSON body with status 200
- `api.JSONResponse({...}, status, headers)` / `api.Response(...)` – explicit status/headers
- `{"status": 200, "body": "...", "headers": {...}}` – legacy-compatible envelope

## Production with Nginx

Put `datacode-server` behind Nginx as a reverse proxy. Example config:

```nginx
server {
    listen 80;
    location / {
        proxy_pass http://127.0.0.1:8080;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
    location /static/ {
        root /var/www/app;
    }
}
```

Run `datacode-server app.dc --host 127.0.0.1 --port 8080` and reload Nginx.
