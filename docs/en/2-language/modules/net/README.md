# Module `net`

Built-in module for network operations, HTTP requests, and converting HTML/JSON data into DataCode structures.

```datacode
from net import http, data
```

`net` ships with DataCode: it is always available and needs no external
module or installation. It never exposes browser automation — `from net import
browser` is invalid by design.

## Namespaces

| Namespace | Description |
|-----------|-------------|
| `http` | HTTP client (`get`, `post`, …) → `HttpResponse` |
| `data` | HTML / JSON / HTTP response → tables or arrays of records |

`http` and `data` are independent of the optional external `web` module
provided by DataWeb. Installing or removing DataWeb does not affect them.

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
