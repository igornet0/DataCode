# External module `web`

`web` is **not** built into DataCode. It is an optional external module
provided by [DataWeb](https://github.com/igornet0/DataWeb), which runs the
Servo-based `rust-browser` runtime. It exposes exactly one namespace:

```datacode
from web import browser
```

Built-in networking lives in a separate module: `from net import http, data`
(see the [`net` documentation](../net/README.md)). `web` never provides `http`
or `data`, and `net` never provides `browser`.

## Browser

`web.browser` is **not** part of the DataCode build. It is provided by the
optional [DataWeb](https://github.com/igornet0/DataWeb) native module, which
runs the Servo-based `rust-browser` runtime.

### Installation

DataWeb must be installed separately. Build the native module and the
`rust-browser` runtime, then put both where DataCode can find them:

```sh
cargo build --manifest-path DataWeb/Cargo.toml --release
# copy libdataweb.dylib / libdataweb.so / dataweb.dll to ~/.datacode/native/
# copy the rust-browser binary to ~/.datacode/dataweb/ or PATH
```

`rust-browser` is a runtime dependency: DataWeb starts it as a child process.
See the [DataWeb README](https://github.com/igornet0/DataWeb) for the pinned
RustBrowser revision, platform matrix, version compatibility, search paths,
`DATACODE_NATIVE_PATH` / `DATAWEB_BROWSER_BIN`, and update/remove steps.

Without DataWeb, `from web import browser` fails with a
missing-optional-module error that points to DataWeb. `net.http` and `net.data`
are unaffected and work without any optional module.

```datacode
from web import browser

page = browser.open("https://example.com", false)  # headless=false by default
page.click("#login")
page.type("#username", "admin")
page.fill("#password", "secret")
page.wait_for(".dashboard")
print(page.text())
page.screenshot("./dashboard.png")
page.close()
```

`browser.open(url, headless?, user_agent?, headers?, stealth?, options?, profile?)` or an options object.

### Options

```datacode
from web import browser

page = browser.open("https://example.com", stealth=true)

# or
page = browser.open("https://example.com", options={
    stealth: true,
    profile: "./profiles/example",
    locale: "en-US",
    viewport: [1920, 1080]
})

page.wait_for("#content")
page.close()
```

| Option | Description |
|--------|-------------|
| `stealth` | Accepted for API compatibility |
| `profile` | Persistent browser data dir (cookies, storage) |
| `locale` / `timezone` / `viewport` | Environment hints (`viewport` resizes the tab) |
| `headless` | Accepted for API compatibility; the Servo content process is offscreen either way |
| `user_agent` / `headers` | Accepted for API compatibility |

The page API (`goto`, `click`, `type`, …) is unchanged by the Servo-based
runtime.

### `WebPage` methods / properties

`goto`, `close`, `click`, `type`, `fill`, `clear`, `select`, `text`, `html`, `screenshot`, `wait`, `wait_for`, `wait_for_navigation`, `find`, `find_all`, `set_cookie`, `delete_cookie`, property `cookies`.

### `WebElement`

Returned by `find` / `find_all`: `click`, `text`, `html`, `type`, `fill`, `clear`, `attr`, property `attributes`.

Open pages are closed automatically when the DataCode run finishes, via the
module's `cleanup` hook; `page.close()` closes one page explicitly. Repeated
cleanup is safe.

Under Restricted policy, `net.browser` is denied before any page operation.

## Data and browser pages

HTML/JSON processing lives in the built-in `net` module, not in `web`:

```datacode
from web import browser
from net import data

page = browser.open("https://example.com/products", true)
products = data.extract(page, ".product", {
    name: ".name",
    price: ".price",
    url: { selector: "a", attribute: "href" }
})
table products = data.table(products)
```

See [`net`](../net/README.md) for `data.table` / `data.extract` and the HTTP
client.

## Examples

Full runnable examples: [`examples/en/16-web/`](../../../../../examples/en/16-web/)
(RU: [`examples/ru/16-web/`](../../../../../examples/ru/16-web/)).

| File | What it shows |
|------|---------------|
| `03-browser.dc` | First `browser.open`, `text` / `html` / `screenshot` |
| `04-browser-stealth.dc` | Named options and an options object |
| `05-browser-navigation.dc` | `goto`, `wait_for`, `wait_for_navigation`, `close` |
| `06-browser-forms.dc` | `type`, `fill`, `clear`, `select`, `click`, cookies |
| `07-browser-extract.dc` | `find`, `find_all`, `WebElement`, `data.extract` |
| `08-browser-screenshots.dc` | `screenshot`, persistent `profile`, `viewport` |
