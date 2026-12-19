# `web` browser examples

These examples use the optional **`web`** module, which is provided by
[DataWeb](https://github.com/igornet0/DataWeb) and runs the Servo-based
`rust-browser` runtime. The browser examples need network access.

`from web import browser` works only when DataWeb is installed. Built-in
`net.http` and `net.data` need no optional module — see
[`01-http.dc`](01-http.dc) and [`02-data-html.dc`](02-data-html.dc).

```sh
# 1. Build/install DataWeb and rust-browser (see the DataWeb README)
# 2. Run any example:
datacode examples/en/16-web/05-browser-navigation.dc
```

| File | What it shows |
|------|---------------|
| [`01-http.dc`](01-http.dc) | `net.http` GET + JSON, no browser |
| [`02-data-html.dc`](02-data-html.dc) | `net.data` HTML tables/records, no browser |
| [`03-api/01-app.dc`](03-api/01-app.dc) | `net.api.App`, `@app.get`, response objects, no network |
| [`03-api/02-router.dc`](03-api/02-router.dc) | `net.api.Router`, `@router.get`/`@router.post`, `include_router` |
| [`03-api/03-schema.dc`](03-api/03-schema.dc) | `net.schema` validators + `HTTPException`, no network |
| [`03-api/04-decorators.dc`](03-api/04-decorators.dc) | Generic decorators (expressions, calls, stacking) |
| [`03-browser.dc`](03-browser.dc) | First `browser.open` + `text` / `html` / `screenshot` |
| [`04-browser-stealth.dc`](04-browser-stealth.dc) | Named options and an options object |
| [`05-browser-navigation.dc`](05-browser-navigation.dc) | `goto`, `wait_for`, `wait_for_navigation`, `close` |
| [`06-browser-forms.dc`](06-browser-forms.dc) | `type`, `fill`, `clear`, `select`, `click`, cookies |
| [`07-browser-extract.dc`](07-browser-extract.dc) | `find`, `find_all`, `WebElement`, `data.extract` |
| [`08-browser-screenshots.dc`](08-browser-screenshots.dc) | `screenshot`, persistent `profile`, `viewport` |

## Notes

- `headless`, `stealth`, `user_agent`, `locale` and `timezone` are accepted for
  API compatibility. Currently only `profile` and `viewport` change how the
  Servo session starts.
- Examples read public demo sites (`httpbin.org`, `books.toscrape.com`,
  `selenium.dev`); if a site changes, adjust the selectors.
- `03-browser.dc` and `08-browser-screenshots.dc` write PNG files next to the
  script.
- Open pages are closed automatically at the end of the run; `page.close()` is
  still good practice and is safe to call twice.

API reference: [`docs/en/2-language/modules/web`](../../../docs/en/2-language/modules/web/README.md).
