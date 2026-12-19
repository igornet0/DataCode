# Примеры браузера `web`

Эти примеры используют опциональный модуль **`web`**, который предоставляет
[DataWeb](https://github.com/igornet0/DataWeb) и запускает браузерный рантайм
`rust-browser` на движке Servo. Примерам с браузером нужен доступ в сеть.

`from web import browser` работает только при установленном DataWeb. Встроенные
`net.http` и `net.data` не требуют внешних модулей — см.
[`01-http.dc`](01-http.dc) и [`02-data-html.dc`](02-data-html.dc).

```sh
# 1. Соберите/установите DataWeb и rust-browser (см. README DataWeb)
# 2. Запустите любой пример:
datacode examples/ru/16-web/05-browser-navigation.dc
```

| Файл | Что показывает |
|------|----------------|
| [`01-http.dc`](01-http.dc) | `net.http` GET + JSON, без браузера |
| [`02-data-html.dc`](dataweb/01-data-html.dc) | HTML-таблицы/записи через `net.data`, без браузера |
| [`03-api/01-app.dc`](03-api/01-app.dc) | `net.api.App`, `@app.get`, объекты ответов, без сети |
| [`03-api/02-router.dc`](03-api/02-router.dc) | `net.api.Router`, `@router.get`/`@router.post`, `include_router` |
| [`03-api/03-schema.dc`](03-api/03-schema.dc) | Валидаторы `net.schema` + `HTTPException`, без сети |
| [`03-api/04-decorators.dc`](03-api/04-decorators.dc) | Универсальные декораторы (выражения, вызовы, стекирование) |
| [`03-browser.dc`](dataweb/02-browser.dc) | Первый `browser.open` + `text` / `html` / `screenshot` |
| [`04-browser-stealth.dc`](03-browser-stealth.dc) | Именованные опции и объект опций |
| [`05-browser-navigation.dc`](04-browser-navigation.dc) | `goto`, `wait_for`, `wait_for_navigation`, `close` |
| [`06-browser-forms.dc`](05-browser-forms.dc) | `type`, `fill`, `clear`, `select`, `click`, cookie |
| [`07-browser-extract.dc`](06-browser-extract.dc) | `find`, `find_all`, `WebElement`, `data.extract` |
| [`08-browser-screenshots.dc`](07-browser-screenshots.dc) | `screenshot`, постоянный `profile`, `viewport` |

## Замечания

- `headless`, `stealth`, `user_agent`, `locale` и `timezone` принимаются для
  совместимости с API. Сейчас на запуск сессии Servo влияют только `profile` и
  `viewport`.
- Примеры обращаются к публичным демо-сайтам (`httpbin.org`,
  `books.toscrape.com`, `selenium.dev`); если сайт изменится, поправьте
  селекторы.
- `03-browser.dc` и `08-browser-screenshots.dc` пишут PNG рядом со скриптом.
- Открытые страницы закрываются автоматически по завершении запуска;
  `page.close()` всё равно полезен и безопасен при повторном вызове.

Справочник API: [`docs/ru/2-язык/модули/web`](../../../docs/ru/2-язык/модули/web/README.md).
