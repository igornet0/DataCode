# Внешний модуль `web`

`web` **не входит** в сборку DataCode. Это опциональный внешний модуль,
который предоставляет [DataWeb](https://github.com/igornet0/DataWeb) — он
запускает браузерный рантайм `rust-browser` на движке Servo. Модуль
экспортирует ровно одно пространство имён:

```datacode
from web import browser
```

Встроенные сетевые операции находятся в отдельном модуле:
`from net import http, data` (см. [документацию `net`](../net/README.md)).
`web` никогда не предоставляет `http` или `data`, а `net` никогда не
предоставляет `browser`.

## Browser

`web.browser` не входит в сборку DataCode. Его предоставляет опциональный
нативный модуль [DataWeb](https://github.com/igornet0/DataWeb), работающий через
браузерный рантайм `rust-browser` на движке Servo.

### Установка

DataWeb устанавливается отдельно. Соберите нативный модуль и рантайм
`rust-browser`, затем разместите оба там, где DataCode сможет их найти:

```sh
cargo build --manifest-path DataWeb/Cargo.toml --release
# скопировать libdataweb.dylib / libdataweb.so / dataweb.dll в ~/.datacode/native/
# скопировать rust-browser в ~/.datacode/dataweb/ или PATH
```

`rust-browser` — рантайм-зависимость: DataWeb запускает его как дочерний
процесс. Закреплённая ревизия RustBrowser, матрица платформ, совместимость
версий, пути поиска, `DATACODE_NATIVE_PATH` / `DATAWEB_BROWSER_BIN`, а также
шаги обновления и удаления описаны в
[README DataWeb](https://github.com/igornet0/DataWeb).

Без DataWeb `from web import browser` завершается ошибкой отсутствующего
опционального модуля со ссылкой на DataWeb. `net.http` и `net.data` при этом
работают как обычно и не требуют внешних модулей.

```datacode
from web import browser

page = browser.open("https://example.com", false)
page.click("#login")
page.type("#username", "admin")
page.fill("#password", "secret")
page.wait_for(".dashboard")
print(page.text())
page.screenshot("./dashboard.png")
page.close()
```

`browser.open(url, headless?, user_agent?, headers?, stealth?, options?, profile?)` или объект опций.

### Опции

```datacode
from web import browser

page = browser.open("https://example.com", stealth=true)

page = browser.open("https://example.com", options={
    stealth: true,
    profile: "./profiles/example",
    locale: "en-US",
    viewport: [1920, 1080]
})

page.wait_for("#content")
page.close()
```

| Опция | Описание |
|--------|----------|
| `stealth` | Принимается для совместимости API |
| `profile` | Постоянный каталог данных браузера (cookies, storage) |
| `locale` / `timezone` / `viewport` | Подсказки окружения (`viewport` меняет размер вкладки) |
| `headless` | Принимается для совместимости; процесс Servo и так без окна |
| `user_agent` / `headers` | Принимаются для совместимости |

API страницы (`goto`, `click`, `type`, …) не меняется при переходе на рантайм
на базе Servo.

Методы страницы: `goto`, `close`, `click`, `type`, `fill`, `clear`, `select`, `text`, `html`, `screenshot`, `wait`, `wait_for`, `wait_for_navigation`, `find`, `find_all`, `set_cookie`, `delete_cookie`, свойство `cookies`.

Элементы (`find` / `find_all`): `click`, `text`, `html`, `type`, `fill`, `clear`, `attr`, свойство `attributes`.

Открытые страницы закрываются автоматически при завершении программы через
хук `cleanup` модуля; `page.close()` закрывает страницу явно. Повторный
`cleanup` безопасен.

В режиме Restricted `net.browser` запрещён до любой операции со страницей.

## Data и страницы браузера

Обработка HTML/JSON находится во встроенном модуле `net`, а не в `web`:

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

`data.table` / `data.extract` и HTTP-клиент описаны в
[документации `net`](../net/README.md).

## Примеры

Полные запускаемые примеры:
[`examples/ru/16-web/`](../../../../../examples/ru/16-web/)
(EN: [`examples/en/16-web/`](../../../../../examples/en/16-web/)).

| Файл | Что показывает |
|------|----------------|
| `03-browser.dc` | Первый `browser.open`, `text` / `html` / `screenshot` |
| `04-browser-stealth.dc` | Именованные опции и объект опций |
| `05-browser-navigation.dc` | `goto`, `wait_for`, `wait_for_navigation`, `close` |
| `06-browser-forms.dc` | `type`, `fill`, `clear`, `select`, `click`, cookie |
| `07-browser-extract.dc` | `find`, `find_all`, `WebElement`, `data.extract` |
| `08-browser-screenshots.dc` | `screenshot`, постоянный `profile`, `viewport` |
