# Модуль `net`

Встроенный модуль для сетевых операций, выполнения HTTP-запросов, нативного
веб-фреймворка (`net.api`), валидации запросов (`net.schema`), сетевых ошибок
(`net.error`) и преобразования HTML/JSON-данных в структуры DataCode.

```datacode
from net import http, data, api, schema, error
```

`net` поставляется вместе с DataCode: он доступен всегда и не требует
установки внешних модулей. Автоматизация браузера в нём отсутствует —
`from net import browser` не работает по архитектуре.

## Пространства имён

| Namespace | Назначение |
|-----------|------------|
| `http` | HTTP-клиент (`get` / `post` / …) → `HttpResponse` |
| `data` | HTML / JSON / HTTP-ответ → таблица или массив записей |
| `api` | Веб-фреймворк — `App`, `Router`, ответы, middleware |
| `schema` | Валидаторы-дескрипторы (`Int`, `Str`, `List`, …) для параметров и тел |
| `error` | Иерархия сетевых ошибок (`NetError`, `HTTPException`, `ValidationError`, …) и `error.validate` |

`http` и `data` не зависят от опционального внешнего модуля `web`, который
предоставляет DataWeb. Установка или удаление DataWeb не влияет на `net`.

Все ошибки встроенных сетевых модулей (`net.http`, `net.api`, `net.schema`,
`net.data`, WebSocket-сервер) принадлежат иерархии `net.error`. Ошибки VM,
файловой системы и компилятора остаются в своих подсистемах.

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

users = http.get_table("https://api.example.com/users")
```

Методы: `get`, `post`, `put`, `patch`, `delete`, `head`, `options`, `get_table`.

Второй аргумент — объект опций (`params`, `headers`, `body`, `json`, `timeout`)
или те же значения позиционно после `url`.

### Свойства `HttpResponse`

| Свойство | Описание |
|----------|----------|
| `status` | Код ответа |
| `status_text` | Текст статуса |
| `ok` | `true`, если статус 2xx |
| `headers` | Объект заголовков |
| `body` | Тело как UTF-8 строка |
| `json` | Разобранный JSON (кэш) |
| `url` | Итоговый URL после редиректов |
| `size` | Размер тела в байтах |

Разрешены только `http://` и `https://`. В режиме `Restricted` запрещён
`net.http`.

Ответы 4xx и 5xx возвращаются как `HttpResponse` с `ok == false`; ошибки
транспорта (неверный URL, таймаут, сбой соединения) приводят к исключению.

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

- `data.table(source, selector?)` — HTML-таблица, `HttpResponse` (JSON- или
  HTML-тело), массив объектов или объект → `Table`
- `data.extract(source, schema)` — одна запись (в массиве из одного элемента)
- `data.extract(source, item_selector, schema)` — все подходящие элементы

Источником может быть HTML-строка, `HttpResponse`, объект/массив табличных
данных или — если установлен DataWeb — страница/элемент `web.browser`.
Сами помощники обработки данных находятся в `net`; автоматизации браузера
здесь нет.

Если селектор ничего не нашёл, соответствующее поле получает пустую строку.

## Веб-фреймворк (`api` и `schema`)

`net.api` — нативный веб-фреймворк: объекты `App` и `Router` регистрируют
маршруты декораторами, а `net.schema` собирает валидаторы-дескрипторы для
параметров и тел запросов. Обработчик маршрута возвращает обычное значение
(объект, строку, число), которое фреймворк сериализует, либо явный объект
ответа.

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

- `App` — HTTP-приложение: хранит настройки сервера и принимает маршрутизаторы через `include_router`.
- `Router` — маршрутизатор: группирует маршруты с общим префиксом (`prefix = "/users"`) и тегами (`tags = "users"`).
- `@router.get("/{id}")` и `@router.post("/{id}")` — регистрация обработчиков `GET` и `POST`; параметр `{id}` из пути передаётся обработчику первым аргументом `id`.
- `app.include_router(router, prefix = "/api")` — подключает маршрутизатор к приложению; итоговые пути — `GET /api/users/{id}` и `POST /api/users/{id}`.

Обработчик возвращает обычное значение (объект, строку, число) — фреймворк сериализует его в JSON, — либо явный объект ответа. Для валидации параметров и тел используются дескрипторы `net.schema`, для ошибок — классы `net.error`. `app.run(...)` лишь фиксирует намерение запустить сервер; сам HTTP-сервер стартует из CLI-обёртки (`datacode-server` или `datacode --http`). При запуске скрипта напрямую через `datacode` вызов `app.run` ничего не делает, поэтому файл остаётся обычным запускаемым скриптом.

### `App` и `Router`

| Объект | Назначение |
|--------|------------|
| `api.App(title, description, version, host, port, workers, body_limit, timeout, debug)` | Приложение: реестр маршрутов и конфигурация сервера |
| `api.Router(prefix, tags)` | Группа маршрутов с общим префиксом; подключается через `app.include_router(router, prefix)` |

Методы маршрутов у `App` и `Router` одинаковые: `get`, `post`, `put`, `patch`,
`delete`, `head`, `options` и универсальный `route(method, path)`. Каждый
возвращает декоратор, поэтому они используются как `@app.get("/path")` над
функцией.

```datacode
router = api.Router(prefix = "/users", tags = "users")

@router.get("/{id}")
fn get_user(id) { return { "id": id } }

app.include_router(router, prefix = "/api")
```

### Объекты ответов

Обработчик может вернуть обычное значение (сериализуется как JSON) или один
из следующих объектов:

| Конструктор | Описание |
|-------------|----------|
| `api.Response(content, status_code, headers, media_type)` | Универсальный ответ |
| `api.JSONResponse(content, status_code, headers)` | Тело JSON |
| `api.HTMLResponse(content, status_code, headers)` | Тело HTML |
| `api.RedirectResponse(url, status_code)` | Редирект |
| `api.FileResponse(path, filename, media_type, headers)` | Тело файла |

### `net.error` — иерархия сетевых ошибок

`net.error` — единственный namespace ошибок сетевой подсистемы. Все классы
наследуются от `NetError` и имеют поля `message`, `code`, `type`, `details`,
`cause`; у `HTTPException` дополнительно есть `status_code`, `detail` и
`headers`.

| Класс | Назначение |
|-------|------------|
| `NetError` | Базовый класс всех сетевых ошибок |
| `HTTPException(status_code, detail, headers?)` | HTTP-ошибка: фреймворк превращает её в ответ с этим статусом и заголовками |
| `NetworkError` | Сетевой сбой на уровне транспорта |
| `ConnectionError` | Соединение не установлено или потеряно (подтип `NetworkError`) |
| `TimeoutError` | Истекло время ожидания операции (подтип `NetworkError`) |
| `RequestError` | Некорректный или невалидный запрос |
| `ResponseError` | Некорректный или непригодный ответ |
| `ValidationError` | Ошибка валидации (`net.schema`, `error.validate`) |
| `SerializationError` | Ошибка JSON/сериализации |
| `ServerError` | Серверная ошибка, поднятая фреймворком |
| `WebSocketError` | Ошибка WebSocket (рукопожатие/сессия/кадр) |

Конструкторы:

- `error.HTTPException(status_code, detail, headers?)` — `detail` это строка
  или обычный объект (он же становится `details`); `message` — строка detail.
- Остальные классы: `error.Class(message, details?, cause?, code?, type?)` или
  один объект полей `{ message, code, type, details, cause }` первым
  аргументом.

Возбуждение, перехват и проверка типа:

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

`error.validate(schema, value)` проверяет `value` по дескриптору `net.schema`
и возбуждает структурированную `ValidationError` с
`details = { loc, msg, type }`; при успехе возвращает `true`.

#### Обработка ошибок во фреймворке

`@app.exception_handler(error.Class)` регистрирует обработчик, который
вызывается до стандартного сопоставления ошибок. Обработчик с одним аргументом
получает объект ошибки; с двумя — `(request, error)`. Он может вернуть объект
ответа или обычное значение, заменяющее стандартный ответ.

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

Стандартное сопоставление, если обработчик не найден:

| Ошибка | Ответ |
|--------|-------|
| `HTTPException` | Свой `status_code` и `headers`; тело `{"detail": detail}` |
| `ValidationError` | `422` с `{"detail": [details]}` |
| `ConnectionError` / `NetworkError` | `502 Bad Gateway` |
| `TimeoutError` | `504 Gateway Timeout` |
| `RequestError` | `400 Bad Request` |
| Прочие ошибки / неожиданные сбои | Логируются на сервере, клиент получает общий `500 Internal Server Error` (детали наружу не попадают) |

Клиентские/транспортные сбои (например, `ConnectionError`) никогда не
выдаются как HTTP `500`; HTTP-ошибки создаются только `HTTPException` или
сопоставлением фреймворка.

### Валидаторы `net.schema`

Дескрипторы — обычные host-объекты, описывающие форму значения; их можно
переиспользовать как runtime-валидаторы или передавать как аннотации
параметров и тел маршрутов.

| Конструктор | Описание |
|-------------|----------|
| `schema.Int(min, max)` | Целое в `[min, max]` |
| `schema.Float(min, max)` | Вещественное в `[min, max]` |
| `schema.Str(min_len, max_len, pattern)` | Строка с ограничением длины / regex |
| `schema.Bool()` | Логическое значение |
| `schema.List(schema)` | Массив из `schema` |
| `schema.Optional(schema, default)` | Необязательное значение |
| `schema.Dict()` | Объект |

### Универсальные декораторы

`@app.get(...)` основан на универсальных декораторах DataCode: декоратор — это
функция, которая принимает функцию и возвращает функцию, а несколько
декораторов применяются снизу вверх (ближний оборачивает первым). См.
`examples/ru/16-web/03-api/04-decorators.dc`.

## Внешний модуль браузера (`web`)

Автоматизация браузера не входит в `net` и никогда не доступна как
`net.browser`. Её предоставляет опциональный внешний модуль `web`, работающий
через DataWeb:

```datacode
from web import browser
```

DataWeb устанавливается отдельно. См.
[документацию внешнего модуля `web`](../web/README.md) и
[README DataWeb](https://github.com/igornet0/DataWeb). Без DataWeb этот импорт
завершается ошибкой отсутствующего опционального модуля, а `net.http` и
`net.data` продолжают работать.

## Примеры

- [examples/ru/16-web/](../../../../../examples/ru/16-web/)
- EN: [examples/en/16-web/](../../../../../examples/en/16-web/)
