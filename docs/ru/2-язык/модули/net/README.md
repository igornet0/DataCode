# Модуль `net`

Встроенный модуль для сетевых операций, выполнения HTTP-запросов и преобразования HTML/JSON-данных в структуры DataCode.

```datacode
from net import http, data
```

`net` поставляется вместе с DataCode: он доступен всегда и не требует
установки внешних модулей. Автоматизация браузера в нём отсутствует —
`from net import browser` не работает по архитектуре.

## Пространства имён

| Namespace | Назначение |
|-----------|------------|
| `http` | HTTP-клиент (`get` / `post` / …) → `HttpResponse` |
| `data` | HTML / JSON / HTTP-ответ → таблица или массив записей |

`http` и `data` не зависят от опционального внешнего модуля `web`, который
предоставляет DataWeb. Установка или удаление DataWeb не влияет на `net`.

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
