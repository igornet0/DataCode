# Модуль `dcp`

Встроенный модуль `dcp` предоставляет **безопасный** доступ к данным текущей DCP-сессии: таблицам Arrow, ассетам, метаданным и сводке пакета. Пути сервера, host/port и учётные данные при этом не раскрываются.

```dc
from dcp import source_table, tables, package_info, content_assets

print(tables())          # ["orders", ...]
print(content_assets())  # SHA-256 id content-addressed assets
print(package_info())

global orders = source_table("orders")
global subset = source_table("orders", ["id", "date", "value"])
global renamed = source_table("orders", {"id": null, "value": "amount"})
```

## Функции

| Функция | Описание |
|---------|----------|
| `tables()` | Массив имён секций `ARROW_TABLE` |
| `has_table(name)` | Есть ли таблица с указанным именем |
| `source_table(name, columns?)` | Загрузить таблицу в значение-таблицу; проверяет ссылки `asset://` |
| `assets()` | Логические пути path-based ASSET (VFS, без абсолютных путей сервера) |
| `has_asset(name)` | Есть ли path asset |
| `content_assets()` | SHA-256 id content-addressed ассетов (секции `assets/{id}`) |
| `has_content_asset(id)` | Есть ли content asset с таким id |
| `content_asset(id)` | `Image` для image kind/mime, иначе `ByteBuffer` |
| `metadata()` | Пользовательские метаданные DCP в виде объекта (строковые значения) |
| `metadata_get(key)` | Одно значение метаданных или `null` |
| `package_info()` | Безопасная сводка пакета (включая `content_asset_count`) |

## Фильтр колонок `source_table(name, columns)`

- `columns` не передан или `null` — все колонки;
- массив строк — только перечисленные колонки в заданном порядке; **ошибка**, если колонки нет в таблице;
- объект — только перечисленные ключи; строковое значение переименовывает колонку, `null` оставляет имя; **ошибка**, если ключа нет в таблице.

## Типы колонок Arrow `Utf8`

Тип выводится по всей колонке. Колонка становится числовой (или датой), только если **каждое** непустое значение — каноничное число (или дата); пустые ячейки такой колонки становятся `null`. Иначе вся колонка остаётся строковой. Каноничным не считается число с ведущим нулём (`007`, `001.20`), со знаком `+` (`+79161234567`) и целое больше 2^53 — такие значения не теряют символов ни в VM, ни при экспорте в SQLite (колонка `TEXT`). Чтобы гарантированно получить числа, используйте колонки Arrow `Int64` / `Float64`.

## Content-addressed assets

В ячейках таблиц могут храниться UTF-8 ссылки `asset://{sha256}`; байты лежат в секциях `ASSET` с именем `assets/{sha256}` (дедупликация по хешу). Path-based VFS assets для `read(path(...))` остаются отдельными. При `--build_model` content assets записываются в SQLite-таблицу `__assets` (`id`, `kind`, `mime_type`, `filename`, `size`, `data`).

## Ошибки и сессия

Вне активной DCP-сессии (например, при обычном запуске скрипта) вызовы функций модуля завершаются ошибкой `dcp: no active DCP session`.

Пример: [`examples/ru/07-websocket/dc/dcp_source_table.dc`](../../../../../examples/ru/07-websocket/dc/dcp_source_table.dc).

См. также: [WebSocket-сервер](../../сервисы/websocket-сервер.md).
