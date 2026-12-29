# WebSocket сервер DataCode

WebSocket сервер для удалённого выполнения DataCode через **DCP-пакеты** (формат Datacode Package).

**📚 Примеры:**
- [`examples/ru/07-websocket/`](../../../../examples/ru/07-websocket/)
- Формат DCP: [DCP-python](https://github.com/igornet0/DCP-python/blob/main/README.md)

## Запуск сервера

```bash
datacode --websocket
datacode --websocket --host 0.0.0.0 --port 8899 --build_model
datacode examples/ru/07-websocket/dc/ws_app.dc --websocket --host 0.0.0.0 --port 8899
```

Для каждого клиента — sandbox (`getcwd()` пустой, пути относительно ASSET в DCP). Файлы читаются из **in-memory VFS**, каталог `temp_sessions` **не создаётся**.

Локальная запись через `save()` **запрещена** в DCP WebSocket-сессиях.

**Песочница сессии** (каждый DCP-пакет и обработчик `@ws_route`):

| Область | Поведение в сессии |
|---------|--------------------|
| Пути | Любой путь, который встроенная функция возвращает, печатает или пишет в ошибке, — относительно корня сессии (`./data/a.csv`). `path(...).exists`, `.is_file`, `.is_dir` проверяют VFS пакета, а не диск сервера |
| Запись | `save()`, `save_csv`, `save_sqlite`, `save_tables_sqlite`, `response.save*`, `extract` архива, `system.fs.write`, файловые подключения `sqlite:` запрещены при **любой** `execute_policy` (защита диска сервера). `sqlite::memory:` разрешён. С `allow_write` запись идёт в папку сессии (ниже) |
| Сведения о хосте | `system.env.get_home_dir()` / `get_temp_dir()` возвращают `"./"`; `get_username()`, `get_hostname()`, `system.env.get(...)`, `system.net.get_ip()` — `null`; `system.net.get_interfaces()` — `[]` |
| Разрешения | `execute_policy` по умолчанию **`restricted`**: запрещены `system.fs.read`, `system.process.exec`, `system.env.set_env`, `net.http`, `net.browser` |

**Папка сессии** (`configure({"allow_write": true, "write_quota_mb": 50})`): у каждого клиентского соединения своя папка. Она создаётся только при первой записи и удаляется, когда клиент отключается. Пути — только относительные (`out/report.csv`), абсолютные пути и `..` отклоняются. Записанные файлы можно прочитать, вывести через `list_files` и проверить `.exists`; все возвращаемые пути имеют вид `./…`. Размер папки ограничен `write_quota_mb` (по умолчанию 50): запись сверх квоты завершается ошибкой, а файл удаляется.

`configure({"execute_policy": "allow_all"})` в `ws_app.dc` — осознанное решение разработчика: оно снова открывает клиентскому коду `fs.read`, `process.exec`, `env.set_env` и сеть. Запись и сведения о хосте остаются в песочнице.

### Скрипт приложения (`ws_app.dc`)

Опциональный скрипт настройки. Выполняется один раз при старте.

```dc
from websocket import configure, disable_builtin, ws_route

configure({"execute_policy": "restricted"})

@ws_route("ping")
fn ping(req) {
    return {"success": true, "message": "pong"}
}
```

| Функция | Описание |
|---------|----------|
| `websocket.configure({...})` | `execute_policy`: `"restricted"` (по умолчанию) или `"allow_all"`; `allow_write`: `false` (по умолчанию) / `true` — папка сессии; `write_quota_mb` (по умолчанию 50). Действует для всех клиентских соединений |
| `websocket.disable_builtin("type")` | Отключить встроенный JSON-обработчик |
| `websocket.enable_builtin("type")` | Включить обратно |
| `websocket.ws_route("type")` | Декоратор (импортируется через `from websocket import ws_route`) |

**`@ws_route("type")`** — пользовательский JSON-обработчик. Получает объект запроса, возвращает объект ответа. `ws_route` — обычная функция встроенного модуля `websocket` (не ключевое слово), поэтому её нужно сначала импортировать; декоратор записывает маршрут в обработчик и возвращает саму функцию.

## Протокол

### Выполнение через DCP

| Направление | Формат |
|-------------|--------|
| Запрос | **Binary WebSocket frame** — сырые байты `.dcp` (magic `DCPK`) |
| Ответ | **JSON text** — результат выполнения |

**Сборка пакета:**

```bash
dcp create -o job.dcp --code script.dc --assets-dir ./data
```

**Отправка:** один binary frame с содержимым файла.

**Ответ:**

```json
{
  "success": true,
  "output": "asset: hello\n2 + 2 = 4\n",
  "error": null
}
```

С `--build_model` при успехе может быть поле `sqlite_db` (base64 SQLite).

В `sqlite_db` попадают только таблицы, объявленные `global`. Локальные переменные скрипта (промежуточные шаги, `src = source_table(...)`) не экспортируются — как и скаляры в `_datacode_variables`. Переназначение глобальной переменной (`orders = orders[...]`) экспортирует её последнее значение.

```dc
global orders = table([[1, 10]], ["id", "amount"])   # в sqlite_db
tmp = orders["amount" > 5]                            # не экспортируется
```

### Режим проверки FK (`__config__`)

В DCP можно добавить секцию **`__config__`** (`SectionType.CONFIG = 5`) с JSON `{"fk_check":"warn"}`. Флаг сервера не меняется: `datacode --websocket --build_model` без этой секции — **`strict`**.

```python
from datacode_dcp import DCPEncoder

DCPEncoder().code(script).fk_check("warn").write(buf)
```

| режим | FK в DDL | сироты | экспорт |
|-------|----------|--------|---------|
| `strict` (по умолчанию) | все `relate` | нет | fail |
| `warn` | только выполняемые | да, без сломанного FK | ok + `warning` |
| `skip` | все `relate` | да | ok, БД с нарушениями |

Невалидное значение `fk_check` — ошибка decode пакета. При `warn` / `skip` в JSON-ответе может быть поле `warning` (`success: true`, `sqlite_db` заполнен).

### SQL после сборки модели (секция `__sql__`)

В DCP можно добавить секцию **`__sql__`** (`SectionType.SQL = 7`) с UTF-8 SQL-скриптом. Сервер выполняет его **после** экспорта глобальных таблиц в SQLite, в одной транзакции, **только с флагом `--build_model`**.

```python
from datacode_dcp import DCPEncoder

DCPEncoder().code("""
global t = table([[1, "a"]], ["id", "name"])
""").sql("CREATE VIEW v_names AS SELECT name FROM t;").write(buf)
```

| Исход | `success` | `error` | `sqlite_db` |
|-------|-----------|---------|-------------|
| Код + экспорт + SQL OK | `true` | `null` | БД **с** SQL |
| Код OK, SQL упал | `false` | `"SQL error: ..."` | БД **без** SQL |
| SQL без `--build_model` | `false` | `"SQL section requires --build_model"` | `null` |

Пример: [`examples/ru/07-websocket/python/test_dcp_sql.py`](../../../../examples/ru/07-websocket/python/test_dcp_sql.py).

### Мягкий SQL к таблицам (`sql_table` / `table_insert`)

Вставки после экспорта `--build_model`. Ошибки (нет таблицы, несовпадение колонок) — **пропуск + warning в консоль**, пакет не падает.

```python
DCPEncoder().code("""
global t = table([[1, "a"]], ["id", "name"])
""").table_insert("t", {"id": 2, "name": "b"}).write(buf)
```

Секция `__sql_table__` (type=8). Применяется **до** жёсткого `__sql__`.

Пакет должен содержать секцию `CODE` (`__code__`). ASSET-секции монтируются в in-memory VFS. Секции `ARROW_TABLE` доступны через встроенный модуль **`dcp`** (см. ниже).

### Модуль `dcp` (API текущей DCP-сессии)

Пока на WebSocket выполняется DCP-пакет, код может импортировать `dcp` для **безопасного** доступа к данным пакета — без путей сервера, host/port и учётных данных. Тот же модуль доступен в любой активной DCP-сессии.

```dc
from dcp import source_table, tables, assets, content_assets, package_info

print(tables())
print(content_assets())  # SHA-256 id content-addressed assets
global orders = source_table("orders", ["id", "date", "value"])
global renamed = source_table("orders", {"id": null, "value": "amount"})
```

| Функция | Описание |
|---------|----------|
| `tables()` | Имена секций ARROW_TABLE |
| `has_table(name)` | Есть ли таблица |
| `source_table(name, columns?)` | Загрузить таблицу; проверяет ссылки `asset://` |
| `assets()` | Логические пути path-based ASSET (VFS) |
| `has_asset(name)` | Есть ли path asset |
| `content_assets()` | SHA-256 id content-addressed assets (`assets/{id}`) |
| `has_content_asset(id)` | Есть ли content asset |
| `content_asset(id)` | `Image` для image kind/mime, иначе `ByteBuffer` |
| `metadata()` | Пользовательские metadata (строки) |
| `metadata_get(key)` | Одно значение или `null` |
| `package_info()` | Сводка (включая `content_asset_count`) |

**Фильтр колонок `source_table`** (строже, чем `read(..., header=...)`):

- без аргумента / `null` — все колонки
- массив строк — только перечисленные, порядок как в массиве; **ошибка**, если колонки нет
- объект — только ключи; строка переименовывает, `null` оставляет имя; **ошибка**, если ключ отсутствует в таблице

**Типы колонок Arrow `Utf8`.** Тип выводится по всей колонке. Колонка становится числовой (или датой), только если **каждое** непустое значение — каноничное число (или дата); пустые ячейки такой колонки — `null`. Иначе вся колонка остаётся строками. Каноничным не считается число с ведущим нулём (`007`, `001.20`), со знаком `+` (`+79161234567`) и целое больше 2^53 — такие значения (коды, телефоны, индексы, длинные id) не теряют символов ни в VM, ни при экспорте в SQLite (колонка `TEXT`). Чтобы гарантированно получить числа, отправляйте колонки Arrow `Int64` / `Float64`.

**Content-addressed assets:** в ячейках таблиц — UTF-8 `asset://{sha256}`; байты в секциях `ASSET` с именем `assets/{sha256}` (дедуп по хешу). Path-based VFS assets для `read(path(...))` остаются отдельно. При `--build_model` content assets пишутся в SQLite-таблицу `__assets`; бизнес-колонки сохраняют текст `asset://`.

Вне активной DCP-сессии: `dcp: no active DCP session`.

Пример: [`examples/ru/07-websocket/dc/dcp_source_table.dc`](../../../../examples/ru/07-websocket/dc/dcp_source_table.dc).

### SMB (JSON text)

```json
{
  "type": "smb_connect",
  "ip": "192.168.1.100",
  "login": "username",
  "password": "password",
  "domain": "WORKGROUP",
  "share_name": "share_name"
}
```

После подключения отправляйте DCP с кодом, использующим `lib://share_name/path`.

## Пример клиента (Python)

```python
import asyncio, io, json, websockets
from datacode_dcp import DCPEncoder

async def run():
    buf = io.BytesIO()
    DCPEncoder().code("print('Hello from DCP')").write(buf)
    async with websockets.connect("ws://127.0.0.1:8899") as ws:
        await ws.send(buf.getvalue())
        print(json.loads(await ws.recv())["output"])

asyncio.run(run())
```

Полный пример: [`examples/ru/07-websocket/python/test_dcp_run.py`](../../../../examples/ru/07-websocket/python/test_dcp_run.py)

## Безопасность

⚠️ Аутентификация не реализована. Не используйте на публичных сетях без дополнительной защиты.

---

**См. также:**
- [Примеры WebSocket](../../../../examples/ru/07-websocket/)
- [DCP-python README](../../../../DCP-python/README.md)
