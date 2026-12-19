# Встроенные модули

Документация по модулям, поставляемым с DataCode.

| Модуль | Описание |
|--------|----------|
| [plot](./plot/README.md) | Графики, изображения, окна |
| [uuid](./uuid/README.md) | Генерация UUID |
| [settings_env](./settings_env/README.md) | Переменные окружения из `.env` |
| [system](./system/README.md) | ОС, рантайм, sandbox |
| [database](./database/README.md) | `database_engine`, SQL, SQLite |
| [heapq](./heapq/README.md) | Min-куча (очередь с приоритетом) |
| [pathfind](./pathfind/README.md) | Native A* на сетке (production SLA) |
| [grid](./grid/README.md) | Плоские буферы + `grid.astar` для DC A* |
| [crypto](./crypto/README.md) | Argon2id, bcrypt, `secure_compare` |
| [net](./net/README.md) | HTTP-клиент, веб-фреймворк (`net.api`), валидация (`net.schema`), ошибки (`net.error`), HTML/JSON→таблица |
| [debug](./debug/README.md) | `debug.operators()` — таблица операторов VM |
| `datacode_server` | `route(method, path)` — декоратор HTTP-маршрута для `datacode-server` / `--http` |
| `websocket` | `configure`, `disable_builtin`, `enable_builtin`, `ws_route(type)` — скрипт приложения WebSocket-сервера |

### Опциональные внешние модули

Они **не** входят в сборку DataCode и устанавливаются отдельно:

| Модуль | Описание |
|--------|----------|
| [web](./web/README.md) | `web.browser` — автоматизация браузера через [DataWeb](https://github.com/igornet0/DataWeb) |

### Устанавливаемые пакеты (DPM)

| Модуль | Описание |
|--------|----------|
| [ml](./ml-модуль.md) | Машинное обучение — `dpm add ml`, [ML-Datacode-lib](https://github.com/igornet0/ML-Datacode-lib) |

Импорт и структура пакетов: [0-синтаксис/модули-и-импорты](../../0-синтаксис/11-модули-и-импорты.md).

Реализация загрузки модулей: [200-разработчикам/module_import_system.md](../../200-разработчикам/module_import_system.md).
