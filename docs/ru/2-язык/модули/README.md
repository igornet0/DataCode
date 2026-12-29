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
| [net](./net/README.md) | HTTP-клиент, веб-фреймворк (`net.api`: `App`, `Router`, `@router.get`/`@router.post`, `include_router`), валидация (`net.schema`), ошибки (`net.error`), HTML/JSON→таблица |
| [debug](./debug/README.md) | `debug.operators()` — таблица операторов VM |
| [dcp](./dcp/README.md) | `source_table`, `tables`, `package_info`, `assets`, `metadata` и другие функции доступа к текущей DCP-сессии |
| `websocket` | `configure`, `disable_builtin`, `enable_builtin`, `ws_route(type)` — скрипт приложения WebSocket-сервера |

## Реестр модулей и интроспекция в CLI

Рантайм ведёт единый **реестр модулей** (`data_code::vm::module_registry::ModuleRegistry`) — модулей, которые **фактически зарегистрированы** в VM. CLI не хранит собственный список модулей: `--info`, `--list-modules` и `--module-info` выводят именно этот реестр.

Обнаружение модулей состоит из трёх этапов:

1. **Сборка** — статическая таблица `BUILTIN_MODULE_NAMES` (плюс необязательная таблица `FEATURE_GATED_MODULES`, фильтруемая по `CARGO_FEATURE_*` текущей сборки) перечисляет встроенные модули ровно один раз (`src/vm/modules.rs`). В других местах имена модулей не перечисляются.
2. **Регистрация в рантайме** — `Vm::register_all_builtin_modules` регистрирует встроенные модули и опциональный внешний `web` (`attach_optional_web_module`, только если библиотека `dataweb` реально загрузилась); `ensure_module_loaded` / обработчик импорта записывают лениво подгруженные встроенные модули; нативные библиотеки, загруженные ABI-загрузчиком (`.dcmodule`, `lib<name>.*`, DPM-пакеты, `--lib`), записываются с `ModuleSource::Native`. Повторная регистрация с тем же именем отклоняется (`DuplicateModuleError`).
3. **Интроспекция** — `ModuleRegistry` → текст или JSON (`--json`), детерминированный порядок (сортировка по имени).

### Команды

```bash
datacode --info                  # имя/версия/ABI рантайма + число и список зарегистрированных модулей
datacode --info --json
datacode --list-modules          # по одному имени модуля на строку
datacode --list-modules --json   # { "count": N, "modules": [ ModuleMetadata... ] }
datacode --module-info <name>    # Name/Version/Description/Category/Source/Exports
datacode --module-info <name> --json
```

- `--module-info` для незарегистрированного модуля выводит в stderr `Error: Module '<name>' is not registered.` и завершается с кодом `1`.
- `--list-modules` / `--info` в человекочитаемом режиме при пустом реестре выводят `No modules registered.`.
- Необязательные флаги команд интроспекции: `--lib <path>` (проверить указанную библиотеку, например тестовую сборку) и `--base-dir <dir>` (искать `<name>.dcmodule`, `lib<name>.*`, `env/packages/<name>/` и DPM-пакеты там). `--info`/`--list-modules` дополнительно проверяют прямые кандидаты `<name>.dcmodule` / `lib<name>.*` и каталоги DPM-пакетов в базовом каталоге (с ограничением); `--module-info <name>` проверяет только запрошенный модуль (плюс `--lib`).
- Старое поведение флагов сохранено: при вызове скрипта `.dc` аргументы после пути (включая `--json`, `--info`) по-прежнему сопоставляются параметрам `fn __main__` / позиционным аргументам скрипта. Флаг интроспекции **до** пути `.dc` — ошибка.

### Метаданные модуля

Каждый модуль описывается структурой `ModuleMetadata`:

| Поле | Значение |
|------|----------|
| `name` | Имя модуля (имя импорта) |
| `version` | Версия модуля (у встроенных — версия пакета рантайма) |
| `description` | Человекочитаемое описание |
| `category` | Категория (`runtime`, `data`, `network`, `test`, …) |
| `source` | `builtin` / `extension` / `native` (в JSON в нижнем регистре) |
| `exports` | Отсортированный `[{ "name", "kind" }]`, `kind` ∈ `function`, `class`, `method`, `global`, `namespace`, `value` |

Метаданные встроенных модулей берутся из `vm::modules::builtin_module_metadata`. Метаданные нативных/внешних модулей задаёт сама библиотека: дескриптор **ABI 1.17+** ссылается на `AbiModuleMetadata { description, version, category }` (в SDK: `ModuleBuilder::description/version/category`, `datacode_sdk::ModuleMetadata`). Более старые модули (или дескрипторы без метаданных) получают значения по умолчанию: `description = "Native module"`, `version = <версия рантайма>`, `category = "native"`; для архивов `.dcmodule` при отсутствии метаданных ABI 1.17 используются необязательные поля `description`/`category` манифеста. Внутренние служебные экспорты (`__*`) и экспорты plugin-хуков в публичный список экспортов не попадают. Опциональный внешний `web` показывается с источником `extension` только когда внешний плагин `dataweb` установлен и загружен; иначе его нет в реестре.

### Как сторонний модуль сообщает метаданные

`ModuleBuilder` (Rust SDK):

```rust
ModuleBuilder::new("my_module", 1, 17)
    .description("My module")
    .version("0.3.0")
    .category("math")
    .function("increment", dc_trampoline_args!(increment))
    .build()
```

или `ModuleBuilder::metadata(datacode_sdk::ModuleMetadata { description, version, category })`. В C задайте `.metadata` у `DatacodeAbiModuleDescriptor` указателем на статическую `DatacodeAbiModuleMetadata` и объявите `abi_version.minor = 17`. Макросы `define_module!` / `define_module_entry!` выставляют `metadata: null()`, поэтому модули на плоских макросах просто получают значения по умолчанию, если дескриптор не собран вручную.

### Манифест `.dcmodule`

Помимо обязательных полей, `manifest.json` принимает необязательные строки `description` и `category` (аддитивно; старые манифесты остаются валидными). Они используются только если нативный дескриптор не несёт метаданных ABI 1.17. Модуль всё равно регистрируется под **именем из дескриптора** — имя архива не создаёт вторую запись в реестре.

---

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
