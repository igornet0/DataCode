# Built-in Modules

Documentation for modules shipped with DataCode.

| Module | Description |
|--------|-------------|
| [plot](./plot/README.md) | Charts, images, windows |
| [uuid](./uuid/README.md) | UUID generation |
| [settings_env](./settings_env/README.md) | Environment variables from `.env` |
| [system](./system/README.md) | OS, runtime, sandbox |
| [database](./database/README.md) | `database_engine`, SQL, SQLite |
| [heapq](./heapq/README.md) | Min-heap (priority queue) |
| [pathfind](./pathfind/README.md) | Native grid A* (production SLA) |
| [grid](./grid/README.md) | Flat buffers + `grid.astar` for DC A* |
| [crypto](./crypto/README.md) | Argon2id, bcrypt, `secure_compare` |
| [net](./net/README.md) | HTTP client, web framework (`net.api`: `App`, `Router`, `@router.get`/`@router.post`, `include_router`), validation (`net.schema`), errors (`net.error`), HTML/JSON→table |
| [debug](./debug/README.md) | `debug.operators()` — VM operator table |
| [dcp](./dcp/README.md) | `source_table`, `tables`, `package_info`, `assets`, `metadata` and other current DCP session helpers |
| `websocket` | `configure`, `disable_builtin`, `enable_builtin`, `ws_route(type)` — WebSocket server app script |

## Runtime registry and CLI introspection

The runtime keeps a single **module registry** (`data_code::vm::module_registry::ModuleRegistry`) of modules that were **actually registered** in a VM. The CLI never keeps its own module list — `--info`, `--list-modules` and `--module-info` render that registry.

Discovery has three stages:

1. **Build-time** — the static table `BUILTIN_MODULE_NAMES` (plus the optional `FEATURE_GATED_MODULES` table, filtered by `CARGO_FEATURE_*` of the running build) lists the built-in modules exactly once (`src/vm/modules.rs`). No other place lists module names.
2. **Runtime registration** — `Vm::register_all_builtin_modules` registers built-ins and the optional external `web` module (`attach_optional_web_module`, only when the `dataweb` library actually loads); `ensure_module_loaded` / the import handler records built-ins loaded lazily; native libraries loaded via the ABI loader (`.dcmodule`, `lib<name>.*`, DPM packages, `--lib`) are recorded with `ModuleSource::Native`. Duplicate registrations are rejected (`DuplicateModuleError`).
3. **Introspection** — `ModuleRegistry` → text or JSON (`--json`), deterministic order (sorted by name).

### Commands

```bash
datacode --info                  # runtime name/version/ABI + registered count and modules
datacode --info --json
datacode --list-modules          # one module name per line
datacode --list-modules --json   # { "count": N, "modules": [ ModuleMetadata... ] }
datacode --module-info <name>    # Name/Version/Description/Category/Source/Exports
datacode --module-info <name> --json
```

- `--module-info` for a module that is not registered prints `Error: Module '<name>' is not registered.` to stderr and exits with code `1`.
- Human `--list-modules` / `--info` on an empty registry print `No modules registered.`.
- Optional flags for the introspection commands: `--lib <path>` (probe that library, e.g. a test build) and `--base-dir <dir>` (look for `<name>.dcmodule`, `lib<name>.*`, `env/packages/<name>/` and DPM packages there). `--info`/`--list-modules` also probe direct `<name>.dcmodule` / `lib<name>.*` candidates and DPM package directories in the base dir (bounded); `--module-info <name>` probes only the requested module (plus `--lib`).
- Flags keep the old meaning: with a `.dc` script path, the arguments after the path (including `--json`, `--info`) are still mapped to `fn __main__` parameters / positional script args. An introspection flag **before** a `.dc` path is rejected with an error.

### Module metadata

Each module is described by `ModuleMetadata`:

| Field | Meaning |
|-------|---------|
| `name` | Module name (import name) |
| `version` | Module version string (built-ins: runtime package version) |
| `description` | Human-readable description |
| `category` | Category (`runtime`, `data`, `network`, `test`, …) |
| `source` | `builtin` / `extension` / `native` (JSON lowercase) |
| `exports` | Sorted `[{ "name", "kind" }]`, `kind` ∈ `function`, `class`, `method`, `global`, `namespace`, `value` |

Built-in metadata comes from `vm::modules::builtin_module_metadata`. Native/extension metadata comes from the library itself: an **ABI 1.17+** descriptor points to `AbiModuleMetadata { description, version, category }` (see the SDK: `ModuleBuilder::description/version/category`, `datacode_sdk::ModuleMetadata`). Older modules (or descriptors without metadata) get fallbacks: `description = "Native module"`, `version = <runtime version>`, `category = "native"`; for `.dcmodule` archives the optional `description`/`category` manifest fields are used when the descriptor has no ABI 1.17 metadata. Internal runtime exports (`__*`) and plugin-hook exports are not listed as public module exports. The optional `web` extension is reported with source `extension` only when the external `dataweb` plugin is installed and loaded; otherwise it is absent.

### How a third-party module supplies metadata

`ModuleBuilder` (Rust SDK):

```rust
ModuleBuilder::new("my_module", 1, 17)
    .description("My module")
    .version("0.3.0")
    .category("math")
    .function("increment", dc_trampoline_args!(increment))
    .build()
```

or `ModuleBuilder::metadata(datacode_sdk::ModuleMetadata { description, version, category })`. In C, set `.metadata` of `DatacodeAbiModuleDescriptor` to a static `DatacodeAbiModuleMetadata` and declare `abi_version.minor = 17`. `define_module!` / `define_module_entry!` macros emit `metadata: null()`, so modules built with the flat macros simply use the defaults unless the descriptor is built manually.

### `.dcmodule` manifest

Besides the required fields, `manifest.json` accepts optional `description` and `category` strings (additive; older manifests remain valid). They are used only when the native descriptor does not carry ABI 1.17 metadata. The module is still registered under the **declared descriptor name** — the archive name does not create a second module entry.

---

### Optional external modules

These are **not** built into DataCode and must be installed separately:

| Module | Description |
|--------|-------------|
| [web](./web/README.md) | `web.browser` — browser automation via [DataWeb](https://github.com/igornet0/DataWeb) |

### Installable packages (DPM)

| Module | Description |
|--------|-------------|
| [ml](./ml-module.md) | Machine learning — `dpm add ml`, [ML-Datacode-lib](https://github.com/igornet0/ML-Datacode-lib) |

Imports and package layout: [0-syntax/11-modules-and-imports](../../0-syntax/11-modules-and-imports.md).

Module loading implementation: [200-developers/module_import_system.md](../../200-developers/module_import_system.md).
