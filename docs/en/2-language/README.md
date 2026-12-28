# 2 — DataCode Language

**What code means**: types, built-in functions, modules, semantics.

> Canonical user reference. Map: [docs/en/README.md](../README.md).

## Contents

### Types and values

| Section | Document |
|---------|----------|
| Overview (readable articles) | [data-types/](./data-types/README.md) |
| Full technical reference | [type-reference.md](./type-reference.md) |
| Scoping and closures | [scoping-and-closures.md](./scoping-and-closures.md) |

### Language API

| Section | Document |
|---------|----------|
| Built-in functions | [functions/](./functions/README.md) |
| Tables | [tables/creation-and-operations.md](./tables/creation-and-operations.md) |
| JOIN | [tables/join.md](./tables/join.md) |
| Class special methods (`@add`, …) | [special-methods.md](./special-methods.md) |

### Built-in modules

| Module | Document |
|--------|----------|
| `plot` | [modules/plot/](./modules/plot/README.md) |
| `uuid` | [modules/uuid/](./modules/uuid/README.md) |
| `settings_env` | [modules/settings_env/](./modules/settings_env/README.md) |
| `system` | [modules/system/](./modules/system/README.md) |
| `database_engine` | [modules/database/](./modules/database/README.md) |
| `heapq` | [modules/heapq/](./modules/heapq/README.md) |
| `crypto` | [modules/crypto/](./modules/crypto/README.md) |
| `net` | [modules/net/](./modules/net/README.md) |
| `dcp` | [modules/dcp/](./modules/dcp/README.md) |
| `websocket` | [services/websocket-server.md](./services/websocket-server.md) |

### Services

| Section | Document |
|---------|----------|
| WebSocket server | [services/websocket-server.md](./services/websocket-server.md) |

## Syntax vs semantics

- **How to write** → [0 — Syntax](../0-syntax/README.md)
- **What it means** → this section
- **Try it** → [1 — Examples](../1-examples/README.md)
- **How it works inside** → [200 — Developers](../200-developers/README.md)

## Quick lookup

| Question | Where |
|----------|-------|
| What type is this value? | [typeof and isinstance](./data-types/typeof-and-isinstance.md) |
| How do I read user input? | [`input()`](./functions/utilities.md#inputprompt) |
| How do I work with strings? | [string](./data-types/string.md) |
| How do I filter a table? | [tables](./tables/creation-and-operations.md) |
| How do I import a module? | [0-syntax/modules-and-imports](../0-syntax/11-modules-and-imports.md) |
