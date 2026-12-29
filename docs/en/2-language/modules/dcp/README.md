# `dcp` Module

The built-in `dcp` module gives **safe** access to the current DCP session: Arrow tables, assets, metadata and package summary. Server paths, host/port and credentials are never exposed.

```dc
from dcp import source_table, tables, package_info, content_assets

print(tables())          # ["orders", ...]
print(content_assets())  # SHA-256 ids of content-addressed assets
print(package_info())

global orders = source_table("orders")
global subset = source_table("orders", ["id", "date", "value"])
global renamed = source_table("orders", {"id": null, "value": "amount"})
```

## Functions

| Function | Description |
|----------|-------------|
| `tables()` | Array of `ARROW_TABLE` section names |
| `has_table(name)` | Whether a table section exists |
| `source_table(name, columns?)` | Load a table by section name into a table value; validates `asset://` refs |
| `assets()` | Logical path-based ASSET paths (VFS; no absolute server paths) |
| `has_asset(name)` | Whether a path asset exists |
| `content_assets()` | SHA-256 ids of content-addressed assets (`assets/{id}` sections) |
| `has_content_asset(id)` | Whether a content asset id exists |
| `content_asset(id)` | `Image` when kind/mime is image, otherwise `ByteBuffer` |
| `metadata()` | Custom DCP metadata as an object (string values) |
| `metadata_get(key)` | A single metadata value or `null` |
| `package_info()` | Safe package summary (including `content_asset_count`) |

## Column filter for `source_table(name, columns)`

- `columns` omitted or `null` — all columns;
- array of strings — select columns in array order; **error** if a name is missing;
- object — select only listed keys; string value renames, `null` keeps the name; **error** if a key is missing.

## Types of Arrow `Utf8` columns

The type is inferred for the whole column. A column becomes numeric (or a date) only if **every** non-empty value is a canonical number (or date); empty cells in such a column become `null`. Otherwise the whole column stays text. Numbers with a leading zero (`007`, `001.20`), an explicit `+` (`+79161234567`) or integers beyond 2^53 are not canonical, so codes, phone numbers, ZIP codes and long ids keep every character in the VM and in the SQLite export (`TEXT` column). Send Arrow `Int64` / `Float64` columns to get numbers unconditionally.

## Content-addressed assets

Table cells may store UTF-8 refs `asset://{sha256}`. Bytes live in `ASSET` sections named `assets/{sha256}` (deduped by hash). Path-based VFS assets (for `read(path(...))`) remain separate. With `--build_model`, content assets are written to SQLite table `__assets` (`id`, `kind`, `mime_type`, `filename`, `size`, `data`).

## Errors and session

Outside an active DCP session (for example, in a regular script run), module calls fail with `dcp: no active DCP session`.

Example: [`examples/en/07-websocket/dc/dcp_source_table.dc`](../../../../../examples/en/07-websocket/dc/dcp_source_table.dc).

See also: [WebSocket server](../../services/websocket-server.md).
