// Публичный API языка DataCode (новая архитектура Bytecode + VM)

#[cfg(feature = "allocator_jemalloc")]
#[global_allocator]
static GLOBAL: jemallocator::Jemalloc = jemallocator::Jemalloc;

pub mod abi;
pub mod abi_policy;
pub mod bytecode;
pub mod common;
pub mod compiler;
pub mod compute;
pub mod dcmodule;
pub mod dpm;
pub mod infra;
pub mod lexer;
pub mod parser;
pub mod semantic;
pub mod vm;

#[path = "lib/crypto/mod.rs"]
pub mod crypto;
#[path = "lib/database_engine/mod.rs"]
pub mod database_engine;
#[path = "lib/dcp/mod.rs"]
pub mod dcp;
#[path = "lib/grid/mod.rs"]
pub mod grid;
#[path = "lib/heapq/mod.rs"]
pub mod heapq;
#[path = "lib/net/mod.rs"]
pub mod net;
#[path = "lib/pathfind/mod.rs"]
pub mod pathfind;
#[path = "lib/plot/mod.rs"]
pub mod plot;
#[path = "lib/settings_env/mod.rs"]
pub mod settings_env;
#[path = "lib/system/mod.rs"]
pub mod system;
#[path = "lib/task/mod.rs"]
pub mod task;
#[path = "lib/uuid/mod.rs"]
pub mod uuid;
#[path = "lib/websocket/mod.rs"]
pub mod websocket;

// Infrastructure components physically live under `src/infra/`; these root
// aliases preserve the existing crate paths used by VM code and tests.
pub use infra::{archive, async_bridge, datasource, file_io, sqlite_export, ws_route_decorator};

mod run_api;

// Публичный API для запуска интерпретатора и компиляции
pub use bytecode::Chunk;
pub use common::{error::LangError, value::Value};
pub use run_api::{
    compile, extract_globals_from_vm, get_main_entry_params, get_main_entry_signature, run,
    run_debug, run_lib_file, run_with_base_path, run_with_existing_vm, run_with_options,
    run_with_vm, run_with_vm_and_path, run_with_vm_with_args, run_with_vm_with_args_and_lib,
    run_with_vm_with_main_args_and_lib, run_with_vm_with_policy, MainParam, PreloadContext,
    RunOptions,
};
pub use vm::PermissionPolicy;
pub use vm::Vm;

/// Crate-internal helpers used by VM / file import (export remapping, parse-time preload).
pub(crate) use run_api::{
    preload_native_call_registry_for_parse, preload_operator_registry_for_parse,
};
