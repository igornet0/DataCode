// Infrastructure layer: CLI, REPL, GUI, HTTP/WebSocket servers.
// VM does not depend on this module; binaries (main, datacode-server) use it.

pub mod archive;
pub mod async_bridge;
pub mod cli;
pub mod datasource;
pub mod file_io;
pub mod gui;
pub mod http_server;
pub mod repl;
pub mod runtime_state;
pub mod self_update;
pub mod sqlite_export;
pub mod task_manager;
pub mod websocket;
pub mod window_events;
pub mod ws_route_decorator;

// Re-export public API for binaries
pub use cli::{
    extract_param_args, parse_args, print_help, print_version, version, CliArgs,
    FileExecutionConfig, HttpServerConfig, IntrospectionCommand, IntrospectionConfig,
    WebSocketConfig,
};
pub use gui::run_with_event_loop;
pub use http_server::start_http_server;
pub use repl::run_repl;
pub use websocket::start_websocket_server;
