// CLI argument parsing and structures

use std::env;
use std::path::Path;

const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Configuration for WebSocket server
#[derive(Debug, Clone)]
pub struct WebSocketConfig {
    pub host: String,
    pub port: u16,
    pub use_ve: bool,
    pub build_model: bool,
    /// Optional ws_app.dc with `@ws_route` handlers (from `websocket import ws_route`) and websocket.configure()
    pub app_file: Option<String>,
    /// When set, resolve app file path from this directory
    pub base_dir: Option<String>,
}

/// Configuration for HTTP server (datacode-server)
#[derive(Debug, Clone)]
pub struct HttpServerConfig {
    pub host: String,
    pub port: u16,
    /// Optional app entry file (e.g. app.dc) with `net.api` App/Router handlers; if None, GET / returns fixed string.
    pub app_file: Option<String>,
    /// Maximum request body size in bytes (default 1 MiB). Larger bodies → 413.
    pub body_limit: usize,
    /// Number of worker threads (default 1). Reserved for the multi-threaded worker pool.
    pub workers: usize,
    /// Per-request handler timeout in milliseconds (0 = no timeout).
    pub timeout_ms: u64,
    /// Positional arguments for `fn __main__` / `argv` in the app file.
    pub script_args: Vec<String>,
    /// Full command line (for named `--name=value` arguments of `fn __main__`).
    pub raw_args: Vec<String>,
}

impl Default for HttpServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            app_file: None,
            body_limit: 1024 * 1024,
            workers: 1,
            timeout_ms: 0,
            script_args: Vec::new(),
            raw_args: Vec::new(),
        }
    }
}

/// Configuration for file execution
#[derive(Debug, Clone)]
pub struct FileExecutionConfig {
    pub filename: String,
    /// When set, resolve relative script path and load_env base from this directory (e.g. when running via cargo from subdirectory).
    pub base_dir: Option<String>,
    pub build_model: bool,
    pub output_db: Option<String>,
    pub debug: bool,
    /// When true, run in main thread without GUI event loop (script output visible; no plot windows)
    pub no_gui: bool,
    /// Explicit execution mode override: `Some(true)` = headless, `Some(false)` = GUI,
    /// `None` = auto-detect from the environment (see [`resolve_headless`]).
    pub headless: Option<bool>,
    /// Явный путь к нативной библиотеке (`lib<name>.dylib` / `.so` / `.dll`) для тестирования; имеет приоритет над DPM и поиском по умолчанию.
    pub native_lib: Option<String>,
    pub script_args: Vec<String>, // Аргументы для передачи в скрипт (позиционные + из --имя=значение по первому параметру __main__)
    /// Полная командная строка для извлечения опций вида --X=value по имени первого параметра __main__.
    pub raw_args: Vec<String>,
}

/// Configuration for runtime introspection commands (`--info`, `--list-modules`,
/// `--module-info`). These flags inspect the modules actually registered in a
/// fresh runtime and never execute a script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IntrospectionConfig {
    pub command: IntrospectionCommand,
    /// Emit machine-readable JSON (`--json`).
    pub json: bool,
    /// Optional native library override (`--lib path/to/lib<name>.dylib`).
    pub native_lib: Option<String>,
    /// Optional directory used to resolve native modules / packages (`--base-dir`).
    pub base_dir: Option<String>,
}

/// Which introspection query to run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IntrospectionCommand {
    /// `--info`: runtime name, version, ABI version and registered modules.
    Info,
    /// `--list-modules`: list of registered modules.
    ListModules,
    /// `--module-info <name>`: metadata of one registered module.
    ModuleInfo(String),
}

/// Parsed CLI arguments
#[derive(Debug)]
pub enum CliArgs {
    Help,
    Version,
    UpdateVersion,
    WebSocket(WebSocketConfig),
    HttpServer(HttpServerConfig),
    FileExecution(FileExecutionConfig),
    /// Interactive REPL; `Option<bool>` overrides headless detection (see [`resolve_headless`]).
    Repl(Option<bool>),
    /// Runtime introspection (`--info`, `--list-modules`, `--module-info`, `--json`).
    Introspection(IntrospectionConfig),
}

/// Print help message
pub fn print_help() {
    println!("🧠 DataCode - Interactive Programming Language");
    println!();
    println!("Usage:");
    println!("  datacode                   # Start interactive REPL (default)");
    println!("  datacode main.dc           # Execute DataCode file");
    println!("  datacode main.dc --<param>=value  # fn __main__(param, ...) → --param=value adds to argv");
    println!("  datacode main.dc --build_model  # Execute and export tables to SQLite");
    println!("  datacode main.dc --build_model output.db  # Export to specific file");
    println!("  datacode main.dc --no-gui       # Run in main thread (script output visible, no plot windows)");
    println!("  datacode main.dc --headless     # Never create a GUI event loop; plot.save() still works");
    println!("  datacode main.dc --gui          # Force GUI mode even if no display is detected");
    println!("  datacode --headless             # Start REPL without a GUI event loop");
    println!("  datacode --base-dir <dir> main.dc  # Resolve script and .env paths from <dir> (see Path resolution below)");
    println!("  datacode script.dc --lib path/to/libml.dylib  # Load native module from this dylib (testing; overrides DPM search)");
    println!(
        "  datacode --info            # Show runtime info and registered modules (--json for JSON)"
    );
    println!(
        "  datacode --list-modules    # List modules registered in the runtime (--json for JSON)"
    );
    println!("  datacode --module-info <name>  # Show metadata of one registered module (--json for JSON)");
    println!("  datacode --websocket       # Start WebSocket server for remote code execution");
    println!("  datacode --http            # Start HTTP server (or use datacode-server binary)");
    println!("  datacode --help            # Show this help");
    println!("  datacode --update-version  # Проверить релиз на GitHub и обновить бинарники в каталоге datacode");
    println!();
    println!("File Execution:");
    println!("  • Create files with .dc extension");
    println!("  • Execute: datacode filename.dc  [arg1 arg2 ...]  [--<name>=value] [--debug]");
    println!("  • argv = values from --<first __main__ param>=value (e.g. fn __main__(env, ...) → --env=prod) + positional");
    println!();
    println!("Path resolution (--base-dir):");
    println!("  • Relative script path (e.g. src/main.dc) is resolved from current working directory (CWD).");
    println!(
        "  • When running from repo root or IDE, CWD may be the project root — then load_env reads"
    );
    println!("    settings from that tree (e.g. project_root/src/settings/dev.env), not from the script dir.");
    println!(
        "  • Use --base-dir <dir> to fix: datacode --base-dir sandbox/config_test src/main.dc"
    );
    println!(
        "  • Or run from the script directory: cd sandbox/config_test && cargo run -- src/main.dc"
    );
    println!("  • Use --debug to print CWD, script path and resolved .env path to stderr.");
    println!();
    println!("SQLite Export (--build_model):");
    println!("  • Exports all tables from global variables to SQLite database");
    println!("  • Automatically detects foreign key relationships");
    println!("  • Creates metadata table _datacode_variables with all variable info");
    println!("  • Default output: <script_name>.db");
    println!("  • Custom output: --build_model output.db");
    println!("  • Environment variable: DATACODE_SQLITE_OUTPUT=path.db");
    println!();
    println!("Runtime Introspection:");
    println!("  • datacode --info [--json]                  # runtime name/version/ABI + registered modules");
    println!("  • datacode --list-modules [--json]          # modules actually registered in the runtime");
    println!("  • datacode --module-info <name> [--json]    # metadata of one registered module");
    println!("  • Modules come from the runtime registry: built-ins, enabled build features, and");
    println!(
        "    native/extension libraries loaded by the ABI loader (e.g. with --lib). Libraries"
    );
    println!("    that are only present in source but not registered are not listed.");
    println!(
        "  • Unknown module: datacode --module-info <name> prints an error and exits with code 1."
    );
    println!();
    println!("WebSocket Server:");
    println!("  • Start server: datacode --websocket");
    println!("  • With app script: datacode ws_app.dc --websocket --host 0.0.0.0 --port 8899");
    println!("  • Or: datacode --websocket ws_app.dc --build_model");
    println!("  • Default address: ws://127.0.0.1:8080");
    println!("  • Custom host/port: datacode --websocket --host 0.0.0.0 --port 8899");
    println!("  • Or use env var: DATACODE_WS_ADDRESS=0.0.0.0:3000 datacode --websocket");
    println!(
        "  • --use-ve: kept for CLI compatibility (in-memory DCP VFS is always used on WebSocket)"
    );
    println!("  • App script (ws_app.dc): @ws_route(\"type\") handlers (from websocket import ws_route), websocket.configure()");
    println!("    - DCP assets are read from in-memory VFS (no temp_sessions folder)");
    println!("    - getcwd() returns empty string");
    println!("    - Local save()/write is blocked in DCP WebSocket sessions; configure({{\"allow_write\": true}}) gives each connection a session folder (./…, quota write_quota_mb)");
    println!("    - execute_policy is \"restricted\" by default; opt in with configure({{\"execute_policy\": \"allow_all\"}})");
    println!("    - Host details (home, temp, user, host, env, IP) are hidden from client code");
    println!("  • Send binary WebSocket frame with raw .dcp package bytes (magic DCPK)");
    println!("  • Receive JSON: {{\"success\": true, \"output\": \"...\", \"error\": null}}");
    println!("  • SMB control still uses JSON text: smb_connect, smb_list_files, smb_read_file");
    println!();
    println!("HTTP Server (datacode-server):");
    println!("  • Start: datacode --http  or  datacode-server");
    println!("  • Default: http://127.0.0.1:8080");
    println!("  • Custom: datacode-server --host 0.0.0.0 --port 3000");
    println!("  • GET / returns \"Hello from DataCode\" (Stage 1)");
    println!();
    println!("Features:");
    println!("  • Interactive REPL with multiline support");
    println!("  • User-defined functions with local scope");
    println!("  • Arithmetic and logical operations");
    println!("  • File system operations");
    println!("  • For loops and control structures");
    println!("  • Improved error messages with line numbers");
    println!("  • Path manipulation");
    println!("  • Functional programming methods (map, filter, reduce)");
    println!("  • WebSocket server for remote code execution");
    println!();
    println!("Example DataCode file (example.dc):");
    println!("  # Simple DataCode program");
    println!("  fn greet(name) {{");
    println!("      return 'Hello, ' + name + '!'");
    println!("  }}");
    println!("  ");
    println!("  global message = greet('DataCode')");
    println!("  print(message)");
    println!();
    println!("Run with: datacode example.dc");
    println!("Debug run: datacode example.dc --debug");
}

/// Print version
pub fn print_version() {
    println!("DataCode v{}", VERSION);
}

/// Собирает значения опций вида --param_name и --param_name=value из полного argv.
/// Используется для передачи в скрипт по имени первого параметра fn __main__(param_name, ...).
pub fn extract_param_args(args: &[String], param_name: &str) -> Vec<String> {
    let mut out = Vec::new();
    let prefix_eq = format!("--{}=", param_name);
    let flag = format!("--{}", param_name);
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        if arg == &flag {
            if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                out.push(args[i + 1].clone());
                i += 2;
            } else {
                i += 1;
            }
        } else if arg.starts_with(&prefix_eq) {
            let value = arg.strip_prefix(&prefix_eq).unwrap_or("").to_string();
            out.push(value);
            i += 1;
        } else {
            i += 1;
        }
    }
    out
}

/// Параметр `fn __main__` для сопоставления CLI-аргументов.
pub struct MainArgSpec<'a> {
    pub name: &'a str,
    /// Параметр типа `bool`: `--name` без значения → `true`, `--no-name` → `false`.
    pub is_bool: bool,
}

/// Сопоставляет аргументы командной строки параметрам `fn __main__`.
/// Именованные (`--name=value`, `--name value`, `--flag`, `--no-flag`) имеют приоритет;
/// позиционные заполняют оставшиеся параметры по порядку. `None` — аргумент не передан
/// (будет использовано значение по умолчанию). Хвостовые `None` отбрасываются.
pub fn map_main_args(
    raw_args: &[String],
    script_args: &[String],
    params: &[MainArgSpec],
) -> Vec<Option<String>> {
    let find = |key: &str| {
        params
            .iter()
            .position(|p| p.name == key || p.name.replace('_', "-") == key)
    };
    let mut named: Vec<Option<String>> = vec![None; params.len()];
    let mut consumed_values: Vec<&String> = Vec::new();
    let mut i = 0;
    while i < raw_args.len() {
        let Some(opt) = raw_args[i].strip_prefix("--") else {
            i += 1;
            continue;
        };
        if let Some((key, value)) = opt.split_once('=') {
            if let Some(idx) = find(key) {
                named[idx] = Some(value.to_string());
            }
        } else if let Some(idx) = find(opt) {
            if params[idx].is_bool {
                named[idx] = Some("true".to_string());
            } else if let Some(next) = raw_args.get(i + 1).filter(|n| !n.starts_with('-')) {
                named[idx] = Some(next.clone());
                consumed_values.push(next);
                i += 1;
            }
        } else if let Some(idx) = opt
            .strip_prefix("no-")
            .and_then(|k| find(k))
            .filter(|&idx| params[idx].is_bool)
        {
            named[idx] = Some("false".to_string());
        }
        i += 1;
    }

    // Значения, забранные `--name value`, не должны попасть в позиционные.
    let mut positional: Vec<&String> = script_args.iter().collect();
    for v in consumed_values {
        if let Some(pos) = positional.iter().position(|p| *p == v) {
            positional.remove(pos);
        }
    }
    let mut positional = positional.into_iter();
    let mut out: Vec<Option<String>> = named
        .into_iter()
        .map(|v| v.or_else(|| positional.next().cloned()))
        .collect();
    // Лишние позиционные (больше, чем параметров) остаются доступны через argv.
    out.extend(positional.cloned().map(Some));
    while matches!(out.last(), Some(None)) {
        out.pop();
    }
    out
}

/// Resolves CLI arguments against the `fn __main__` signature of `source`.
/// Missing arguments become `None` so the VM can keep declared defaults.
pub fn resolve_main_args(
    source: &str,
    raw_args: &[String],
    script_args: &[String],
) -> Vec<Option<String>> {
    if let Some(params) = crate::get_main_entry_signature(source) {
        let specs: Vec<MainArgSpec> = params
            .iter()
            .map(|p| MainArgSpec {
                name: &p.name,
                is_bool: p.is_bool(),
            })
            .collect();
        map_main_args(raw_args, script_args, &specs)
    } else {
        script_args.iter().cloned().map(Some).collect()
    }
}

/// Parse --build_model, --debug, --no-gui/--headless/--gui, --base-dir, --lib and script args from a slice.
/// skip_script_arg_index: if Some(i), args[i] is the .dc filename and is not added to script_args.
fn parse_file_execution_flags(
    args: &[String],
    skip_script_arg_index: Option<usize>,
) -> Result<
    (
        bool,
        Option<String>,
        bool,
        bool,
        Option<bool>,
        Option<String>,
        Option<String>,
        Vec<String>,
    ),
    String,
> {
    let mut build_model = false;
    let mut output_db: Option<String> = None;
    let mut debug = false;
    let mut no_gui = false;
    let mut headless: Option<bool> = None;
    let mut base_dir: Option<String> = None;
    let mut native_lib: Option<String> = None;
    let mut script_args = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--build_model" | "--build-model" => {
                build_model = true;
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    output_db = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    i += 1;
                }
            }
            "--debug" => {
                debug = true;
                i += 1;
            }
            "--no-gui" => {
                no_gui = true;
                headless = Some(true);
                i += 1;
            }
            "--headless" => {
                headless = Some(true);
                i += 1;
            }
            "--gui" => {
                headless = Some(false);
                i += 1;
            }
            "--base-dir" | "--base_dir" => {
                if i + 1 < args.len() {
                    base_dir = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    return Err(
                        "Ошибка: --base-dir требует значение (путь к директории)".to_string()
                    );
                }
            }
            "--lib" => {
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    native_lib = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    return Err(
                        "Ошибка: --lib требует путь к нативной библиотеке (например libml.dylib)"
                            .to_string(),
                    );
                }
            }
            arg => {
                if !arg.starts_with('-') {
                    if Some(i) != skip_script_arg_index {
                        script_args.push(arg.to_string());
                    }
                }
                i += 1;
            }
        }
    }
    Ok((
        build_model,
        output_db,
        debug,
        no_gui,
        headless,
        base_dir,
        native_lib,
        script_args,
    ))
}

/// True when a display server is reachable for `winit` on this platform.
///
/// On Linux, `winit` requires `DISPLAY` (X11) or `WAYLAND_DISPLAY` (Wayland).
/// macOS and Windows always have a window server available.
pub fn display_available() -> bool {
    display_available_with(
        env::var_os("DISPLAY").as_deref(),
        env::var_os("WAYLAND_DISPLAY").as_deref(),
    )
}

/// Platform-aware display check with explicit environment values (testable).
#[doc(hidden)]
pub fn display_available_with(
    display: Option<&std::ffi::OsStr>,
    wayland_display: Option<&std::ffi::OsStr>,
) -> bool {
    #[cfg(target_os = "linux")]
    {
        display.is_some() || wayland_display.is_some()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (display, wayland_display);
        true
    }
}

/// Resolve whether to run in headless mode.
///
/// `override_mode`: `Some(true)` forces headless (`--headless`/`--no-gui`),
/// `Some(false)` forces GUI (`--gui`), `None` auto-detects from the display
/// environment.
pub fn resolve_headless(override_mode: Option<bool>) -> bool {
    match override_mode {
        Some(value) => value,
        None => !display_available(),
    }
}

/// Parse WebSocket server flags from full argv (when --websocket appears anywhere).
fn parse_websocket_args(args: &[String]) -> Result<WebSocketConfig, String> {
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut use_ve = false;
    let mut build_model = false;
    let mut app_file: Option<String> = None;
    let mut base_dir: Option<String> = None;

    if let Ok(ws_address) = env::var("DATACODE_WS_ADDRESS") {
        if let Some(colon_pos) = ws_address.find(':') {
            host = ws_address[..colon_pos].to_string();
            if let Ok(p) = ws_address[colon_pos + 1..].parse::<u16>() {
                port = p;
            }
        } else {
            host = ws_address;
        }
    }

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--websocket" => {
                i += 1;
            }
            "--host" => {
                if i + 1 < args.len() {
                    host = args[i + 1].clone();
                    i += 2;
                } else {
                    return Err("Ошибка: --host требует значение".to_string());
                }
            }
            "--port" => {
                if i + 1 < args.len() {
                    if let Ok(p) = args[i + 1].parse::<u16>() {
                        port = p;
                        i += 2;
                    } else {
                        return Err("Ошибка: неверный номер порта".to_string());
                    }
                } else {
                    return Err("Ошибка: --port требует значение".to_string());
                }
            }
            "--use-ve" => {
                use_ve = true;
                i += 1;
            }
            "--build_model" | "--build-model" => {
                build_model = true;
                i += 1;
            }
            "--base-dir" | "--base_dir" => {
                if i + 1 < args.len() {
                    base_dir = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    return Err(
                        "Ошибка: --base-dir требует значение (путь к директории)".to_string()
                    );
                }
            }
            arg if !arg.starts_with('-') && arg.ends_with(".dc") => {
                if app_file.is_none() {
                    app_file = Some(arg.to_string());
                }
                i += 1;
            }
            _ => {
                return Err(format!("Неизвестный аргумент WebSocket: {}", args[i]));
            }
        }
    }

    if let Some(ref app) = app_file {
        let script_path: std::path::PathBuf = if let Some(ref b) = base_dir {
            Path::new(b).join(app)
        } else {
            Path::new(app).to_path_buf()
        };
        if !script_path.exists() {
            return Err(format!(
                "Ошибка: файл ws_app '{}' не найден",
                script_path.display()
            ));
        }
    }

    Ok(WebSocketConfig {
        host,
        port,
        use_ve,
        build_model,
        app_file,
        base_dir,
    })
}

/// True for flags that belong exclusively to runtime introspection
/// (`--info`, `--list-modules`, `--module-info`, `--json`).
fn is_introspection_flag(arg: &str) -> bool {
    matches!(
        arg,
        "--info"
            | "--list-modules"
            | "--list_modules"
            | "--module-info"
            | "--module_info"
            | "--json"
    )
}

/// Parse introspection command flags from `args[1..]` (the argv slice after the
/// program name). Returns:
/// - `Ok(Some(config))` when an introspection command (`--info`,
///   `--list-modules`, `--module-info <name>`) is present (optionally with
///   `--json`, `--base-dir <dir>`, `--lib <path>`);
/// - `Ok(None)` when no introspection command flag appears in argv, or only
///   `--json` appears (left to the normal parser so `--json` still works as a
///   script / `__main__` parameter);
/// - `Err(message)` for malformed introspection invocations (missing
///   `--module-info` value, unexpected extra arguments).
fn parse_introspection_args(args: &[String]) -> Result<Option<IntrospectionConfig>, String> {
    let mut cmd: Option<IntrospectionCommand> = None;
    let mut json = false;
    let mut native_lib: Option<String> = None;
    let mut base_dir: Option<String> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--info" => {
                if cmd.is_some() {
                    return Err("Ошибка: можно указать только одну команду: --info, --list-modules или --module-info".to_string());
                }
                cmd = Some(IntrospectionCommand::Info);
                i += 1;
            }
            "--list-modules" | "--list_modules" => {
                if cmd.is_some() {
                    return Err("Ошибка: можно указать только одну команду: --info, --list-modules или --module-info".to_string());
                }
                cmd = Some(IntrospectionCommand::ListModules);
                i += 1;
            }
            "--module-info" | "--module_info" => {
                if cmd.is_some() {
                    return Err("Ошибка: можно указать только одну команду: --info, --list-modules или --module-info".to_string());
                }
                if i + 1 >= args.len() || args[i + 1].starts_with('-') {
                    return Err("Ошибка: --module-info требует имя модуля".to_string());
                }
                cmd = Some(IntrospectionCommand::ModuleInfo(args[i + 1].clone()));
                i += 2;
            }
            "--json" => {
                json = true;
                i += 1;
            }
            "--lib" => {
                if i + 1 < args.len() && !args[i + 1].starts_with('-') {
                    native_lib = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    return Err(
                        "Ошибка: --lib требует путь к нативной библиотеке (например libml.dylib)"
                            .to_string(),
                    );
                }
            }
            "--base-dir" | "--base_dir" => {
                if i + 1 < args.len() {
                    base_dir = Some(args[i + 1].clone());
                    i += 2;
                } else {
                    return Err(
                        "Ошибка: --base-dir требует значение (путь к директории)".to_string()
                    );
                }
            }
            other => {
                return Err(format!(
                    "Ошибка: неизвестный аргумент для команды интроспекции: {}",
                    other
                ));
            }
        }
    }
    Ok(cmd.map(|command| IntrospectionConfig {
        command,
        json,
        native_lib,
        base_dir,
    }))
}

/// Parse CLI arguments
pub fn parse_args(args: Vec<String>) -> Result<CliArgs, String> {
    if args.len() > 1 {
        // WebSocket mode: --websocket may appear anywhere in argv
        if args.iter().skip(1).any(|a| a == "--websocket") {
            return Ok(CliArgs::WebSocket(parse_websocket_args(&args)?));
        }

        // Introspection commands may appear anywhere in argv, but only when no
        // script file is being executed (a `.dc` path in argv takes priority so
        // `--json` / `--info` keep working as `__main__` parameters when a
        // script is run).
        // When a script is present, introspection flags in *command position*
        // (before the script path) still mean a user error; `--json` / `--info`
        // after the script path keep flowing to the script as `__main__` args.
        let has_script = args[1..].iter().any(|a| a.ends_with(".dc"));
        // `--help` / `--version` keep their historical behavior regardless of
        // other flags: only dispatch the introspection parser when an
        // introspection flag is actually present.
        let has_introspection_flag = args[1..].iter().any(|a| is_introspection_flag(a));
        if !has_script && has_introspection_flag {
            match parse_introspection_args(&args[1..]) {
                Ok(Some(config)) => return Ok(CliArgs::Introspection(config)),
                Ok(None) => {}
                Err(e) => return Err(e),
            }
        } else if has_script
            && args[1..]
                .iter()
                .take_while(|a| !a.ends_with(".dc"))
                .any(|a| is_introspection_flag(a))
        {
            return Err(
                "Ошибка: команды --info, --list-modules, --module-info и --json нельзя использовать вместе с файлом .dc".to_string(),
            );
        }

        let arg = &args[1];

        match arg.as_str() {
            "-h" | "--help" => {
                return Ok(CliArgs::Help);
            }
            "-v" | "--version" => {
                return Ok(CliArgs::Version);
            }
            "--update-version" | "--update_version" => {
                if args.len() > 2 {
                    return Err("Опция --update-version не принимает аргументы".to_string());
                }
                return Ok(CliArgs::UpdateVersion);
            }
            "--http" => {
                let mut host = "127.0.0.1".to_string();
                let mut port = 8080u16;
                let mut app_file: Option<String> = None;
                if let Ok(addr) = env::var("DATACODE_HTTP_ADDRESS") {
                    if let Some(colon_pos) = addr.find(':') {
                        host = addr[..colon_pos].to_string();
                        if let Ok(p) = addr[colon_pos + 1..].parse::<u16>() {
                            port = p;
                        }
                    } else {
                        host = addr;
                    }
                }
                let mut script_args: Vec<String> = Vec::new();
                let mut script_raw_args: Vec<String> = Vec::new();
                let mut i = 2;
                while i < args.len() {
                    match args[i].as_str() {
                        "--host" => {
                            if i + 1 < args.len() {
                                host = args[i + 1].clone();
                                i += 2;
                            } else {
                                return Err("Ошибка: --host требует значение".to_string());
                            }
                        }
                        "--port" => {
                            if i + 1 < args.len() {
                                if let Ok(p) = args[i + 1].parse::<u16>() {
                                    port = p;
                                    i += 2;
                                } else {
                                    return Err("Ошибка: неверный номер порта".to_string());
                                }
                            } else {
                                return Err("Ошибка: --port требует значение".to_string());
                            }
                        }
                        arg if !arg.starts_with('-')
                            && arg.ends_with(".dc")
                            && app_file.is_none() =>
                        {
                            app_file = Some(arg.to_string());
                            i += 1;
                        }
                        arg if !arg.starts_with('-') => {
                            script_args.push(arg.to_string());
                            script_raw_args.push(arg.to_string());
                            i += 1;
                        }
                        arg => {
                            // Unknown options are passed through to fn __main__ as named args.
                            script_raw_args.push(arg.to_string());
                            i += 1;
                        }
                    }
                }
                return Ok(CliArgs::HttpServer(HttpServerConfig {
                    host,
                    port,
                    app_file,
                    body_limit: 1024 * 1024,
                    workers: 1,
                    timeout_ms: 0,
                    script_args,
                    raw_args: script_raw_args,
                }));
            }
            _ => {
                // Allow flags before filename (e.g. datacode --no-gui script.dc); if first arg is a flag, find .dc file in args
                if arg.starts_with('-') {
                    let dc_idx = args[1..].iter().position(|a| a.ends_with(".dc"));
                    let dc_idx = dc_idx.map(|i| i + 1);
                    if let Some(idx) = dc_idx {
                        let filename = args[idx].clone();
                        let flag_slice: Vec<String> = args[1..]
                            .iter()
                            .enumerate()
                            .filter_map(|(pos, a)| {
                                let is_script = pos == idx - 1;
                                if is_script || !is_introspection_flag(a) {
                                    Some(a.clone())
                                } else {
                                    None
                                }
                            })
                            .collect();
                        let script_flag_index = flag_slice
                            .iter()
                            .position(|a| a == &filename)
                            .unwrap_or(idx - 1);
                        let (
                            build_model,
                            output_db,
                            debug,
                            no_gui,
                            headless,
                            base_dir,
                            native_lib,
                            script_args,
                        ) = parse_file_execution_flags(&flag_slice, Some(script_flag_index))?;
                        let script_path_for_check: std::path::PathBuf =
                            if let Some(ref b) = base_dir {
                                Path::new(b).join(&filename)
                            } else {
                                Path::new(&filename).to_path_buf()
                            };
                        if !script_path_for_check.exists() {
                            return Err(format!(
                                "Ошибка: файл '{}' не найден",
                                script_path_for_check.display()
                            ));
                        }
                        if !filename.ends_with(".dc") {
                            eprintln!(
                                "Предупреждение: файл '{}' не имеет расширения .dc",
                                filename
                            );
                        }
                        return Ok(CliArgs::FileExecution(FileExecutionConfig {
                            filename,
                            base_dir,
                            build_model,
                            output_db,
                            debug,
                            no_gui,
                            headless,
                            native_lib,
                            script_args,
                            raw_args: args.clone(),
                        }));
                    }
                    // No script file: allow headless/GUI flags for the REPL.
                    let repl_mode = match arg.as_str() {
                        "--headless" | "--no-gui" => Some(true),
                        "--gui" => Some(false),
                        _ => None,
                    };
                    if let Some(mode) = repl_mode {
                        return Ok(CliArgs::Repl(Some(mode)));
                    }
                    return Err(format!(
                        "Неизвестная опция: {}\nИспользуйте --help для справки",
                        arg
                    ));
                }
            }
        }

        // File execution: first arg is the .dc filename
        let filename = arg.clone();
        // Strip dedicated introspection flags from script positional args
        // (`__main__(json, ...)` still receives them via raw_args; they just
        // never become positional argv entries).
        let cleaned_script_args: Vec<String> = args[2..]
            .iter()
            .filter(|a| !is_introspection_flag(a))
            .cloned()
            .collect();
        let (build_model, output_db, debug, no_gui, headless, base_dir, native_lib, script_args) =
            parse_file_execution_flags(&cleaned_script_args, None)?;

        // Check file existence: if base_dir set and path relative, resolve relative to base_dir
        let script_path_for_check: std::path::PathBuf = if let Some(ref b) = base_dir {
            Path::new(b).join(&filename)
        } else {
            Path::new(&filename).to_path_buf()
        };
        if !script_path_for_check.exists() {
            return Err(format!(
                "Ошибка: файл '{}' не найден",
                script_path_for_check.display()
            ));
        }

        if !filename.ends_with(".dc") {
            eprintln!(
                "Предупреждение: файл '{}' не имеет расширения .dc",
                filename
            );
        }

        Ok(CliArgs::FileExecution(FileExecutionConfig {
            filename,
            base_dir,
            build_model,
            output_db,
            debug,
            no_gui,
            headless,
            native_lib,
            script_args,
            raw_args: args.clone(),
        }))
    } else {
        // REPL mode (interactive)
        Ok(CliArgs::Repl(None))
    }
}

/// Get version string
pub fn version() -> &'static str {
    VERSION
}
