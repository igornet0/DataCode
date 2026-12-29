use data_code::common::debug;
use data_code::compile;
use data_code::infra::{cli, gui, http_server, repl, websocket};
use data_code::sqlite_export;
use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    let args: Vec<String> = env::args().collect();

    match cli::parse_args(args) {
        Ok(cli::CliArgs::Help) => {
            cli::print_help();
        }
        Ok(cli::CliArgs::Version) => {
            cli::print_version();
        }
        Ok(cli::CliArgs::UpdateVersion) => {
            if let Err(e) = data_code::infra::self_update::run() {
                eprintln!("{}", e);
                std::process::exit(1);
            }
        }
        Ok(cli::CliArgs::WebSocket(config)) => {
            if let Err(e) = websocket::start_websocket_server(config) {
                eprintln!("{}", e);
                std::process::exit(1);
            }
        }
        Ok(cli::CliArgs::HttpServer(config)) => {
            if let Err(e) = http_server::start_http_server(config) {
                eprintln!("{}", e);
                std::process::exit(1);
            }
        }
        Ok(cli::CliArgs::FileExecution(config)) => {
            // Set debug mode if flag is present
            debug::set_debug(config.debug);
            execute_file(config);
        }
        Ok(cli::CliArgs::Introspection(config)) => {
            run_introspection(config);
        }
        Ok(cli::CliArgs::Repl(force_headless)) => {
            if cli::resolve_headless(force_headless) {
                // No display / explicit headless: run REPL directly, no `winit` event loop.
                if let Err(e) = repl::run_repl() {
                    eprintln!("Ошибка: {}", e);
                }
            } else if let Err(e) = gui::run_with_event_loop(repl::run_repl) {
                eprintln!("Ошибка: {}", e);
            }
        }
        Err(e) => {
            eprintln!("{}", e);
            std::process::exit(1);
        }
    }
}

/// Build a fresh runtime with all built-in modules registered (plus the
/// optional external `web` module / `dataweb` native plugin when installed)
/// and print the requested introspection result.
fn run_introspection(config: cli::IntrospectionConfig) {
    use data_code::dpm::resolve_env_and_packages;
    use data_code::vm::module_registry::{
        unknown_module_error, ModuleListJson, RuntimeInfoJson, NO_MODULES_MESSAGE,
    };
    use data_code::vm::Vm;
    use std::path::Path;

    // Execution mode: no plots/GUI while introspecting.
    data_code::plot::ExecutionMode::set(data_code::plot::ExecutionMode::Headless);

    let native_lib_resolved: Option<PathBuf> = config.native_lib.as_ref().map(|s| {
        let p = Path::new(s);
        let p = if p.is_absolute() {
            p.to_path_buf()
        } else {
            std::env::current_dir()
                .ok()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(p)
        };
        fs::canonicalize(&p).unwrap_or(p)
    });
    if let Some(ref p) = native_lib_resolved {
        if !p.is_file() {
            eprintln!("Ошибка: --lib: файл не найден: {}", p.display());
            std::process::exit(1);
        }
    }
    // The dylib passed via `--lib` may belong to any module (for example
    // `libmath_native.dylib`): probe every candidate module name so the
    // override is honoured and the module is actually loaded + registered.
    let mut probe_modules: Vec<String> = Vec::new();
    let _native_lib_guard =
        data_code::vm::file_import::push_native_lib_override(native_lib_resolved.clone());

    // Base path: explicit --base-dir, otherwise the current directory so
    // `<name>.dcmodule` in CWD is discoverable just like script execution.
    let base_path: PathBuf = match config.base_dir.as_ref() {
        Some(dir) => Path::new(dir).to_path_buf(),
        None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    };
    let base_abs = fs::canonicalize(&base_path).unwrap_or(base_path);
    data_code::vm::file_import::set_base_path(Some(base_abs.clone()));

    // DPM package paths (if a dpm.toml project exists above base_path, or an
    // `env/packages` directory exists right in the base dir) so native modules
    // installed as packages are discovered.
    let mut dpm_package_paths = match resolve_env_and_packages(&base_abs) {
        Ok(Some((_env_root, paths))) => paths,
        _ => Vec::new(),
    };
    let env_packages = base_abs.join("env").join("packages");
    if env_packages.is_dir() && !dpm_package_paths.contains(&env_packages) {
        dpm_package_paths.push(env_packages);
    }
    data_code::vm::file_import::set_dpm_package_paths(dpm_package_paths.clone());

    let mut vm = Vm::new();
    vm.set_base_path(Some(base_abs.clone()));
    // Discover the optional `dataweb` native plugin first: when it is
    // installed, `register_all_builtin_modules` attaches the external `web`
    // module (which depends on `dataweb` being loaded already).
    let dataweb_name = data_code::vm::modules::DATAWEB_NATIVE_MODULE.to_string();
    let _ = vm.try_register_native_module(&dataweb_name);
    if let Err(e) = vm.register_all_builtin_modules() {
        eprintln!("Ошибка инициализации модулей: {}", e);
        std::process::exit(1);
    }

    // Native library discovery for introspection. Built-in modules are already
    // in the registry; here we probe *native/extension* candidates:
    // 1. `--lib <path>` — module name inferred from the file name (any module);
    // 2. `--module-info <name>` — only that module name is probed;
    // 3. `--info` / `--list-modules` — direct candidate files in `<base-dir>`
    //    (`<name>.dcmodule`, DPM `packages/<name>/<name>.dcmodule`) plus
    //    `<base-dir>/lib<name>.<ext>`. Only modules whose library actually
    //    exists and loads end up in the registry.
    let explicit_probe = match &config.command {
        cli::IntrospectionCommand::ModuleInfo(name) => Some(name.clone()),
        _ => None,
    };
    if !matches!(config.command, cli::IntrospectionCommand::ModuleInfo(_)) {
        // `--list-modules` / `--info` additionally scan `<base-dir>` and DPM
        // package directories for installed native modules; `--module-info`
        // probes only the requested module (plus `--lib`).
        if let Some(lib_path) = native_lib_resolved.as_ref() {
            if let Some(inferred) =
                data_code::vm::native_loader::infer_module_name_from_dylib_path(lib_path)
            {
                probe_modules.push(inferred);
            }
        }
    }
    if let Some(req_name) = explicit_probe {
        probe_modules.push(req_name);
    } else if probe_modules.is_empty() {
        // Direct candidates in the base directory (bounded, deterministic).
        if let Ok(entries) = fs::read_dir(&base_abs) {
            let mut candidates: Vec<String> = entries
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.is_file())
                .filter_map(|p| {
                    if p.extension().and_then(|s| s.to_str()) == Some("dcmodule") {
                        p.file_stem().and_then(|s| s.to_str()).map(str::to_string)
                    } else {
                        data_code::vm::native_loader::infer_module_name_from_dylib_path(&p)
                    }
                })
                .collect();
            candidates.sort();
            candidates.dedup();
            probe_modules.extend(candidates.into_iter().take(24));
        }
        // DPM-installed packages (`<packages>/<name>/` directories).
        let mut pkg_dirs: Vec<String> = Vec::new();
        for packages_dir in &dpm_package_paths {
            if let Ok(entries) = fs::read_dir(packages_dir) {
                for entry in entries.flatten() {
                    let pkg = entry.path();
                    if pkg.is_dir() {
                        if let Some(name) = pkg.file_name().and_then(|s| s.to_str()) {
                            pkg_dirs.push(name.to_string());
                        }
                    }
                }
            }
        }
        pkg_dirs.sort();
        pkg_dirs.dedup();
        probe_modules.extend(pkg_dirs.into_iter().take(24));
    }
    probe_modules.sort();
    probe_modules.dedup();
    for name in probe_modules {
        let _ = vm.try_register_native_module(&name);
    }

    // Always report the registered native modules (discovered above) sorted
    // deterministically; the registry itself is a BTreeMap, so order is stable.
    match config.command {
        cli::IntrospectionCommand::Info => {
            if config.json {
                let info = RuntimeInfoJson::new(
                    "datacode",
                    env!("CARGO_PKG_VERSION"),
                    data_code::abi::DATACODE_ABI_VERSION.to_string(),
                    vm.module_registry(),
                );
                match serde_json::to_string_pretty(&info) {
                    Ok(text) => println!("{}", text),
                    Err(e) => {
                        eprintln!("Ошибка сериализации JSON: {}", e);
                        std::process::exit(1);
                    }
                }
            } else {
                println!("DataCode {}", env!("CARGO_PKG_VERSION"));
                println!("ABI version: {}", data_code::abi::DATACODE_ABI_VERSION);
                println!("Registered modules: {}", vm.module_registry().len());
                if vm.module_registry().is_empty() {
                    println!("{}", NO_MODULES_MESSAGE);
                } else {
                    for meta in vm.registered_modules() {
                        println!(
                            "  - {} ({}) - {}",
                            meta.name, meta.category, meta.description
                        );
                    }
                }
            }
        }
        cli::IntrospectionCommand::ListModules => {
            if config.json {
                let list = ModuleListJson::from_registry(vm.module_registry());
                match serde_json::to_string_pretty(&list) {
                    Ok(text) => println!("{}", text),
                    Err(e) => {
                        eprintln!("Ошибка сериализации JSON: {}", e);
                        std::process::exit(1);
                    }
                }
            } else if vm.module_registry().is_empty() {
                println!("{}", NO_MODULES_MESSAGE);
            } else {
                for meta in vm.registered_modules() {
                    println!("{}", meta.name);
                }
            }
        }
        cli::IntrospectionCommand::ModuleInfo(name) => match vm.registered_module(&name) {
            Some(meta) => {
                if config.json {
                    match serde_json::to_string_pretty(&meta) {
                        Ok(text) => println!("{}", text),
                        Err(e) => {
                            eprintln!("Ошибка сериализации JSON: {}", e);
                            std::process::exit(1);
                        }
                    }
                } else {
                    println!("Name: {}", meta.name);
                    println!("Version: {}", meta.version);
                    println!("Description: {}", meta.description);
                    println!("Category: {}", meta.category);
                    println!("Source: {}", meta.source.as_str());
                    if meta.exports.is_empty() {
                        println!("Exports: (none)");
                    } else {
                        println!("Exports ({}):", meta.exports.len());
                        for export in &meta.exports {
                            println!("  - {} ({})", export.name, export.kind.as_str());
                        }
                    }
                }
            }
            None => {
                eprintln!("{}", unknown_module_error(&name));
                std::process::exit(1);
            }
        },
    }
}

fn execute_file(config: cli::FileExecutionConfig) {
    use data_code::dpm::{
        datacode_version_satisfies, find_project_root, load_manifest, lock_file_name,
        resolve_env_and_packages,
    };
    use std::path::Path;

    // Until the GUI event loop is actually created (see `gui::run_with_event_loop`,
    // which calls `init_plot_system` and flips the mode to GUI), treat the process
    // as headless so no plot native touches an uninitialized plot system.
    let headless = config.no_gui || cli::resolve_headless(config.headless);
    data_code::plot::ExecutionMode::set(data_code::plot::ExecutionMode::Headless);

    let native_lib_resolved: Option<PathBuf> = config.native_lib.as_ref().map(|s| {
        let p = Path::new(s);
        let p = if p.is_absolute() {
            p.to_path_buf()
        } else {
            std::env::current_dir()
                .ok()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(p)
        };
        fs::canonicalize(&p).unwrap_or(p)
    });
    if let Some(ref p) = native_lib_resolved {
        if !p.is_file() {
            eprintln!("Ошибка: --lib: файл не найден: {}", p.display());
            std::process::exit(1);
        }
    }
    let _native_lib_guard =
        data_code::vm::file_import::push_native_lib_override(native_lib_resolved);

    // Определяем путь к файлу
    let file_path = Path::new(&config.filename);

    // Базовый путь скрипта (директория файла) — передаём в VM для разрешения импортов и load_env.
    // Если задан --base-dir и путь относительный, разрешаем относительно base_dir (стабильно при cargo run из подкаталога).
    // Иначе: CWD + относительный путь, затем канонизация.
    let script_abs: PathBuf = if file_path.is_absolute() {
        file_path.to_path_buf()
    } else if let Some(ref base_dir) = config.base_dir {
        Path::new(base_dir).join(file_path)
    } else {
        std::env::current_dir()
            .ok()
            .unwrap_or_else(|| PathBuf::from("."))
            .join(file_path)
    };
    let script_canonical = fs::canonicalize(&script_abs).unwrap_or(script_abs.clone());
    let script_base_path = script_canonical.parent().map(PathBuf::from);

    // Путь к файлу для чтения и для __lib__.dc — всегда канонический
    let script_path_for_read = &script_canonical;

    // `__lib__.dc` next to the script is not preloaded: it is the package module of its directory
    // and runs once when imported (`from pkg import x`). Preloading ran it twice and shifted the
    // script's own function indices.
    let lib_path: Option<PathBuf> = None;

    // Устанавливаем базовый путь для импортов и load_env — всегда абсолютный,
    // чтобы разрешение путей не зависело от current_dir() (иначе при cargo run из подкаталога — нестабильно).
    use data_code::vm::file_import;
    if let Some(ref base) = script_base_path {
        file_import::set_base_path(Some(base.clone()));
    }

    // Отладочный вывод путей (при --debug): при null/null в load_env сразу видно CWD и какой файл читается
    if config.debug {
        eprintln!("[datacode path] CWD = {:?}", std::env::current_dir().ok());
        eprintln!("[datacode path] script_canonical = {:?}", script_canonical);
        eprintln!("[datacode path] script_base_path = {:?}", script_base_path);
    }

    // DPM: найти dpm.toml, проверить dpm.lock, установить пути пакетов для импорта (от разрешённого пути скрипта)
    let dpm_package_paths = match resolve_env_and_packages(script_path_for_read.as_path()) {
        Ok(Some((_env_root, paths))) => {
            if let Some(project_root) = find_project_root(script_path_for_read.as_path()) {
                if let Ok(manifest) = load_manifest(&project_root) {
                    let lock_file = lock_file_name(&manifest);
                    let lock_path = project_root.join(lock_file);
                    if !manifest.dependencies.is_empty() && !lock_path.exists() {
                        eprintln!(
                            "Предупреждение: dpm.toml найден, но {} отсутствует. Выполните: dpm init",
                            lock_file
                        );
                    }
                    if let Some(ref proj) = manifest.project {
                        if let Some(ref req) = proj.datacode {
                            let current = env!("CARGO_PKG_VERSION");
                            if !datacode_version_satisfies(req, current) {
                                eprintln!(
                                    "Предупреждение: dpm.toml требует datacode {}, установлена {}",
                                    req, current
                                );
                            }
                        }
                    }
                }
            }
            paths
        }
        Ok(None) => Vec::new(),
        Err(e) => {
            eprintln!("Предупреждение DPM: {}", e);
            Vec::new()
        }
    };
    file_import::set_dpm_package_paths(dpm_package_paths.clone());

    // Унифицированный подход: используем run_with_vm_with_args_and_lib для обоих случаев
    // Читаем файл по разрешённому пути (каноническому), чтобы при --base-dir использовался правильный файл
    match fs::read_to_string(script_path_for_read) {
        Ok(source) => {
            // argv для скрипта: по каждому параметру fn __main__(a, b, ...) — --a=value / --flag или позиция.
            // Непереданные параметры = None: default из сигнатуры подставит run_api (с исходным типом).
            let script_args: Vec<Option<String>> =
                if let Some(params) = data_code::get_main_entry_signature(&source) {
                    let specs: Vec<cli::MainArgSpec> = params
                        .iter()
                        .map(|p| cli::MainArgSpec {
                            name: &p.name,
                            is_bool: p.is_bool(),
                        })
                        .collect();
                    cli::map_main_args(&config.raw_args, &config.script_args, &specs)
                } else {
                    config.script_args.iter().cloned().map(Some).collect()
                };
            if config.debug {
                eprintln!(
                    "[DataCode] script_args (argv для скрипта): {:?}",
                    script_args
                );
            }
            // If debug mode, print bytecode first
            if config.debug {
                match compile(&source) {
                    Ok((chunk, functions)) => {
                        println!("{}", chunk.disassemble("<main>"));
                        for function in &functions {
                            println!("{}", function.chunk.disassemble(&function.name));
                        }
                    }
                    Err(_) => {
                        // Continue execution even if compilation fails
                    }
                }
            }

            if config.build_model {
                // Execute with SQLite export
                match data_code::run_with_vm_with_main_args_and_lib(
                    &source,
                    Some(script_args),
                    lib_path.as_deref(),
                    script_base_path.as_deref(),
                    Some(script_canonical.as_path()),
                ) {
                    Ok((_, mut vm)) => {
                        // Determine output database filename
                        let db_filename = if let Some(db) = config.output_db {
                            db
                        } else if let Ok(env_db) = env::var("DATACODE_SQLITE_OUTPUT") {
                            env_db
                        } else {
                            // Default: script name with .db extension
                            let path = PathBuf::from(&config.filename);
                            let stem = path
                                .file_stem()
                                .and_then(|s| s.to_str())
                                .unwrap_or("output");
                            format!("{}.db", stem)
                        };

                        // Export tables to SQLite
                        match sqlite_export::export_to_sqlite(
                            &mut vm,
                            &db_filename,
                            false,
                            sqlite_export::FkCheckMode::Strict,
                        ) {
                            Ok(_) => {
                                println!("✅ База данных создана: {}", db_filename);
                            }
                            Err(e) => {
                                eprintln!("❌ Ошибка экспорта в SQLite: {}", e);
                                std::process::exit(1);
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("Ошибка выполнения: {}", e);
                        std::process::exit(1);
                    }
                }
            } else {
                // Normal execution without export
                if headless {
                    // Run in main thread: script output (print) is visible; no plot windows.
                    // `plot.save()` still works (offscreen renderer).
                    match data_code::run_with_vm_with_main_args_and_lib(
                        &source,
                        Some(script_args),
                        lib_path.as_deref(),
                        script_base_path.as_deref(),
                        Some(script_canonical.as_path()),
                    ) {
                        Ok(_) => {}
                        Err(e) => {
                            eprintln!("Ошибка выполнения: {}", e);
                            std::process::exit(1);
                        }
                    }
                } else {
                    // Use run_with_event_loop to support plot functionality
                    let source_clone = source.clone();
                    let script_args_clone = script_args.clone();
                    let lib_path_clone = lib_path.clone();
                    let script_base_path_clone = script_base_path.clone();
                    let script_canonical_clone = script_canonical.clone();
                    let dpm_paths_clone = dpm_package_paths.clone();

                    match gui::run_with_event_loop(move || {
                        // Устанавливаем базовый путь (абсолютный) и DPM пути в GUI потоке (thread-local)
                        use data_code::vm::file_import;
                        if let Some(ref base) = script_base_path_clone {
                            file_import::set_base_path(Some(base.clone()));
                        }
                        file_import::set_dpm_package_paths(dpm_paths_clone.clone());

                        // Используем run_with_vm_with_args_and_lib для передачи пути к __lib__.dc и base_path
                        // __lib__.dc будет выполнен внутри GUI потока перед основным скриптом
                        data_code::run_with_vm_with_main_args_and_lib(
                            &source_clone,
                            Some(script_args_clone),
                            lib_path_clone.as_deref(),
                            script_base_path_clone.as_deref(),
                            Some(script_canonical_clone.as_path()),
                        )
                        .map(|_| ()) // Ignore return value
                        .map_err(|e| e.to_string())
                    }) {
                        Ok(_) => {}
                        Err(e) => {
                            eprintln!("Ошибка выполнения: {}", e);
                            std::process::exit(1);
                        }
                    }
                }
            }
        }
        Err(e) => {
            eprintln!(
                "Ошибка чтения файла '{}': {}",
                script_path_for_read.display(),
                e
            );
            std::process::exit(1);
        }
    }
}
