//! Integration tests for the runtime module registry and CLI introspection:
//! `--info`, `--list-modules`, `--module-info <name>`, `--json`.
//!
//! These tests invoke the real `datacode` binary so the user-visible behavior
//! (stdout/stderr, exit codes, JSON validity) is verified end to end.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::OnceLock;

use data_code::infra::cli::{parse_args, CliArgs, IntrospectionCommand};
use data_code::vm::module_registry::{
    ExportKind, ModuleExport, ModuleListJson, ModuleMetadata, ModuleRegistry, ModuleSource,
    RuntimeInfoJson,
};
use data_code::vm::modules::{
    builtin_module_metadata, feature_gated_modules, BUILTIN_MODULE_NAMES, FEATURE_GATED_MODULES,
};
use tempfile::TempDir;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_datacode")
}

fn run(args: &[&str]) -> Output {
    Command::new(bin())
        .args(args)
        .output()
        .expect("failed to run datacode binary")
}

fn run_in(dir: &Path, args: &[&str]) -> Output {
    Command::new(bin())
        .args(args)
        .current_dir(dir)
        .output()
        .expect("failed to run datacode binary")
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).to_string()
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).to_string()
}

// ---------------------------------------------------------------------------
// Registry unit-level checks (no subprocess)
// ---------------------------------------------------------------------------

#[test]
fn builtin_metadata_covers_every_builtin_module() {
    let vm_modules = BUILTIN_MODULE_NAMES;
    assert!(!vm_modules.is_empty());
    let mut seen = std::collections::HashSet::new();
    for name in vm_modules {
        assert!(seen.insert(*name), "duplicate built-in module name: {name}");
        let meta =
            builtin_module_metadata(name).unwrap_or_else(|| panic!("no metadata for {name}"));
        assert_eq!(meta.name, *name);
        assert_eq!(meta.source, ModuleSource::Builtin);
        assert!(!meta.version.is_empty());
        assert!(!meta.description.is_empty(), "empty description for {name}");
        assert!(!meta.category.is_empty(), "empty category for {name}");
        assert!(!meta.exports.is_empty(), "no exports for {name}");
        assert!(meta.is_complete(), "incomplete metadata for {name}");
    }
    // Non-built-in names get no built-in metadata (e.g. an excluded external `ml`).
    assert!(builtin_module_metadata("ml").is_none());
    assert!(builtin_module_metadata("web").is_none());
    assert!(builtin_module_metadata("ws").is_none());
    assert!(builtin_module_metadata("datacode_server").is_none());
    assert!(builtin_module_metadata("not_a_module").is_none());
    assert!(BUILTIN_MODULE_NAMES.contains(&"dcp"));
    assert!(BUILTIN_MODULE_NAMES.contains(&"net"));
    assert!(!BUILTIN_MODULE_NAMES.contains(&"ws"));
    assert!(!BUILTIN_MODULE_NAMES.contains(&"datacode_server"));
}

#[test]
fn builtin_export_kinds_classify_namespace_class_and_function() {
    let system = builtin_module_metadata("system").unwrap();
    let kind = |m: &[ModuleExport], name: &str| {
        m.iter()
            .find(|e| e.name == name)
            .unwrap_or_else(|| panic!("missing export {name}"))
            .kind
    };
    assert_eq!(kind(&system.exports, "env"), ExportKind::Namespace);
    assert_eq!(kind(&system.exports, "fs"), ExportKind::Namespace);

    let crypto = builtin_module_metadata("crypto").unwrap();
    assert_eq!(kind(&crypto.exports, "Argon2"), ExportKind::Class);
    assert_eq!(kind(&crypto.exports, "bcrypt"), ExportKind::Namespace);
    assert_eq!(
        kind(&crypto.exports, "secure_compare"),
        ExportKind::Function
    );

    let uuid = builtin_module_metadata("uuid").unwrap();
    assert_eq!(kind(&uuid.exports, "DNS"), ExportKind::Function);
    assert_eq!(kind(&uuid.exports, "v4"), ExportKind::Function);
}

#[test]
fn feature_gate_table_is_a_single_extension_point() {
    // No shipped module is feature-gated today.
    assert!(FEATURE_GATED_MODULES.is_empty());
    assert!(feature_gated_modules(|_| true).is_empty());
    // A feature-enabled predicate reaches every table entry (exercised with a
    // synthetic predicate: the function applies the predicate to each entry).
    assert!(feature_gated_modules(|_| false).is_empty());
    // Every static built-in is unique.
    let mut sorted: Vec<&str> = BUILTIN_MODULE_NAMES.to_vec();
    sorted.sort();
    sorted.dedup();
    assert_eq!(sorted.len(), BUILTIN_MODULE_NAMES.len());
}

#[test]
fn registry_rejects_duplicates_and_serializes_json() {
    let mut reg = ModuleRegistry::new();
    assert!(reg.is_empty());
    let meta = |name: &str| {
        ModuleMetadata::new(name, "1.0.0", ModuleSource::Extension)
            .with_description("d")
            .with_category("c")
            .with_exports(vec![ModuleExport::new("f", ExportKind::Function)])
    };
    reg.register(meta("b")).unwrap();
    reg.register(meta("a")).unwrap();
    assert!(reg.register(meta("a")).is_err());
    assert_eq!(reg.len(), 2);
    assert_eq!(reg.names(), vec!["a".to_string(), "b".to_string()]);

    let json = serde_json::to_string(&ModuleListJson::from_registry(&reg)).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed["count"], 2);
    assert_eq!(parsed["modules"][0]["name"], "a");
    assert_eq!(parsed["modules"][0]["source"], "extension");

    let info = RuntimeInfoJson::new("datacode", "2.5.0", "1.17", &reg);
    let json = serde_json::to_string(&info).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed["module_count"], 2);
    assert_eq!(parsed["abi_version"], "1.17");
}

// ---------------------------------------------------------------------------
// CLI argument parsing (in-process)
// ---------------------------------------------------------------------------

#[test]
fn cli_parses_introspection_commands() {
    let parse = |args: &[&str]| parse_args(args.iter().map(|s| s.to_string()).collect());

    match parse(&["datacode", "--info"]).unwrap() {
        CliArgs::Introspection(cfg) => {
            assert_eq!(cfg.command, IntrospectionCommand::Info);
            assert!(!cfg.json);
        }
        other => panic!("unexpected: {other:?}"),
    }
    match parse(&["datacode", "--list-modules", "--json"]).unwrap() {
        CliArgs::Introspection(cfg) => {
            assert_eq!(cfg.command, IntrospectionCommand::ListModules);
            assert!(cfg.json);
        }
        other => panic!("unexpected: {other:?}"),
    }
    match parse(&["datacode", "--module-info", "system", "--json"]).unwrap() {
        CliArgs::Introspection(cfg) => {
            assert_eq!(
                cfg.command,
                IntrospectionCommand::ModuleInfo("system".into())
            );
            assert!(cfg.json);
        }
        other => panic!("unexpected: {other:?}"),
    }
    // Flags may appear in any order before the command.
    match parse(&["datacode", "--json", "--info"]).unwrap() {
        CliArgs::Introspection(cfg) => assert!(cfg.json),
        other => panic!("unexpected: {other:?}"),
    }
}

#[test]
fn cli_keeps_legacy_flags_and_rejects_invalid_introspection_usage() {
    let parse = |args: &[&str]| parse_args(args.iter().map(|s| s.to_string()).collect());

    assert!(matches!(
        parse(&["datacode", "--help"]).unwrap(),
        CliArgs::Help
    ));
    assert!(matches!(
        parse(&["datacode", "--version"]).unwrap(),
        CliArgs::Version
    ));
    assert!(matches!(parse(&["datacode", "-h"]).unwrap(), CliArgs::Help));
    assert!(matches!(
        parse(&["datacode", "-v"]).unwrap(),
        CliArgs::Version
    ));
    assert!(matches!(
        parse(&["datacode", "--headless"]).unwrap(),
        CliArgs::Repl(Some(true))
    ));
    assert!(matches!(
        parse(&["datacode", "--gui"]).unwrap(),
        CliArgs::Repl(Some(false))
    ));

    // Missing module name for --module-info.
    assert!(parse(&["datacode", "--module-info"]).is_err());
    // Two introspection commands at once.
    assert!(parse(&["datacode", "--info", "--list-modules"]).is_err());
    // Introspection flag before a `.dc` script path is an error.
    assert!(parse(&["datacode", "--info", "/tmp/x.dc"]).is_err());
    // `--json` alone (no introspection command) is not a valid option.
    assert!(parse(&["datacode", "--json"]).is_err());
}

#[test]
fn cli_script_args_still_map_to_main_parameters() {
    let dir = TempDir::new().unwrap();
    let script = dir.path().join("echo.dc");
    fs::write(
        &script,
        r#"fn __main__(json: bool = true, name: str = "anon", flag: bool = false) {
    print("json=" + str(json) + " name=" + str(name) + " flag=" + str(flag))
}
"#,
    )
    .unwrap();
    let script_s = script.to_string_lossy().to_string();

    // `--json` after the script is a `__main__` parameter (`json=true`), not a
    // rejected introspection flag, and the script runs normally.
    let out = run_in(
        dir.path(),
        &[&script_s, "--headless", "--json", "--name=alice", "--flag"],
    );
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("json=true"),
        "stdout: {}",
        stdout(&out)
    );
    assert!(
        stdout(&out).contains("name=alice"),
        "stdout: {}",
        stdout(&out)
    );
    assert!(
        stdout(&out).contains("flag=true"),
        "stdout: {}",
        stdout(&out)
    );

    // Value passing with `=` and `--no-<bool>` switching a bool parameter off.
    let out = run_in(
        dir.path(),
        &[
            &script_s,
            "--headless",
            "--json=false",
            "--no-flag",
            "--name",
            "bob",
        ],
    );
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).contains("json=false"),
        "stdout: {}",
        stdout(&out)
    );
    assert!(
        stdout(&out).contains("name=bob"),
        "stdout: {}",
        stdout(&out)
    );

    let typed = dir.path().join("typed.dc");
    fs::write(
        &typed,
        r#"fn __main__(json: int = 0, name: str = "anon") {
    print("json=" + str(json) + " name=" + str(name))
}
"#,
    )
    .unwrap();
    let typed_s = typed.to_string_lossy().to_string();
    let out = run_in(
        dir.path(),
        &[&typed_s, "--headless", "--json=42", "--name", "bob"],
    );
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("json=42"), "stdout: {}", stdout(&out));
    assert!(
        stdout(&out).contains("name=bob"),
        "stdout: {}",
        stdout(&out)
    );

    // `--json` never leaks into positional script args when the parameter exists.
    let positional = dir.path().join("pos.dc");
    fs::write(
        &positional,
        r#"fn __main__(first="none", second="none") {
    print("first=" + str(first) + " second=" + str(second))
}
"#,
    )
    .unwrap();
    let positional_s = positional.to_string_lossy().to_string();
    let out = run_in(
        dir.path(),
        &[&positional_s, "--headless", "--json", "--first", "x"],
    );
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains("first=x"), "stdout: {}", stdout(&out));
}

// ---------------------------------------------------------------------------
// CLI `--info` / `--list-modules` / `--module-info` real invocations
// ---------------------------------------------------------------------------

#[test]
fn cli_info_lists_registered_builtin_modules() {
    let out = run(&["--info"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("DataCode "), "text: {text}");
    assert!(text.contains("ABI version: 1.17"), "text: {text}");
    assert!(
        text.contains(&format!(
            "Registered modules: {}",
            BUILTIN_MODULE_NAMES.len()
        )),
        "text: {text}"
    );
    for name in BUILTIN_MODULE_NAMES {
        assert!(
            text.contains(&format!("  - {name} (")) || text.contains(&format!("- {name} ")),
            "missing {name} in {text}"
        );
    }
    // External, not-installed modules are never listed.
    assert!(
        !text.lines().any(|l| l.trim_start().starts_with("- ml ")),
        "ml must not be listed: {text}"
    );
    assert!(
        !text.lines().any(|l| l.trim_start().starts_with("- web ")),
        "web must not be listed: {text}"
    );
    // Removed / non-library modules are never listed.
    assert!(
        !text.lines().any(|l| l.trim_start().starts_with("- ws ")),
        "ws must not be listed: {text}"
    );
    assert!(
        !text
            .lines()
            .any(|l| l.trim_start().starts_with("- datacode_server ")),
        "datacode_server must not be listed: {text}"
    );
}

#[test]
fn cli_list_modules_and_json_are_valid() {
    let out = run(&["--list-modules"]);
    assert!(out.status.success());
    let text = stdout(&out);
    let names: Vec<&str> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|s| s.trim())
        .collect();
    assert_eq!(names.len(), BUILTIN_MODULE_NAMES.len());
    // Sorted, deterministic.
    let mut sorted = names.clone();
    sorted.sort();
    assert_eq!(names, sorted);

    let out = run(&["--list-modules", "--json"]);
    assert!(out.status.success());
    let parsed: serde_json::Value = serde_json::from_str(&stdout(&out)).expect("valid JSON");
    assert_eq!(parsed["count"], BUILTIN_MODULE_NAMES.len());
    let modules = parsed["modules"].as_array().expect("modules array");
    assert_eq!(modules.len(), BUILTIN_MODULE_NAMES.len());
    let mut module_names = std::collections::HashSet::new();
    for m in modules {
        for field in [
            "name",
            "version",
            "description",
            "category",
            "source",
            "exports",
        ] {
            assert!(m.get(field).is_some(), "missing field {field} in {m}");
        }
        assert_eq!(m["source"], "builtin");
        assert_eq!(m["version"], env!("CARGO_PKG_VERSION"));
        assert!(!m["exports"].as_array().unwrap().is_empty());
        module_names.insert(m["name"].as_str().unwrap());
        for export in m["exports"].as_array().unwrap() {
            assert!(export["name"].is_string());
            assert!([
                "function",
                "class",
                "method",
                "global",
                "namespace",
                "value"
            ]
            .contains(&export["kind"].as_str().unwrap()));
        }
    }
    assert!(module_names.contains("dcp"), "dcp must be listed");
    assert!(module_names.contains("net"), "net must be listed");
    assert!(!module_names.contains("ws"), "ws must not be listed");
    assert!(
        !module_names.contains("datacode_server"),
        "datacode_server must not be listed"
    );

    let out = run(&["--info", "--json"]);
    assert!(out.status.success());
    let parsed: serde_json::Value = serde_json::from_str(&stdout(&out)).expect("valid JSON");
    assert_eq!(parsed["name"], "datacode");
    assert_eq!(parsed["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(parsed["abi_version"], "1.17");
    assert_eq!(parsed["module_count"], BUILTIN_MODULE_NAMES.len());
    assert_eq!(
        parsed["modules"].as_array().unwrap().len(),
        BUILTIN_MODULE_NAMES.len()
    );
}

#[test]
fn cli_module_info_known_and_unknown() {
    let out = run(&["--module-info", "system"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let text = stdout(&out);
    assert!(text.contains("Name: system"));
    assert!(text.contains("Description: "));
    assert!(text.contains("Category: runtime"));
    assert!(text.contains("Source: builtin"));
    assert!(text.contains("Exports (9):"));
    assert!(text.contains("env (namespace)"));

    let out = run(&["--module-info", "system", "--json"]);
    assert!(out.status.success());
    let parsed: serde_json::Value = serde_json::from_str(&stdout(&out)).expect("valid JSON");
    assert_eq!(parsed["name"], "system");
    assert_eq!(parsed["source"], "builtin");
    assert_eq!(parsed["category"], "runtime");
    assert_eq!(parsed["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(parsed["exports"].as_array().unwrap().len(), 9);

    // Unknown module: exact error message on stderr, exit code 1, no crash.
    let out = run(&["--module-info", "unknown"]);
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(
        stderr(&out).trim(),
        "Error: Module 'unknown' is not registered."
    );
    assert!(stdout(&out).is_empty());

    let out = run(&["--module-info", "unknown", "--json"]);
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(
        stderr(&out).trim(),
        "Error: Module 'unknown' is not registered."
    );

    // An excluded library (`ml` is not installed by default) is not registered.
    let out = run(&["--module-info", "ml"]);
    assert_eq!(out.status.code(), Some(1));
    assert_eq!(stderr(&out).trim(), "Error: Module 'ml' is not registered.");

    // Removed / non-library names are unknown modules.
    for removed in ["ws", "datacode_server"] {
        let out = run(&["--module-info", removed]);
        assert_eq!(out.status.code(), Some(1));
        assert_eq!(
            stderr(&out).trim(),
            format!("Error: Module '{removed}' is not registered.")
        );
        assert!(stdout(&out).is_empty());

        let out = run(&["--module-info", removed, "--json"]);
        assert_eq!(out.status.code(), Some(1));
        assert_eq!(
            stderr(&out).trim(),
            format!("Error: Module '{removed}' is not registered.")
        );
    }

    // `dcp` exposes the 11 unified DCP/table/asset functions.
    let out = run(&["--module-info", "dcp", "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let parsed: serde_json::Value = serde_json::from_str(&stdout(&out)).expect("valid JSON");
    assert_eq!(parsed["name"], "dcp");
    assert_eq!(parsed["source"], "builtin");
    let exports: Vec<&str> = parsed["exports"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["name"].as_str().unwrap())
        .collect();
    for expected in [
        "assets",
        "content_asset",
        "content_assets",
        "has_asset",
        "has_content_asset",
        "has_table",
        "metadata",
        "metadata_get",
        "package_info",
        "source_table",
        "tables",
    ] {
        assert!(
            exports.contains(&expected),
            "missing export {expected}: {exports:?}"
        );
    }
    assert_eq!(exports.len(), 11, "unexpected dcp exports: {exports:?}");

    // `net` exports only its five modern namespaces; legacy `route` is gone.
    let out = run(&["--module-info", "net", "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let parsed: serde_json::Value = serde_json::from_str(&stdout(&out)).expect("valid JSON");
    let net_exports: Vec<&str> = parsed["exports"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["name"].as_str().unwrap())
        .collect();
    for expected in ["http", "data", "api", "schema", "error"] {
        assert!(
            net_exports.contains(&expected),
            "missing net export {expected}: {net_exports:?}"
        );
    }
    assert!(
        !net_exports.contains(&"route"),
        "legacy route must not be exported: {net_exports:?}"
    );
    assert_eq!(
        net_exports.len(),
        5,
        "unexpected net exports: {net_exports:?}"
    );
}

#[test]
fn cli_help_and_version_still_work() {
    let out = run(&["--help"]);
    assert!(out.status.success());
    let text = stdout(&out);
    assert!(text.contains("--info"));
    assert!(text.contains("--list-modules"));
    assert!(text.contains("--module-info"));
    assert!(text.contains("--json"));
    // Legacy options remain documented.
    for flag in [
        "--debug",
        "--headless",
        "--gui",
        "--no-gui",
        "--base-dir",
        "--lib",
        "--build_model",
        "--websocket",
        "--http",
        "--update-version",
    ] {
        assert!(text.contains(flag), "help missing {flag}");
    }

    let out = run(&["--version"]);
    assert!(out.status.success());
    assert!(stdout(&out).contains(&format!("DataCode v{}", env!("CARGO_PKG_VERSION"))));
}

#[test]
fn cli_unknown_option_still_errors() {
    let out = run(&["--definitely-not-an-option"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(stderr(&out).contains("--help"));
}

// ---------------------------------------------------------------------------
// Native modules + extensions
// ---------------------------------------------------------------------------

fn release_math_dylib() -> PathBuf {
    let target_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("test_lib")
        .join("math_native")
        .join("target");
    let release = target_dir.join("release");
    if cfg!(target_os = "macos") {
        release.join("libmath_native.dylib")
    } else if cfg!(windows) {
        release.join("math_native.dll")
    } else {
        release.join("libmath_native.so")
    }
}

static MATH_NATIVE_BUILD: OnceLock<Result<(), String>> = OnceLock::new();

fn ensure_math_native_built() -> Result<PathBuf, String> {
    MATH_NATIVE_BUILD.get_or_init(|| {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("test_lib")
            .join("math_native")
            .join("Cargo.toml");
        let target_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("tests")
            .join("test_lib")
            .join("math_native")
            .join("target");
        let status = Command::new("cargo")
            .args(["build", "--release", "--manifest-path"])
            .arg(&manifest)
            .arg("--target-dir")
            .arg(&target_dir)
            .output()
            .map_err(|e| format!("cargo: {e}"))?;
        if !status.status.success() {
            return Err(format!(
                "cargo build math_native failed: {}",
                String::from_utf8_lossy(&status.stderr)
            ));
        }
        Ok(())
    });
    let lib = release_math_dylib();
    if lib.is_file() {
        Ok(lib)
    } else {
        Err(format!("math_native dylib missing at {}", lib.display()))
    }
}

#[test]
fn native_module_with_abi_metadata_is_registered() {
    let Ok(lib) = ensure_math_native_built() else {
        eprintln!("skipping: math_native dylib could not be built");
        return;
    };
    let lib_s = lib.to_string_lossy().to_string();

    // `--lib` override: the library is loaded and registered under its module name.
    let out = run(&["--lib", &lib_s, "--list-modules", "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let parsed: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    let names: Vec<&str> = parsed["modules"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"math_native"), "names: {names:?}");
    assert!(names.contains(&"system"));

    // ABI 1.17 metadata supplied by the module descriptor.
    let out = run(&["--lib", &lib_s, "--module-info", "math_native", "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let parsed: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(parsed["name"], "math_native");
    assert_eq!(parsed["description"], "Minimal arithmetic test module");
    assert_eq!(parsed["version"], "0.1.0");
    assert_eq!(parsed["category"], "test");
    assert_eq!(parsed["source"], "native");
    let exports: Vec<&str> = parsed["exports"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| e["name"].as_str().unwrap())
        .collect();
    assert_eq!(exports, vec!["add", "mul", "sum_array"]);
    // Internal runtime markers never leak into the public export list.
    assert!(!exports.iter().any(|e| e.starts_with("__")));

    // Discovery via DPM-like `env/packages/<name>/` layout with `--base-dir`.
    let tmp = TempDir::new().unwrap();
    let pkg_dir = tmp.path().join("env").join("packages").join("math_native");
    fs::create_dir_all(&pkg_dir).unwrap();
    let fname = lib.file_name().unwrap();
    fs::copy(&lib, pkg_dir.join(fname)).unwrap();

    let base_s = tmp.path().to_string_lossy().to_string();
    let out = run(&["--base-dir", &base_s, "--list-modules"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(
        stdout(&out).lines().any(|l| l.trim() == "math_native"),
        "stdout: {}",
        stdout(&out)
    );

    let out = run(&[
        "--base-dir",
        &base_s,
        "--module-info",
        "math_native",
        "--json",
    ]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let parsed: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    assert_eq!(parsed["source"], "native");
    assert_eq!(parsed["category"], "test");

    // The module is actually loadable and callable by the runtime: run a
    // script that imports it from the DPM-like `env/packages` layout.
    let script = tmp.path().join("use_math.dc");
    fs::write(
        &script,
        "import math_native\nprint(math_native.add(2, 3))\n",
    )
    .unwrap();
    let out = Command::new(bin())
        .arg(&script)
        .arg("--headless")
        .arg("--lib")
        .arg(&lib)
        .output()
        .unwrap();
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    assert!(stdout(&out).contains('5'), "stdout: {}", stdout(&out));
}

#[test]
fn external_extension_is_registered_separately_from_native_source() {
    // The `web` extension is backed by an external native `dataweb` plugin and
    // is only registered when that plugin is actually loadable. Without it,
    // `web` must be absent and the error must say so.
    let out = run(&["--module-info", "web"]);
    assert_eq!(out.status.code(), Some(1));
    assert!(
        stderr(&out).contains("Module 'web' is not registered.")
            || stderr(&out).contains("not registered"),
        "stderr: {}",
        stderr(&out)
    );

    // A `.dcmodule` archive placed in the base dir is discovered and registered
    // with the manifest's name, description and category (extension metadata).
    let Ok(lib) = ensure_math_native_built() else {
        eprintln!("skipping: math_native dylib could not be built");
        return;
    };
    let tmp = TempDir::new().unwrap();
    let staging = tmp.path().join("staging");
    fs::create_dir_all(&staging).unwrap();
    let lib_name = lib.file_name().unwrap().to_string_lossy().to_string();
    fs::copy(&lib, staging.join(&lib_name)).unwrap();
    let manifest = format!(
        r#"{{
  "schema_version": 1,
  "name": "archived_math",
  "version": "0.9.0",
  "abi_version": {{ "major": 1, "minor": 17 }},
  "library": "{lib_name}",
  "description": "Archived arithmetic module",
  "category": "math"
}}"#
    );
    fs::write(staging.join("manifest.json"), manifest).unwrap();
    let archive_path = tmp.path().join("archived_math.dcmodule");
    data_code::dcmodule::pack_directory(&staging, &archive_path).expect("pack .dcmodule archive");

    let base_s = tmp.path().to_string_lossy().to_string();
    // The dylib inside the archive declares module `math_native` (ABI 1.17
    // metadata from its descriptor), so loading it registers `math_native`
    // (never duplicated) and the archive's manifest name is not a separate
    // module entry: a registry module exists only when a library was loaded.
    let out = run(&["--base-dir", &base_s, "--list-modules", "--json"]);
    assert!(out.status.success(), "stderr: {}", stderr(&out));
    let parsed: serde_json::Value = serde_json::from_str(&stdout(&out)).unwrap();
    let modules = parsed["modules"].as_array().unwrap();
    let math: Vec<_> = modules
        .iter()
        .filter(|m| m["name"] == "math_native")
        .collect();
    assert_eq!(
        math.len(),
        1,
        "math_native must be registered exactly once: {modules:?}"
    );
    assert_eq!(math[0]["source"], "native");
    assert_eq!(math[0]["description"], "Minimal arithmetic test module");
    assert_eq!(math[0]["version"], "0.1.0");
    assert_eq!(math[0]["category"], "test");
    assert!(
        !modules.iter().any(|m| m["name"] == "archived_math"),
        "archive name must not be registered separately: {modules:?}"
    );
}
