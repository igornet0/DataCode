//! Lightweight architecture checks (no new magic native indices drift, ABI policy present).

use data_code::abi_policy;
use data_code::vm::native_indices;

#[test]
fn host_abi_version_is_nonzero() {
    let v = abi_policy::host_abi_version();
    assert!(v.major > 0 || v.minor > 0);
}

#[test]
fn abi_policy_rejects_absurd_version() {
    use data_code::abi::AbiVersion;
    let ancient = AbiVersion {
        major: 65535,
        minor: 65535,
    };
    assert!(abi_policy::ensure_module_abi_compatible(&ancient).is_err());
}

#[test]
fn builtin_native_indices_stable_entrypoints() {
    assert_eq!(native_indices::builtin::PRINT, 0);
    assert_eq!(native_indices::builtin::RANGE, 2);
    assert_eq!(native_indices::builtin::LEN, 1);
    assert_eq!(native_indices::builtin::PUSH, 41);
    const { assert!(native_indices::builtin::PRINT < native_indices::builtin::LEN) };
}

#[test]
fn src_lib_contains_only_importable_library_directories() {
    use data_code::vm::modules::BUILTIN_MODULE_NAMES;
    use std::path::PathBuf;

    let lib_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("src")
        .join("lib");
    let mut entries: Vec<String> = std::fs::read_dir(&lib_dir)
        .expect("read src/lib")
        .map(|e| {
            e.expect("dir entry")
                .file_name()
                .to_string_lossy()
                .to_string()
        })
        .collect();
    entries.sort();

    // Every entry must be a directory backed by a registered, importable module.
    for entry in &entries {
        let path = lib_dir.join(entry);
        assert!(
            path.is_dir(),
            "src/lib/{entry} must be an importable library directory, not a file"
        );
        assert!(
            BUILTIN_MODULE_NAMES.contains(&entry.as_str()),
            "src/lib/{entry} is not a registered importable module"
        );
    }

    // Legacy / infrastructure components moved out of src/lib.
    for removed in [
        "archive",
        "async_bridge.rs",
        "datasource",
        "file_io",
        "route_decorator.rs",
        "ws_route_decorator.rs",
        "sqlite_export",
        "ws",
        "datacode_server",
    ] {
        assert!(
            !lib_dir.join(removed).exists(),
            "src/lib/{removed} must not exist"
        );
    }
}
