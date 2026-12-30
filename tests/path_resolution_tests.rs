//! Regression tests for the unified path resolver.
//!
//! Contract:
//! - relative paths in a script resolve against the script directory;
//! - relative paths in the REPL resolve against the process working directory;
//! - absolute paths are used unchanged;
//! - lexical path values (`path(...)`, `path_parent`) stay unchanged, while
//!   filesystem operations and predicates use the resolver.

use data_code::{run_with_base_path, run_with_vm_with_policy, PermissionPolicy, Value};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use tempfile::TempDir;

static SEQ: AtomicU64 = AtomicU64::new(0);

fn unique_name(prefix: &str) -> String {
    let id = SEQ.fetch_add(1, Ordering::Relaxed);
    format!("dc_path_test_{}_{}_{}", std::process::id(), id, prefix)
}

fn dc_string_path(path: &Path) -> String {
    path.to_string_lossy()
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
}

fn assert_true(value: Value, context: &str) {
    match value {
        Value::Bool(true) => {}
        other => panic!("{context}: expected Bool(true), got {other:?}"),
    }
}

/// Removes files a failing (pre-fix) test could create in the repository CWD or a
/// fixture directory, so tests never leave artifacts behind.
struct FileCleanup(Vec<PathBuf>);

impl FileCleanup {
    fn new(paths: Vec<PathBuf>) -> Self {
        let guard = Self(paths);
        guard.cleanup();
        guard
    }

    fn cleanup(&self) {
        for path in &self.0 {
            let _ = fs::remove_file(path);
        }
    }
}

impl Drop for FileCleanup {
    fn drop(&mut self) {
        self.cleanup();
    }
}

#[test]
fn script_relative_file_operations_use_base_directory() {
    let base = TempDir::new().expect("tempdir");
    fs::create_dir_all(base.path().join("nested")).unwrap();

    let cwd = std::env::current_dir().expect("cwd");
    let note = unique_name("note.txt");
    let path_note = unique_name("path_note.txt");
    let saved = format!("{}.csv", unique_name("saved"));

    let _cleanup = FileCleanup::new(vec![
        base.path().join(&note),
        base.path().join(&path_note),
        base.path().join(&saved),
        cwd.join(&note),
        cwd.join(&path_note),
        cwd.join(&saved),
    ]);

    let src = r#"
import system

system.fs.write("__NOTE__", "hello")
system.fs.write(path("__PATH_NOTE__"), "world")

t = table([[1, "alpha"]], ["id", "name"])
save(t, "__SAVED__")

r1 = system.fs.read("__NOTE__")
r2 = system.fs.read(path("__PATH_NOTE__"))

found_in_listing = false
for entry in list_files(path(".")) {
    if path_name(entry) == "__NOTE__" {
        found_in_listing = path_exists(entry) and path_is_file(entry)
    }
}

ok = r1 == "hello" and r2 == "world"
ok = ok and path_exists(path("__SAVED__")) and path_is_file(path("__SAVED__"))
ok = ok and path_exists(path("nested/../__NOTE__")) and path_is_file(path("nested/../__NOTE__"))
ok = ok and path_is_dir(path("nested"))
ok = ok and !path_exists(path("missing_file.txt"))
ok = ok and !path_is_file(path("nested"))
ok = ok and found_in_listing
ok
"#
    .replace("__NOTE__", &note)
    .replace("__PATH_NOTE__", &path_note)
    .replace("__SAVED__", &saved);

    let result = run_with_base_path(&src, base.path()).expect("script execution");
    assert_true(result, "script-relative operations");

    assert_eq!(
        fs::read_to_string(base.path().join(&note)).expect("note next to script"),
        "hello"
    );
    assert_eq!(
        fs::read_to_string(base.path().join(&path_note)).expect("path note next to script"),
        "world"
    );
    assert!(
        base.path().join(&saved).is_file(),
        "saved table next to script"
    );
    assert!(
        !cwd.join(&note).exists(),
        "write must not land in process CWD"
    );
    assert!(
        !cwd.join(&path_note).exists(),
        "path write must not land in process CWD"
    );
    assert!(
        !cwd.join(&saved).exists(),
        "save must not land in process CWD"
    );
}

#[test]
fn cli_script_relative_paths_ignore_launch_directory() {
    let root = TempDir::new().expect("tempdir");
    let script_dir = root.path().join("script dir");
    let launch_dir = root.path().join("launch dir");
    fs::create_dir_all(&script_dir).unwrap();
    fs::create_dir_all(&launch_dir).unwrap();

    let script = script_dir.join("main.dc");
    fs::write(
        &script,
        r#"
import system

system.fs.write("cli_note.txt", "cli-data")
save("cli-save", "cli_saved.txt")

found = false
for entry in list_files(path(".")) {
    if path_name(entry) == "cli_note.txt" {
        found = path_exists(entry) and path_is_file(entry)
    }
}

print(system.fs.read("cli_note.txt"))
print(path_exists(path("cli_saved.txt")))
print(path_is_file(path("cli_note.txt")))
print(path_is_dir(path(".")))
print(path_exists(path("cli_note.txt")) and found)
"#,
    )
    .unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_datacode"))
        .arg(&script)
        .arg("--headless")
        .current_dir(&launch_dir)
        .output()
        .expect("run datacode CLI");
    assert!(
        output.status.success(),
        "CLI failed\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    assert_eq!(
        fs::read_to_string(script_dir.join("cli_note.txt")).expect("CLI write beside script"),
        "cli-data"
    );
    assert!(script_dir.join("cli_saved.txt").is_file());
    assert!(!launch_dir.join("cli_note.txt").exists());
    assert!(!launch_dir.join("cli_saved.txt").exists());

    let stdout = String::from_utf8_lossy(&output.stdout);
    let lines: Vec<&str> = stdout
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    assert!(lines.contains(&"cli-data"), "stdout: {stdout}");
    assert!(
        lines.iter().filter(|l| **l == "true").count() >= 4,
        "stdout: {stdout}"
    );
}

#[test]
fn repl_relative_paths_use_process_working_directory() {
    let work = TempDir::new().expect("tempdir");
    let name = unique_name("repl.txt");

    let mut child = Command::new(env!("CARGO_BIN_EXE_datacode"))
        .arg("--headless")
        .current_dir(work.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("start REPL");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        writeln!(stdin, "save(\"repl-data\", \"{name}\")").unwrap();
        writeln!(stdin, "path_exists(path(\"{name}\"))").unwrap();
        writeln!(stdin, "read(\"{name}\")").unwrap();
        writeln!(stdin, "exit").unwrap();
    }
    let output = child.wait_with_output().expect("REPL output");
    assert!(
        output.status.success(),
        "REPL failed\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    assert_eq!(
        fs::read_to_string(work.path().join(&name)).expect("REPL file in process CWD"),
        "repl-data"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("true"), "REPL stdout: {stdout}");
    assert!(stdout.contains("repl-data"), "REPL stdout: {stdout}");
}

#[test]
fn dot_dot_nested_unicode_and_absolute_paths_resolve_uniformly() {
    let root = TempDir::new().expect("tempdir");
    let base = root.path().join("script");
    let absolute_dir = root.path().join("absolute");
    fs::create_dir_all(base.join("nested")).unwrap();
    fs::create_dir_all(&absolute_dir).unwrap();

    fs::write(root.path().join("outside.txt"), "outside-data").unwrap();
    fs::write(base.join("unicode_файл.txt"), "unicode-data").unwrap();
    fs::write(base.join("nested").join("leaf.txt"), "leaf-data").unwrap();
    let abs_file = absolute_dir.join("absolute.txt");
    fs::write(&abs_file, "absolute-data").unwrap();

    let abs_escaped = dc_string_path(&abs_file);
    let src = format!(
        r#"
import system

parent_read = system.fs.read("../outside.txt")
parent_exists = path_exists(path("../outside.txt")) and path_is_file(path("../outside.txt"))
nested_read = read("nested/../nested/leaf.txt")
unicode_read = system.fs.read("unicode_файл.txt")
unicode_exists = path_exists(path("unicode_файл.txt"))
absolute_read = system.fs.read("{abs}")
absolute_read_path = system.fs.read(path("{abs}"))
absolute_exists = path_exists(path("{abs}")) and path_is_file(path("{abs}"))

parent_read == "outside-data" and parent_exists and nested_read == "leaf-data" and unicode_read == "unicode-data" and unicode_exists and absolute_read == "absolute-data" and absolute_read_path == "absolute-data" and absolute_exists
"#,
        abs = abs_escaped,
    );
    let result = run_with_base_path(&src, &base).expect("path execution");
    assert_true(result, "dot-dot, unicode and absolute paths");
}

#[test]
fn path_properties_keep_lexical_values_but_check_resolved_files() {
    let base = TempDir::new().expect("tempdir");
    fs::create_dir_all(base.path().join("sub")).unwrap();
    fs::write(base.path().join("sub").join("data.txt"), "content").unwrap();

    let src = r#"
p = path("sub/data.txt")
p.exists and p.is_file and !p.is_dir and p.name == "data.txt" and p.extension == "txt" and p.parent == path("sub") and path_parent(path("sub/data.txt")) == path("sub")
"#;
    let result = run_with_base_path(src, base.path()).expect("path property execution");
    assert_true(result, "lexical path values + resolved property checks");
}

#[test]
fn empty_paths_stay_empty_and_do_not_resolve_to_base() {
    let base = TempDir::new().expect("tempdir");
    let src = r#"
!path_exists(path("")) and !path_is_file(path("")) and !path_is_dir(path("")) and path_name(path("")) == ""
"#;
    let result = run_with_base_path(src, base.path()).expect("empty path execution");
    assert_true(result, "empty path must not resolve to base directory");
}

#[cfg(unix)]
#[test]
fn symlinks_and_symlinked_directories_resolve_relative_to_base() {
    use std::os::unix::fs::symlink;

    let base = TempDir::new().expect("tempdir");
    fs::create_dir_all(base.path().join("real_dir")).unwrap();
    fs::write(
        base.path().join("real_dir").join("file.txt"),
        "symlink-data",
    )
    .unwrap();
    symlink("real_dir/file.txt", base.path().join("link.txt")).unwrap();
    symlink("real_dir", base.path().join("link_dir")).unwrap();

    let src = r#"
import system

file_ok = path_exists(path("link.txt")) and path_is_file(path("link.txt")) and system.fs.read("link.txt") == "symlink-data"
dir_ok = path_is_dir(path("link_dir")) and path_exists(path("link_dir/file.txt"))
leaf_ok = read(path("link_dir/file.txt")) == "symlink-data"
file_ok and dir_ok and leaf_ok
"#;
    let result = run_with_base_path(src, base.path()).expect("symlink execution");
    assert_true(result, "symlinks relative to base");
}

#[test]
fn archive_and_sqlite_relative_paths_use_base_directory() {
    let base = TempDir::new().expect("tempdir");
    let cwd = std::env::current_dir().expect("cwd");

    // Create a small zip fixture next to the script.
    let zip_path = base.path().join("input.zip");
    {
        use zip::write::SimpleFileOptions;
        use zip::ZipWriter;
        let file = fs::File::create(&zip_path).unwrap();
        let mut zip = ZipWriter::new(file);
        let opts = SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
        zip.start_file("inner.txt", opts).unwrap();
        zip.write_all(b"inside-archive").unwrap();
        zip.finish().unwrap();
    }

    let db_name = format!("{}.sqlite", unique_name("db"));
    let _cleanup = FileCleanup::new(vec![
        cwd.join(&db_name),
        cwd.join("extracted").join("inner.txt"),
    ]);

    let src = r#"
from database_engine import engine

z = archive("input.zip")
text = z.read_text("inner.txt")
z.extract("extracted")
z.close()
db = engine("sqlite:///__DB__", false, false, 5, 10)
text == "inside-archive" and path_exists(path("extracted/inner.txt")) and db != null
"#
    .replace("__DB__", &db_name);

    let result = run_with_base_path(&src, base.path()).expect("archive/sqlite execution");
    assert_true(result, "archive and sqlite relative paths");

    assert_eq!(
        fs::read_to_string(base.path().join("extracted").join("inner.txt"))
            .expect("archive extracted next to script"),
        "inside-archive"
    );
    assert!(
        base.path().join(&db_name).is_file(),
        "sqlite database must be created next to script"
    );
    assert!(
        !cwd.join(&db_name).exists(),
        "sqlite database must not be created in process CWD"
    );
}

#[test]
fn restricted_policy_still_denies_system_fs_read_and_write() {
    let dir = TempDir::new().expect("tempdir");
    let source_file = dir.path().join("secret.txt");
    let denied_write = dir.path().join("denied.txt");
    fs::write(&source_file, "secret-data").unwrap();

    let src = format!(
        r#"
import system

r = system.fs.read(path("{read_path}"))
w = system.fs.write(path("{write_path}"), "changed")
r == "permission denied: fs.read" and w == "permission denied: fs.write"
"#,
        read_path = dc_string_path(&source_file),
        write_path = dc_string_path(&denied_write),
    );

    let (result, _vm) =
        run_with_vm_with_policy(&src, PermissionPolicy::Restricted).expect("restricted run");
    assert_true(result, "restricted policy denial");
    assert_eq!(fs::read_to_string(&source_file).unwrap(), "secret-data");
    assert!(
        !denied_write.exists(),
        "restricted write must not create a file"
    );
}
