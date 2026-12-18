//! Headless execution + `plot.save()` PNG export tests.
//!
//! These tests exercise the code paths used when DataCode runs without a display
//! server: no `winit` event loop, no plot system, charts rendered offscreen and
//! encoded as PNG.

use data_code::infra::cli;
use data_code::{run, Value};
use std::collections::HashSet;
use std::path::Path;
use std::process::Command;
use tempfile::TempDir;

fn write_plot_script(dir: &Path, name: &str) -> std::path::PathBuf {
    let script = dir.join(name);
    std::fs::write(
        &script,
        r#"
import plot

plot.line([1, 2, 3, 4], [4, 1, 3, 2], true, color="blue")
plot.save("cli_plot.png")
print("headless-ok")
"#,
    )
    .unwrap();
    script
}

#[test]
fn cli_runs_plot_script_in_headless_mode() {
    let dir = TempDir::new().unwrap();
    let script = write_plot_script(dir.path(), "cli.dc");

    let output = Command::new(env!("CARGO_BIN_EXE_datacode"))
        .arg(&script)
        .arg("--headless")
        .current_dir(dir.path())
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .output()
        .expect("failed to run datacode binary");

    assert!(
        output.status.success(),
        "headless run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("headless-ok"));
    assert!(dir.path().join("cli_plot.png").is_file());
}

#[cfg(target_os = "linux")]
#[test]
fn cli_auto_detects_headless_without_display() {
    let dir = TempDir::new().unwrap();
    let script = write_plot_script(dir.path(), "auto.dc");

    let output = Command::new(env!("CARGO_BIN_EXE_datacode"))
        .arg(&script)
        .current_dir(dir.path())
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .output()
        .expect("failed to run datacode binary");

    assert!(
        output.status.success(),
        "auto headless run failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(dir.path().join("cli_plot.png").is_file());
}

#[test]
fn cli_show_fails_clearly_in_headless_mode() {
    let dir = TempDir::new().unwrap();
    let script = dir.path().join("show.dc");
    std::fs::write(
        &script,
        "import plot\nplot.line([1, 2], [2, 1])\nplot.show()\n",
    )
    .unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_datacode"))
        .arg(&script)
        .arg("--headless")
        .current_dir(dir.path())
        .env_remove("DISPLAY")
        .env_remove("WAYLAND_DISPLAY")
        .output()
        .expect("failed to run datacode binary");

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("plot.show() is unavailable in headless mode"),
        "unexpected stderr: {}",
        stderr
    );
}

fn run_ok(source: &str) -> Value {
    run(source).unwrap_or_else(|e| panic!("execution failed: {}", e))
}

fn run_err(source: &str) -> String {
    match run(source) {
        Ok(value) => panic!("expected error, got {:?}", value),
        Err(e) => format!("{}", e),
    }
}

#[test]
fn resolve_headless_honours_override() {
    assert!(cli::resolve_headless(Some(true)));
    assert!(!cli::resolve_headless(Some(false)));
}

#[test]
fn display_detection_matches_platform() {
    use std::ffi::OsStr;

    #[cfg(target_os = "linux")]
    {
        assert!(!cli::display_available_with(None, None));
        assert!(cli::display_available_with(Some(OsStr::new(":0")), None));
        assert!(cli::display_available_with(
            None,
            Some(OsStr::new("wayland-0"))
        ));
    }

    #[cfg(not(target_os = "linux"))]
    {
        let _ = OsStr::new("");
        assert!(cli::display_available_with(None, None));
    }
}

#[test]
fn headless_script_runs_math_and_output() {
    // Plain scripts must work without any plot system / event loop.
    let value = run_ok("let x = 6 * 7\nx + 1");
    match value {
        Value::Number(n) => assert_eq!(n, 43.0),
        other => panic!("unexpected value: {:?}", other),
    }
}

#[test]
fn plot_save_writes_decodable_png_with_content() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("line.png");
    let path_str = path.to_string_lossy().replace('\\', "/");

    run_ok(&format!(
        r#"
import plot

x = [1, 2, 3, 4, 5]
y = [2, 4, 1, 6, 3]
plot.xlabel("Time")
plot.ylabel("Value")
plot.line(x, y, true, color="blue")
plot.save("{path}")
"#,
        path = path_str
    ));

    assert!(path.is_file(), "PNG file was not created at {:?}", path);

    let image = image::open(&path).expect("saved file must decode as an image");
    let rgba = image.to_rgba8();
    assert_eq!((rgba.width(), rgba.height()), (800, 600));

    // Content check: a real chart, not a blank canvas or screenshot.
    let mut distinct = HashSet::new();
    let mut non_background = 0usize;
    for pixel in rgba.pixels() {
        let [r, g, b, a] = pixel.0;
        assert_eq!(a, 255, "PNG must be fully opaque");
        distinct.insert((r, g, b));
        if (r, g, b) != (30, 30, 30) {
            non_background += 1;
        }
    }

    assert!(
        distinct.contains(&(30, 30, 30)),
        "expected chart background color"
    );
    assert!(
        distinct.len() > 50,
        "expected many colors (axes/lines/labels), got {}",
        distinct.len()
    );
    assert!(
        non_background > 1000,
        "expected chart content beyond background, got {} pixels",
        non_background
    );
}

#[test]
fn plot_save_supports_bar_pie_and_heatmap() {
    let dir = TempDir::new().unwrap();

    for (name, body) in [
        (
            "bar",
            r#"
plot.bar(["a", "b", "c"], [3, 7, 5])
plot.save("PATH")
"#,
        ),
        (
            "pie",
            r#"
plot.pie(["a", "b", "c"], [3, 7, 5])
plot.save("PATH")
"#,
        ),
        (
            "heatmap",
            r#"
plot.heatmap([[1, 2], [3, 4]])
plot.save("PATH")
"#,
        ),
    ] {
        let path = dir.path().join(format!("{}.png", name));
        let path_str = path.to_string_lossy().replace('\\', "/");
        let source = format!("import plot\n{}", body.replace("PATH", &path_str));
        run_ok(&source);

        let image =
            image::open(&path).unwrap_or_else(|e| panic!("{} chart PNG must decode: {}", name, e));
        assert!(image.width() > 0 && image.height() > 0);
    }
}

#[test]
fn plot_save_figure_uses_figsize() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("figure.png");
    let path_str = path.to_string_lossy().replace('\\', "/");

    run_ok(&format!(
        r#"
import plot

fig = plot.subplots(2, 2, (6, 4))
fig.axes[0][0].set_title("A")
fig.axes[1][1].set_title("B")
plot.save(fig, "{path}")
"#,
        path = path_str
    ));

    let image = image::open(&path).expect("figure PNG must decode");
    // `figsize * 100`, matching the GUI window sizing for figures.
    assert_eq!((image.width(), image.height()), (600, 400));
}

#[test]
fn plot_show_reports_headless_error() {
    let message = run_err(
        r#"
import plot

plot.line([1, 2, 3], [1, 2, 3])
plot.show()
"#,
    );

    assert!(
        message.contains("plot.show() is unavailable in headless mode"),
        "unexpected error: {}",
        message
    );
    assert!(
        message.contains("plot.save"),
        "error must suggest plot.save: {}",
        message
    );
}

#[test]
fn plot_wait_reports_headless_error() {
    let message = run_err(
        r#"
import plot

plot.wait(0)
"#,
    );

    assert!(
        message.contains("plot.wait() is unavailable in headless mode"),
        "unexpected error: {}",
        message
    );
}

#[test]
fn plot_save_reports_write_error() {
    let dir = TempDir::new().unwrap();
    // Directory does not exist: the write must fail with a clear message.
    let path = dir.path().join("missing").join("plot.png");
    let path_str = path.to_string_lossy().replace('\\', "/");

    let message = run_err(&format!(
        r#"
import plot

plot.line([1, 2, 3], [3, 2, 1])
plot.save("{path}")
"#,
        path = path_str
    ));

    assert!(
        message.contains("Cannot save plot: failed to write file"),
        "unexpected error: {}",
        message
    );
    assert!(!Path::new(&path).exists());
}

#[test]
fn plot_save_without_data_reports_error() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("empty.png");
    let path_str = path.to_string_lossy().replace('\\', "/");

    let message = run_err(&format!(
        r#"
import plot

plot.save("{path}")
"#,
        path = path_str
    ));

    assert!(
        message.contains("Cannot save plot: no plot data available"),
        "unexpected error: {}",
        message
    );
    assert!(!Path::new(&path).exists());
}

#[test]
fn plot_save_requires_path() {
    let message = run_err(
        r#"
import plot

plot.save()
"#,
    );

    assert!(
        message.contains("plot.save() expects a file path"),
        "unexpected error: {}",
        message
    );
}
