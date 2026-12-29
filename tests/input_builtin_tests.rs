//! Builtin `input()` — unit-level (scripted provider) and end-to-end (real binary).
//!
//! Covers: no args, prompt, `int(input())` / `float(input())`, empty string,
//! Unicode, preserved spaces, EOF, I/O error, REPL and `.dc` file execution.

use std::io::{self, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex};

use data_code::common::error::ErrorType;
use data_code::common::value::Value;
use data_code::infra::websocket::output_capture::OutputCapture;
use data_code::run;
use data_code::vm::io::{with_input_provider, InputProvider, ScriptedInput};
use tempfile::TempDir;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_datacode")
}

/// Run `datacode <args>` with `stdin_data` piped to stdin.
fn run_bin_with_stdin(args: &[&str], stdin_data: &str) -> (std::process::Output, String, String) {
    let mut child = Command::new(bin())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("failed to spawn datacode binary");
    child
        .stdin
        .as_mut()
        .expect("stdin piped")
        .write_all(stdin_data.as_bytes())
        .expect("failed to write stdin");
    let out = child
        .wait_with_output()
        .expect("failed to wait for datacode");
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    (out, stdout, stderr)
}

/// Provider that records prompts and returns a scripted answer.
struct RecordingProvider {
    prompts: Arc<Mutex<Vec<String>>>,
    answer: String,
}

impl InputProvider for RecordingProvider {
    fn read_line(&mut self, prompt: &str) -> io::Result<String> {
        self.prompts.lock().unwrap().push(prompt.to_string());
        Ok(self.answer.clone())
    }
}

fn runtime_message(err: &data_code::common::error::LangError) -> String {
    match err {
        data_code::common::error::LangError::RuntimeError { message, .. } => message.clone(),
        other => format!("{:?}", other),
    }
}

fn assert_string_result(source: &str, lines: &[&str], expected: &str) {
    let result = with_input_provider(Box::new(ScriptedInput::new(lines.iter().copied())), || {
        run(source)
    });
    match result {
        Ok(Value::String(s)) => assert_eq!(s, expected),
        Ok(v) => panic!("expected String, got {:?}", v),
        Err(e) => panic!("unexpected error: {:?}", e),
    }
}

// ---------------------------------------------------------------------------
// In-process tests via the scripted provider
// ---------------------------------------------------------------------------

#[test]
fn input_without_args_reads_line() {
    assert_string_result("input()", &["World"], "World");
}

#[test]
fn input_returns_string_type() {
    let result = with_input_provider(Box::new(ScriptedInput::new(["World"])), || {
        run("typeof(input())")
    });
    assert_eq!(result.unwrap(), Value::String("string".to_string()));
}

#[test]
fn input_with_prompt_returns_line() {
    assert_string_result("input(\"Enter: \")", &["World"], "World");
}

#[test]
fn input_prompt_is_passed_to_provider() {
    let prompts = Arc::new(Mutex::new(Vec::new()));
    let provider = RecordingProvider {
        prompts: Arc::clone(&prompts),
        answer: "World".to_string(),
    };
    let result = with_input_provider(Box::new(provider), || run("x = input(\"Enter: \")\nx"));
    assert_eq!(result.unwrap(), Value::String("World".to_string()));
    assert_eq!(*prompts.lock().unwrap(), vec!["Enter: ".to_string()]);
}

#[test]
fn input_prompt_via_named_argument() {
    let prompts = Arc::new(Mutex::new(Vec::new()));
    let provider = RecordingProvider {
        prompts: Arc::clone(&prompts),
        answer: "World".to_string(),
    };
    let result = with_input_provider(Box::new(provider), || run("input(prompt = \"Name: \")"));
    assert_eq!(result.unwrap(), Value::String("World".to_string()));
    assert_eq!(*prompts.lock().unwrap(), vec!["Name: ".to_string()]);
}

#[test]
fn input_int_conversion() {
    let result = with_input_provider(Box::new(ScriptedInput::new(["42"])), || run("int(input())"));
    assert_eq!(result.unwrap(), Value::Number(42.0));
}

#[test]
fn input_float_conversion() {
    let result = with_input_provider(Box::new(ScriptedInput::new(["3.5"])), || {
        run("float(input())")
    });
    assert_eq!(result.unwrap(), Value::Number(3.5));
}

#[test]
fn input_empty_string_preserved() {
    assert_string_result("input()", &[""], "");
}

#[test]
fn input_unicode_preserved() {
    assert_string_result("input()", &["Привет, мир! 你好"], "Привет, мир! 你好");
}

#[test]
fn input_spaces_preserved() {
    assert_string_result("input()", &["  two  spaces  "], "  two  spaces  ");
}

#[test]
fn input_multiple_lines_consumed_in_order() {
    let result = with_input_provider(
        Box::new(ScriptedInput::new(["first", "second", "third"])),
        || run("a = input()\nb = input()\nc = input()\na + \"|\" + b + \"|\" + c"),
    );
    assert_eq!(
        result.unwrap(),
        Value::String("first|second|third".to_string())
    );
}

#[test]
fn input_eof_returns_empty_string() {
    // ScriptedInput yields "" once its lines are exhausted (EOF semantics).
    assert_string_result("input()", &[], "");
    let result = with_input_provider(Box::new(ScriptedInput::new(Vec::<String>::new())), || {
        run("x = input()\ntypeof(x)")
    });
    assert_eq!(result.unwrap(), Value::String("string".to_string()));
}

#[test]
fn input_io_error_surfaces_as_io_error() {
    let mut provider = ScriptedInput::new(Vec::<String>::new());
    provider.push_error(io::Error::other("boom"));
    let result = with_input_provider(Box::new(provider), || run("input()"));
    let err = result.expect_err("I/O failure must surface as an error");
    assert_eq!(err.error_type(), Some(&ErrorType::IOError));
    assert!(
        runtime_message(&err).contains("IOError: input() failed: boom"),
        "unexpected message: {}",
        runtime_message(&err)
    );
}

#[test]
fn input_io_error_is_catchable() {
    let mut provider = ScriptedInput::new(Vec::<String>::new());
    provider.push_error(io::Error::other("boom"));
    let result = with_input_provider(Box::new(provider), || {
        run("r = \"\"\ntry {\n    input()\n} catch e {\n    r = \"caught\"\n}\nr")
    });
    assert_eq!(result.unwrap(), Value::String("caught".to_string()));
}

#[test]
fn input_non_string_prompt_is_type_error() {
    let result = with_input_provider(Box::new(ScriptedInput::new(["x"])), || run("input(5)"));
    let err = result.expect_err("non-string prompt must fail");
    assert_eq!(err.error_type(), Some(&ErrorType::TypeError));
    assert!(
        runtime_message(&err).contains("TypeError: input() prompt must be a string, got number"),
        "unexpected message: {}",
        runtime_message(&err)
    );
}

#[test]
fn input_too_many_args_is_type_error() {
    let result = with_input_provider(Box::new(ScriptedInput::new(["x"])), || run("input(1, 2)"));
    let err = result.expect_err("too many arguments must fail");
    assert_eq!(err.error_type(), Some(&ErrorType::TypeError));
    assert!(
        runtime_message(&err).contains("TypeError: input() expected at most 1 argument, got 2"),
        "unexpected message: {}",
        runtime_message(&err)
    );
}

#[test]
fn input_prompt_is_written_to_output_capture() {
    let capture = OutputCapture::new();
    let prompts = Arc::new(Mutex::new(Vec::new()));
    let provider = RecordingProvider {
        prompts: Arc::clone(&prompts),
        answer: "World".to_string(),
    };
    // `OutputCapture` is thread-local: enable capture on the same thread that
    // runs the program (each `#[test]` runs on its own thread).
    capture.set_capture(true);
    let write_result = with_input_provider(Box::new(provider), || {
        data_code::vm::io::write_prompt("Prompt: ")
    });
    let captured = capture.get_output();
    capture.set_capture(false);
    write_result.expect("prompt write must succeed");
    assert_eq!(captured, "Prompt: ");
}

#[test]
fn input_prompt_reaches_capture_during_program_run() {
    // End-to-end capture check: a program calling `input(prompt)` with
    // capture active on the current thread. The provider prints the prompt via
    // `write_prompt`, which routes it into the capture buffer instead of
    // stdout while capture is enabled.
    struct PromptWritingProvider {
        prompts: Arc<Mutex<Vec<String>>>,
        answer: String,
    }
    impl InputProvider for PromptWritingProvider {
        fn read_line(&mut self, prompt: &str) -> io::Result<String> {
            self.prompts.lock().unwrap().push(prompt.to_string());
            data_code::vm::io::write_prompt(prompt)?;
            Ok(self.answer.clone())
        }
    }

    let capture = OutputCapture::new();
    let prompts = Arc::new(Mutex::new(Vec::new()));
    let provider = PromptWritingProvider {
        prompts: Arc::clone(&prompts),
        answer: "World".to_string(),
    };
    capture.set_capture(true);
    let result = with_input_provider(Box::new(provider), || run("x = input(\"Prompt: \")\nx"));
    let captured = capture.get_output();
    capture.set_capture(false);
    assert_eq!(result.unwrap(), Value::String("World".to_string()));
    assert_eq!(*prompts.lock().unwrap(), vec!["Prompt: ".to_string()]);
    assert_eq!(captured, "Prompt: ");
}

// ---------------------------------------------------------------------------
// End-to-end tests: `.dc` file and REPL through the real binary
// ---------------------------------------------------------------------------

fn write_script(dir: &Path, name: &str, source: &str) -> std::path::PathBuf {
    let path = dir.join(name);
    std::fs::write(&path, source).expect("failed to write script");
    path
}

#[test]
fn dc_file_reads_input_and_flushes_prompt() {
    let dir = TempDir::new().unwrap();
    let script = write_script(
        dir.path(),
        "read_input.dc",
        "name = input(\"Enter: \")\nprint(name)\n",
    );
    let (out, stdout, stderr) =
        run_bin_with_stdin(&[script.to_str().unwrap(), "--headless"], "World\n");
    assert!(out.status.success(), "stderr: {}", stderr);
    assert_eq!(stdout, "Enter: World\n");
}

#[test]
fn dc_file_int_and_float_input() {
    let dir = TempDir::new().unwrap();
    let script = write_script(
        dir.path(),
        "numbers.dc",
        "a = int(input())\nb = float(input())\nprint(a + 1)\nprint(b * 2)\n",
    );
    let (out, stdout, stderr) =
        run_bin_with_stdin(&[script.to_str().unwrap(), "--headless"], "41\n2.5\n");
    assert!(out.status.success(), "stderr: {}", stderr);
    assert_eq!(stdout, "42\n5\n");
}

#[test]
fn dc_file_preserves_spaces_and_unicode() {
    let dir = TempDir::new().unwrap();
    let script = write_script(dir.path(), "text.dc", "print(input())\n");
    let (out, stdout, stderr) = run_bin_with_stdin(
        &[script.to_str().unwrap(), "--headless"],
        "  Привет, мир!  \n",
    );
    assert!(out.status.success(), "stderr: {}", stderr);
    assert_eq!(stdout, "  Привет, мир!  \n");
}

#[test]
fn dc_file_eof_returns_empty_string() {
    let dir = TempDir::new().unwrap();
    let script = write_script(
        dir.path(),
        "eof.dc",
        "x = input()\nprint(typeof(x))\nprint(len(x))\n",
    );
    let (out, stdout, stderr) = run_bin_with_stdin(&[script.to_str().unwrap(), "--headless"], "");
    assert!(out.status.success(), "stderr: {}", stderr);
    assert_eq!(stdout, "string\n0\n");
}

#[test]
fn dc_file_crlf_input_is_stripped() {
    let dir = TempDir::new().unwrap();
    let script = write_script(dir.path(), "crlf.dc", "print(input())\n");
    let (out, stdout, stderr) =
        run_bin_with_stdin(&[script.to_str().unwrap(), "--headless"], "hello\r\n");
    assert!(out.status.success(), "stderr: {}", stderr);
    assert_eq!(stdout, "hello\n");
}

#[test]
fn dc_file_without_prompt_prints_nothing_extra() {
    let dir = TempDir::new().unwrap();
    let script = write_script(dir.path(), "silent.dc", "print(input())\n");
    let (out, stdout, stderr) =
        run_bin_with_stdin(&[script.to_str().unwrap(), "--headless"], "quiet\n");
    assert!(out.status.success(), "stderr: {}", stderr);
    assert_eq!(stdout, "quiet\n");
}

#[test]
fn repl_reads_input_and_prints_value() {
    let (out, stdout, stderr) = run_bin_with_stdin(&["--headless"], "print(input())\nhello\n");
    assert!(out.status.success(), "stderr: {}", stderr);
    // The REPL prints the `hello` line that the compiled expression printed.
    assert!(
        stdout.contains("hello"),
        "REPL output did not contain the input line: {:?}\nstderr: {:?}",
        stdout,
        stderr
    );
}

#[test]
fn repl_prompt_is_shown() {
    let (out, stdout, stderr) =
        run_bin_with_stdin(&["--headless"], "print(input(\"P: \"))\nvalue\n");
    assert!(out.status.success(), "stderr: {}", stderr);
    assert!(
        stdout.contains("P: "),
        "REPL output did not contain prompt: {:?}\nstderr: {:?}",
        stdout,
        stderr
    );
    assert!(
        stdout.contains("value"),
        "REPL output did not contain input value: {:?}\nstderr: {:?}",
        stdout,
        stderr
    );
}

#[test]
fn repl_input_eof_returns_empty_string() {
    // `print(input())` followed by EOF: the REPL line loop reads the expression
    // line, then the nested input() read hits EOF and yields "".
    let (out, stdout, stderr) = run_bin_with_stdin(&["--headless"], "print(typeof(input()))\n");
    assert!(out.status.success(), "stderr: {}", stderr);
    assert!(
        stdout.contains("string"),
        "expected `string` from typeof(input()) on EOF: {:?}\nstderr: {:?}",
        stdout,
        stderr
    );
}
