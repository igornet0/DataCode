//! Line-oriented input abstraction for the builtin `input()` function.
//!
//! The builtin reads a single line from the process standard input by default
//! (buffered through [`std::io::BufRead`]). Tests and future embedding hosts can
//! swap the source for the current thread via [`set_input_provider`] /
//! [`with_input_provider`]; the REPL and `.dc` script execution share the same
//! code path, so both get identical prompt/EOF/error semantics.
//!
//! Note: `input()` always reads from the *process* stdin (stdout for prompts),
//! not from a separate simulated terminal. In a pipe/REPL this means the same
//! stream that launched the process.

use std::cell::RefCell;
use std::io::{self, BufRead, Write};

/// Source of a single line of user input.
///
/// Implementations print the prompt themselves (including flushing) and return
/// the next line **without** the trailing line terminator (`\n` or `\r\n`).
/// Other whitespace is preserved verbatim.
pub trait InputProvider {
    /// Print `prompt` (if non-empty), flush it, then read one line.
    ///
    /// Returns `Ok("")` on EOF (matches Python's `input()` behaviour: EOF yields
    /// an empty string). I/O failures are returned as `Err` and surface as
    /// `IOError` from the DataCode program.
    fn read_line(&mut self, prompt: &str) -> io::Result<String>;
}

/// Default provider backed by the real process stdin/stdout.
///
/// `io::Stdin` itself holds the internal line buffer (`BufReader<StdinRaw>`), so
/// locking it per call reuses that single buffer instead of allocating one.
/// The prompt is written to stdout and flushed before reading.
pub struct StdInputProvider;

impl InputProvider for StdInputProvider {
    fn read_line(&mut self, prompt: &str) -> io::Result<String> {
        write_prompt(prompt)?;
        let mut line = String::new();
        let stdin = io::stdin();
        let n = stdin.lock().read_line(&mut line)?;
        if n == 0 {
            return Ok(String::new());
        }
        strip_line_terminator(&mut line);
        Ok(line)
    }
}

/// Write `prompt` to stdout (if any) and flush it immediately so interactive
/// terminals show it before blocking on the read.
///
/// When `OutputCapture` is active (e.g. `eval` from the WebSocket server), the
/// prompt is appended to the captured output buffer instead of stdout.
pub fn write_prompt(prompt: &str) -> io::Result<()> {
    use crate::infra::websocket::output_capture::OutputCapture;
    if OutputCapture::is_capturing() {
        OutputCapture::write_output_raw(prompt);
        return Ok(());
    }
    if prompt.is_empty() {
        return Ok(());
    }
    let stdout = io::stdout();
    let mut lock = stdout.lock();
    lock.write_all(prompt.as_bytes())?;
    lock.flush()
}

/// Strip a single trailing `\n` or `\r\n`. Leaves all other spaces intact,
/// including leading/trailing `\t` and spaces (e.g. `"  a b  "` stays as-is).
pub fn strip_line_terminator(line: &mut String) {
    if line.ends_with('\n') {
        line.pop();
        if line.ends_with('\r') {
            line.pop();
        }
    }
}

thread_local! {
    static INPUT_OVERRIDE: RefCell<Option<Box<dyn InputProvider>>> = const { RefCell::new(None) };
}

/// Install a custom provider for the current thread. Returns any previous one.
pub fn set_input_provider(provider: Box<dyn InputProvider>) -> Option<Box<dyn InputProvider>> {
    INPUT_OVERRIDE.with(|slot| slot.borrow_mut().replace(provider))
}

/// Clear the thread-local provider override (restores stdin).
pub fn clear_input_provider() {
    INPUT_OVERRIDE.with(|slot| {
        slot.borrow_mut().take();
    });
}

/// Run `f` with a provider installed for the current thread, always restoring
/// the previous provider afterwards (even on panic).
pub fn with_input_provider<R, F>(provider: Box<dyn InputProvider>, f: F) -> R
where
    F: FnOnce() -> R,
{
    struct Restore(Option<Box<dyn InputProvider>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = self.0.take();
            INPUT_OVERRIDE.with(|slot| {
                *slot.borrow_mut() = prev;
            });
        }
    }
    let prev = set_input_provider(provider);
    let _guard = Restore(prev);
    f()
}

/// Read one line using the active provider (override if installed, otherwise
/// process stdin). This is the single entry point used by `native_input`.
pub fn read_line(prompt: &str) -> io::Result<String> {
    let has_override = INPUT_OVERRIDE.with(|slot| slot.borrow().is_some());
    if has_override {
        INPUT_OVERRIDE.with(|slot| {
            // Re-borrow only for the duration of the read so the provider can be
            // replaced/cleared by the caller outside of this call.
            let mut guard = slot.borrow_mut();
            match guard.as_mut() {
                Some(provider) => provider.read_line(prompt),
                None => StdInputProvider.read_line(prompt),
            }
        })
    } else {
        StdInputProvider.read_line(prompt)
    }
}

/// In-memory provider used by tests and embedders that script the answers:
/// lines are consumed in order; once exhausted, reads report EOF (`""`).
pub struct ScriptedInput {
    lines: std::collections::VecDeque<Result<String, io::Error>>,
    /// Prompts passed to [`InputProvider::read_line`], for assertions.
    pub prompts: Vec<String>,
}

impl ScriptedInput {
    pub fn new<I, S>(lines: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            lines: lines.into_iter().map(|s| Ok(s.into())).collect(),
            prompts: Vec::new(),
        }
    }

    /// Append a provider error to be returned by a later read.
    pub fn push_error(&mut self, err: io::Error) {
        self.lines.push_back(Err(err));
    }
}

impl InputProvider for ScriptedInput {
    fn read_line(&mut self, prompt: &str) -> io::Result<String> {
        self.prompts.push(prompt.to_string());
        match self.lines.pop_front() {
            Some(Ok(s)) => Ok(s),
            Some(Err(e)) => Err(e),
            None => Ok(String::new()),
        }
    }
}

/// Adapter over any [`BufRead`] (pipes, in-memory buffers, alternate terminals).
/// The inner reader is buffered once for the lifetime of the adapter.
pub struct BufferedInput<R: BufRead> {
    reader: R,
    pub prompts: Vec<String>,
}

impl<R: BufRead> BufferedInput<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            prompts: Vec::new(),
        }
    }

    /// Read the next line, returning `None` on EOF (no prompt is written).
    pub fn next_line(&mut self) -> io::Result<Option<String>> {
        let mut line = String::new();
        let n = self.reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        strip_line_terminator(&mut line);
        Ok(Some(line))
    }
}

impl<R: BufRead> InputProvider for BufferedInput<R> {
    fn read_line(&mut self, prompt: &str) -> io::Result<String> {
        write_prompt(prompt)?;
        self.prompts.push(prompt.to_string());
        Ok(self.next_line()?.unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_line_terminator_keeps_spaces() {
        let mut lf = String::from("  hello world  \n");
        strip_line_terminator(&mut lf);
        assert_eq!(lf, "  hello world  ");

        let mut crlf = String::from("Привет, мир!\r\n");
        strip_line_terminator(&mut crlf);
        assert_eq!(crlf, "Привет, мир!");

        let mut bare_cr = String::from("abc\r");
        strip_line_terminator(&mut bare_cr);
        assert_eq!(bare_cr, "abc\r");
    }

    #[test]
    fn scripted_provider_reports_prompts_eof_and_errors() {
        let mut p = ScriptedInput::new(["first", ""]);
        p.push_error(io::Error::other("boom"));
        assert_eq!(p.read_line("A: ").unwrap(), "first");
        assert_eq!(p.read_line("B: ").unwrap(), "");
        assert!(p.read_line("C: ").is_err());
        assert_eq!(p.read_line("D: ").unwrap(), "");
        assert_eq!(p.prompts, vec!["A: ", "B: ", "C: ", "D: "]);
    }

    #[test]
    fn buffered_input_splits_lines_crlf_and_eof() {
        let data: &[u8] =
            b"  spaced  \r\nUnicode: \xd0\x9f\xd1\x80\xd0\xb8\xd0\xb2\xd0\xb5\xd1\x82\n\nlast";
        let mut input = BufferedInput::new(data);
        assert_eq!(input.next_line().unwrap().unwrap(), "  spaced  ");
        assert_eq!(input.next_line().unwrap().unwrap(), "Unicode: Привет");
        assert_eq!(input.next_line().unwrap().unwrap(), "");
        assert_eq!(input.next_line().unwrap().unwrap(), "last");
        assert_eq!(input.next_line().unwrap(), None);
    }

    #[test]
    fn with_input_provider_restores_previous() {
        let res = with_input_provider(Box::new(ScriptedInput::new(["x"])), || read_line("p: "));
        assert_eq!(res.unwrap(), "x");
        // Override is cleared; a provider can be installed again.
        let prev = set_input_provider(Box::new(ScriptedInput::new(["y"])));
        assert!(prev.is_none());
        assert_eq!(read_line("").unwrap(), "y");
        clear_input_provider();
    }
}
