// Execution mode for the plot subsystem.
//
// DataCode can run with a GUI event loop (windows + interactive plots) or in
// headless mode (no display server at all). In headless mode plot data is still
// built and can be exported to PNG with `plot.save(path)`, but no `winit`
// event loop, window or surface is created.

use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionMode {
    /// No event loop / windows: scripts run in the main thread, `plot.save` works.
    Headless,
    /// Interactive GUI: `winit` event loop, windows and `plot.show`.
    Gui,
}

// Headless is the safe default: library users that never initialize the GUI
// event loop must not hit a `winit` requirement.
static GUI_MODE: AtomicBool = AtomicBool::new(false);

impl ExecutionMode {
    pub fn current() -> Self {
        if GUI_MODE.load(Ordering::Relaxed) {
            ExecutionMode::Gui
        } else {
            ExecutionMode::Headless
        }
    }

    pub fn set(mode: Self) {
        GUI_MODE.store(matches!(mode, ExecutionMode::Gui), Ordering::Relaxed);
    }

    pub fn is_headless() -> bool {
        !GUI_MODE.load(Ordering::Relaxed)
    }

    pub fn is_gui() -> bool {
        GUI_MODE.load(Ordering::Relaxed)
    }
}
