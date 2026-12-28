// Native functions for plot module

use crate::common::value::Value;
use crate::plot::command::{
    AxisData, ChartData as CommandChartData, ChartType as CommandChartType, FigureData,
};
use crate::plot::renderer::Renderer;
use crate::plot::{system, Figure, GuiCommand, Image, PlotContext, PlotWindowHandle, Window};
use crate::vm::native_loader::call_abi_native;
use crate::vm::vm::current_vm_ptr;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::rc::Rc;
use std::sync::{mpsc, Arc, Condvar, Mutex};
use winit::window::{Icon, WindowId};

// Plot state is in PlotContext (VM-owned, set thread-local at run()). No global RefCells.

// Helper function to get PlotSystem (panics if not initialized)
fn get_plot_system() -> system::PlotSystem {
    system::get_plot_system()
}

/// True when GUI plot operations (windows, `plot.show`, `plot.wait`) are possible.
/// Requires both GUI execution mode and an initialized event loop proxy.
fn gui_available() -> bool {
    crate::plot::ExecutionMode::is_gui() && system::try_get_plot_system().is_some()
}

/// Report a recoverable DataCode runtime error and return `Value::Null`.
fn plot_error(message: impl Into<String>) -> Value {
    crate::infra::runtime_state::set_native_error(message.into());
    Value::Null
}

fn gui_unavailable_error(function: &str) -> Value {
    plot_error(format!(
        "{} is unavailable in headless mode. Use plot.save(\"my_plot.png\") to export the graph.",
        function
    ))
}

// Helper functions: delegate to PlotContext (set by VM at run()). Panic if context not set.
pub fn with_active_windows<F, R>(f: F) -> R
where
    F: FnOnce(&mut HashMap<WindowId, Rc<RefCell<Window>>>) -> R,
{
    PlotContext::with_current(|ctx| f(&mut ctx.active_windows))
}

pub fn with_closed_windows<F, R>(f: F) -> R
where
    F: FnOnce(&mut HashSet<WindowId>) -> R,
{
    PlotContext::with_current(|ctx| f(&mut ctx.closed_windows))
}

/// Load window icon from file
/// Tries multiple paths to find the icon file
pub fn load_window_icon() -> Option<Icon> {
    // Try different possible paths for the icon
    let mut icon_paths = Vec::new();

    // Try relative to current working directory first (most common case)
    if let Ok(cwd) = std::env::current_dir() {
        icon_paths.push(
            cwd.join("src/lib/plot/icon/datacode-plot.png")
                .to_string_lossy()
                .to_string(),
        );
        icon_paths.push(
            cwd.join("icon/datacode-plot.png")
                .to_string_lossy()
                .to_string(),
        );
    }

    // Relative to project root (for development)
    icon_paths.push("src/lib/plot/icon/datacode-plot.png".to_string());
    icon_paths.push("./src/lib/plot/icon/datacode-plot.png".to_string());

    // Relative to executable (for installed version)
    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            // Try relative to executable directory
            icon_paths.push(
                exe_dir
                    .join("icon/datacode-plot.png")
                    .to_string_lossy()
                    .to_string(),
            );
            icon_paths.push(
                exe_dir
                    .join("src/lib/plot/icon/datacode-plot.png")
                    .to_string_lossy()
                    .to_string(),
            );
        }
    }

    for path_str in &icon_paths {
        let path = Path::new(path_str);
        if path.exists() {
            // Load image using image crate
            if let Ok(img) = image::open(path) {
                // Convert to RGBA8
                let rgba_img = img.to_rgba8();
                let (width, height) = rgba_img.dimensions();

                // Resize icon to appropriate size for window icon
                // macOS requires square icons, preferably powers of 2: 16, 32, 64, 128, 256, 512
                // Use 512x512 for best quality on macOS (retina displays)
                let target_size = if width > 512 || height > 512 {
                    512
                } else if width > 256 || height > 256 {
                    256
                } else if width > 128 || height > 128 {
                    128
                } else if width > 64 || height > 64 {
                    64
                } else {
                    // Ensure minimum size of 32x32
                    32.max(width.max(height))
                };

                // Resize to square maintaining aspect ratio, then center on square canvas
                let scale = (target_size as f32 / width.max(height) as f32).min(1.0);
                let new_width = (width as f32 * scale) as u32;
                let new_height = (height as f32 * scale) as u32;

                // Resize image
                let resized = image::imageops::resize(
                    &rgba_img,
                    new_width,
                    new_height,
                    image::imageops::FilterType::Lanczos3,
                );

                // Create square canvas and center the resized image
                let mut square_img = image::RgbaImage::new(target_size, target_size);
                // Fill with transparent background
                for pixel in square_img.pixels_mut() {
                    *pixel = image::Rgba([0, 0, 0, 0]);
                }

                // Calculate offset to center the image
                let offset_x = (target_size - new_width) / 2;
                let offset_y = (target_size - new_height) / 2;

                // Copy resized image to center of square canvas
                image::imageops::overlay(
                    &mut square_img,
                    &resized,
                    offset_x as i64,
                    offset_y as i64,
                );

                let rgba_data = square_img.into_raw();

                // Create Icon from RGBA data (must be square)
                match Icon::from_rgba(rgba_data, target_size, target_size) {
                    Ok(icon) => {
                        return Some(icon);
                    }
                    Err(_e) => {
                        // Icon creation failed, try next path
                    }
                }
            }
        }
    }

    None
}

// Note: The ensure_global_event_loop function was removed as we're using a simpler approach
// The global event loop is managed directly in native_plot_window and native_plot_wait

/// Load image from file path
/// plot.image(path) -> Image
pub fn native_plot_image(args: &[Value]) -> Value {
    if args.len() != 1 {
        return Value::Null;
    }

    let path = match &args[0] {
        Value::String(s) => s.clone(),
        Value::Path(p) => p.to_string_lossy().to_string(),
        _ => return Value::Null,
    };

    match Image::load_from_path(&path) {
        Ok(image) => Value::Image(Rc::new(RefCell::new(image))),
        Err(_) => Value::Null,
    }
}

/// Create a window
/// plot.window(width, height, title) -> Window
pub fn native_plot_window(args: &[Value]) -> Value {
    if args.len() != 3 {
        return Value::Null;
    }

    // Parse arguments
    let width = match &args[0] {
        Value::Number(n) => *n as u32,
        _ => return Value::Null,
    };

    let height = match &args[1] {
        Value::Number(n) => *n as u32,
        _ => return Value::Null,
    };

    let title = match &args[2] {
        Value::String(s) => s.clone(),
        _ => "Window".to_string(),
    };

    if !gui_available() {
        return gui_unavailable_error("plot.window()");
    }

    // Get PlotSystem (EventLoop is created in main.rs)
    let plot_system = get_plot_system();
    let proxy = plot_system.proxy();

    // Create channel for response
    let (tx, rx) = mpsc::channel();

    // Load window icon
    let icon = load_window_icon();

    // Send request to create window via EventLoopProxy
    let command = GuiCommand::CreateWindow {
        width,
        height,
        title: title.clone(),
        icon,
        response: tx,
    };

    if let Err(_e) = proxy.send_event(command) {
        return Value::Null;
    }

    // Wait for response from main thread
    match rx.recv() {
        Ok(Ok(window_id)) => {
            // Return PlotWindowHandle (contains only WindowId) - Window stays in GUI thread
            let handle = PlotWindowHandle::new(window_id);
            return Value::Window(handle);
        }
        Ok(Err(_e)) => {
            return Value::Null;
        }
        Err(_) => {
            return Value::Null;
        }
    }
}

/// Draw image to window
/// window.draw(image) -> Null
/// Runtime sends command to GUI thread - never touches Window directly
pub fn native_window_draw(args: &[Value]) -> Value {
    if args.len() != 2 {
        return Value::Null;
    }

    if !gui_available() {
        return gui_unavailable_error("plot.draw()");
    }

    let window_handle = match &args[0] {
        Value::Window(handle) => *handle,
        _ => return Value::Null,
    };

    let image_rc = match &args[1] {
        Value::Image(img) => img.clone(),
        _ => return Value::Null,
    };

    // Convert Rc<RefCell<Image>> to Arc<Mutex<Image>> for Send
    // Image doesn't implement Clone, so we need to manually clone the data
    let image = {
        let img_ref = image_rc.borrow();
        let cloned_image = Image {
            width: img_ref.width,
            height: img_ref.height,
            data: img_ref.data.clone(),
        };
        Arc::new(Mutex::new(cloned_image))
    };

    // Send command to GUI thread to draw image
    let plot_system = get_plot_system();
    let proxy = plot_system.proxy();

    let command = GuiCommand::DrawImage {
        window_id: window_handle.id(),
        image,
    };

    if let Err(_e) = proxy.send_event(command) {
        return Value::Null;
    }

    Value::Null
}

/// Wait for window to close (blocking).
/// plot.wait(window) -> Null
/// **Blocks the runtime thread** until the window is closed (Condvar::wait). While waiting,
/// the VM does not execute other code. See docs/gil_bottlenecks.md.
pub fn native_plot_wait(args: &[Value]) -> Value {
    if !gui_available() {
        return gui_unavailable_error("plot.wait()");
    }

    if args.len() != 1 {
        return Value::Null;
    }

    let window_handle = match &args[0] {
        Value::Window(handle) => *handle,
        _ => return Value::Null,
    };

    let window_id = window_handle.id();

    // Create a waiter for this window's close event
    let waiter = Arc::new((Mutex::new(false), Condvar::new()));
    // Send waiter to event loop (no global WINDOW_WAITERS Mutex)
    let _ = get_plot_system()
        .proxy()
        .send_event(GuiCommand::RegisterWaiter {
            window_id,
            waiter: waiter.clone(),
        });

    // Event loop is running in main thread - just wait for window to close
    let (lock, cvar) = &*waiter;
    let mut closed = lock.lock().unwrap();
    while !*closed {
        closed = cvar.wait(closed).unwrap();
    }
    Value::Null
}

/// Convenience function: show image in window
/// plot.show(path) -> Null
/// plot.show(tensor) -> Null
/// plot.show(path, title) -> Null
/// plot.show(tensor, title) -> Null
/// plot.show(figure) -> Null
/// plot.show(title="...") -> Null (for line charts)
pub fn native_plot_show(args: &[Value]) -> Value {
    if !gui_available() {
        return gui_unavailable_error("plot.show()");
    }

    // Check if first argument is a Figure
    if !args.is_empty() {
        if let Value::Figure(_) = &args[0] {
            return native_plot_show_figure(args);
        }
    }

    // Check if we have pie/bar/heatmap/line data in plot state (from PlotContext)
    let (has_pie_data, has_bar_data, has_heatmap_data, has_line_data) =
        PlotContext::with_current(|ctx| {
            (
                !ctx.plot_state.pie_data.is_empty(),
                !ctx.plot_state.bar_data.is_empty(),
                !ctx.plot_state.heatmap_data.is_empty(),
                !ctx.plot_state.line_data.is_empty(),
            )
        });

    // If we have pie data and no image arguments, render pie chart
    if has_pie_data {
        // Check if first argument is an object with title key (named arguments)
        let title = if !args.is_empty() {
            match &args[0] {
                Value::Object(map_rc) => {
                    let map = map_rc.borrow();
                    if let Some(Value::String(s)) = map.str_key_get("title") {
                        Some(s.clone())
                    } else {
                        None
                    }
                }
                Value::String(s) => Some(s.clone()),
                _ => None,
            }
        } else {
            None
        };

        // Get plot state data
        let (xlabel, ylabel, pie_data) = PlotContext::with_current(|ctx| {
            (
                ctx.plot_state.xlabel.clone(),
                ctx.plot_state.ylabel.clone(),
                ctx.plot_state.pie_data.clone(),
            )
        });

        // Clear plot state after reading
        PlotContext::with_current(|ctx| {
            ctx.plot_state.xlabel = None;
            ctx.plot_state.ylabel = None;
            ctx.plot_state.pie_data.clear();
        });

        // Check if we have pie data
        if pie_data.is_empty() {
            return Value::Null;
        }

        // Clone all pie data for storage
        let pies_clone: Vec<(Vec<String>, Vec<f64>, u32)> = pie_data
            .iter()
            .map(|(x, y, c)| (x.clone(), y.clone(), *c))
            .collect();
        let xlabel_clone = xlabel.clone();
        let ylabel_clone = ylabel.clone();

        // Create window with default size for charts
        let window_width = 800;
        let window_height = 600;
        let window_title = title.unwrap_or_else(|| "Pie Chart".to_string());

        let window_args = vec![
            Value::Number(window_width as f64),
            Value::Number(window_height as f64),
            Value::String(window_title),
        ];
        let window_result = native_plot_window(&window_args);
        let window = match window_result {
            Value::Window(w) => w,
            _ => return Value::Null,
        };

        // Send command to GUI thread to update chart data
        // Rendering will happen in GUI thread on RedrawRequested
        let plot_system = get_plot_system();
        let proxy = plot_system.proxy();

        // Convert to command::ChartData
        let chart_data = CommandChartData {
            chart_type: CommandChartType::Pie,
            lines: Vec::new(),
            bars: Vec::new(),
            pies: pies_clone,
            heatmaps: Vec::new(),
            xlabel: xlabel_clone,
            ylabel: ylabel_clone,
            pie_rotation: -std::f64::consts::PI / 2.0,
        };

        let command = GuiCommand::UpdateChart {
            window_id: window.id(),
            chart_data,
        };

        if let Err(_e) = proxy.send_event(command) {
            return Value::Null;
        }

        // Wait for window to close
        let wait_args = vec![Value::Window(window)];
        native_plot_wait(&wait_args);

        return Value::Null;
    }

    // If we have bar data and no image arguments, render bar chart
    if has_bar_data {
        // Check if first argument is an object with title key (named arguments)
        let title = if !args.is_empty() {
            match &args[0] {
                Value::Object(map_rc) => {
                    let map = map_rc.borrow();
                    if let Some(Value::String(s)) = map.str_key_get("title") {
                        Some(s.clone())
                    } else {
                        None
                    }
                }
                Value::String(s) => Some(s.clone()),
                _ => None,
            }
        } else {
            None
        };

        // Get plot state data
        let (xlabel, ylabel, bar_data) = PlotContext::with_current(|ctx| {
            (
                ctx.plot_state.xlabel.clone(),
                ctx.plot_state.ylabel.clone(),
                ctx.plot_state.bar_data.clone(),
            )
        });

        // Clear plot state after reading
        PlotContext::with_current(|ctx| {
            ctx.plot_state.xlabel = None;
            ctx.plot_state.ylabel = None;
            ctx.plot_state.bar_data.clear();
        });

        // Check if we have bar data
        if bar_data.is_empty() {
            return Value::Null;
        }

        // Clone all bar data for storage
        let bars_clone: Vec<(Vec<String>, Vec<f64>, u32)> = bar_data
            .iter()
            .map(|(x, y, c)| (x.clone(), y.clone(), *c))
            .collect();
        let xlabel_clone = xlabel.clone();
        let ylabel_clone = ylabel.clone();

        // Create window with default size for charts
        let window_width = 800;
        let window_height = 600;
        let window_title = title.unwrap_or_else(|| "Bar Chart".to_string());

        let window_args = vec![
            Value::Number(window_width as f64),
            Value::Number(window_height as f64),
            Value::String(window_title),
        ];
        let window_result = native_plot_window(&window_args);
        let window = match window_result {
            Value::Window(w) => w,
            _ => return Value::Null,
        };

        // Send command to GUI thread to update chart data
        let plot_system = get_plot_system();
        let proxy = plot_system.proxy();

        let chart_data = CommandChartData {
            chart_type: CommandChartType::Bar,
            lines: Vec::new(),
            bars: bars_clone.clone(),
            pies: Vec::new(),
            heatmaps: Vec::new(),
            xlabel: xlabel_clone.clone(),
            ylabel: ylabel_clone.clone(),
            pie_rotation: 0.0,
        };

        let cmd = GuiCommand::UpdateChart {
            window_id: window.id(),
            chart_data,
        };

        if let Err(_e) = proxy.send_event(cmd) {
            return Value::Null;
        }

        // Wait for window to close
        let wait_args = vec![Value::Window(window)];
        native_plot_wait(&wait_args);

        return Value::Null;
    }

    // If we have heatmap data and no image arguments, render heatmap
    if has_heatmap_data {
        // Check if first argument is an object with title key (named arguments)
        let title = if !args.is_empty() {
            match &args[0] {
                Value::Object(map_rc) => {
                    let map = map_rc.borrow();
                    if let Some(Value::String(s)) = map.str_key_get("title") {
                        Some(s.clone())
                    } else {
                        None
                    }
                }
                Value::String(s) => Some(s.clone()),
                _ => None,
            }
        } else {
            None
        };

        // Get plot state data
        let (xlabel, ylabel, heatmap_data) = PlotContext::with_current(|ctx| {
            (
                ctx.plot_state.xlabel.clone(),
                ctx.plot_state.ylabel.clone(),
                ctx.plot_state.heatmap_data.clone(),
            )
        });

        // Clear plot state after reading
        PlotContext::with_current(|ctx| {
            ctx.plot_state.xlabel = None;
            ctx.plot_state.ylabel = None;
            ctx.plot_state.heatmap_data.clear();
        });

        // Check if we have heatmap data
        if heatmap_data.is_empty() {
            return Value::Null;
        }

        // Clone all heatmap data for storage
        let heatmaps_clone: Vec<(Vec<Vec<f64>>, Option<f64>, Option<f64>, String)> = heatmap_data
            .iter()
            .map(|(d, min, max, p)| (d.clone(), *min, *max, p.clone()))
            .collect();
        let xlabel_clone = xlabel.clone();
        let ylabel_clone = ylabel.clone();

        // Create window with default size for charts
        let window_width = 800;
        let window_height = 600;
        let window_title = title.unwrap_or_else(|| "Heatmap".to_string());

        let window_args = vec![
            Value::Number(window_width as f64),
            Value::Number(window_height as f64),
            Value::String(window_title),
        ];
        let window_result = native_plot_window(&window_args);
        let window = match window_result {
            Value::Window(w) => w,
            _ => return Value::Null,
        };

        // Send command to GUI thread to update chart data
        let plot_system = get_plot_system();
        let proxy = plot_system.proxy();

        let chart_data = CommandChartData {
            chart_type: CommandChartType::Heatmap,
            lines: Vec::new(),
            bars: Vec::new(),
            pies: Vec::new(),
            heatmaps: heatmaps_clone,
            xlabel: xlabel_clone,
            ylabel: ylabel_clone,
            pie_rotation: 0.0,
        };

        let cmd = GuiCommand::UpdateChart {
            window_id: window.id(),
            chart_data,
        };

        if let Err(_e) = proxy.send_event(cmd) {
            return Value::Null;
        }

        // Wait for window to close
        let wait_args = vec![Value::Window(window)];
        native_plot_wait(&wait_args);

        return Value::Null;
    }

    // If we have line data and no image arguments, render line chart
    if has_line_data {
        // Check if first argument is an object with title key (named arguments)
        let title = if !args.is_empty() {
            match &args[0] {
                Value::Object(map_rc) => {
                    let map = map_rc.borrow();
                    if let Some(Value::String(s)) = map.str_key_get("title") {
                        Some(s.clone())
                    } else {
                        None
                    }
                }
                Value::String(s) => Some(s.clone()),
                _ => None,
            }
        } else {
            None
        };

        // Get plot state data
        let (xlabel, ylabel, line_data) = PlotContext::with_current(|ctx| {
            (
                ctx.plot_state.xlabel.clone(),
                ctx.plot_state.ylabel.clone(),
                ctx.plot_state.line_data.clone(),
            )
        });

        // Clear plot state after reading
        PlotContext::with_current(|ctx| {
            ctx.plot_state.xlabel = None;
            ctx.plot_state.ylabel = None;
            ctx.plot_state.line_data.clear();
        });

        // Check if we have line data
        if line_data.is_empty() {
            return Value::Null;
        }

        // Clone all line data for storage
        let lines_clone: Vec<(Vec<f64>, Vec<f64>, bool, usize, usize, u32)> = line_data
            .iter()
            .map(|(x, y, sp, ps, lw, c)| (x.clone(), y.clone(), *sp, *ps, *lw, *c))
            .collect();
        let xlabel_clone = xlabel.clone();
        let ylabel_clone = ylabel.clone();

        // Create window with default size for charts
        let window_width = 800;
        let window_height = 600;
        let window_title = title.unwrap_or_else(|| "Line Chart".to_string());

        let window_args = vec![
            Value::Number(window_width as f64),
            Value::Number(window_height as f64),
            Value::String(window_title),
        ];
        let window_result = native_plot_window(&window_args);
        let window = match window_result {
            Value::Window(w) => w,
            _ => return Value::Null,
        };

        // Send command to GUI thread to update chart data
        let plot_system = get_plot_system();
        let proxy = plot_system.proxy();

        let chart_data = CommandChartData {
            chart_type: CommandChartType::Line,
            lines: lines_clone.clone(),
            bars: Vec::new(),
            pies: Vec::new(),
            heatmaps: Vec::new(),
            xlabel: xlabel_clone.clone(),
            ylabel: ylabel_clone.clone(),
            pie_rotation: 0.0,
        };

        let cmd = GuiCommand::UpdateChart {
            window_id: window.id(),
            chart_data,
        };

        if let Err(_e) = proxy.send_event(cmd) {
            return Value::Null;
        }

        // Wait for window to close
        let wait_args = vec![Value::Window(window)];
        native_plot_wait(&wait_args);

        return Value::Null;
    }

    // Original image handling logic
    if args.is_empty() {
        return Value::Null;
    }

    if args.len() > 2 {
        return Value::Null;
    }

    // Extract image (from path)
    let image = match &args[0] {
        Value::String(_) | Value::Path(_) => {
            // Load from path
            let image_result = native_plot_image(&args[0..1]);
            match image_result {
                Value::Image(img) => img,
                _ => return Value::Null,
            }
        }
        Value::PluginOpaque { .. } => {
            return Value::Null;
        }
        _ => return Value::Null,
    };

    // Extract title (optional)
    let title = if args.len() == 2 {
        match &args[1] {
            Value::String(s) => s.clone(),
            Value::Number(n) => {
                // Convert number to string for title
                if n.fract() == 0.0 {
                    format!("{}", *n as i64)
                } else {
                    format!("{}", n)
                }
            }
            _ => "Image Viewer".to_string(),
        }
    } else {
        "Image Viewer".to_string()
    };

    let img_ref = image.borrow();

    // Calculate scale factor (like matplotlib - scale small images)
    // For images <= 100px, use scale 10, otherwise scale 4
    let scale = if img_ref.width <= 100 && img_ref.height <= 100 {
        10
    } else if img_ref.width <= 200 && img_ref.height <= 200 {
        5
    } else {
        4
    };

    // Create window with scaled dimensions (like matplotlib imshow)
    let width = img_ref.width * scale;
    let height = img_ref.height * scale;
    drop(img_ref);

    let window_args = vec![
        Value::Number(width as f64),
        Value::Number(height as f64),
        Value::String(title),
    ];
    let window_result = native_plot_window(&window_args);
    let window = match window_result {
        Value::Window(w) => w,
        _ => return Value::Null,
    };

    // Draw image
    let draw_args = vec![Value::Window(window), Value::Image(image)];
    native_window_draw(&draw_args);

    // Wait for window to close
    let wait_args = vec![Value::Window(window)];
    native_plot_wait(&wait_args);

    Value::Null
}

/// Show multiple images in a grid layout
/// plot.show_grid(images, rows, cols) -> Null
/// plot.show_grid(images) -> Null (auto-calculate grid)
pub fn native_plot_show_grid(args: &[Value]) -> Value {
    if !gui_available() {
        return gui_unavailable_error("plot.show_grid()");
    }

    if args.is_empty() || args.len() > 3 {
        return Value::Null;
    }

    // Extract images array
    let images_array = match &args[0] {
        Value::Array(arr) => {
            let arr_ref = arr.borrow();
            arr_ref.clone()
        }
        _ => return Value::Null,
    };

    if images_array.is_empty() {
        return Value::Null;
    }

    // Calculate or extract rows and cols
    let (rows, cols) = if args.len() == 3 {
        // Both rows and cols provided
        let rows_val = match &args[1] {
            Value::Number(n) => *n as usize,
            _ => return Value::Null,
        };
        let cols_val = match &args[2] {
            Value::Number(n) => *n as usize,
            _ => return Value::Null,
        };
        (rows_val, cols_val)
    } else if args.len() == 2 {
        // Only one dimension provided - assume it's total, calculate square grid
        let total = match &args[1] {
            Value::Number(n) => *n as usize,
            _ => return Value::Null,
        };
        let dim = (total as f64).sqrt().ceil() as usize;
        (dim, dim)
    } else {
        // Auto-calculate grid: find smallest square that fits all images
        let num_images = images_array.len();
        let dim = (num_images as f64).sqrt().ceil() as usize;
        (dim, dim)
    };

    // Convert all images to Image objects
    let mut images = Vec::new();
    let mut titles = Vec::new();

    for (idx, val) in images_array.iter().enumerate() {
        let image = match val {
            Value::String(_) | Value::Path(_) => {
                // Load from path
                let image_result = native_plot_image(std::slice::from_ref(val));
                match image_result {
                    Value::Image(img) => img,
                    _ => continue, // Skip invalid images
                }
            }
            Value::PluginOpaque { .. } => continue,
            Value::Image(img) => img.clone(),
            _ => continue, // Skip invalid values
        };

        images.push(image);
        titles.push(format!("{}", idx));
    }

    if images.is_empty() {
        return Value::Null;
    }

    // Calculate window size based on grid
    // Estimate: each cell should be at least 150x150 pixels
    let cell_size = 150;
    let padding = 10;
    let window_width = cols * cell_size + (cols + 1) * padding;
    let window_height = rows * cell_size + (rows + 1) * padding;

    // Create window
    let window_args = vec![
        Value::Number(window_width as f64),
        Value::Number(window_height as f64),
        Value::String("Image Grid".to_string()),
    ];
    let window_result = native_plot_window(&window_args);
    let window = match window_result {
        Value::Window(w) => w,
        _ => return Value::Null,
    };

    // Convert images to Arc<Mutex<Image>> for Send
    let images_arc: Vec<Arc<Mutex<Image>>> = images
        .iter()
        .map(|img_rc| {
            let img_ref = img_rc.borrow();
            let cloned_image = Image {
                width: img_ref.width,
                height: img_ref.height,
                data: img_ref.data.clone(),
            };
            Arc::new(Mutex::new(cloned_image))
        })
        .collect();

    // Send command to GUI thread to update image grid
    let plot_system = get_plot_system();
    let proxy = plot_system.proxy();

    let cmd = GuiCommand::UpdateImageGrid {
        window_id: window.id(),
        images: images_arc,
        rows,
        cols,
        titles,
    };

    if let Err(_e) = proxy.send_event(cmd) {
        return Value::Null;
    }

    // Wait for window to close
    let wait_args = vec![Value::Window(window)];
    native_plot_wait(&wait_args);

    Value::Null
}

/// Extract `(width, height)` from a tuple/array value such as `(10, 10)`.
fn figsize_from_value(value: &Value) -> Option<(f64, f64)> {
    let (first, second) = match value {
        Value::Array(arr) => {
            let arr = arr.borrow();
            (arr.first().cloned(), arr.get(1).cloned())
        }
        Value::Tuple(tuple) => {
            let tuple = tuple.borrow();
            (tuple.first().cloned(), tuple.get(1).cloned())
        }
        _ => return None,
    };
    match (first, second) {
        (Some(Value::Number(width)), Some(Value::Number(height))) => Some((width, height)),
        _ => None,
    }
}

/// Create a figure with subplots
/// plot.subplots(rows, cols) -> figure
/// plot.subplots(rows, cols, figsize=(width, height)) -> figure
pub fn native_plot_subplots(args: &[Value]) -> Value {
    if args.len() < 2 || args.len() > 3 {
        return Value::Null;
    }

    let rows = match &args[0] {
        Value::Number(n) => *n as usize,
        _ => return Value::Null,
    };

    let cols = match &args[1] {
        Value::Number(n) => *n as usize,
        _ => return Value::Null,
    };

    // Parse figsize if provided (as named argument or positional tuple/array).
    // `(w, h)` literals are `Value::Tuple`, lists are `Value::Array`.
    let figsize = if args.len() == 3 {
        let value = match &args[2] {
            Value::Object(map_rc) => map_rc.borrow().str_key_get("figsize").cloned(),
            other => Some(other.clone()),
        };
        value
            .as_ref()
            .and_then(figsize_from_value)
            .unwrap_or((10.0, 10.0))
    } else {
        (10.0, 10.0)
    };

    // Create figure
    let figure = Figure::new(rows, cols, figsize);
    let figure_rc = Rc::new(RefCell::new(figure));

    // Return only the figure (axes accessible via fig.axes)
    Value::Figure(figure_rc)
}

/// ML tensor (`PluginOpaque` tag 0) → plot `Image` via `native_plugin_call(_, "shape")` / `"data"`.
fn plugin_tensor_to_plot_image(tensor: &Value) -> Option<Rc<RefCell<Image>>> {
    let Value::PluginOpaque { tag, .. } = tensor else {
        return None;
    };
    if *tag != 0 {
        return None;
    }
    let vm_ptr = current_vm_ptr()?;
    unsafe {
        let vm = &*vm_ptr;
        let native_idx = vm.plugin_call_native?;
        let builtin_count = vm.builtin_natives_count();
        let abi_natives = vm.get_abi_natives();
        if native_idx < builtin_count || native_idx >= builtin_count + abi_natives.len() {
            return None;
        }
        let abi_fn = abi_natives[native_idx - builtin_count];

        let shape_val = call_abi_native(
            abi_fn,
            &[tensor.clone(), Value::String("shape".to_string())],
            Some((vm.value_store(), vm.heavy_store())),
        );
        if crate::vm::native_loader::take_last_abi_error().is_some() {
            return None;
        }
        let data_val = call_abi_native(
            abi_fn,
            &[tensor.clone(), Value::String("data".to_string())],
            Some((vm.value_store(), vm.heavy_store())),
        );
        if crate::vm::native_loader::take_last_abi_error().is_some() {
            return None;
        }
        let shape = value_array_to_usize(&shape_val)?;
        let data = value_array_to_f32(&data_val)?;
        let img = Image::from_tensor_shape_data(&shape, &data).ok()?;
        Some(Rc::new(RefCell::new(img)))
    }
}

fn value_array_to_usize(v: &Value) -> Option<Vec<usize>> {
    match v {
        Value::Array(arr) => {
            let r = arr.borrow();
            let mut out = Vec::with_capacity(r.len());
            for x in r.iter() {
                match x.as_finite_f64() {
                    Some(n) if n >= 0.0 && n.fract() == 0.0 => out.push(n as usize),
                    _ => return None,
                }
            }
            Some(out)
        }
        _ => None,
    }
}

fn value_array_to_f32(v: &Value) -> Option<Vec<f32>> {
    match v {
        Value::Array(arr) => {
            let r = arr.borrow();
            let mut out = Vec::with_capacity(r.len());
            for x in r.iter() {
                out.push(x.as_ieee_f64()? as f32);
            }
            Some(out)
        }
        _ => None,
    }
}

/// Display image in axis
/// axis.imshow(image) -> Null
/// axis.imshow(image, cmap='gray') -> Null
pub fn native_axis_imshow(args: &[Value]) -> Value {
    for (_i, _arg) in args.iter().enumerate() {}
    if args.is_empty() || args.len() > 3 {
        return Value::Null;
    }

    // Try to find Axis in args - it might be in a different position due to argument ordering
    let axis = args.iter().find_map(|arg| {
        if let Value::Axis(a) = arg {
            Some(a.clone())
        } else {
            None
        }
    });

    let axis = match axis {
        Some(a) => a,
        None => {
            return Value::Null;
        }
    };

    // Extract image (from Image)
    // Find image in args (skip the axis we already found)
    let image = args.iter().find_map(|arg| match arg {
        Value::PluginOpaque { tag, .. } if *tag == 0 => plugin_tensor_to_plot_image(arg),
        Value::Image(img) => Some(img.clone()),
        Value::String(_) | Value::Path(_) => {
            let image_result = native_plot_image(std::slice::from_ref(arg));
            match image_result {
                Value::Image(img) => Some(img),
                _ => None,
            }
        }
        _ => None,
    });

    let image = match image {
        Some(img) => img,
        None => {
            return Value::Null;
        }
    };

    // Extract cmap if provided - find String in args (skip axis and image)
    let cmap = args
        .iter()
        .find_map(|arg| {
            match arg {
                Value::String(s) if s != "off" && s != "on" => {
                    // This is likely cmap, not axis('off') or axis('on')
                    Some(s.clone())
                }
                Value::Object(map_rc) => {
                    let map = map_rc.borrow();
                    // Named arguments: cmap='gray' might be passed as object
                    if let Some(Value::String(s)) = map.str_key_get("cmap") {
                        Some(s.clone())
                    } else {
                        None
                    }
                }
                _ => None,
            }
        })
        .unwrap_or_else(|| "gray".to_string());

    // Update axis
    let mut axis_ref = axis.borrow_mut();
    axis_ref.image = Some(image.clone());
    axis_ref.cmap = cmap;

    // Debug: verify image was set
    let _img_ref = image.borrow();

    Value::Null
}

/// Set title for axis
/// axis.set_title(title) -> Null
pub fn native_axis_set_title(args: &[Value]) -> Value {
    if args.len() != 2 {
        return Value::Null;
    }

    // Try to find Axis in args - it might be in a different position due to argument ordering
    let axis = args.iter().find_map(|arg| {
        if let Value::Axis(a) = arg {
            Some(a.clone())
        } else {
            None
        }
    });

    let axis = match axis {
        Some(a) => a,
        None => {
            return Value::Null;
        }
    };

    // Find title (String or Number) in args
    let title = args.iter().find_map(|arg| match arg {
        Value::String(s) => Some(s.clone()),
        Value::Number(n) => {
            if n.fract() == 0.0 {
                Some(format!("{}", *n as i64))
            } else {
                Some(format!("{}", n))
            }
        }
        _ => None,
    });

    let title = match title {
        Some(t) => t,
        None => {
            return Value::Null;
        }
    };

    let mut axis_ref = axis.borrow_mut();
    axis_ref.title = Some(title);

    Value::Null
}

/// Control axis visibility
/// axis.axis('off') -> Null
/// axis.axis('on') -> Null
pub fn native_axis_axis(args: &[Value]) -> Value {
    if args.len() != 2 {
        return Value::Null;
    }

    // Try to find Axis in args - it might be in a different position due to argument ordering
    let axis = args.iter().find_map(|arg| {
        if let Value::Axis(a) = arg {
            Some(a.clone())
        } else {
            None
        }
    });

    let axis = match axis {
        Some(a) => a,
        None => return Value::Null,
    };

    // Find mode string ('on' or 'off') in args
    let mode = args.iter().find_map(|arg| {
        if let Value::String(s) = arg {
            Some(s.clone())
        } else {
            None
        }
    });

    let mode = match mode {
        Some(m) => m,
        None => return Value::Null,
    };

    let mut axis_ref = axis.borrow_mut();
    axis_ref.axis_visible = mode == "on";

    Value::Null
}

/// Apply tight layout to figure
/// plot.tight_layout(figure) -> Null
pub fn native_plot_tight_layout(args: &[Value]) -> Value {
    if args.len() != 1 {
        return Value::Null;
    }

    let figure = match &args[0] {
        Value::Figure(f) => f.clone(),
        _ => return Value::Null,
    };

    let mut figure_ref = figure.borrow_mut();
    figure_ref.tight_layout = true;

    Value::Null
}

/// Show figure with all axes
/// plot.show(figure) -> Null
/// plot.show(figure, title) -> Null
pub fn native_plot_show_figure(args: &[Value]) -> Value {
    if !gui_available() {
        return gui_unavailable_error("plot.show()");
    }

    if args.len() < 1 || args.len() > 2 {
        return Value::Null;
    }

    let figure = match &args[0] {
        Value::Figure(f) => f.clone(),
        _ => return Value::Null,
    };

    // Extract title (optional)
    let title = if args.len() == 2 {
        match &args[1] {
            Value::String(s) => s.clone(),
            Value::Number(n) => {
                // Convert number to string for title
                if n.fract() == 0.0 {
                    format!("{}", *n as i64)
                } else {
                    format!("{}", n)
                }
            }
            _ => "Figure".to_string(),
        }
    } else {
        "Figure".to_string()
    };

    let figure_ref = figure.borrow();
    let rows = figure_ref.axes.len();
    let _cols = if rows > 0 {
        figure_ref.axes[0].len()
    } else {
        0
    };

    // Convert figsize to pixels (figsize is in "figure units", convert to pixels)
    // Default: 1 unit = 100 pixels, so (10, 10) = 1000x1000 pixels
    let scale_factor = 100.0;
    let window_width = (figure_ref.figsize.0 * scale_factor) as u32;
    let window_height = (figure_ref.figsize.1 * scale_factor) as u32;

    // Create window
    let window_args = vec![
        Value::Number(window_width as f64),
        Value::Number(window_height as f64),
        Value::String(title),
    ];
    let window_result = native_plot_window(&window_args);
    let window = match window_result {
        Value::Window(w) => w,
        _ => return Value::Null,
    };

    // Get window ID
    let window_id = window.id();

    // Extract figure data for sending to GUI thread
    let figure_data = {
        let figure_ref = figure.borrow();
        let mut axes_data = Vec::new();

        for row in &figure_ref.axes {
            let mut row_data = Vec::new();
            for axis_rc in row {
                let axis_ref = axis_rc.borrow();
                let axis_data = AxisData {
                    image: axis_ref.image.as_ref().map(|img_rc| {
                        // Convert Rc<RefCell<Image>> to Arc<Mutex<Image>>
                        let img = img_rc.borrow();
                        Arc::new(Mutex::new(Image {
                            width: img.width,
                            height: img.height,
                            data: img.data.clone(),
                        }))
                    }),
                    title: axis_ref.title.clone(),
                    axis_visible: axis_ref.axis_visible,
                    cmap: axis_ref.cmap.clone(),
                };
                row_data.push(axis_data);
            }
            axes_data.push(row_data);
        }

        FigureData {
            axes: axes_data,
            tight_layout: figure_ref.tight_layout,
        }
    };

    // Send command to GUI thread to update figure
    let plot_system = get_plot_system();
    let proxy = plot_system.proxy();

    let command = GuiCommand::UpdateFigure {
        window_id,
        figure_data,
    };

    if let Err(_e) = proxy.send_event(command) {
        return Value::Null;
    }

    // Wait for window to close
    let wait_args = vec![Value::Window(window)];
    native_plot_wait(&wait_args);

    Value::Null
}

/// Set x-axis label
/// plot.xlabel(label) -> Null
pub fn native_plot_xlabel(args: &[Value]) -> Value {
    if args.len() != 1 {
        return Value::Null;
    }

    let label = match &args[0] {
        Value::String(s) => s.clone(),
        Value::Number(n) => {
            if n.fract() == 0.0 {
                format!("{}", *n as i64)
            } else {
                format!("{}", n)
            }
        }
        _ => return Value::Null,
    };

    PlotContext::with_current(|ctx| {
        ctx.plot_state.xlabel = Some(label);
    });

    Value::Null
}

/// Set y-axis label
/// plot.ylabel(label) -> Null
pub fn native_plot_ylabel(args: &[Value]) -> Value {
    if args.len() != 1 {
        return Value::Null;
    }

    let label = match &args[0] {
        Value::String(s) => s.clone(),
        Value::Number(n) => {
            if n.fract() == 0.0 {
                format!("{}", *n as i64)
            } else {
                format!("{}", n)
            }
        }
        _ => return Value::Null,
    };

    PlotContext::with_current(|ctx| {
        ctx.plot_state.ylabel = Some(label);
    });

    Value::Null
}

/// Parse color string to u32 (BGRA format: 0xAABBGGRR)
/// Supports named colors: blue, green, red, black, white
/// Supports hex format: #RRGGBB or RRGGBB
/// Returns default blue (0xFF00BFFF) on error
fn parse_color(color_str: &str) -> u32 {
    let color_lower = color_str.to_lowercase();

    // Named colors
    match color_lower.as_str() {
        "blue" => 0xFF00BFFF,  // Deep sky blue
        "green" => 0xFF00FF00, // Lime green
        "red" => 0xFFFF0000,   // Red
        "black" => 0xFF000000, // Black
        "white" => 0xFFFFFFFF, // White
        _ => {
            // Try to parse as hex color
            let hex_str = if color_str.starts_with('#') {
                &color_str[1..]
            } else {
                color_str
            };

            if hex_str.len() == 6 {
                if let Ok(rgb) = u32::from_str_radix(hex_str, 16) {
                    let r = ((rgb >> 16) & 0xFF) as u8;
                    let g = ((rgb >> 8) & 0xFF) as u8;
                    let b = (rgb & 0xFF) as u8;
                    // Convert RGB to BGRA format: 0xAABBGGRR
                    return (0xFF << 24) | ((b as u32) << 16) | ((g as u32) << 8) | (r as u32);
                }
            }

            // Default to blue on error
            0xFF00BFFF
        }
    }
}

/// Add line data to plot
/// plot.line(x, y) -> Null
/// plot.line(x, y, show_points) -> Null
/// plot.line(x, y, point_size=5, line_width=2) -> Null
/// plot.line(x, y, color="blue") -> Null
/// plot.line(x, y, color="#a434eb") -> Null
/// Note: When called as plot.line(x, y, ...), args[0] is the receiver (plot object), so x=args[1], y=args[2].
pub fn native_plot_line(args: &[Value]) -> Value {
    // When called as plot.line(x, y, ...), args[0] is receiver (plot object), args[1]=x, args[2]=y.
    let offset = if args.len() >= 3 && matches!(&args[0], Value::Object(_)) {
        1
    } else {
        0
    };
    if args.len() < offset + 2 {
        return Value::Null;
    }

    let x_arg = &args[offset];
    let y_arg = &args[offset + 1];

    // Extract x array
    let x_array = match x_arg {
        Value::Array(arr) => {
            let arr_ref = arr.borrow();
            let len = arr_ref.len();
            let mut x_data = Vec::with_capacity(len);
            for i in 0..len {
                match arr_ref.get(i) {
                    Some(Value::Number(n)) => x_data.push(*n),
                    _ => return Value::Null, // Invalid data type or index in x array
                }
            }
            x_data
        }
        _ => return Value::Null,
    };

    // Extract y array
    let y_array = match y_arg {
        Value::Array(arr) => {
            let arr_ref = arr.borrow();
            let len = arr_ref.len();
            let mut y_data = Vec::with_capacity(len);
            for i in 0..len {
                match arr_ref.get(i) {
                    Some(Value::Number(n)) => y_data.push(*n),
                    _ => return Value::Null, // Invalid data type or index in y array
                }
            }
            y_data
        }
        _ => return Value::Null,
    };

    // Check that arrays have the same length
    if x_array.len() != y_array.len() {
        return Value::Null;
    }

    // Check that arrays are not empty
    if x_array.is_empty() {
        return Value::Null;
    }

    // Default values
    let mut show_points = false;
    let mut point_size = 5usize; // Default: 5 pixels (increased from 3)
    let mut line_width = 2usize; // Default: 2 pixels (increased from 1)
    let mut color = 0xFF00BFFF; // Default: blue (Deep sky blue)

    // Handle positional arguments first (for backward compatibility)
    if args.len() >= offset + 3 {
        match &args[offset + 2] {
            Value::Bool(b) => {
                // Positional boolean argument: show_points
                show_points = *b;
            }
            Value::Number(n) => {
                // Positional number argument: treat as point_size for backward compatibility
                point_size = (*n as usize).max(1).min(50);
            }
            _ => {}
        }
    }

    // Extract named parameters from all Object arguments (skip first two arrays for positional)
    // Named arguments can appear anywhere after the first two positional arguments
    // They can be in separate Object arguments or combined in one Object
    // Also check all arguments (not just skip(2)) in case named args come before positional
    for arg in args.iter() {
        if let Value::Object(map_rc) = arg {
            let map = map_rc.borrow();
            // Extract all named parameters from this Object
            if let Some(Value::Bool(b)) = map.str_key_get("marker") {
                show_points = *b;
            }
            if let Some(Value::Bool(b)) = map.str_key_get("show_points") {
                show_points = *b;
            }

            if let Some(Value::Number(n)) = map.str_key_get("point_size") {
                point_size = (*n as usize).max(1).min(50); // Clamp between 1 and 50
            }

            if let Some(Value::Number(n)) = map.str_key_get("line_width") {
                line_width = (*n as usize).max(1).min(20); // Clamp between 1 and 20
            }

            if let Some(Value::String(s)) = map.str_key_get("color") {
                color = parse_color(s);
            }
        }
    }

    // Handle case where color is passed as a positional string argument after positional args
    // This happens when color="blue" is compiled as a positional argument
    for arg in args.iter() {
        if let Value::String(s) = arg {
            // Check if this string looks like a color (named color or hex)
            let s_lower = s.to_lowercase();
            let is_named_color = matches!(
                s_lower.as_str(),
                "blue" | "green" | "red" | "black" | "white"
            );
            let is_hex_color = s.starts_with('#')
                && s.len() == 7
                && s[1..].chars().all(|c| c.is_ascii_hexdigit())
                || !s.starts_with('#') && s.len() == 6 && s.chars().all(|c| c.is_ascii_hexdigit());

            if is_named_color || is_hex_color {
                color = parse_color(s);
                break; // Use first valid color string found
            }
        }
    }

    // Add line data to plot state
    PlotContext::with_current(|ctx| {
        ctx.plot_state.line_data.push((
            x_array,
            y_array,
            show_points,
            point_size,
            line_width,
            color,
        ));
    });

    Value::Null
}

/// Add bar data to plot
/// plot.bar(x, y) -> Null
/// plot.bar(x, y, color="blue") -> Null
/// plot.bar(x, y, color="#a434eb") -> Null
/// x can be array of strings (categories) or numbers (will be converted to strings)
/// Note: When called as plot.bar(x, y, ...), args[0] is the receiver (plot object), so x=args[1], y=args[2].
pub fn native_plot_bar(args: &[Value]) -> Value {
    let offset = if args.len() >= 3 && matches!(&args[0], Value::Object(_)) {
        1
    } else {
        0
    };
    if args.len() < offset + 2 {
        return Value::Null;
    }

    // Extract x array (can be strings or numbers)
    let x_labels = match &args[offset] {
        Value::Array(arr) => {
            let arr_ref = arr.borrow();
            let mut labels = Vec::new();
            for val in arr_ref.iter() {
                match val {
                    Value::String(s) => labels.push(s.clone()),
                    Value::Number(n) => {
                        // Convert number to string
                        if n.fract() == 0.0 {
                            labels.push(format!("{}", *n as i64));
                        } else {
                            labels.push(format!("{}", n));
                        }
                    }
                    _ => return Value::Null, // Invalid data type in x array
                }
            }
            labels
        }
        _ => return Value::Null,
    };

    // Extract y array (must be numbers)
    let y_array = match &args[offset + 1] {
        Value::Array(arr) => {
            let arr_ref = arr.borrow();
            let mut y_data = Vec::new();
            for val in arr_ref.iter() {
                match val {
                    Value::Number(n) => y_data.push(*n),
                    _ => return Value::Null, // Invalid data type in y array
                }
            }
            y_data
        }
        _ => return Value::Null,
    };

    // Check that arrays have the same length
    if x_labels.len() != y_array.len() {
        return Value::Null;
    }

    // Check that arrays are not empty
    if x_labels.is_empty() {
        return Value::Null;
    }

    // Default color
    let mut color = 0xFF00BFFF; // Default: blue (Deep sky blue)

    // Extract named parameters from all Object arguments
    for arg in args.iter() {
        if let Value::Object(map_rc) = arg {
            let map = map_rc.borrow();
            if let Some(Value::String(s)) = map.str_key_get("color") {
                color = parse_color(s);
            }
        }
    }

    // Handle case where color is passed as a positional string argument
    if args.len() >= offset + 3 {
        for arg in args.iter().skip(offset + 2) {
            if let Value::String(s) = arg {
                let s_lower = s.to_lowercase();
                let is_named_color = matches!(
                    s_lower.as_str(),
                    "blue" | "green" | "red" | "black" | "white"
                );
                let is_hex_color = s.starts_with('#')
                    && s.len() == 7
                    && s[1..].chars().all(|c| c.is_ascii_hexdigit())
                    || !s.starts_with('#')
                        && s.len() == 6
                        && s.chars().all(|c| c.is_ascii_hexdigit());

                if is_named_color || is_hex_color {
                    color = parse_color(s);
                    break;
                }
            }
        }
    }

    // Add bar data to plot state
    PlotContext::with_current(|ctx| {
        ctx.plot_state.bar_data.push((x_labels, y_array, color));
    });

    Value::Null
}

/// Add pie data to plot
/// plot.pie(x, y) -> Null
/// plot.pie(x, y, color="blue") -> Null
/// plot.pie(x, y, color="#a434eb") -> Null
/// x can be array of strings (categories) or numbers (will be converted to strings)
/// Note: When called as plot.pie(x, y, ...), args[0] is the receiver (plot object), so x=args[1], y=args[2].
pub fn native_plot_pie(args: &[Value]) -> Value {
    let offset = if args.len() >= 3 && matches!(&args[0], Value::Object(_)) {
        1
    } else {
        0
    };
    if args.len() < offset + 2 {
        return Value::Null;
    }

    // Extract x array (can be strings or numbers)
    let x_labels = match &args[offset] {
        Value::Array(arr) => {
            let arr_ref = arr.borrow();
            let mut labels = Vec::new();
            for val in arr_ref.iter() {
                match val {
                    Value::String(s) => labels.push(s.clone()),
                    Value::Number(n) => {
                        // Convert number to string
                        if n.fract() == 0.0 {
                            labels.push(format!("{}", *n as i64));
                        } else {
                            labels.push(format!("{}", n));
                        }
                    }
                    _ => return Value::Null, // Invalid data type in x array
                }
            }
            labels
        }
        _ => return Value::Null,
    };

    // Extract y array (must be numbers)
    let y_array = match &args[offset + 1] {
        Value::Array(arr) => {
            let arr_ref = arr.borrow();
            let mut y_data = Vec::new();
            for val in arr_ref.iter() {
                match val {
                    Value::Number(n) => y_data.push(*n),
                    _ => return Value::Null, // Invalid data type in y array
                }
            }
            y_data
        }
        _ => return Value::Null,
    };

    // Check that arrays have the same length
    if x_labels.len() != y_array.len() {
        return Value::Null;
    }

    // Check that arrays are not empty
    if x_labels.is_empty() {
        return Value::Null;
    }

    // Default color (will be overridden by palette in renderer if not specified)
    let mut color = 0xFF00BFFF; // Default: blue (Deep sky blue)

    // Extract named parameters from all Object arguments
    for arg in args.iter() {
        if let Value::Object(map_rc) = arg {
            let map = map_rc.borrow();
            if let Some(Value::String(s)) = map.str_key_get("color") {
                color = parse_color(s);
            }
        }
    }

    // Handle case where color is passed as a positional string argument
    if args.len() >= offset + 3 {
        for arg in args.iter().skip(offset + 2) {
            if let Value::String(s) = arg {
                let s_lower = s.to_lowercase();
                let is_named_color = matches!(
                    s_lower.as_str(),
                    "blue" | "green" | "red" | "black" | "white"
                );
                let is_hex_color = s.starts_with('#')
                    && s.len() == 7
                    && s[1..].chars().all(|c| c.is_ascii_hexdigit())
                    || !s.starts_with('#')
                        && s.len() == 6
                        && s.chars().all(|c| c.is_ascii_hexdigit());

                if is_named_color || is_hex_color {
                    color = parse_color(s);
                    break;
                }
            }
        }
    }

    // Add pie data to plot state
    PlotContext::with_current(|ctx| {
        ctx.plot_state.pie_data.push((x_labels, y_array, color));
    });

    Value::Null
}

/// Add heatmap data to plot
/// plot.heatmap(data) -> Null
/// plot.heatmap(data, min=0, max=100) -> Null
/// plot.heatmap(data, palette="red") -> Null
/// data must be a 2D array (array of arrays of numbers)
/// Note: When called as plot.heatmap(data, ...), args[0] is the receiver (plot object), so data=args[1].
pub fn native_plot_heatmap(args: &[Value]) -> Value {
    let offset = if args.len() >= 2 && matches!(&args[0], Value::Object(_)) {
        1
    } else {
        0
    };
    if args.len() <= offset {
        return Value::Null;
    }

    // Extract data array (must be 2D array)
    let heatmap_data = match &args[offset] {
        Value::Array(arr) => {
            let arr_ref = arr.borrow();
            let mut data = Vec::new();

            // Check if array is empty
            if arr_ref.is_empty() {
                return Value::Null;
            }

            // Get first row to determine column count
            let first_row = match &arr_ref[0] {
                Value::Array(row) => {
                    let row_ref = row.borrow();
                    let mut row_data = Vec::new();
                    for val in row_ref.iter() {
                        match val {
                            Value::Number(n) => row_data.push(*n),
                            _ => return Value::Null, // Invalid data type in row
                        }
                    }
                    if row_data.is_empty() {
                        return Value::Null;
                    }
                    row_data
                }
                _ => return Value::Null, // First element must be an array
            };

            let col_count = first_row.len();
            data.push(first_row);

            // Process remaining rows
            for val in arr_ref.iter().skip(1) {
                match val {
                    Value::Array(row) => {
                        let row_ref = row.borrow();
                        let mut row_data = Vec::new();
                        for val in row_ref.iter() {
                            match val {
                                Value::Number(n) => row_data.push(*n),
                                _ => return Value::Null, // Invalid data type in row
                            }
                        }
                        // Check that all rows have the same length
                        if row_data.len() != col_count {
                            return Value::Null;
                        }
                        data.push(row_data);
                    }
                    _ => return Value::Null, // All elements must be arrays
                }
            }

            data
        }
        _ => return Value::Null,
    };

    // Check that data is not empty
    if heatmap_data.is_empty() || heatmap_data[0].is_empty() {
        return Value::Null;
    }

    // Default values
    let mut min_val: Option<f64> = None;
    let mut max_val: Option<f64> = None;
    let mut palette = "green".to_string();

    // Extract named parameters from all Object arguments
    for arg in args.iter() {
        if let Value::Object(map_rc) = arg {
            let map = map_rc.borrow();
            if let Some(Value::Number(n)) = map.str_key_get("min") {
                min_val = Some(*n);
            }
            if let Some(Value::Number(n)) = map.str_key_get("max") {
                max_val = Some(*n);
            }
            if let Some(Value::String(s)) = map.str_key_get("palette") {
                let s_lower = s.to_lowercase();
                // Validate palette name
                if matches!(s_lower.as_str(), "green" | "red" | "blue" | "bw") {
                    palette = s_lower;
                }
            }
        }
    }

    // Handle case where parameters are passed as positional arguments
    if args.len() >= offset + 2 {
        for arg in args.iter().skip(offset + 1) {
            if let Value::Number(n) = arg {
                // If min is not set, use this as min; otherwise use as max
                if min_val.is_none() {
                    min_val = Some(*n);
                } else if max_val.is_none() {
                    max_val = Some(*n);
                }
            } else if let Value::String(s) = arg {
                let s_lower = s.to_lowercase();
                if matches!(s_lower.as_str(), "green" | "red" | "blue" | "bw") {
                    palette = s_lower;
                }
            }
        }
    }

    // Add heatmap data to plot state
    PlotContext::with_current(|ctx| {
        ctx.plot_state
            .heatmap_data
            .push((heatmap_data, min_val, max_val, palette));
    });

    Value::Null
}

// ---------------------------------------------------------------------------
// Headless PNG export: plot.save(path)
// ---------------------------------------------------------------------------

/// Collect the current plot state into a `ChartData` snapshot.
/// Priority mirrors `plot.show`: pie -> bar -> heatmap -> line.
fn pending_chart_data() -> Option<CommandChartData> {
    PlotContext::with_current(|ctx| {
        let ps = &ctx.plot_state;
        if !ps.pie_data.is_empty() {
            Some(CommandChartData {
                chart_type: CommandChartType::Pie,
                lines: Vec::new(),
                bars: Vec::new(),
                pies: ps.pie_data.clone(),
                heatmaps: Vec::new(),
                xlabel: ps.xlabel.clone(),
                ylabel: ps.ylabel.clone(),
                pie_rotation: -std::f64::consts::PI / 2.0,
            })
        } else if !ps.bar_data.is_empty() {
            Some(CommandChartData {
                chart_type: CommandChartType::Bar,
                lines: Vec::new(),
                bars: ps.bar_data.clone(),
                pies: Vec::new(),
                heatmaps: Vec::new(),
                xlabel: ps.xlabel.clone(),
                ylabel: ps.ylabel.clone(),
                pie_rotation: 0.0,
            })
        } else if !ps.heatmap_data.is_empty() {
            Some(CommandChartData {
                chart_type: CommandChartType::Heatmap,
                lines: Vec::new(),
                bars: Vec::new(),
                pies: Vec::new(),
                heatmaps: ps.heatmap_data.clone(),
                xlabel: ps.xlabel.clone(),
                ylabel: ps.ylabel.clone(),
                pie_rotation: 0.0,
            })
        } else if !ps.line_data.is_empty() {
            Some(CommandChartData {
                chart_type: CommandChartType::Line,
                lines: ps.line_data.clone(),
                bars: Vec::new(),
                pies: Vec::new(),
                heatmaps: Vec::new(),
                xlabel: ps.xlabel.clone(),
                ylabel: ps.ylabel.clone(),
                pie_rotation: 0.0,
            })
        } else {
            None
        }
    })
}

/// Extract Send + Sync figure data and grid metadata from a `Figure`.
fn extract_figure_data(figure: &Rc<RefCell<Figure>>) -> (FigureData, usize, usize, Vec<String>) {
    let figure_ref = figure.borrow();
    let rows = figure_ref.axes.len();
    let cols = if rows > 0 {
        figure_ref.axes[0].len()
    } else {
        0
    };

    let mut axes_data = Vec::new();
    let mut titles = Vec::new();
    for row in &figure_ref.axes {
        let mut row_data = Vec::new();
        for axis_rc in row {
            let axis_ref = axis_rc.borrow();
            row_data.push(AxisData {
                image: axis_ref.image.as_ref().map(|img_rc| {
                    let img = img_rc.borrow();
                    Arc::new(Mutex::new(Image {
                        width: img.width,
                        height: img.height,
                        data: img.data.clone(),
                    }))
                }),
                title: axis_ref.title.clone(),
                axis_visible: axis_ref.axis_visible,
                cmap: axis_ref.cmap.clone(),
            });
            titles.push(axis_ref.title.clone().unwrap_or_default());
        }
        axes_data.push(row_data);
    }

    (
        FigureData {
            axes: axes_data,
            tight_layout: figure_ref.tight_layout,
        },
        rows,
        cols,
        titles,
    )
}

fn render_pending_plot_image() -> Result<Image, String> {
    let chart = pending_chart_data()
        .ok_or_else(|| "Cannot save plot: no plot data available.".to_string())?;
    // Same default dimensions as `plot.show` for line/bar/pie/heatmap charts.
    let mut renderer = Renderer::new_offscreen(1.0);
    Ok(renderer.render_chart_to_image(&chart, 800, 600))
}

fn render_figure_image(figure: &Rc<RefCell<Figure>>) -> Image {
    // Same pixel scale as `plot.show(figure)` (1 figure unit = 100 px).
    let (width, height) = {
        let figure_ref = figure.borrow();
        (
            (figure_ref.figsize.0 * 100.0).max(1.0) as u32,
            (figure_ref.figsize.1 * 100.0).max(1.0) as u32,
        )
    };
    let (figure_data, rows, cols, titles) = extract_figure_data(figure);
    let mut renderer = Renderer::new_offscreen(1.0);
    renderer.render_figure_data_to_image(figure_data, rows, cols, &titles, width, height)
}

fn write_png(image: &Image, path: &str) -> Result<(), String> {
    image::save_buffer_with_format(
        Path::new(path),
        &image.data,
        image.width,
        image.height,
        image::ColorType::Rgba8,
        image::ImageFormat::Png,
    )
    .map_err(|e| e.to_string())
}

/// Save a plot or figure to a PNG file without creating a window.
///
/// Supported call forms:
///   plot.save("my_plot.png")          # current line/bar/pie/heatmap data
///   plot.save("fig.png", figure)      # figure from plot.subplots(...)
///   plot.save(figure, "fig.png")
///   plot.save(path="my_plot.png")
pub fn native_plot_save(args: &[Value]) -> Value {
    let mut path: Option<String> = None;
    let mut figure: Option<Rc<RefCell<Figure>>> = None;

    for arg in args {
        match arg {
            Value::String(s) => {
                if path.is_none() {
                    path = Some(s.clone());
                }
            }
            Value::Path(p) => {
                if path.is_none() {
                    path = Some(p.to_string_lossy().to_string());
                }
            }
            Value::Figure(f) => {
                if figure.is_none() {
                    figure = Some(f.clone());
                }
            }
            Value::Object(map_rc) => {
                let map = map_rc.borrow();
                if path.is_none() {
                    for key in ["path", "filename", "file"] {
                        if let Some(Value::String(s)) = map.str_key_get(key) {
                            path = Some(s.clone());
                            break;
                        }
                    }
                }
                if figure.is_none() {
                    if let Some(Value::Figure(f)) = map.str_key_get("figure") {
                        figure = Some(f.clone());
                    }
                }
            }
            _ => {}
        }
    }

    let Some(path) = path else {
        return plot_error("plot.save() expects a file path, e.g. plot.save(\"my_plot.png\").");
    };

    let image = match figure {
        Some(figure) => render_figure_image(&figure),
        None => match render_pending_plot_image() {
            Ok(image) => image,
            Err(message) => return plot_error(message),
        },
    };

    match write_png(&image, &path) {
        Ok(()) => Value::String(path),
        Err(e) => plot_error(format!(
            "Cannot save plot: failed to write file '{}': {}",
            path, e
        )),
    }
}
