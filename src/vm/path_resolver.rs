//! Single path resolver for all DataCode filesystem operations.
//!
//! Resolution contract:
//! - DCP WebSocket sessions: paths are normalized in the package VFS.
//! - `--use-ve` sessions: paths are confined to the per-connection session folder.
//! - Normal execution: relative paths resolve against the active script/module
//!   base directory (or the process CWD when no base is set, e.g. REPL).
//!   Absolute paths are returned unchanged, `.` components are dropped, and
//!   `..` components are preserved so the OS resolves them with normal symlink
//!   semantics.
//!
//! `path(...)` values remain lexical; this resolver is applied only at
//! filesystem/predicate operation boundaries.

use std::env;
use std::path::{Component, Path, PathBuf};

/// Base directory for the current execution context.
///
/// An active VM's `base_path` is authoritative (script directory or module
/// directory). When no VM is active, fall back to the thread-local file-import
/// base path (used by direct Rust callers and tests).
pub fn base_dir() -> Option<PathBuf> {
    if let Some(ptr) = crate::vm::vm::current_vm_ptr() {
        let vm_base = unsafe { (*ptr).get_base_path() };
        if vm_base.is_some() {
            return vm_base;
        }
        // An active VM without a base path means an explicitly base-less run
        // (for example REPL or a WebSocket session): use the process CWD and
        // do not pick up a stale thread-local base from an earlier run.
        return None;
    }
    crate::vm::file_import::get_base_path()
}

/// Join a relative path onto `base`, dropping only `.` components.
/// `..` is kept so the OS resolves it naturally (including through symlinks).
fn join_preserving_parent(base: &Path, path: &Path) -> PathBuf {
    let mut out = base.to_path_buf();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => out.push(".."),
            Component::Normal(part) => out.push(part),
            Component::RootDir | Component::Prefix(_) => return path.to_path_buf(),
        }
    }
    if out.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

/// Resolve a path relative to the active base directory (normal mode).
/// Absolute paths are unchanged; an empty path stays empty.
pub fn resolve_relative_to_base(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    if path.as_os_str().is_empty() {
        return PathBuf::new();
    }
    let base = base_dir().or_else(|| env::current_dir().ok());
    match base {
        Some(base) => join_preserving_parent(&base, path),
        None => path.to_path_buf(),
    }
}

/// Resolve a path for a filesystem operation according to the active environment.
pub fn resolve_path(path: &Path) -> Result<PathBuf, String> {
    if crate::dcp::dcp_vfs_active() {
        let key = crate::dcp::normalize_vfs_path(path).map_err(|e| e.to_string())?;
        return Ok(crate::dcp::logical_path_to_pathbuf(&key));
    }

    use crate::infra::runtime_state::{get_use_ve, get_user_session_path};

    if !get_use_ve() {
        return Ok(resolve_relative_to_base(path));
    }

    let session_path = match get_user_session_path() {
        Some(p) => p,
        None => return Err("Session path not available".to_string()),
    };

    // Normalize session_path for comparison.
    let session_path_normalized = match session_path.canonicalize() {
        Ok(p) => p,
        Err(_) => session_path.clone(),
    };

    // Reject directory traversal in --use-ve mode.
    let path_str = path.to_string_lossy().to_string();
    if path_str.contains("..") {
        return Err("Path traversal not allowed in --use-ve mode".to_string());
    }

    // Empty path and "." are the current session directory.
    if path_str.is_empty() || path_str == "." {
        return Ok(session_path_normalized.clone());
    }

    if path.is_absolute() {
        // Absolute paths must point inside the session directory.
        let path_normalized = if path.exists() {
            match path.canonicalize() {
                Ok(p) => p,
                Err(_) => {
                    if path.starts_with(&session_path) || path.starts_with(&session_path_normalized)
                    {
                        path.to_path_buf()
                    } else {
                        return Err("Access outside session directory not allowed".to_string());
                    }
                }
            }
        } else if let Some(parent) = path.parent() {
            match parent.canonicalize() {
                Ok(p) => {
                    if p.starts_with(&session_path_normalized) {
                        path.to_path_buf()
                    } else {
                        let parent_components: Vec<_> = p.components().collect();
                        let session_components: Vec<_> =
                            session_path_normalized.components().collect();
                        if parent_components.len() >= session_components.len() {
                            let mut matches = true;
                            for (i, session_comp) in session_components.iter().enumerate() {
                                if i >= parent_components.len()
                                    || parent_components[i] != *session_comp
                                {
                                    matches = false;
                                    break;
                                }
                            }
                            if matches {
                                path.to_path_buf()
                            } else {
                                return Err("Path resolved outside session directory".to_string());
                            }
                        } else {
                            return Err("Path resolved outside session directory".to_string());
                        }
                    }
                }
                Err(_) => {
                    if parent.starts_with(&session_path)
                        || parent.starts_with(&session_path_normalized)
                    {
                        path.to_path_buf()
                    } else {
                        return Err("Access outside session directory not allowed".to_string());
                    }
                }
            }
        } else if path.starts_with(&session_path) || path.starts_with(&session_path_normalized) {
            path.to_path_buf()
        } else {
            return Err("Access outside session directory not allowed".to_string());
        };

        // Final safety check via normalized paths.
        if path_normalized.starts_with(&session_path_normalized)
            || path_normalized.starts_with(&session_path)
        {
            Ok(path_normalized)
        } else {
            let path_components: Vec<_> = path_normalized.components().collect();
            let session_components: Vec<_> = session_path_normalized.components().collect();
            if path_components.len() >= session_components.len() {
                let mut matches = true;
                for (i, session_comp) in session_components.iter().enumerate() {
                    if i >= path_components.len() || path_components[i] != *session_comp {
                        matches = false;
                        break;
                    }
                }
                if matches {
                    Ok(path_normalized)
                } else {
                    Err("Path resolved outside session directory".to_string())
                }
            } else {
                Err("Access outside session directory not allowed".to_string())
            }
        }
    } else {
        // Relative path resolves against the session folder and must stay inside it.
        let resolved = session_path.join(path);

        let normalized = if resolved.exists() {
            match resolved.canonicalize() {
                Ok(p) => p,
                Err(_) => resolved,
            }
        } else if let Some(parent) = resolved.parent() {
            match parent.canonicalize() {
                Ok(p) => {
                    if p.starts_with(&session_path_normalized) {
                        resolved
                    } else {
                        return Err("Path resolved outside session directory".to_string());
                    }
                }
                Err(_) => {
                    if parent.starts_with(&session_path) {
                        resolved
                    } else {
                        return Err("Path resolved outside session directory".to_string());
                    }
                }
            }
        } else {
            resolved
        };

        if normalized.starts_with(&session_path_normalized) || normalized.starts_with(&session_path)
        {
            Ok(normalized)
        } else {
            Err("Path resolved outside session directory".to_string())
        }
    }
}
