// File operations native functions

use crate::common::value::Value;
use chrono::{FixedOffset, Utc};
use regex::Regex;
use std::cell::RefCell;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::rc::Rc;

pub fn native_now(_args: &[Value]) -> Value {
    Value::Date(Utc::now().with_timezone(&FixedOffset::east_opt(0).expect("offset")))
}

pub fn native_getcwd(_args: &[Value]) -> Value {
    use crate::infra::runtime_state::get_use_ve;

    // Если включен режим use_ve, возвращаем пустой путь для безопасности
    if get_use_ve() {
        Value::Path(PathBuf::new()) // Пустой путь в режиме use_ve для безопасности
    } else {
        // Возвращаем текущую рабочую директорию
        match env::current_dir() {
            Ok(path) => Value::Path(path),
            Err(_) => Value::Path(PathBuf::new()), // При ошибке возвращаем пустой путь
        }
    }
}

/// `(exists, is_file, is_dir)` for a `Path` property lookup.
///
/// Inside a WebSocket session the answer comes from the DCP package VFS only:
/// the server disk is never probed, so `exists` cannot be used to explore it.
pub fn path_status(path: &PathBuf) -> (bool, bool, bool) {
    if let Some(vfs) = crate::dcp::get_dcp_vfs() {
        let Ok(key) = crate::dcp::normalize_vfs_path(path) else {
            return (false, false, false);
        };
        if key.is_empty() {
            return (true, false, true);
        }
        let is_file = vfs.contains_file(&key);
        let is_dir = !is_file && vfs.is_dir(&key);
        if is_file || is_dir {
            return (true, is_file, is_dir);
        }
        return session_folder_status(std::path::Path::new(&key));
    }
    if crate::infra::runtime_state::client_sandbox_active() {
        return session_folder_status(path);
    }
    (path.exists(), path.is_file(), path.is_dir())
}

/// Status of a path written earlier in this session (session folder only).
fn session_folder_status(path: &std::path::Path) -> (bool, bool, bool) {
    let Some(dir) = crate::infra::websocket::session_ve::ve_dir() else {
        return (false, false, false);
    };
    let raw = path.to_string_lossy();
    if path.is_absolute() || raw.split(['/', '\\']).any(|part| part == "..") {
        return (false, false, false);
    }
    let target = dir.join(raw.trim_start_matches("./"));
    (target.exists(), target.is_file(), target.is_dir())
}

/// Безопасное форматирование пути для сообщений об ошибках
/// В режиме --use-ve преобразует полный путь в относительный
pub fn format_path_for_error(path: &PathBuf) -> String {
    if let Some(shown) = crate::infra::websocket::session_ve::display_if_inside(path) {
        return shown;
    }
    if crate::dcp::dcp_vfs_active() {
        if let Ok(key) = crate::dcp::normalize_vfs_path(path) {
            return crate::dcp::format_logical_path(&key);
        }
    }

    use crate::infra::runtime_state::{get_use_ve, get_user_session_path};

    if get_use_ve() {
        if let Some(session_path) = get_user_session_path() {
            // Канонизируем оба пути для корректного сравнения
            let canonical_session = session_path
                .canonicalize()
                .ok()
                .unwrap_or(session_path.clone());
            let canonical_path = path.canonicalize().ok().unwrap_or(path.clone());

            // Проверяем, начинается ли путь с пути сессии
            if let Ok(stripped) = canonical_path.strip_prefix(&canonical_session) {
                // Формируем относительный путь с префиксом ./
                let relative = stripped.to_string_lossy().to_string();
                if relative.is_empty() || relative == "." {
                    "./".to_string()
                } else {
                    // Убираем начальные слеши и добавляем ./
                    let trimmed = relative.trim_start_matches(['/', '\\']);
                    if trimmed.is_empty() {
                        "./".to_string()
                    } else {
                        format!("./{}", trimmed)
                    }
                }
            } else {
                // Путь вне сессии - возвращаем как есть (не канонизированный для сохранения оригинального формата)
                path.to_string_lossy().to_string()
            }
        } else {
            // Нет пути сессии - возвращаем как есть
            path.to_string_lossy().to_string()
        }
    } else {
        // Не режим --use-ve - возвращаем полный путь
        path.to_string_lossy().to_string()
    }
}

/// Resolve a relative path against script `base_path`, VM base, or cwd (outside --use-ve).
fn resolve_relative_to_base(path: &PathBuf) -> PathBuf {
    if path.is_absolute() {
        return path.clone();
    }
    if let Some(base) = crate::vm::file_import::get_base_path() {
        return base.join(path);
    }
    if let Some(base) =
        crate::vm::vm::current_vm_ptr().and_then(|ptr| unsafe { (*ptr).get_base_path().clone() })
    {
        return base.join(path);
    }
    if let Ok(cwd) = env::current_dir() {
        return cwd.join(path);
    }
    path.clone()
}

/// Безопасное разрешение пути относительно папки сессии в режиме --use-ve
pub fn resolve_path_in_session(path: &PathBuf) -> Result<PathBuf, String> {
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

    // Нормализуем session_path для корректного сравнения
    let session_path_normalized = match session_path.canonicalize() {
        Ok(p) => p,
        Err(_) => {
            // Если канонизация не удалась, используем исходный путь
            // но нормализуем его (убираем лишние компоненты)
            session_path.clone()
        }
    };

    // Проверяем на directory traversal атаки
    let path_str = path.to_string_lossy().to_string();
    if path_str.contains("..") {
        return Err("Path traversal not allowed in --use-ve mode".to_string());
    }

    // Обрабатываем пустой путь и "." как текущую директорию сессии
    if path_str.is_empty() || path_str == "." {
        return Ok(session_path_normalized.clone());
    }

    // Проверяем абсолютные пути
    if path.is_absolute() {
        // Для абсолютных путей проверяем, что они внутри сессии
        // Пытаемся канонизировать оба пути для корректного сравнения
        let path_normalized = if path.exists() {
            match path.canonicalize() {
                Ok(p) => p,
                Err(_) => {
                    // Если канонизация не удалась, но путь существует,
                    // проверяем через starts_with с исходными путями
                    if path.starts_with(&session_path) || path.starts_with(&session_path_normalized)
                    {
                        path.clone()
                    } else {
                        return Err("Access outside session directory not allowed".to_string());
                    }
                }
            }
        } else {
            // Если файл не существует, пытаемся канонизировать родительскую директорию
            // для проверки безопасности
            if let Some(parent) = path.parent() {
                match parent.canonicalize() {
                    Ok(p) => {
                        if p.starts_with(&session_path_normalized) {
                            path.clone()
                        } else {
                            // Дополнительная проверка через сравнение компонентов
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
                                    path.clone()
                                } else {
                                    return Err(
                                        "Path resolved outside session directory".to_string()
                                    );
                                }
                            } else {
                                return Err("Path resolved outside session directory".to_string());
                            }
                        }
                    }
                    Err(_) => {
                        // Если родительская директория не может быть канонизирована,
                        // проверяем через starts_with
                        if parent.starts_with(&session_path)
                            || parent.starts_with(&session_path_normalized)
                        {
                            path.clone()
                        } else {
                            return Err("Access outside session directory not allowed".to_string());
                        }
                    }
                }
            } else {
                // Нет родительской директории - проверяем напрямую
                if path.starts_with(&session_path) || path.starts_with(&session_path_normalized) {
                    path.clone()
                } else {
                    return Err("Access outside session directory not allowed".to_string());
                }
            }
        };

        // Финальная проверка безопасности через канонизированные пути
        if path_normalized.starts_with(&session_path_normalized) {
            Ok(path_normalized)
        } else if path_normalized.starts_with(&session_path) {
            // Если session_path не был канонизирован, но путь начинается с него
            Ok(path_normalized)
        } else {
            // Дополнительная проверка через сравнение компонентов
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
        // Относительный путь разрешаем относительно папки сессии
        let resolved = session_path.join(path);

        // Нормализуем путь и проверяем, что он все еще внутри сессии
        let normalized = if resolved.exists() {
            match resolved.canonicalize() {
                Ok(p) => p,
                Err(_) => resolved,
            }
        } else {
            // Если файл не существует, проверяем родительскую директорию
            if let Some(parent) = resolved.parent() {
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
            }
        };

        if normalized.starts_with(&session_path_normalized) || normalized.starts_with(&session_path)
        {
            Ok(normalized)
        } else {
            Err("Path resolved outside session directory".to_string())
        }
    }
}

/// Конвертирует glob паттерн в regex
/// Поддерживает: *, ?, [abc], | (альтернативы), экранирование специальных символов
fn glob_to_regex(glob: &str) -> String {
    // Если паттерн содержит |, разделяем на альтернативы
    if glob.contains('|') {
        let alternatives: Vec<&str> = glob.split('|').collect();
        let regex_alternatives: Vec<String> = alternatives
            .iter()
            .map(|alt| glob_to_regex_single(alt.trim()))
            .collect();
        return format!("^({})$", regex_alternatives.join("|"));
    }

    // Для одиночного паттерна добавляем якоря
    format!("^{}$", glob_to_regex_single(glob))
}

/// Конвертирует один glob паттерн (без |) в regex
/// Не добавляет якоря ^ и $ - они добавляются в вызывающей функции
fn glob_to_regex_single(glob: &str) -> String {
    let mut regex = String::new();
    let mut chars = glob.chars().peekable();

    while let Some(ch) = chars.next() {
        match ch {
            '*' => {
                // Проверяем на ** (рекурсивный glob)
                if chars.peek() == Some(&'*') {
                    chars.next(); // Пропускаем второй *
                    regex.push_str(".*");
                } else {
                    regex.push_str(".*");
                }
            }
            '?' => {
                regex.push('.');
            }
            '.' | '(' | ')' | '[' | ']' | '{' | '}' | '+' | '^' | '$' | '\\' => {
                // Экранируем специальные символы regex (кроме |, который обрабатывается отдельно)
                regex.push('\\');
                regex.push(ch);
            }
            _ => {
                regex.push(ch);
            }
        }
    }

    regex
}

/// Рекурсивно обходит директорию и собирает все файлы и директории
/// Применяет regex фильтрацию к именам файлов и директорий, если regex задан
fn list_files_recursive(
    dir: &PathBuf,
    regex: Option<&Regex>,
    session_path: &PathBuf,
) -> Vec<Value> {
    if let Some(vfs) = crate::dcp::get_dcp_vfs() {
        return list_files_vfs(dir, regex, &vfs);
    }

    let mut files = Vec::new();

    // Проверяем безопасность пути в режиме --use-ve
    let resolved_dir = match resolve_path_in_session(dir) {
        Ok(p) => p,
        Err(_) => return files, // Пропускаем недоступные пути
    };

    if !resolved_dir.exists() || !resolved_dir.is_dir() {
        return files;
    }

    match fs::read_dir(&resolved_dir) {
        Ok(entries) => {
            for entry in entries.filter_map(Result::ok) {
                let entry_path = entry.path();

                // Пропускаем служебные файлы
                if let Some(file_name) = entry_path.file_name() {
                    if let Some(name_str) = file_name.to_str() {
                        if name_str.starts_with(".") || name_str == ".DS_Store" {
                            continue;
                        }
                    }
                }

                let metadata = match entry.metadata() {
                    Ok(m) => m,
                    Err(_) => continue,
                };

                if metadata.is_file() {
                    // Для файлов проверяем regex фильтрацию
                    if let Some(re) = regex {
                        if let Some(file_name) = entry_path.file_name() {
                            if let Some(name_str) = file_name.to_str() {
                                if !re.is_match(name_str) {
                                    continue; // Файл не соответствует regex
                                }
                            } else {
                                continue; // Невалидное имя файла
                            }
                        } else {
                            continue; // Нет имени файла
                        }
                    }
                    files.push(Value::Path(entry_path));
                } else if metadata.is_dir() {
                    // Для директорий проверяем regex фильтрацию (если задан)
                    let should_include = if let Some(re) = regex {
                        if let Some(dir_name) = entry_path.file_name() {
                            if let Some(name_str) = dir_name.to_str() {
                                re.is_match(name_str)
                            } else {
                                false // Невалидное имя директории
                            }
                        } else {
                            false // Нет имени директории
                        }
                    } else {
                        true // Если regex не задан, включаем все директории
                    };

                    if should_include {
                        // Добавляем директорию в результат
                        files.push(Value::Path(entry_path.clone()));
                    }

                    // Рекурсивно обходим содержимое директории
                    let sub_files = list_files_recursive(&entry_path, regex, session_path);
                    files.extend(sub_files);
                }
            }
        }
        Err(_) => {
            // Игнорируем ошибки чтения директории
        }
    }

    files
}

fn list_files_vfs(dir: &PathBuf, regex: Option<&Regex>, vfs: &crate::dcp::DcpVfs) -> Vec<Value> {
    let prefix = match resolve_path_in_session(dir) {
        Ok(p) => crate::dcp::normalize_vfs_path(&p).unwrap_or_default(),
        Err(_) => return Vec::new(),
    };

    let mut files = Vec::new();
    if !prefix.is_empty() && !vfs.is_dir(&prefix) {
        if vfs.contains_file(&prefix) {
            return vec![Value::Path(crate::dcp::logical_path_to_pathbuf(&prefix))];
        }
    } else {
        list_files_vfs_recursive(&prefix, regex, vfs, &mut files);
    }
    // Files written earlier in this session, as logical `./…` paths.
    for rel in crate::infra::websocket::session_ve::list_written(&prefix) {
        let name = rel.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if regex.as_ref().is_none_or(|re| re.is_match(name)) {
            files.push(Value::Path(rel));
        }
    }
    files
}

fn list_files_vfs_recursive(
    prefix: &str,
    regex: Option<&Regex>,
    vfs: &crate::dcp::DcpVfs,
    out: &mut Vec<Value>,
) {
    for child_path in vfs.list_dir_paths(prefix) {
        let key = crate::dcp::normalize_vfs_path(&child_path).unwrap_or_default();
        let name = child_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("");
        if name.starts_with('.') || name == ".DS_Store" {
            continue;
        }

        if vfs.contains_file(&key) {
            if regex.as_ref().is_none_or(|re| re.is_match(name)) {
                out.push(Value::Path(child_path));
            }
        } else if vfs.is_dir(&key) {
            if regex.as_ref().is_none_or(|re| re.is_match(name)) {
                out.push(Value::Path(child_path.clone()));
            }
            list_files_vfs_recursive(&key, regex, vfs, out);
        }
    }
}

pub fn native_list_files(args: &[Value]) -> Value {
    if args.is_empty() {
        return Value::Array(Rc::new(RefCell::new(Vec::new())));
    }

    // Первый аргумент - путь к директории
    let dir_path = match &args[0] {
        Value::Path(p) => p.clone(),
        Value::String(s) => PathBuf::from(s),
        _ => return Value::Array(Rc::new(RefCell::new(Vec::new()))),
    };

    // Второй аргумент (опциональный) - regex паттерн для фильтрации
    let regex_pattern = if args.len() > 1 {
        match &args[1] {
            Value::String(s) if !s.is_empty() => Some(s.clone()),
            _ => None,
        }
    } else {
        None
    };

    // Компилируем regex, если он задан
    let regex = if let Some(pattern) = &regex_pattern {
        // Проверяем, является ли паттерн glob-подобным (содержит * или ?)
        let is_glob = pattern.contains('*') || pattern.contains('?');

        let regex_pattern_str = if is_glob {
            // Конвертируем glob в regex
            glob_to_regex(pattern)
        } else {
            // Используем как есть (предполагаем, что это уже regex)
            pattern.clone()
        };

        match Regex::new(&regex_pattern_str) {
            Ok(re) => Some(re),
            Err(e) => {
                // При ошибке компиляции regex устанавливаем ошибку и возвращаем пустой массив
                use crate::infra::runtime_state::set_native_error;
                set_native_error(format!("Invalid regex pattern '{}': {}", pattern, e));
                return Value::Array(Rc::new(RefCell::new(Vec::new())));
            }
        }
    } else {
        None
    };

    let dir_path_str = dir_path.to_string_lossy().to_string();

    // Проверяем, является ли это SMB путем (lib://)
    if dir_path_str.starts_with("lib://") {
        let (share_name, dir_path_on_share) =
            match crate::file_io::parse_lib_smb_path(&dir_path_str) {
                Ok(parts) => parts,
                Err(err_msg) => {
                    use crate::infra::runtime_state::set_native_error;
                    set_native_error(err_msg);
                    return Value::Array(Rc::new(RefCell::new(Vec::new())));
                }
            };

        // Получаем SmbManager из thread-local storage; hold lock only for list_files, then release before building result.
        if let Some(smb_manager) = crate::vm::file_ops::get_smb_manager() {
            let regex_str = regex_pattern.as_deref();
            let list_result = {
                let guard = smb_manager.lock().unwrap();
                guard.list_files(&share_name, &dir_path_on_share, regex_str, true)
            };
            match list_result {
                Ok(files) => {
                    let file_values: Vec<Value> = files
                        .iter()
                        .map(|f| {
                            // Конструируем полный путь для SMB
                            let full_path = if dir_path_on_share.is_empty() {
                                format!("lib://{}/{}", share_name, f)
                            } else {
                                format!("lib://{}/{}/{}", share_name, dir_path_on_share, f)
                            };
                            Value::Path(PathBuf::from(full_path))
                        })
                        .collect();
                    Value::Array(Rc::new(RefCell::new(file_values)))
                }
                Err(_) => Value::Array(Rc::new(RefCell::new(Vec::new()))),
            }
        } else {
            Value::Array(Rc::new(RefCell::new(Vec::new())))
        }
    } else {
        // Обычная локальная директория
        // Разрешаем путь относительно папки сессии в режиме --use-ve
        let resolved_path = match resolve_path_in_session(&dir_path) {
            Ok(p) => p,
            Err(err_msg) => {
                // При ошибке безопасности сохраняем сообщение об ошибке
                use crate::infra::runtime_state::set_native_error;
                set_native_error(err_msg);
                return Value::Array(Rc::new(RefCell::new(Vec::new())));
            }
        };

        // Получаем путь сессии для проверки безопасности в рекурсивной функции
        use crate::infra::runtime_state::{get_use_ve, get_user_session_path};
        let session_path = if get_use_ve() {
            get_user_session_path().unwrap_or_else(|| PathBuf::from("."))
        } else {
            PathBuf::from(".")
        };

        // Используем рекурсивную функцию для обхода директории
        let files = list_files_recursive(&resolved_path, regex.as_ref(), &session_path);
        Value::Array(Rc::new(RefCell::new(files)))
    }
}

/// Reads a file as raw bytes. Path rules match `read_file` (local + `lib://` SMB).
pub fn native_read_file_bin(args: &[Value]) -> Value {
    if args.is_empty() {
        return Value::Null;
    }

    let file_path = match &args[0] {
        Value::Path(p) => p.clone(),
        Value::String(s) => PathBuf::from(s),
        _ => return Value::Null,
    };

    let file_path_str = file_path.to_string_lossy().to_string();

    if file_path_str.starts_with("lib://") {
        let (share_name, file_path_on_share) =
            match crate::file_io::parse_lib_smb_path(&file_path_str) {
                Ok(parts) => parts,
                Err(err_msg) => {
                    use crate::infra::runtime_state::set_native_error;
                    set_native_error(err_msg);
                    return Value::Null;
                }
            };

        if let Some(smb_manager) = crate::vm::file_ops::get_smb_manager() {
            let read_result = {
                let guard = smb_manager.lock().unwrap();
                guard.read_file(&share_name, &file_path_on_share)
            };
            match read_result {
                Ok(content) => {
                    Value::ByteBuffer(crate::common::value::ByteBuffer::from_vec(content))
                }
                Err(_) => Value::Null,
            }
        } else {
            Value::Null
        }
    } else {
        match crate::file_io::read_bytes_from_path(&file_path) {
            Ok(content) => Value::ByteBuffer(crate::common::value::ByteBuffer::from_vec(content)),
            Err(err_msg) => {
                use crate::infra::runtime_state::set_native_error;
                set_native_error(err_msg);
                Value::Null
            }
        }
    }
}
