// Тесты для path_parent() в DataCode.
//
// Проверяем:
// 1. Текущий каталог "."
// 2. Файл без родительского каталога
// 3. Относительные пути
// 4. Вложенные относительные пути
// 5. Абсолютные пути
// 6. Корневой каталог "/"

#[cfg(test)]
mod tests {
    use data_code::{run, Value};
    use std::path::PathBuf;

    // Выполнение DataCode-кода.
    fn run_source(source: &str) -> Value {
        match run(source) {
            Ok(value) => value,
            Err(error) => panic!("DataCode execution failed:\n{}\nError: {:?}", source, error),
        }
    }

    // Проверка возвращаемого Path.
    fn assert_path_result(source: &str, expected: &str) {
        let result = run_source(source);

        match result {
            Value::Path(path) => {
                assert_eq!(
                    path,
                    PathBuf::from(expected),
                    "Expected path '{}', got '{}'",
                    expected,
                    path.display()
                );
            }
            Value::Null => {
                panic!("Expected Path('{}'), got Null", expected);
            }
            value => {
                panic!("Expected Path('{}'), got {:?}", expected, value);
            }
        }
    }

    // Проверка отсутствия родительского каталога.
    fn assert_null_result(source: &str) {
        let result = run_source(source);

        assert!(
            matches!(result, Value::Null),
            "Expected Null, got {:?}",
            result
        );
    }

    // --------------------------------------------------
    // Относительные пути
    // --------------------------------------------------

    #[test]
    fn test_current_directory() {
        assert_path_result("path_parent(path(\".\"))", ".");
    }

    #[test]
    fn test_file_without_directory() {
        assert_path_result("path_parent(path(\"file.txt\"))", ".");
    }

    #[test]
    fn test_relative_path() {
        assert_path_result("path_parent(path(\"src/main.rs\"))", "src");
    }

    #[test]
    fn test_nested_relative_path() {
        assert_path_result("path_parent(path(\"src/lib/module.rs\"))", "src/lib");
    }

    // --------------------------------------------------
    // Абсолютные пути
    // --------------------------------------------------

    #[cfg(unix)]
    #[test]
    fn test_absolute_path() {
        assert_path_result("path_parent(path(\"/home/user/file.txt\"))", "/home/user");
    }

    #[cfg(unix)]
    #[test]
    fn test_root_directory() {
        assert_null_result("path_parent(path(\"/\"))");
    }

    // --------------------------------------------------
    // Проверка типа результата
    // --------------------------------------------------

    #[test]
    fn test_parent_returns_path_type() {
        let result = run_source("typeof(path_parent(path(\"src/main.rs\")))");

        match result {
            Value::String(value) => {
                assert_eq!(value, "path");
            }
            value => {
                panic!("Expected String(\"path\"), got {:?}", value);
            }
        }
    }

    #[test]
    fn test_root_returns_null_type() {
        #[cfg(unix)]
        {
            let result = run_source("typeof(path_parent(path(\"/\")))");

            match result {
                Value::String(value) => {
                    assert_eq!(value, "null");
                }
                value => {
                    panic!("Expected String(\"null\"), got {:?}", value);
                }
            }
        }
    }
}
