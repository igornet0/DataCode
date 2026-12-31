// Компилятор AST → Bytecode

use crate::bytecode::{CapturedVar, Chunk, Function, OpCode};
use crate::common::error::LangError;
use crate::common::value::Value;
use crate::compiler::args;
use crate::compiler::closure;
use crate::compiler::constant_fold;
use crate::compiler::context::{ExceptionHandler, LoopContext};
use crate::compiler::expr;
use crate::compiler::labels::LabelManager;
use crate::compiler::natives;
use crate::compiler::scope::ScopeManager;
use crate::compiler::stmt;
use crate::compiler::unpack;
use crate::debug_println;
use crate::lexer::TokenKind;
use crate::parser::ast::{
    Arg, AssignTarget, Expr, ImportItem, ImportStmt, Stmt, TypePart, UnpackPattern,
};
use std::sync::Arc;

pub struct Compiler {
    chunk: Chunk,
    functions: Vec<Function>,
    function_names: Vec<String>,               // Имена функций для поиска
    current_function: Option<usize>,           // Индекс текущей компилируемой функции
    scope: ScopeManager,                       // Управление областями видимости
    labels: LabelManager,                      // Управление метками и jump-инструкциями
    current_line: usize,                       // Текущий номер строки (для отладки и ошибок)
    exception_handlers: Vec<ExceptionHandler>, // Стек обработчиков исключений
    error_type_table: Vec<String>,             // Таблица типов ошибок для текущей функции
    loop_contexts: Vec<LoopContext>,           // Стек контекстов циклов для break/continue
    /// Symbols from `from module import X`: name -> module. Uppercase names from file modules are compiled as constructor calls.
    imported_symbols: std::collections::HashMap<String, String>,
    /// Set when compiling `from M import *`; unknown call names may allocate globals for runtime ImportFrom.
    has_star_import: bool,
    /// Class name -> list of private field names (for inheritance: merge in subclass constructors).
    class_private_fields: std::collections::HashMap<String, Vec<String>>,
    /// Class name -> list of protected field names (for inheritance: merge in subclass constructors).
    class_protected_fields: std::collections::HashMap<String, Vec<String>>,
    /// Class name -> list of private method names (for inheritance: merge in subclass constructors).
    class_private_methods: std::collections::HashMap<String, Vec<String>>,
    /// Class name -> list of protected method names (for inheritance: merge in subclass constructors).
    class_protected_methods: std::collections::HashMap<String, Vec<String>>,
    /// Subclass name -> superclass name, set when implicit constructor was skipped (superclass has no matching constructor).
    class_superclass: std::collections::HashMap<String, String>,
    /// Class name -> true if extends Table (directly or indirectly). Used for isinstance(x, Table).
    class_extends_table: std::collections::HashMap<String, bool>,
    /// Class name -> true if extends SQLEnum (directly or indirectly).
    class_extends_sqenum: std::collections::HashMap<String, bool>,
    /// Class name -> (constructor_name, function_index). For extends_table classes with implicit field constructor; used to resolve named-arg calls.
    class_constructor: std::collections::HashMap<String, (String, usize)>,
    /// Class names marked with @Abstract (so calls load class object for VM __abstract check).
    abstract_classes: std::collections::HashSet<String>,
    /// Class name -> env_prefix from model_config (Settings subclasses). Used to pass nested_specs to load_env.
    class_settings_env_prefix: std::collections::HashMap<String, String>,
    /// Class name -> nested_specs Value (array) for Settings subclasses. Subclasses use parent's value when calling super.
    class_nested_specs_value: std::collections::HashMap<String, Value>,
    /// Class name -> default required_keys array for Settings subclasses. Used at call site for Config(path) to pass 3 args.
    class_required_keys_value: std::collections::HashMap<String, Value>,
    /// Source file path for error messages.
    source_name: Option<String>,
    /// Preloaded `native_call_descriptor` rows (import ml / etc.).
    native_call_param_registry:
        Option<Arc<crate::vm::native_call_registry::NativeCallParamRegistry>>,
    /// Best-effort set-type tracking for emitting set integral opcodes.
    known_set_vars: std::collections::HashSet<String>,
    /// Best-effort class-instance tracking to avoid miscompiling `.add`.
    known_class_instance_vars: std::collections::HashSet<String>,
    /// Best-effort const tuple-of-pairs tracking for for-in unroll.
    known_const_pair_tuples: std::collections::HashMap<String, Vec<(i64, i64)>>,
    /// Names assigned or declared in the current compilation unit (scope-aware object literal keys).
    known_bound_names: std::collections::HashSet<String>,
    /// Nesting depth of active `for` pattern scopes.
    for_loop_scope_depth: usize,
    /// Module-level compile-time constant bindings (for default parameter resolution).
    compile_time_bindings: std::collections::HashMap<String, Value>,
    /// Per-compile pass counter for duplicate function names (nested fns with the same name).
    function_compile_pass: std::collections::HashMap<String, usize>,
    /// Local slot index -> user function index (nested fn bindings and self-recursion).
    local_fn_by_slot: std::collections::HashMap<usize, usize>,
    /// Names of functions with generic decorators (bypass static call fast paths).
    decorated_functions: std::collections::HashSet<String>,
    /// When true (script entry), emit a call to `fn __main__` at end of the main chunk. When false (imported .dc module), only compile `__main__` without invoking it.
    invoke_main_entry: bool,
}

impl Compiler {
    pub fn new() -> Self {
        Self::new_with_source_and_native_registry(None, None)
    }

    pub fn new_with_native_call_registry(
        registry: Option<Arc<crate::vm::native_call_registry::NativeCallParamRegistry>>,
    ) -> Self {
        Self::new_with_source_and_native_registry(None, registry)
    }

    pub fn new_with_source_name(source_name: Option<&str>) -> Self {
        Self::new_with_source_and_native_registry(source_name, None)
    }

    pub fn new_with_source_and_native_registry(
        source_name: Option<&str>,
        native_call_param_registry: Option<
            Arc<crate::vm::native_call_registry::NativeCallParamRegistry>,
        >,
    ) -> Self {
        let mut compiler = Self {
            chunk: Chunk::new(),
            functions: Vec::new(),
            function_names: Vec::new(),
            current_function: None,
            scope: ScopeManager::new(),
            labels: LabelManager::new(),
            current_line: 0,
            exception_handlers: Vec::new(),
            error_type_table: Vec::new(),
            loop_contexts: Vec::new(),
            imported_symbols: std::collections::HashMap::new(),
            has_star_import: false,
            class_private_fields: std::collections::HashMap::new(),
            class_protected_fields: std::collections::HashMap::new(),
            class_private_methods: std::collections::HashMap::new(),
            class_protected_methods: std::collections::HashMap::new(),
            class_superclass: std::collections::HashMap::new(),
            class_extends_table: std::collections::HashMap::new(),
            class_extends_sqenum: std::collections::HashMap::new(),
            class_constructor: std::collections::HashMap::new(),
            abstract_classes: std::collections::HashSet::new(),
            class_settings_env_prefix: std::collections::HashMap::new(),
            class_nested_specs_value: std::collections::HashMap::new(),
            class_required_keys_value: std::collections::HashMap::new(),
            source_name: source_name.map(String::from),
            native_call_param_registry,
            known_set_vars: std::collections::HashSet::new(),
            known_class_instance_vars: std::collections::HashSet::new(),
            known_const_pair_tuples: std::collections::HashMap::new(),
            known_bound_names: std::collections::HashSet::new(),
            for_loop_scope_depth: 0,
            compile_time_bindings: std::collections::HashMap::new(),
            function_compile_pass: std::collections::HashMap::new(),
            local_fn_by_slot: std::collections::HashMap::new(),
            decorated_functions: std::collections::HashSet::new(),
            invoke_main_entry: true,
        };
        compiler.register_natives();
        compiler
    }

    /// Compiler for an importable module: defines `__main__` but does not call it when the module is loaded.
    pub fn for_module(
        source_name: Option<&str>,
        native_call_param_registry: Option<
            Arc<crate::vm::native_call_registry::NativeCallParamRegistry>,
        >,
    ) -> Self {
        let mut c =
            Self::new_with_source_and_native_registry(source_name, native_call_param_registry);
        c.invoke_main_entry = false;
        c
    }

    fn register_natives(&mut self) {
        natives::register_natives(&mut self.scope.globals);
    }

    pub fn compile(&mut self, statements: &[Stmt]) -> Result<Chunk, LangError> {
        self.chunk.set_source_name(self.source_name.as_deref());
        // Начинаем область видимости для главной функции
        self.begin_scope();

        self.pass_sorted_top_level_function_slots(statements);

        // `import m` names are module namespaces everywhere in the file, including function bodies
        // compiled before the import statement: `m.add(x)` / `m.get(k)` are module calls, not
        // set/dict method fast paths.
        for stmt in statements {
            if let Stmt::Import {
                import_stmt: crate::parser::ast::ImportStmt::Modules(modules),
                ..
            } = stmt
            {
                self.known_class_instance_vars
                    .extend(modules.iter().cloned());
            }
        }

        // Первый проход: объявляем все функции (forward declaration), включая вложенные
        self.collect_all_functions(statements)?;

        self.pass_declare_global_lets(statements);

        // Второй проход: компилируем все statements (порядок детерминирован — AST/parse order, Vec).
        // pop_value: снимать значение со стека, если не последний statement или последний не производит значения (программа без выражения должна вернуть Null).
        // Expr и If (с ветками-выражениями) оставляют значение на стеке — не снимаем.
        let last_is_expression = statements
            .last()
            .map(|s| matches!(s, Stmt::Expr { .. } | Stmt::If { .. }))
            .unwrap_or(false);
        for (i, stmt) in statements.iter().enumerate() {
            let is_last = i == statements.len() - 1;
            let pop_value = !is_last || !last_is_expression;
            self.compile_stmt_with_pop(stmt, pop_value)?;
        }

        // Script entry: call __main__ if present. Module compile skips auto-invoke (see invoke_main_entry).
        if self.invoke_main_entry {
            self.emit_main_entry_call()?;
        } else {
            self.chunk
                .write_with_line(OpCode::Return, self.current_line);
        }

        // Заканчиваем область видимости главной функции
        self.end_scope();

        // Эталонный алгоритм апгрейда jump-инструкций: стабилизация layout и финализация
        self.labels
            .stabilize_layout(&mut self.chunk, self.current_line)?;
        self.labels
            .finalize_jumps(&mut self.chunk, self.current_line)?;

        // Очищаем метки после финализации главного скрипта
        self.labels.clear();

        crate::bytecode::fuse_superinstructions(&mut self.chunk);
        Ok(self.chunk.clone())
    }

    /// Emit LoadGlobal(__main__) + Call at end of the main chunk (script entry only).
    fn emit_main_entry_call(&mut self) -> Result<(), LangError> {
        if let Some(main_fn_index) = self.function_names.iter().position(|n| n == "__main__") {
            // Найдена функция __main__, вызываем её вместо выполнения кода верхнего уровня
            let main_function = &self.functions[main_fn_index];
            let main_arity = main_function.arity;

            // Загружаем функцию __main__
            if let Some(&global_index) = self.scope.globals.get("__main__") {
                // Если __main__ принимает аргументы, передаем их из argv
                if main_arity > 0 {
                    // Регистрируем argv в scope для доступа (если его там еще нет)
                    let argv_global_index = if let Some(&idx) = self.scope.globals.get("argv") {
                        debug_println!(
                            "[DEBUG compiler] argv уже зарегистрирован в scope с индексом {}",
                            idx
                        );
                        idx
                    } else {
                        // argv будет установлен в VM, создаем временный индекс
                        let idx = self.scope.globals.len();
                        self.scope.globals.insert("argv".to_string(), idx);
                        self.chunk.global_names.insert(idx, "argv".to_string());
                        debug_println!("[DEBUG compiler] Зарегистрирован argv в scope с индексом {} и в chunk.global_names", idx);
                        idx
                    };
                    // Индекс для загрузки __main__ должен быть строго меньше argv, иначе после update_chunk_indices
                    // все LoadGlobal(76) станут argv и вызов подменится на "Can only call functions, got: Array".
                    let load_main_idx =
                        std::cmp::min(global_index, argv_global_index.saturating_sub(1));
                    self.chunk
                        .global_names
                        .insert(load_main_idx, "__main__".to_string());
                } else {
                    self.chunk
                        .global_names
                        .insert(global_index, "__main__".to_string());
                }
                if main_arity > 0 {
                    let argv_global_index = self
                        .scope
                        .globals
                        .get("argv")
                        .copied()
                        .unwrap_or(self.scope.globals.len());
                    let load_main_idx =
                        std::cmp::min(global_index, argv_global_index.saturating_sub(1));

                    // Загружаем аргументы из argv для каждого параметра функции
                    // Порядок важен: сначала загружаем все аргументы, потом функцию
                    for i in 0..main_arity {
                        // Проверяем границы массива: если i >= len(argv), используем значение по умолчанию
                        // Загружаем argv для проверки длины
                        self.chunk.write_with_line(
                            OpCode::LoadGlobal(argv_global_index),
                            self.current_line,
                        );
                        self.chunk
                            .write_with_line(OpCode::GetArrayLength, self.current_line);
                        // Загружаем индекс i
                        let index_const = self.chunk.add_constant(Value::Number(i as f64));
                        self.chunk
                            .write_with_line(OpCode::Constant(index_const), self.current_line);
                        // Сравниваем: i < len(argv) <=> len(argv) > i. Стек [length, i]; VM Greater даёт (a > b) при pop b, pop a -> (length > i). JumpIfFalse: при false (i >= length) переходим к default.
                        self.chunk
                            .write_with_line(OpCode::Greater, self.current_line);

                        // Создаем метки для условного перехода
                        let default_value_label = self.labels.create_label();
                        let after_default_label = self.labels.create_label();

                        // Если (length > i) false, т.е. i >= len(argv), переходим к загрузке значения по умолчанию
                        self.labels.emit_jump(
                            &mut self.chunk,
                            self.current_line,
                            true,
                            default_value_label,
                        )?;

                        // Путь 1: argv[i] существует, загружаем его
                        // Загружаем argv снова для получения элемента
                        self.chunk.write_with_line(
                            OpCode::LoadGlobal(argv_global_index),
                            self.current_line,
                        );
                        // Загружаем индекс i
                        let index_const = self.chunk.add_constant(Value::Number(i as f64));
                        self.chunk
                            .write_with_line(OpCode::Constant(index_const), self.current_line);
                        // Получаем argv[i]
                        self.chunk
                            .write_with_line(OpCode::GetArrayElement, self.current_line);
                        // Переходим к преобразованию типа
                        self.labels.emit_jump(
                            &mut self.chunk,
                            self.current_line,
                            false,
                            after_default_label,
                        )?;

                        // Путь 2: argv[i] не существует, загружаем значение по умолчанию
                        self.labels
                            .mark_label(default_value_label, self.chunk.code.len());

                        // Определяем значение по умолчанию: сначала проверяем default_values функции,
                        // затем используем значения по умолчанию в зависимости от типа параметра
                        let default_value = if let Some(Some(function_default)) =
                            main_function.default_values.get(i)
                        {
                            // Используем значение по умолчанию из определения функции
                            function_default.clone()
                        } else if let Some(param_type) = main_function.param_types.get(i) {
                            // Используем значение по умолчанию в зависимости от типа
                            if let Some(type_parts) = param_type {
                                let has_num =
                                    TypePart::slice_walk_type_names(type_parts, &mut |s| {
                                        s == "int" || s == "float" || s == "num" || s == "number"
                                    });
                                let has_str =
                                    TypePart::slice_walk_type_names(type_parts, &mut |s| {
                                        s == "str" || s == "string"
                                    });
                                let has_bool =
                                    TypePart::slice_walk_type_names(type_parts, &mut |s| {
                                        s == "bool" || s == "boolean"
                                    });
                                if has_num {
                                    Value::Number(0.0)
                                } else if has_str {
                                    Value::String(String::new())
                                } else if has_bool {
                                    Value::Bool(false)
                                } else {
                                    Value::Null
                                }
                            } else {
                                // Тип не указан - используем null
                                Value::Null
                            }
                        } else {
                            // Тип параметра не указан - используем null
                            Value::Null
                        };

                        // Загружаем значение по умолчанию на стек
                        let default_const = self.chunk.add_constant(default_value);
                        self.chunk
                            .write_with_line(OpCode::Constant(default_const), self.current_line);

                        // Помечаем метку после значения по умолчанию
                        self.labels
                            .mark_label(after_default_label, self.chunk.code.len());

                        // Преобразуем значение в нужный тип, если необходимо
                        // (для значения по умолчанию это обычно не нужно, но для argv[i] нужно)
                        if let Some(param_type) = main_function.param_types.get(i) {
                            if let Some(type_parts) = param_type {
                                // Значения argv уже приведены к типам в run_api (coerce_main_arg); int() оставлен
                                // только для чистого `int`, чтобы float/num не усекались.
                                let has_int =
                                    TypePart::slice_walk_type_names(type_parts, &mut |s| {
                                        s == "int"
                                    });
                                let has_other =
                                    TypePart::slice_walk_type_names(type_parts, &mut |s| {
                                        s != "int"
                                    });
                                if has_int && !has_other {
                                    if let Some(&int_global_index) = self.scope.globals.get("int") {
                                        self.chunk.write_with_line(
                                            OpCode::LoadGlobal(int_global_index),
                                            self.current_line,
                                        );
                                        self.chunk
                                            .write_with_line(OpCode::Call(1), self.current_line);
                                    }
                                }
                            }
                        }
                        // Значение argv[i] или значение по умолчанию (возможно преобразованное) теперь на стеке
                    }

                    // Теперь загружаем функцию на стек (load_main_idx гарантированно < argv, чтобы патч не подменил на argv)
                    // На стеке: [argv[0], argv[1], ..., argv[n-1]]
                    self.chunk
                        .write_with_line(OpCode::LoadGlobal(load_main_idx), self.current_line);
                    // Теперь на стеке: [argv[0], argv[1], ..., argv[n-1], function]
                    // Вызываем функцию с аргументами из argv
                    self.chunk
                        .write_with_line(OpCode::Call(main_arity), self.current_line);
                } else {
                    // __main__ не принимает аргументы
                    // Загружаем функцию на стек
                    self.chunk
                        .write_with_line(OpCode::LoadGlobal(global_index), self.current_line);
                    // Вызываем функцию
                    self.chunk
                        .write_with_line(OpCode::Call(0), self.current_line);
                }
            }
        } else {
            // Функция __main__ не найдена, выполняем код верхнего уровня как обычно
            self.chunk
                .write_with_line(OpCode::Return, self.current_line);
        }
        Ok(())
    }

    /// Рекурсивно собирает все объявления функций на всех уровнях вложенности
    fn collect_all_functions(&mut self, statements: &[Stmt]) -> Result<(), LangError> {
        for stmt in statements {
            match stmt {
                Stmt::Function {
                    name,
                    params,
                    return_type,
                    complexity,
                    body,
                    is_cached,
                    ws_route,
                    decorators,
                    ..
                }
                | Stmt::StreamFunction {
                    name,
                    params,
                    return_type,
                    complexity,
                    body,
                    is_cached,
                    ws_route,
                    decorators,
                    ..
                } => {
                    // Объявляем функцию с правильной сигнатурой сразу
                    let arity = params.len();
                    let param_names: Vec<String> = params.iter().map(|p| p.name.clone()).collect();
                    let param_types: Vec<Option<Vec<crate::parser::ast::TypePart>>> =
                        params.iter().map(|p| p.type_annotation.clone()).collect();

                    let mut function = if *is_cached && !matches!(stmt, Stmt::StreamFunction { .. })
                    {
                        Function::with_cache(name.clone(), arity)
                    } else {
                        Function::new(name.clone(), arity)
                    };
                    if matches!(stmt, Stmt::StreamFunction { .. }) {
                        function.is_stream = true;
                    }
                    // Generic decorators: the name is rebound at runtime, so static call
                    // resolution must not treat this function as a direct constant callee.
                    if !decorators.is_empty() {
                        self.decorated_functions.insert(name.clone());
                    }

                    // Устанавливаем имена и типы параметров сразу
                    function.param_names = param_names;
                    function.param_types = param_types;
                    function.return_type = return_type.clone();
                    function.complexity = complexity.clone();
                    // Инициализируем default_values как None для всех параметров (обработаем позже)
                    function.default_values = vec![None; params.len()];
                    // `ws_route` metadata is stamped by the `websocket.ws_route`
                    // runtime decorator, not the compiler.
                    let _ = ws_route;

                    self.functions.push(function);
                    self.function_names.push(name.clone());
                    // Use existing global index if already assigned (e.g. top-level sorted), else assign new
                    let global_index = if let Some(&idx) = self.scope.globals.get(name) {
                        idx
                    } else {
                        let idx = self.scope.globals.len();
                        self.scope.globals.insert(name.clone(), idx);
                        idx
                    };
                    // Ensure chunk.global_names has this index (collect_all_functions runs before compile_stmt)
                    self.chunk.global_names.insert(global_index, name.clone());

                    // Рекурсивно собираем функции из тела этой функции
                    self.collect_all_functions(body)?;
                }
                Stmt::If {
                    then_branch,
                    else_branch,
                    ..
                } => {
                    // Рекурсивно собираем функции из веток if
                    self.collect_all_functions(then_branch)?;
                    if let Some(else_branch) = else_branch {
                        self.collect_all_functions(else_branch)?;
                    }
                }
                Stmt::While { body, .. } => {
                    // Рекурсивно собираем функции из тела while
                    self.collect_all_functions(body)?;
                }
                Stmt::For { body, .. } => {
                    // Рекурсивно собираем функции из тела for
                    self.collect_all_functions(body)?;
                }
                Stmt::Try {
                    try_block,
                    catch_blocks,
                    else_block,
                    ..
                } => {
                    // Рекурсивно собираем функции из try блока
                    self.collect_all_functions(try_block)?;
                    // Рекурсивно собираем функции из catch блоков
                    for catch_block in catch_blocks {
                        self.collect_all_functions(&catch_block.body)?;
                    }
                    // Рекурсивно собираем функции из else блока (если есть)
                    if let Some(else_block) = else_block {
                        self.collect_all_functions(else_block)?;
                    }
                }
                Stmt::Class { .. } => {
                    // Классы обрабатываются в compile_stmt
                }
                _ => {
                    // Другие statements не содержат вложенных statements
                }
            }
        }
        Ok(())
    }

    fn pass_sorted_top_level_function_slots(&mut self, statements: &[Stmt]) {
        let mut top_level_fn_names: Vec<String> = statements
            .iter()
            .filter_map(|s| match s {
                Stmt::Function { name, .. } | Stmt::StreamFunction { name, .. } => {
                    Some(name.clone())
                }
                _ => None,
            })
            .collect();
        top_level_fn_names.sort();
        for name in &top_level_fn_names {
            if !self.scope.globals.contains_key(name) {
                let idx = self.scope.globals.len();
                self.scope.globals.insert(name.clone(), idx);
            }
        }
    }

    fn pass_declare_global_lets(&mut self, statements: &[Stmt]) {
        for stmt in statements {
            if let Stmt::Let {
                name,
                is_global: true,
                ..
            } = stmt
            {
                self.declare_global_name(name);
            }
        }
    }

    /// Объявляет имя глобальной переменной в scope и chunk (без генерации байткода).
    /// Используется ранним проходом, чтобы глобалы вроде `settings` были видны при компиляции тел функций.
    fn declare_global_name(&mut self, name: &str) {
        self.scope.explicit_globals.insert(name.to_string());
        if self.scope.globals.contains_key(name) {
            return;
        }
        let idx = self.scope.globals.len();
        self.scope.globals.insert(name.to_string(), idx);
        self.chunk.global_names.insert(idx, name.to_string());
    }

    pub fn get_functions(mut self) -> Vec<Function> {
        // Function bodies are final (jumps laid out) once compilation is done.
        for function in &mut self.functions {
            crate::bytecode::fuse_superinstructions(&mut function.chunk);
        }
        self.functions
    }

    fn compile_stmt(&mut self, stmt: &Stmt) -> Result<(), LangError> {
        self.compile_stmt_with_pop(stmt, true)
    }

    fn compile_stmt_with_pop(&mut self, stmt: &Stmt, pop_value: bool) -> Result<(), LangError> {
        let mut ctx = self.create_context();
        stmt::compile_stmt(&mut ctx, stmt, pop_value)
    }

    fn create_context(&mut self) -> crate::compiler::context::CompilationContext<'_> {
        crate::compiler::context::CompilationContext {
            chunk: &mut self.chunk,
            scope: &mut self.scope,
            labels: &mut self.labels,
            functions: &mut self.functions,
            function_names: &mut self.function_names,
            current_function: self.current_function,
            current_line: &mut self.current_line,
            exception_handlers: &mut self.exception_handlers,
            error_type_table: &mut self.error_type_table,
            loop_contexts: &mut self.loop_contexts,
            imported_symbols: &mut self.imported_symbols,
            has_star_import: &mut self.has_star_import,
            class_private_fields: &mut self.class_private_fields,
            class_protected_fields: &mut self.class_protected_fields,
            class_private_methods: &mut self.class_private_methods,
            class_protected_methods: &mut self.class_protected_methods,
            class_superclass: &mut self.class_superclass,
            class_extends_table: &mut self.class_extends_table,
            class_extends_sqenum: &mut self.class_extends_sqenum,
            class_constructor: &mut self.class_constructor,
            abstract_classes: &mut self.abstract_classes,
            class_settings_env_prefix: &mut self.class_settings_env_prefix,
            class_nested_specs_value: &mut self.class_nested_specs_value,
            class_required_keys_value: &mut self.class_required_keys_value,
            current_class: None,
            current_superclass: None,
            in_constructor: false,
            constructor_this_slot: None,
            source_name: self.source_name.as_deref(),
            native_call_param_registry: self.native_call_param_registry.as_deref(),
            known_set_vars: &mut self.known_set_vars,
            known_class_instance_vars: &mut self.known_class_instance_vars,
            known_const_pair_tuples: &mut self.known_const_pair_tuples,
            known_bound_names: &mut self.known_bound_names,
            for_loop_scope_depth: &mut self.for_loop_scope_depth,
            compile_time_bindings: &mut self.compile_time_bindings,
            function_compile_pass: &mut self.function_compile_pass,
            local_fn_by_slot: &mut self.local_fn_by_slot,
            decorated_functions: &mut self.decorated_functions,
        }
    }

    #[allow(dead_code)]
    fn compile_stmt_with_pop_old(&mut self, stmt: &Stmt, pop_value: bool) -> Result<(), LangError> {
        let stmt_line = stmt.line();
        self.current_line = stmt_line;
        match stmt {
            Stmt::Import { import_stmt, line } => {
                match import_stmt {
                    ImportStmt::Modules(modules) => {
                        // import plot
                        for module in modules {
                            // Import statements are handled at runtime by the VM
                            // We compile them as a special opcode that the VM will handle
                            // Store the module name as a constant and emit Import opcode
                            let module_index =
                                self.chunk.add_constant(Value::String(module.clone()));
                            self.chunk
                                .write_with_line(OpCode::Import(module_index), *line);

                            // Register the module name in globals so subsequent uses are recognized
                            // This allows the compiler to know about the module even though it's loaded at runtime
                            if !self.scope.globals.contains_key(module) {
                                let global_index = self.scope.globals.len();
                                self.scope.globals.insert(module.clone(), global_index);
                                self.chunk.global_names.insert(global_index, module.clone());
                            }
                            // `m.add(x)` / `m.get(k)` call module functions: no set/dict method fast paths.
                            self.known_class_instance_vars.insert(module.clone());
                        }
                    }
                    ImportStmt::From { module, items } => {
                        // from plot import plot, *
                        // Создаем массив элементов импорта в константах
                        use std::cell::RefCell;
                        use std::rc::Rc;
                        let mut item_strings = Vec::new();
                        for item in items {
                            match item {
                                ImportItem::Named(name) => {
                                    item_strings.push(Value::String(name.clone()));
                                }
                                ImportItem::Aliased { name, alias } => {
                                    // Формат: "name:alias"
                                    item_strings.push(Value::String(format!("{}:{}", name, alias)));
                                }
                                ImportItem::All => {
                                    item_strings.push(Value::String("*".to_string()));
                                }
                            }
                        }
                        let items_array = Value::Array(Rc::new(RefCell::new(item_strings)));
                        let items_index = self.chunk.add_constant(items_array);

                        // Store the module name as a constant
                        let module_index = self.chunk.add_constant(Value::String(module.clone()));
                        self.chunk
                            .write_with_line(OpCode::ImportFrom(module_index, items_index), *line);

                        // Register the module name in globals
                        if !self.scope.globals.contains_key(module) {
                            let global_index = self.scope.globals.len();
                            self.scope.globals.insert(module.clone(), global_index);
                            self.chunk.global_names.insert(global_index, module.clone());
                        }

                        // Register imported item names in globals in deterministic (sorted) order,
                        // so chunk.global_names and VM slots are stable across runs and threads.
                        let mut item_names: Vec<String> = items
                            .iter()
                            .filter_map(|item| match item {
                                ImportItem::Named(name) => Some(name.clone()),
                                ImportItem::Aliased { alias, .. } => Some(alias.clone()),
                                ImportItem::All => None,
                            })
                            .collect();
                        item_names.sort();
                        for name in item_names {
                            if !self.scope.globals.contains_key(&name) {
                                let global_index = self.scope.globals.len();
                                self.scope.globals.insert(name.clone(), global_index);
                                self.chunk.global_names.insert(global_index, name);
                            }
                        }
                    }
                }
            }
            Stmt::Let {
                name,
                value,
                is_global,
                line,
            } => {
                self.current_line = *line;
                // Проверяем, является ли value UnpackAssign (распаковка кортежа)
                if let Expr::UnpackAssign {
                    targets,
                    value: tuple_value,
                    ..
                } = value
                {
                    self.compile_expr(tuple_value)?;

                    let tuple_temp = self.declare_local(&format!("__tuple_temp_{}", line));
                    self.chunk
                        .write_with_line(OpCode::StoreLocal(tuple_temp), *line);

                    for (index, target) in targets.iter().enumerate() {
                        let AssignTarget::Name(var_name) = target else {
                            return Err(LangError::ParseError {
                                message: "let unpack supports variable names only".to_string(),
                                line: *line,
                                file: None,
                            });
                        };
                        // Загружаем кортеж
                        self.chunk
                            .write_with_line(OpCode::LoadLocal(tuple_temp), *line);
                        // Загружаем индекс
                        let index_const = self.chunk.add_constant(Value::Number(index as f64));
                        self.chunk
                            .write_with_line(OpCode::Constant(index_const), *line);
                        // Получаем элемент по индексу
                        self.chunk.write_with_line(OpCode::GetArrayElement, *line);

                        // Сохраняем в переменную
                        if *is_global {
                            // Глобальная переменная
                            let global_index = if let Some(&idx) = self.scope.globals.get(var_name)
                            {
                                idx
                            } else {
                                let idx = self.scope.globals.len();
                                self.scope.globals.insert(var_name.clone(), idx);
                                idx
                            };
                            self.chunk
                                .global_names
                                .insert(global_index, var_name.clone());
                            self.chunk
                                .explicit_global_names
                                .insert(global_index, var_name.clone());
                            self.scope.explicit_globals.insert(var_name.clone());
                            self.chunk
                                .write_with_line(OpCode::StoreGlobal(global_index), *line);
                        } else {
                            // Локальная переменная
                            if let Some(local_index) = self.resolve_local(var_name) {
                                self.chunk
                                    .write_with_line(OpCode::StoreLocal(local_index), *line);
                            } else if self.current_function.is_some() {
                                let var_index = self.declare_local(var_name);
                                self.chunk
                                    .write_with_line(OpCode::StoreLocal(var_index), *line);
                            } else {
                                // На верхнем уровне - проверяем, есть ли глобальная переменная
                                if let Some(&global_index) = self.scope.globals.get(var_name) {
                                    // Глобальная переменная найдена - обновляем
                                    self.chunk
                                        .global_names
                                        .insert(global_index, var_name.clone());
                                    self.chunk
                                        .write_with_line(OpCode::StoreGlobal(global_index), *line);
                                } else {
                                    // Новая глобальная переменная на верхнем уровне
                                    let global_index = self.scope.globals.len();
                                    self.scope.globals.insert(var_name.clone(), global_index);
                                    self.chunk
                                        .global_names
                                        .insert(global_index, var_name.clone());
                                    self.chunk
                                        .write_with_line(OpCode::StoreGlobal(global_index), *line);
                                }
                            }
                        }
                    }

                    // Загружаем последнее значение на стек
                    if let Some(AssignTarget::Name(last_name)) = targets.last() {
                        if let Some(local_index) = self.resolve_local(last_name) {
                            self.chunk
                                .write_with_line(OpCode::LoadLocal(local_index), *line);
                        } else if let Some(&global_index) = self.scope.globals.get(last_name) {
                            self.chunk
                                .write_with_line(OpCode::LoadGlobal(global_index), *line);
                        }
                    }
                    return Ok(());
                }

                // Обычное присваивание
                self.compile_expr(value)?;
                // Не клонируем автоматически - переменные должны разделять ссылки на массивы/таблицы/объекты
                // Клонирование происходит только при явном вызове .clone()
                if *is_global {
                    // Явное объявление глобальной переменной
                    // Всегда изменяет глобальную переменную, даже внутри функций
                    let global_index = if let Some(&idx) = self.scope.globals.get(name) {
                        idx
                    } else {
                        let idx = self.scope.globals.len();
                        self.scope.globals.insert(name.clone(), idx);
                        idx
                    };
                    // Сохраняем имя глобальной переменной для использования в JOIN
                    self.chunk.global_names.insert(global_index, name.clone());
                    // Сохраняем имя явно объявленной глобальной переменной для экспорта в SQLite
                    self.chunk
                        .explicit_global_names
                        .insert(global_index, name.clone());
                    self.scope.explicit_globals.insert(name.clone());
                    self.chunk
                        .write_with_line(OpCode::StoreGlobal(global_index), *line);
                } else {
                    // Локальная переменная или глобальная на верхнем уровне
                    // Проверяем, есть ли переменная в локальной области видимости
                    if let Some(local_index) = self.resolve_local(name) {
                        // Локальная переменная уже объявлена - обновляем
                        self.chunk
                            .write_with_line(OpCode::StoreLocal(local_index), *line);
                    } else if self.current_function.is_some() {
                        // Мы находимся внутри функции - объявляем новую локальную переменную
                        let index = self.declare_local(name);
                        self.chunk.write_with_line(OpCode::StoreLocal(index), *line);
                    } else {
                        // Переменная не найдена локально - проверяем, является ли она глобальной
                        // На верхнем уровне главной функции переменные без 'global' все равно глобальные
                        if let Some(&global_index) = self.scope.globals.get(name) {
                            // Глобальная переменная уже существует - обновляем
                            // Сохраняем имя глобальной переменной для использования в JOIN
                            self.chunk.global_names.insert(global_index, name.clone());
                            self.chunk
                                .write_with_line(OpCode::StoreGlobal(global_index), *line);
                        } else {
                            // Новая глобальная переменная на верхнем уровне
                            let global_index = self.scope.globals.len();
                            self.scope.globals.insert(name.clone(), global_index);
                            // Сохраняем имя глобальной переменной для использования в JOIN
                            self.chunk.global_names.insert(global_index, name.clone());
                            self.chunk
                                .write_with_line(OpCode::StoreGlobal(global_index), *line);
                        }
                    }
                }
                // StoreGlobal/StoreLocal уже удаляют значение со стека, поэтому дополнительный Pop не нужен
            }
            Stmt::Expr { expr, line } => {
                self.current_line = *line;
                self.compile_expr(expr)?;
                if pop_value {
                    self.chunk.write_with_line(OpCode::Pop, *line);
                }
            }
            Stmt::If {
                condition,
                then_branch,
                else_branch,
                line,
            } => {
                self.current_line = *line;
                self.compile_expr(condition)?;

                // Создаем метки для else и end
                let else_label = self.labels.create_label();
                let end_label = self.labels.create_label();

                // Jump if false к else (или end, если else нет)
                let target_label = if else_branch.is_some() {
                    else_label
                } else {
                    end_label
                };
                self.labels
                    .emit_jump(&mut self.chunk, self.current_line, true, target_label)?;

                // Компилируем then ветку (с новой областью видимости)
                self.begin_scope();
                for (i, stmt) in then_branch.iter().enumerate() {
                    let is_last = i == then_branch.len() - 1;
                    self.compile_stmt_with_pop(stmt, !is_last || pop_value)?;
                }
                self.end_scope();

                // Jump к end после then
                self.labels
                    .emit_jump(&mut self.chunk, self.current_line, false, end_label)?;

                // Помечаем метку else (если есть)
                if else_branch.is_some() {
                    self.labels.mark_label(else_label, self.chunk.code.len());

                    // Компилируем else ветку (с новой областью видимости)
                    self.begin_scope();
                    for (i, stmt) in else_branch.as_ref().unwrap().iter().enumerate() {
                        let is_last = i == else_branch.as_ref().unwrap().len() - 1;
                        self.compile_stmt_with_pop(stmt, !is_last || pop_value)?;
                    }
                    self.end_scope();
                }

                // Помечаем метку end
                self.labels.mark_label(end_label, self.chunk.code.len());
            }
            Stmt::While {
                condition,
                body,
                line,
            } => {
                self.current_line = *line;

                // Создаем метки для начала и конца цикла
                let loop_start_label = self.labels.create_label();
                let loop_end_label = self.labels.create_label();

                // Помечаем начало цикла
                self.labels
                    .mark_label(loop_start_label, self.chunk.code.len());

                self.compile_expr(condition)?;
                // Jump if false к концу цикла
                self.labels
                    .emit_jump(&mut self.chunk, self.current_line, true, loop_end_label)?;

                // Создаем контекст цикла
                let loop_context = LoopContext {
                    continue_label: loop_start_label, // continue возвращается к началу цикла
                    break_label: loop_end_label,      // break переходит к концу цикла
                    is_for_range: false,
                };
                self.loop_contexts.push(loop_context);

                // Компилируем тело цикла (с новой областью видимости)
                self.begin_scope();
                for stmt in body {
                    self.compile_stmt(stmt)?;
                }
                self.end_scope();

                // Jump к началу цикла
                self.labels
                    .emit_loop(&mut self.chunk, self.current_line, loop_start_label)?;

                // Помечаем конец цикла
                self.labels
                    .mark_label(loop_end_label, self.chunk.code.len());

                // Контекст цикла уже содержит метки для break/continue

                // Условие уже удалено JumpIfFalse при выходе из цикла
                self.loop_contexts.pop();
            }
            Stmt::For {
                pattern,
                iterable,
                body,
                line,
            } => {
                self.current_line = *line;

                // Начинаем новую область видимости для переменных цикла
                self.begin_scope();

                // Компилируем итерируемое выражение (оно должно быть массивом)
                self.compile_expr(iterable)?;

                // Сохраняем массив во временную переменную (локальную)
                // Создаем скрытую переменную для массива
                let array_local = self.declare_local("__array_iter");
                self.chunk
                    .write_with_line(OpCode::StoreLocal(array_local), *line);

                // Создаем переменную для индекса
                let index_local = self.declare_local("__index_iter");
                // Инициализируем индекс как 0
                let zero_index = self.chunk.add_constant(Value::Number(0.0));
                self.chunk
                    .write_with_line(OpCode::Constant(zero_index), *line);
                self.chunk
                    .write_with_line(OpCode::StoreLocal(index_local), *line);

                // Проверяем, является ли это простым случаем (одна переменная без распаковки)
                let is_simple_case =
                    pattern.len() == 1 && matches!(pattern[0], UnpackPattern::Variable(_));

                // Подсчитываем количество переменных (не wildcard) для проверки
                let expected_count = if is_simple_case {
                    0 // Не распаковываем, просто присваиваем
                } else {
                    unpack::count_unpack_variables(pattern)
                };

                // Объявляем переменные из паттерна распаковки
                let var_locals = if is_simple_case {
                    // Простой случай: одна переменная
                    if let UnpackPattern::Variable(name) = &pattern[0] {
                        let index = self.declare_local(name);
                        vec![Some(index)]
                    } else {
                        vec![None]
                    }
                } else {
                    unpack::declare_unpack_pattern_variables(pattern, &mut self.scope, *line)?
                };

                // Создаем метки для цикла
                let loop_start_label = self.labels.create_label();
                let continue_label = self.labels.create_label();
                let loop_end_label = self.labels.create_label();

                // Помечаем начало цикла
                self.labels
                    .mark_label(loop_start_label, self.chunk.code.len());

                // Проверяем условие: индекс < длина массива
                // Загружаем индекс
                self.chunk
                    .write_with_line(OpCode::LoadLocal(index_local), *line);
                // Загружаем массив
                self.chunk
                    .write_with_line(OpCode::LoadLocal(array_local), *line);
                // Получаем длину массива
                self.chunk.write_with_line(OpCode::GetArrayLength, *line);
                // Сравниваем индекс < длина
                self.chunk.write_with_line(OpCode::Less, *line);

                // Если условие false, выходим из цикла
                self.labels
                    .emit_jump(&mut self.chunk, self.current_line, true, loop_end_label)?;

                // Загружаем элемент массива по индексу
                self.chunk
                    .write_with_line(OpCode::LoadLocal(array_local), *line);
                self.chunk
                    .write_with_line(OpCode::LoadLocal(index_local), *line);
                self.chunk.write_with_line(OpCode::GetArrayElement, *line);

                // Распаковываем элемент в переменные (или просто присваиваем для простого случая)
                // Элемент находится на стеке
                if is_simple_case {
                    // Простой случай: просто сохраняем элемент в переменную
                    if let Some(local_index) = var_locals[0] {
                        self.chunk
                            .write_with_line(OpCode::StoreLocal(local_index), *line);
                    }
                } else {
                    unpack::compile_unpack_pattern(
                        pattern,
                        &var_locals,
                        expected_count,
                        &mut self.chunk,
                        &mut self.scope,
                        &mut self.labels,
                        self.current_line,
                        *line,
                    )?;
                }

                // Создаем контекст цикла
                let loop_context = LoopContext {
                    continue_label: continue_label, // continue переходит к инкременту
                    break_label: loop_end_label,    // break переходит к концу цикла
                    is_for_range: false,
                };
                self.loop_contexts.push(loop_context);

                // Компилируем тело цикла
                for stmt in body {
                    self.compile_stmt(stmt)?;
                }

                // Помечаем метку continue (начало инкремента индекса)
                self.labels
                    .mark_label(continue_label, self.chunk.code.len());

                // Инкрементируем индекс
                self.chunk
                    .write_with_line(OpCode::LoadLocal(index_local), *line);
                let one_index = self.chunk.add_constant(Value::Number(1.0));
                self.chunk
                    .write_with_line(OpCode::Constant(one_index), *line);
                self.chunk.write_with_line(OpCode::Add, *line);
                self.chunk
                    .write_with_line(OpCode::StoreLocal(index_local), *line);

                // Переход к началу цикла
                self.labels
                    .emit_loop(&mut self.chunk, self.current_line, loop_start_label)?;

                // Помечаем конец цикла
                self.labels
                    .mark_label(loop_end_label, self.chunk.code.len());

                // Контекст цикла уже содержит метки для break/continue

                // Очищаем стек от условия (оно уже удалено JumpIfFalse, но на всякий случай)

                // Заканчиваем область видимости
                self.end_scope();
                self.loop_contexts.pop();
            }
            Stmt::Function {
                name,
                params,
                return_type,
                complexity,
                body,
                is_cached,
                ws_route,
                line,
                decorators: _,
            } => {
                self.current_line = *line;
                // Находим индекс функции (она уже объявлена в первом проходе)
                let function_index = self
                    .function_names
                    .iter()
                    .position(|n| n == name)
                    .ok_or_else(|| LangError::ParseError {
                        message: format!("Function '{}' not found in forward declarations", name),
                        line: *line,
                        file: None,
                    })?;

                // Получаем функцию и обновляем количество параметров и флаг кэширования
                let mut function = self.functions[function_index].clone();
                function.arity = params.len();
                function.is_cached = *is_cached;
                function.complexity = complexity.clone();
                // `ws_route` metadata is stamped by the `websocket.ws_route` runtime decorator.
                let _ = ws_route;
                function.param_types = params
                    .iter()
                    .map(|p| p.type_annotation.clone())
                    .collect::<Vec<_>>();
                function.return_type = return_type.clone();

                // Сохраняем имена параметров и вычисляем значения по умолчанию
                let mut param_names = Vec::new();
                let mut default_values = Vec::new();

                let signature_param_names: Vec<String> =
                    params.iter().map(|p| p.name.clone()).collect();
                for param in params.iter() {
                    param_names.push(param.name.clone());

                    if let Some(ref default_expr) = param.default_value {
                        let constant_value =
                            crate::compiler::defaults::resolve_default_param_value(
                                default_expr,
                                &param.name,
                                &signature_param_names,
                                &self.compile_time_bindings,
                                self.source_name.as_deref(),
                            )?;
                        default_values.push(Some(constant_value));
                    } else {
                        default_values.push(None);
                    }
                }

                function.param_names = param_names;
                function.default_values = default_values;
                // Если кэш включен, но еще не инициализирован, инициализируем его
                if *is_cached && function.cache.is_none() {
                    use crate::bytecode::function::FnCache;
                    use std::cell::RefCell;
                    use std::rc::Rc;
                    function.cache = Some(Rc::new(RefCell::new(FnCache::new())));
                }

                // ВАЖНО: Сохраняем сигнатуру функции ДО компиляции тела, чтобы рекурсивные вызовы
                // могли видеть правильное количество параметров и их имена
                self.functions[function_index] = function.clone();

                // Сохраняем текущие локальные области видимости для доступа к переменным родительских функций
                // Это нужно для поддержки замыканий - переменные из родительских функций должны быть доступны
                let parent_locals_snapshot: Vec<std::collections::HashMap<String, usize>> = self
                    .scope
                    .locals
                    .iter()
                    .map(|scope| scope.clone())
                    .collect();

                // Компилируем тело функции в chunk функции
                let saved_chunk = std::mem::replace(&mut self.chunk, function.chunk.clone());
                self.chunk.set_source_name(self.source_name.as_deref());
                let saved_exception_handlers = self.exception_handlers.clone();
                let saved_error_type_table = self.error_type_table.clone();
                let saved_function = self.current_function;
                let enclosing_function_index = saved_function.unwrap_or(usize::MAX);
                let saved_local_count = self.scope.local_count;
                let saved_method_object_temps = self.scope.snapshot_method_object_temps();
                self.current_function = Some(function_index);
                self.scope.local_count = 0;
                self.scope.reset_method_object_temps();
                // Очищаем обработчики и таблицу типов ошибок для новой функции
                self.exception_handlers.clear();
                self.error_type_table.clear();

                // Начинаем новую область видимости для функции
                self.begin_scope();

                // Находим переменные, которые используются в теле функции, но не объявлены в ней
                // (захваченные из родительских функций)
                let param_names: Vec<String> = params.iter().map(|p| p.name.clone()).collect();
                let current_scope = self.scope.locals.last().cloned().unwrap_or_default();
                let captured_vars = closure::find_captured_variables(
                    body,
                    &parent_locals_snapshot,
                    &param_names,
                    &current_scope,
                );

                // Создаем локальные слоты для захваченных переменных (перед параметрами)
                // Эти слоты будут заполнены значениями из родительских функций при вызове
                let mut captured_vars_info = Vec::new();

                for var_name in &captured_vars {
                    let local_slot_index = self.declare_local(var_name);

                    // Находим slot index в родительской функции и глубину предка
                    // Ищем переменную в parent_locals_snapshot (от последней области к первой)
                    // Последняя область - это самая внутренняя, которая соответствует текущему контексту
                    // Это должна быть область видимости непосредственного родителя (родительской функции)
                    let mut parent_slot_index = None;
                    let mut ancestor_depth = 0;
                    // Ищем в обратном порядке, чтобы найти в самой внутренней (последней) области сначала
                    // parent_locals_snapshot[0] - самый внешний предок (например, outer)
                    // parent_locals_snapshot[n-1] - ближайший родитель (например, middle)

                    for (depth, scope) in parent_locals_snapshot.iter().rev().enumerate() {
                        if let Some(&slot_idx) = scope.get(var_name) {
                            parent_slot_index = Some(slot_idx);
                            // depth = 0 означает ближайший родитель, depth = 1 означает дедушку и т.д.
                            ancestor_depth = depth;

                            break;
                        }
                    }

                    // Если переменная не найдена в родительских локальных, она может быть глобальной
                    // В этом случае мы не можем захватить её как локальную переменную
                    // Но для правильного кода она должна быть найдена
                    if parent_slot_index.is_none() {
                        return Err(LangError::ParseError {
                            message: format!(
                                "Captured variable '{}' not found in parent scopes",
                                var_name
                            ),
                            line: *line,
                            file: None,
                        });
                    }

                    let parent_slot = parent_slot_index.unwrap();

                    captured_vars_info.push(CapturedVar {
                        name: var_name.clone(),
                        parent_slot_index: parent_slot,
                        local_slot_index,
                        ancestor_depth,
                        parent_function_index: enclosing_function_index,
                    });
                }

                // Объявляем параметры как локальные переменные (после захваченных переменных)
                for param in params {
                    self.declare_local(&param.name);
                }

                // Компилируем тело функции
                // При компиляции переменных, resolve_local будет искать в текущих областях видимости,
                // которые включают параметры функции. Если переменная не найдена, она будет искаться
                // в родительских областях через parent_locals_snapshot в resolve_local
                for stmt in body {
                    self.compile_stmt(stmt)?;
                }

                // Если функция не вернула значение явно, добавляем неявный return
                // который вернет последнее значение на стеке (если есть) или null
                if self.chunk.code.is_empty()
                    || !matches!(self.chunk.code.last(), Some(OpCode::Return))
                {
                    // Не добавляем Constant(Null) - просто возвращаем то, что на стеке
                    self.chunk.write_with_line(OpCode::Return, *line);
                }

                // Заканчиваем область видимости функции
                self.end_scope();

                // Эталонный алгоритм апгрейда jump-инструкций: стабилизация layout и финализация
                self.labels.stabilize_layout(&mut self.chunk, *line)?;
                self.labels.finalize_jumps(&mut self.chunk, *line)?;

                // Сохраняем скомпилированную функцию (обработчики уже сохранены в chunk при компиляции try/catch)
                let function_chunk = std::mem::replace(&mut self.chunk, saved_chunk);
                function.chunk = function_chunk;
                function.captured_vars = captured_vars_info;
                self.functions[function_index] = function;

                // Восстанавливаем состояние компилятора
                self.exception_handlers = saved_exception_handlers;
                self.error_type_table = saved_error_type_table;
                self.current_function = saved_function;
                self.scope.local_count = saved_local_count;
                self.scope
                    .restore_method_object_temps(saved_method_object_temps);

                // Сохраняем функцию в глобальную таблицу (уже сделано в первом проходе)
                let global_index = *self.scope.globals.get(name).unwrap();

                // Сохраняем имя глобальной переменной для использования в JOIN
                self.chunk.global_names.insert(global_index, name.clone());

                // Сохраняем функцию как константу
                let constant_index = self.chunk.add_constant(Value::Function(function_index));

                // Сохраняем функцию в глобальную переменную
                self.chunk
                    .write_with_line(OpCode::Constant(constant_index), *line);
                self.chunk
                    .write_with_line(OpCode::StoreGlobal(global_index), *line);
            }
            Stmt::Return { value, line } => {
                self.current_line = *line;
                if let Some(expr) = value {
                    self.compile_expr(expr)?;
                } else {
                    let const_index = self.chunk.add_constant(Value::Null);
                    self.chunk
                        .write_with_line(OpCode::Constant(const_index), *line);
                }
                self.chunk.write_with_line(OpCode::Return, *line);
            }
            Stmt::Break { line } => {
                self.current_line = *line;
                if self.loop_contexts.is_empty() {
                    return Err(LangError::ParseError {
                        message: "break statement outside of loop".to_string(),
                        line: *line,
                        file: None,
                    });
                }
                let loop_ctx = self.loop_contexts.last().unwrap();
                if loop_ctx.is_for_range {
                    self.chunk
                        .write_with_line(OpCode::PopForRange, self.current_line);
                }
                let break_label = loop_ctx.break_label;
                self.labels
                    .emit_jump(&mut self.chunk, self.current_line, false, break_label)?;
            }
            Stmt::Continue { line } => {
                self.current_line = *line;
                if self.loop_contexts.is_empty() {
                    return Err(LangError::ParseError {
                        message: "continue statement outside of loop".to_string(),
                        line: *line,
                        file: None,
                    });
                }
                // Jump к метке continue
                let continue_label = self.loop_contexts.last().unwrap().continue_label;
                self.labels
                    .emit_jump(&mut self.chunk, self.current_line, false, continue_label)?;
            }
            Stmt::Throw { value, line } => {
                self.current_line = *line;
                // Компилируем выражение (оно оставит значение на стеке)
                self.compile_expr(value)?;
                // Генерируем Throw опкод (None означает RuntimeError без конкретного типа)
                self.chunk.write_with_line(OpCode::Throw(None), *line);
            }
            Stmt::Try { .. } => {
                // Обрабатывается в compile_stmt_with_pop через stmt::compile_stmt
                unreachable!("Try statement should be handled by stmt::compile_stmt")
            }
            Stmt::Class { .. } => {
                // Обрабатывается в compile_stmt_with_pop через stmt::compile_stmt
                unreachable!("Class statement should be handled by stmt::compile_stmt")
            }
            Stmt::StreamFunction { .. } => {
                unreachable!("StreamFunction should be handled by stmt::compile_stmt")
            }
            Stmt::EReturn { .. } => {
                unreachable!("EReturn should be handled by stmt::compile_stmt")
            }
        }
        Ok(())
    }

    /// Разрешает аргументы функции: именованные -> позиционные, применяет значения по умолчанию
    fn resolve_function_args(
        &self,
        function_name: &str,
        args: &[Arg],
        function_info: Option<(usize, &Function)>,
        line: usize,
        override_native_param_names: Option<&[&str]>,
    ) -> Result<Vec<Arg>, LangError> {
        args::resolve_function_args(
            function_name,
            args,
            function_info,
            line,
            self.source_name.as_deref(),
            None,
            override_native_param_names,
        )
    }

    fn compile_expr(&mut self, expr: &Expr) -> Result<(), LangError> {
        let expr_line = expr.line();
        self.current_line = expr_line;

        // Оптимизация: вычисляем константные выражения во время компиляции
        if let Some(constant_value) = constant_fold::evaluate_constant_expr(expr)? {
            let constant_index = self.chunk.add_constant(constant_value);
            self.chunk
                .write_with_line(OpCode::Constant(constant_index), expr_line);
            return Ok(());
        }

        let mut ctx = self.create_context();
        expr::compile_expr(&mut ctx, expr)
    }

    #[allow(dead_code)]
    fn compile_expr_old(&mut self, expr: &Expr) -> Result<(), LangError> {
        let expr_line = expr.line();
        self.current_line = expr_line;

        // Оптимизация: вычисляем константные выражения во время компиляции
        if let Some(constant_value) = constant_fold::evaluate_constant_expr(expr)? {
            let constant_index = self.chunk.add_constant(constant_value);
            self.chunk
                .write_with_line(OpCode::Constant(constant_index), expr_line);
            return Ok(());
        }

        match expr {
            Expr::Literal { value, line } => {
                let constant_index = self.chunk.add_constant(value.clone());
                self.chunk
                    .write_with_line(OpCode::Constant(constant_index), *line);
            }
            Expr::Ellipsis { line } => {
                let constant_index = self.chunk.add_constant(Value::Ellipsis);
                self.chunk
                    .write_with_line(OpCode::Constant(constant_index), *line);
            }
            Expr::Assign {
                name,
                target,
                value,
                line,
            } => {
                if !target.steps.is_empty() || target.simple_variable() != Some(name.as_str()) {
                    let mut ctx = self.create_context();
                    ctx.record_bound_name(name);
                    expr::compile_expr(&mut ctx, expr)?;
                    return Ok(());
                }
                // Компилируем значение
                self.compile_expr(value)?;
                // Не клонируем автоматически - переменные должны разделять ссылки на массивы/таблицы/объекты
                // Клонирование происходит только при явном вызове .clone()
                // Проверяем, является ли переменная локальной или глобальной
                if let Some(local_index) = self.resolve_local(name) {
                    // Локальная переменная найдена - обновляем
                    self.chunk
                        .write_with_line(OpCode::StoreLocal(local_index), *line);
                    self.chunk
                        .write_with_line(OpCode::LoadLocal(local_index), *line);
                } else if self.current_function.is_some() {
                    // Мы находимся внутри функции - создаем локальную переменную, которая скрывает глобальную
                    let index = self.declare_local(name);
                    self.chunk.write_with_line(OpCode::StoreLocal(index), *line);
                    self.chunk.write_with_line(OpCode::LoadLocal(index), *line);
                } else if let Some(&global_index) = self.scope.globals.get(name) {
                    // Мы в главной функции, глобальная переменная найдена - обновляем
                    // Сохраняем имя глобальной переменной для использования в JOIN
                    self.chunk.global_names.insert(global_index, name.clone());
                    self.chunk
                        .write_with_line(OpCode::StoreGlobal(global_index), *line);
                    self.chunk
                        .write_with_line(OpCode::LoadGlobal(global_index), *line);
                } else {
                    // Переменная не найдена ни локально, ни глобально
                    if self.current_function.is_some() {
                        // Мы находимся внутри функции - создаем локальную переменную
                        let index = self.declare_local(name);
                        self.chunk.write_with_line(OpCode::StoreLocal(index), *line);
                        self.chunk.write_with_line(OpCode::LoadLocal(index), *line);
                    } else {
                        // На верхнем уровне - создаем новую глобальную переменную
                        let global_index = self.scope.globals.len();
                        self.scope.globals.insert(name.clone(), global_index);
                        self.chunk.global_names.insert(global_index, name.clone());
                        self.chunk
                            .write_with_line(OpCode::StoreGlobal(global_index), *line);
                        self.chunk
                            .write_with_line(OpCode::LoadGlobal(global_index), *line);
                    }
                }
            }
            Expr::UnpackAssign {
                targets,
                value,
                line,
            } => {
                self.compile_expr(value)?;

                let tuple_temp = self.declare_local(&format!("__tuple_temp_{}", line));
                self.chunk
                    .write_with_line(OpCode::StoreLocal(tuple_temp), *line);

                for (index, target) in targets.iter().enumerate() {
                    self.chunk
                        .write_with_line(OpCode::LoadLocal(tuple_temp), *line);
                    let index_const = self.chunk.add_constant(Value::Number(index as f64));
                    self.chunk
                        .write_with_line(OpCode::Constant(index_const), *line);
                    self.chunk.write_with_line(OpCode::GetArrayElement, *line);

                    match target {
                        AssignTarget::Name(name) => {
                            if let Some(local_index) = self.resolve_local(name) {
                                self.chunk
                                    .write_with_line(OpCode::StoreLocal(local_index), *line);
                            } else if self.current_function.is_some() {
                                let var_index = self.declare_local(name);
                                self.chunk
                                    .write_with_line(OpCode::StoreLocal(var_index), *line);
                            } else if let Some(&global_index) = self.scope.globals.get(name) {
                                self.chunk.global_names.insert(global_index, name.clone());
                                self.chunk
                                    .write_with_line(OpCode::StoreGlobal(global_index), *line);
                            } else {
                                let global_index = self.scope.globals.len();
                                self.scope.globals.insert(name.clone(), global_index);
                                self.chunk.global_names.insert(global_index, name.clone());
                                self.chunk
                                    .write_with_line(OpCode::StoreGlobal(global_index), *line);
                            }
                        }
                        AssignTarget::Index { array, index } => {
                            self.compile_expr(index)?;
                            self.compile_expr(array)?;
                            self.chunk.write_with_line(OpCode::SetArrayElement, *line);
                        }
                        AssignTarget::Path(_) => {
                            let mut ctx = self.create_context();
                            expr::compile_expr(&mut ctx, expr)?;
                            return Ok(());
                        }
                    }
                }

                if let Some(last_target) = targets.last() {
                    match last_target {
                        AssignTarget::Name(last_name) => {
                            if let Some(local_index) = self.resolve_local(last_name) {
                                self.chunk
                                    .write_with_line(OpCode::LoadLocal(local_index), *line);
                            } else if let Some(&global_index) = self.scope.globals.get(last_name) {
                                self.chunk
                                    .write_with_line(OpCode::LoadGlobal(global_index), *line);
                            }
                        }
                        AssignTarget::Index { array, index } => {
                            self.compile_expr(array)?;
                            self.compile_expr(index)?;
                            self.chunk.write_with_line(OpCode::GetArrayElement, *line);
                        }
                        AssignTarget::Path(_) => {
                            let mut ctx = self.create_context();
                            expr::compile_expr(&mut ctx, expr)?;
                            return Ok(());
                        }
                    }
                }
            }
            Expr::AssignOp {
                name,
                target,
                op,
                value,
                line,
            } => {
                if !target.steps.is_empty() || target.simple_variable() != Some(name.as_str()) {
                    let mut ctx = self.create_context();
                    ctx.record_bound_name(name);
                    expr::compile_expr(&mut ctx, expr)?;
                    return Ok(());
                }
                // Оператор присваивания: a += b эквивалентно a = a + b
                // Проверяем, является ли переменная локальной или глобальной
                if let Some(local_index) = self.resolve_local(name) {
                    // Локальная переменная найдена - загружаем её значение
                    self.chunk
                        .write_with_line(OpCode::LoadLocal(local_index), *line);

                    // Компилируем правую часть
                    self.compile_expr(value)?;

                    // Выполняем операцию
                    match op {
                        TokenKind::PlusEqual => {
                            self.chunk.write_with_line(OpCode::Add, *line);
                        }
                        TokenKind::MinusEqual => {
                            self.chunk.write_with_line(OpCode::Sub, *line);
                        }
                        TokenKind::StarEqual => {
                            self.chunk.write_with_line(OpCode::Mul, *line);
                        }
                        TokenKind::StarStarEqual => {
                            self.chunk.write_with_line(OpCode::Pow, *line);
                        }
                        TokenKind::SlashEqual => {
                            self.chunk.write_with_line(OpCode::Div, *line);
                        }
                        TokenKind::SlashSlashEqual => {
                            self.chunk.write_with_line(OpCode::IntDiv, *line);
                        }
                        TokenKind::PercentEqual => {
                            self.chunk.write_with_line(OpCode::Mod, *line);
                        }
                        _ => {
                            return Err(LangError::ParseError {
                                message: format!("Unknown assignment operator: {:?}", op),
                                line: *line,
                                file: None,
                            });
                        }
                    }

                    // Сохраняем результат обратно в локальную переменную
                    self.chunk
                        .write_with_line(OpCode::StoreLocal(local_index), *line);
                    // Загружаем значение обратно, чтобы присваивание возвращало значение
                    self.chunk
                        .write_with_line(OpCode::LoadLocal(local_index), *line);
                } else if self.current_function.is_some() {
                    // Мы находимся внутри функции - создаем локальную переменную, которая скрывает глобальную
                    let index = self.declare_local(name);
                    // Загружаем 0 как начальное значение
                    let zero_index = self.chunk.add_constant(Value::Number(0.0));
                    self.chunk
                        .write_with_line(OpCode::Constant(zero_index), *line);

                    // Компилируем правую часть
                    self.compile_expr(value)?;

                    // Выполняем операцию
                    match op {
                        TokenKind::PlusEqual => {
                            self.chunk.write_with_line(OpCode::Add, *line);
                        }
                        TokenKind::MinusEqual => {
                            self.chunk.write_with_line(OpCode::Sub, *line);
                        }
                        TokenKind::StarEqual => {
                            self.chunk.write_with_line(OpCode::Mul, *line);
                        }
                        TokenKind::StarStarEqual => {
                            self.chunk.write_with_line(OpCode::Pow, *line);
                        }
                        TokenKind::SlashEqual => {
                            self.chunk.write_with_line(OpCode::Div, *line);
                        }
                        TokenKind::SlashSlashEqual => {
                            self.chunk.write_with_line(OpCode::IntDiv, *line);
                        }
                        TokenKind::PercentEqual => {
                            self.chunk.write_with_line(OpCode::Mod, *line);
                        }
                        _ => {
                            return Err(LangError::ParseError {
                                message: format!("Unknown assignment operator: {:?}", op),
                                line: *line,
                                file: None,
                            });
                        }
                    }

                    // Сохраняем результат обратно в локальную переменную
                    self.chunk.write_with_line(OpCode::StoreLocal(index), *line);
                    // Загружаем значение обратно, чтобы присваивание возвращало значение
                    self.chunk.write_with_line(OpCode::LoadLocal(index), *line);
                } else if let Some(&global_index) = self.scope.globals.get(name) {
                    // Мы в главной функции, глобальная переменная найдена - загружаем её значение
                    self.chunk
                        .write_with_line(OpCode::LoadGlobal(global_index), *line);

                    // Компилируем правую часть
                    self.compile_expr(value)?;

                    // Выполняем операцию
                    match op {
                        TokenKind::PlusEqual => {
                            self.chunk.write_with_line(OpCode::Add, *line);
                        }
                        TokenKind::MinusEqual => {
                            self.chunk.write_with_line(OpCode::Sub, *line);
                        }
                        TokenKind::StarEqual => {
                            self.chunk.write_with_line(OpCode::Mul, *line);
                        }
                        TokenKind::StarStarEqual => {
                            self.chunk.write_with_line(OpCode::Pow, *line);
                        }
                        TokenKind::SlashEqual => {
                            self.chunk.write_with_line(OpCode::Div, *line);
                        }
                        TokenKind::SlashSlashEqual => {
                            self.chunk.write_with_line(OpCode::IntDiv, *line);
                        }
                        TokenKind::PercentEqual => {
                            self.chunk.write_with_line(OpCode::Mod, *line);
                        }
                        _ => {
                            return Err(LangError::ParseError {
                                message: format!("Unknown assignment operator: {:?}", op),
                                line: *line,
                                file: None,
                            });
                        }
                    }

                    // Сохраняем результат обратно в глобальную переменную
                    // Сохраняем имя глобальной переменной для использования в JOIN
                    self.chunk.global_names.insert(global_index, name.clone());
                    self.chunk
                        .write_with_line(OpCode::StoreGlobal(global_index), *line);
                    // Загружаем значение обратно, чтобы присваивание возвращало значение
                    self.chunk
                        .write_with_line(OpCode::LoadGlobal(global_index), *line);
                } else {
                    // Переменная не найдена ни локально, ни глобально - создаем новую локальную переменную
                    let index = self.declare_local(name);
                    // Загружаем 0 как начальное значение
                    let zero_index = self.chunk.add_constant(Value::Number(0.0));
                    self.chunk
                        .write_with_line(OpCode::Constant(zero_index), *line);

                    // Компилируем правую часть
                    self.compile_expr(value)?;

                    // Выполняем операцию
                    match op {
                        TokenKind::PlusEqual => {
                            self.chunk.write_with_line(OpCode::Add, *line);
                        }
                        TokenKind::MinusEqual => {
                            self.chunk.write_with_line(OpCode::Sub, *line);
                        }
                        TokenKind::StarEqual => {
                            self.chunk.write_with_line(OpCode::Mul, *line);
                        }
                        TokenKind::StarStarEqual => {
                            self.chunk.write_with_line(OpCode::Pow, *line);
                        }
                        TokenKind::SlashEqual => {
                            self.chunk.write_with_line(OpCode::Div, *line);
                        }
                        TokenKind::SlashSlashEqual => {
                            self.chunk.write_with_line(OpCode::IntDiv, *line);
                        }
                        TokenKind::PercentEqual => {
                            self.chunk.write_with_line(OpCode::Mod, *line);
                        }
                        _ => {
                            return Err(LangError::ParseError {
                                message: format!("Unknown assignment operator: {:?}", op),
                                line: *line,
                                file: None,
                            });
                        }
                    }

                    // Сохраняем результат обратно в локальную переменную
                    self.chunk.write_with_line(OpCode::StoreLocal(index), *line);
                    // Загружаем значение обратно, чтобы присваивание возвращало значение
                    self.chunk.write_with_line(OpCode::LoadLocal(index), *line);
                }
            }
            Expr::AssignArray { .. }
            | Expr::AssignArrayOp { .. }
            | Expr::AssignTableColumn { .. } => {
                let mut ctx = self.create_context();
                expr::compile_expr(&mut ctx, expr)?;
            }
            Expr::Variable { name, line } => {
                // Определяем, глобальная или локальная переменная
                if let Some(local_index) = self.resolve_local(name) {
                    // Локальная переменная
                    self.chunk
                        .write_with_line(OpCode::LoadLocal(local_index), *line);
                } else if let Some(&global_index) = self.scope.globals.get(name) {
                    // Глобальная переменная или функция
                    self.chunk
                        .write_with_line(OpCode::LoadGlobal(global_index), *line);
                } else {
                    // Переменная не найдена - создаем новый глобальный индекс
                    // Это позволит проверить переменную во время выполнения
                    let global_index = self.scope.globals.len();
                    self.scope.globals.insert(name.clone(), global_index);
                    self.chunk.global_names.insert(global_index, name.clone());
                    self.chunk
                        .write_with_line(OpCode::LoadGlobal(global_index), *line);
                }
            }
            Expr::Unary { op, right, line } => {
                self.current_line = *line;
                match op {
                    TokenKind::Minus => {
                        // Унарный минус: -value
                        self.compile_expr(right)?;
                        self.chunk.write_with_line(OpCode::Negate, *line);
                    }
                    TokenKind::Tilde => {
                        self.compile_expr(right)?;
                        self.chunk.write_with_line(OpCode::BitNot, *line);
                    }
                    TokenKind::Bang => {
                        // Унарный Bang: !value (логическое отрицание)
                        self.compile_expr(right)?;
                        self.chunk.write_with_line(OpCode::Not, *line);
                    }
                    _ => {
                        return Err(LangError::ParseError {
                            message: format!("Unknown unary operator: {:?}", op),
                            line: *line,
                            file: None,
                        });
                    }
                }
            }
            Expr::Binary {
                left,
                op,
                right,
                line,
            } => {
                use crate::parser::ast::BinaryOpKind;
                self.current_line = *line;
                match op {
                    BinaryOpKind::Plugin { name, .. } => {
                        self.compile_expr(left)?;
                        self.compile_expr(right)?;
                        let idx = self.chunk.add_constant(Value::String(name.clone()));
                        self.chunk.write_with_line(OpCode::BinaryOp(idx), *line);
                    }
                    BinaryOpKind::Builtin(TokenKind::EqualEqual) => {
                        self.compile_expr(left)?;
                        self.compile_expr(right)?;
                        self.chunk.write_with_line(OpCode::Equal, *line);
                    }
                    BinaryOpKind::Builtin(TokenKind::BangEqual) => {
                        self.compile_expr(left)?;
                        self.compile_expr(right)?;
                        self.chunk.write_with_line(OpCode::NotEqual, *line);
                    }
                    BinaryOpKind::Builtin(tok) => {
                        self.compile_expr(left)?;
                        self.compile_expr(right)?;
                        match tok {
                            TokenKind::Plus => self.chunk.write_with_line(OpCode::Add, *line),
                            TokenKind::Minus => self.chunk.write_with_line(OpCode::Sub, *line),
                            TokenKind::Star => self.chunk.write_with_line(OpCode::Mul, *line),
                            TokenKind::StarStar => self.chunk.write_with_line(OpCode::Pow, *line),
                            TokenKind::Slash => self.chunk.write_with_line(OpCode::Div, *line),
                            TokenKind::SlashSlash => {
                                self.chunk.write_with_line(OpCode::IntDiv, *line)
                            }
                            TokenKind::Percent => self.chunk.write_with_line(OpCode::Mod, *line),
                            TokenKind::Greater => {
                                self.chunk.write_with_line(OpCode::Greater, *line)
                            }
                            TokenKind::Less => self.chunk.write_with_line(OpCode::Less, *line),
                            TokenKind::GreaterEqual => {
                                self.chunk.write_with_line(OpCode::GreaterEqual, *line)
                            }
                            TokenKind::LessEqual => {
                                self.chunk.write_with_line(OpCode::LessEqual, *line)
                            }
                            TokenKind::In => self.chunk.write_with_line(OpCode::In, *line),
                            TokenKind::Amp => self.chunk.write_with_line(OpCode::BitAnd, *line),
                            TokenKind::Pipe => self.chunk.write_with_line(OpCode::BitOr, *line),
                            TokenKind::Caret => self.chunk.write_with_line(OpCode::BitXor, *line),
                            TokenKind::LessLess => {
                                self.chunk.write_with_line(OpCode::ShiftLeft, *line)
                            }
                            TokenKind::GreaterGreater => {
                                self.chunk.write_with_line(OpCode::ShiftRight, *line)
                            }
                            TokenKind::Or => self.chunk.write_with_line(OpCode::Or, *line),
                            TokenKind::And => self.chunk.write_with_line(OpCode::And, *line),
                            TokenKind::EqualEqual | TokenKind::BangEqual => {
                                return Err(LangError::ParseError {
                                    message: "internal: eq handled above".to_string(),
                                    line: *line,
                                    file: None,
                                });
                            }
                            _ => {
                                return Err(LangError::ParseError {
                                    message: format!("Unknown binary operator: {:?}", tok),
                                    line: *line,
                                    file: None,
                                });
                            }
                        }
                    }
                }
            }
            Expr::Call { name, args, line } => {
                self.current_line = *line;

                // Находим функцию для получения информации о параметрах
                let function_info = if let Some(function_index) =
                    self.function_names.iter().position(|n| n == name)
                {
                    Some((function_index, &self.functions[function_index]))
                } else {
                    None
                };

                // Разрешаем аргументы: именованные -> позиционные, применяем значения по умолчанию
                let resolved_args =
                    self.resolve_function_args(name, args, function_info, *line, None)?;

                // Специальная обработка для isinstance: преобразуем идентификаторы типов в строки
                let processed_args = if name == "isinstance" && resolved_args.len() >= 2 {
                    let mut new_args = resolved_args.clone();
                    let type_arg_line = match &resolved_args[1] {
                        Arg::Positional(e) => e.line(),
                        Arg::Named { value, .. } => value.line(),
                        Arg::UnpackObject(e) | Arg::UnpackArray(e) => e.line(),
                    };
                    if let Arg::Positional(Expr::Variable {
                        name: type_name, ..
                    }) = &resolved_args[1]
                    {
                        let is_type_literal = matches!(
                            type_name.as_str(),
                            "int"
                                | "integer"
                                | "str"
                                | "string"
                                | "bool"
                                | "boolean"
                                | "array"
                                | "list"
                                | "bytes"
                                | "null"
                                | "none"
                                | "num"
                                | "number"
                                | "float"
                                | "table"
                                | "tuple"
                                | "set"
                                | "object"
                                | "dict"
                                | "dictionary"
                                | "path"
                                | "uuid"
                                | "function"
                                | "date"
                                | "money"
                                | "duration"
                                | "enumerate"
                                | "iterable"
                                | "generator"
                                | "ellipsis"
                                | "column"
                                | "window"
                                | "image"
                                | "figure"
                                | "axis"
                                | "plugin_opaque"
                        ) || type_name == "Table"
                            || self.scope.globals.get(type_name).is_some_and(|&idx| {
                                idx < crate::vm::globals::BUILTIN_GLOBAL_COUNT
                                    && matches!(
                                        crate::vm::globals::builtin_global_name(idx),
                                        Some(
                                            "int"
                                                | "float"
                                                | "bool"
                                                | "str"
                                                | "array"
                                                | "set"
                                                | "tuple"
                                                | "table"
                                                | "Table"
                                                | "path"
                                                | "date"
                                                | "money"
                                                | "duration"
                                                | "typeof"
                                                | "enum"
                                        )
                                    )
                            });
                        if is_type_literal {
                            new_args[1] = Arg::Positional(Expr::Literal {
                                value: Value::String(type_name.clone()),
                                line: type_arg_line,
                            });
                        }
                    }
                    new_args
                } else {
                    resolved_args
                };

                // See compiler/expr/call.rs: push must not assign back (alias + update_cell); reverse/sort may.
                let in_place_assign_back = ["reverse", "sort"];
                let should_assign_back = in_place_assign_back.contains(&name.as_str())
                    && !processed_args.is_empty()
                    && matches!(&processed_args[0], Arg::Positional(Expr::Variable { .. }));

                // Если нужно присвоить обратно, сохраняем имя переменной
                let var_name_to_assign = if should_assign_back {
                    if let Arg::Positional(Expr::Variable { name: var_name, .. }) =
                        &processed_args[0]
                    {
                        Some(var_name.clone())
                    } else {
                        None
                    }
                } else {
                    None
                };

                let is_single_unpack = processed_args.len() == 1
                    && matches!(
                        &processed_args[0],
                        Arg::UnpackObject(_) | Arg::UnpackArray(_)
                    );

                // Компилируем аргументы на стек
                for arg in &processed_args {
                    match arg {
                        Arg::Positional(expr) => {
                            self.compile_expr(expr)?;
                        }
                        Arg::Named { value, .. } => {
                            self.compile_expr(value)?;
                        }
                        Arg::UnpackObject(expr) | Arg::UnpackArray(expr) => {
                            self.compile_expr(expr)?;
                        }
                    }
                }

                // Загружаем функцию: сначала проверяем локальные переменные,
                // затем пользовательские функции (они имеют приоритет над встроенными),
                // затем глобальные переменные (встроенные функции)
                if let Some(local_index) = self.resolve_local(name) {
                    // Локальная переменная содержит функцию
                    self.chunk
                        .write_with_line(OpCode::LoadLocal(local_index), self.current_line);
                } else if let Some(function_index) =
                    self.function_names.iter().position(|n| n == name)
                {
                    // Пользовательская функция найдена - она имеет приоритет над встроенными
                    let constant_index = self.chunk.add_constant(Value::Function(function_index));
                    self.chunk
                        .write_with_line(OpCode::Constant(constant_index), self.current_line);
                } else if let Some(&global_index) = self.scope.globals.get(name) {
                    // Глобальная переменная содержит функцию (встроенная функция)
                    self.chunk
                        .write_with_line(OpCode::LoadGlobal(global_index), self.current_line);
                } else {
                    // Функция не найдена - это может быть функция, импортированная через import *
                    // Регистрируем её как глобальную переменную для разрешения во время выполнения
                    let global_index = if let Some(&idx) = self.scope.globals.get(name) {
                        idx
                    } else {
                        let idx = self.scope.globals.len();
                        self.scope.globals.insert(name.clone(), idx);
                        self.chunk.global_names.insert(idx, name.clone());
                        idx
                    };
                    self.chunk
                        .write_with_line(OpCode::LoadGlobal(global_index), self.current_line);
                }

                // Вызываем функцию: при единственном **obj — CallWithUnpack(1)
                if is_single_unpack {
                    self.chunk.write_with_line(OpCode::CallWithUnpack(1), *line);
                } else {
                    self.chunk
                        .write_with_line(OpCode::Call(processed_args.len()), *line);
                }

                // Если нужно присвоить результат обратно в переменную
                if let Some(var_name) = var_name_to_assign {
                    // Определяем, глобальная или локальная переменная
                    let is_local =
                        !self.scope.locals.is_empty() && self.resolve_local(&var_name).is_some();

                    if is_local {
                        // Локальная переменная
                        let local_index = self.resolve_local(&var_name).unwrap();
                        self.chunk
                            .write_with_line(OpCode::StoreLocal(local_index), *line);
                        // Загружаем значение обратно на стек, чтобы выражение возвращало результат
                        self.chunk
                            .write_with_line(OpCode::LoadLocal(local_index), *line);
                    } else {
                        // Глобальная переменная
                        let global_index = if let Some(&idx) = self.scope.globals.get(&var_name) {
                            idx
                        } else {
                            let idx = self.scope.globals.len();
                            self.scope.globals.insert(var_name.clone(), idx);
                            idx
                        };
                        // Сохраняем имя глобальной переменной для использования в JOIN
                        self.chunk
                            .global_names
                            .insert(global_index, var_name.clone());
                        self.chunk
                            .write_with_line(OpCode::StoreGlobal(global_index), *line);
                        // Загружаем значение обратно на стек, чтобы выражение возвращало результат
                        self.chunk
                            .write_with_line(OpCode::LoadGlobal(global_index), *line);
                    }
                }
            }
            Expr::ArrayLiteral { elements, line } => {
                // Компилируем каждый элемент массива
                for element in elements {
                    self.compile_expr(element)?;
                }
                // Создаем массив из элементов на стеке
                let arity = elements.len();
                self.chunk.write_with_line(OpCode::MakeArray(arity), *line);
            }
            Expr::TupleLiteral { elements, line } => {
                // Компилируем каждый элемент кортежа
                for element in elements {
                    self.compile_expr(element)?;
                }
                // Создаем кортеж из элементов на стеке
                // Используем MakeArray, но в VM будем создавать Tuple
                let arity = elements.len();
                self.chunk.write_with_line(OpCode::MakeTuple(arity), *line);
            }
            Expr::ObjectLiteral { pairs, line } => {
                use crate::parser::ast::{ObjectLiteralKey, ObjectPair};
                let has_spread = pairs.iter().any(|p| matches!(p, ObjectPair::Spread(_)));
                if !has_spread {
                    let n_pairs = pairs
                        .iter()
                        .filter(|p| {
                            matches!(
                                p,
                                ObjectPair::KeyValue(_, _) | ObjectPair::KeyValueExpr(_, _)
                            )
                        })
                        .count();
                    for p in pairs.iter().rev() {
                        if let ObjectPair::KeyValue(key, value) = p {
                            let key_val = match key {
                                ObjectLiteralKey::Ident(s) | ObjectLiteralKey::String(s) => {
                                    Value::String(s.clone())
                                }
                                ObjectLiteralKey::Number(n) => Value::Number(*n),
                            };
                            let key_index = self.chunk.add_constant(key_val);
                            self.chunk
                                .write_with_line(OpCode::Constant(key_index), *line);
                            self.compile_expr(value)?;
                        } else if let ObjectPair::KeyValueExpr(key, value) = p {
                            self.compile_expr(key)?;
                            self.compile_expr(value)?;
                        }
                    }
                    self.chunk
                        .write_with_line(OpCode::MakeObject(n_pairs), *line);
                } else {
                    let count_slot = self.declare_local("__object_pair_count");
                    let zero_index = self.chunk.add_constant(Value::Number(0.0));
                    self.chunk
                        .write_with_line(OpCode::Constant(zero_index), *line);
                    self.chunk
                        .write_with_line(OpCode::StoreLocal(count_slot), *line);
                    for p in pairs {
                        match p {
                            ObjectPair::KeyValue(key, value) => {
                                let key_val = match &key {
                                    ObjectLiteralKey::Ident(s) | ObjectLiteralKey::String(s) => {
                                        Value::String(s.clone())
                                    }
                                    ObjectLiteralKey::Number(n) => Value::Number(*n),
                                };
                                let key_index = self.chunk.add_constant(key_val);
                                self.chunk
                                    .write_with_line(OpCode::Constant(key_index), *line);
                                self.compile_expr(value)?;
                                self.chunk
                                    .write_with_line(OpCode::LoadLocal(count_slot), *line);
                                let one_index = self.chunk.add_constant(Value::Number(1.0));
                                self.chunk
                                    .write_with_line(OpCode::Constant(one_index), *line);
                                self.chunk.write_with_line(OpCode::Add, *line);
                                self.chunk
                                    .write_with_line(OpCode::StoreLocal(count_slot), *line);
                            }
                            ObjectPair::KeyValueExpr(key, value) => {
                                self.compile_expr(key)?;
                                self.compile_expr(value)?;
                                self.chunk
                                    .write_with_line(OpCode::LoadLocal(count_slot), *line);
                                let one_index = self.chunk.add_constant(Value::Number(1.0));
                                self.chunk
                                    .write_with_line(OpCode::Constant(one_index), *line);
                                self.chunk.write_with_line(OpCode::Add, *line);
                                self.chunk
                                    .write_with_line(OpCode::StoreLocal(count_slot), *line);
                            }
                            ObjectPair::Spread(expr) => {
                                self.compile_expr(expr)?;
                                self.chunk
                                    .write_with_line(OpCode::UnpackObject(count_slot), *line);
                            }
                        }
                    }
                    self.chunk
                        .write_with_line(OpCode::LoadLocal(count_slot), *line);
                    self.chunk.write_with_line(OpCode::MakeObjectDynamic, *line);
                }
            }
            Expr::DictComprehension { .. } => {
                let mut ctx = self.create_context();
                expr::compile_expr(&mut ctx, expr)?;
            }
            Expr::ListComprehension { .. } => {
                let mut ctx = self.create_context();
                expr::compile_expr(&mut ctx, expr)?;
            }
            Expr::ArrayIndex { .. } => {
                let mut ctx = self.create_context();
                expr::compile_expr(&mut ctx, expr)?;
            }
            Expr::TableFilter { .. } => {
                let mut ctx = self.create_context();
                expr::compile_expr(&mut ctx, expr)?;
            }
            Expr::TableColumnWrite { .. } => {
                let mut ctx = self.create_context();
                expr::compile_expr(&mut ctx, expr)?;
            }
            Expr::Property { object, name, line } => {
                // Компилируем объект
                self.compile_expr(object)?;
                // Для table.idx мы просто оставляем таблицу на стеке
                // Затем при индексации [i] это будет обработано как table[i]
                if name != "idx" {
                    // Для других свойств создаем строку и используем индексацию
                    let name_index = self.chunk.add_constant(Value::String(name.clone()));
                    self.chunk
                        .write_with_line(OpCode::Constant(name_index), *line);
                    self.chunk.write_with_line(OpCode::GetArrayElement, *line);
                }
                // Для "idx" просто оставляем объект на стеке
            }
            Expr::This { .. } => {
                // Обрабатывается в compile_expr через expr::compile_expr
                unreachable!("This expression should be handled by expr::compile_expr")
            }
            Expr::Super { .. } => {
                // Обрабатывается в compile_expr через expr::compile_expr
                unreachable!("Super expression should be handled by expr::compile_expr")
            }
            Expr::SuperCall { .. } => {
                // Обрабатывается в compile_class для конструкторов
                unreachable!("SuperCall expression should be handled by class compiler or expr::compile_expr")
            }
            Expr::SuperMethodCall { .. } => {
                // Обрабатывается в compile_expr через expr::compile_expr
                unreachable!("SuperMethodCall expression should be handled by expr::compile_expr")
            }
            Expr::MethodCall {
                object,
                method,
                args,
                line,
            } => {
                // Компилируем объект
                self.compile_expr(object)?;

                // Специальная обработка для метода clone()
                if method == "clone" {
                    // Для clone() не нужны аргументы
                    if !args.is_empty() {
                        return Err(LangError::ParseError {
                            message: "clone() method takes no arguments".to_string(),
                            line: *line,
                            file: None,
                        });
                    }
                    // Используем специальный opcode для клонирования
                    // Пока используем существующий механизм - просто клонируем значение на стеке
                    // Это будет обработано в VM
                    self.chunk.write_with_line(OpCode::Clone, *line);
                } else if method == "suffixes" {
                    // Метод suffixes для применения суффиксов к колонкам таблицы
                    // Проверяем количество аргументов (должно быть 2)
                    if args.len() != 2 {
                        return Err(LangError::ParseError {
                            message: format!("suffixes() method expects 2 arguments (left_suffix, right_suffix), got {}", args.len()),
                            line: *line,
                            file: None,
                        });
                    }

                    // Сохраняем объект (таблицу) во временную локальную переменную
                    let temp_object_slot = self.scope.begin_method_object_temp();
                    self.chunk
                        .write_with_line(OpCode::StoreLocalKeepView(temp_object_slot), *line);

                    // Компилируем аргументы в нормальном порядке (left_suffix, right_suffix)
                    for arg in args {
                        match arg {
                            Arg::Positional(expr) => self.compile_expr(expr)?,
                            Arg::Named { value, .. } => self.compile_expr(value)?,
                            Arg::UnpackObject(expr) | Arg::UnpackArray(expr) => {
                                self.compile_expr(expr)?
                            }
                        }
                    }

                    // Загружаем объект обратно (он должен быть первым аргументом)
                    // Порядок на стеке должен быть: [left_suffix, right_suffix, table]
                    // Но при вызове Call аргументы извлекаются в обратном порядке и реверсируются
                    // Поэтому нужно: [table, right_suffix, left_suffix] на стеке
                    // Чтобы получить это, загружаем объект последним
                    self.chunk
                        .write_with_line(OpCode::LoadLocal(temp_object_slot), *line);

                    // Находим индекс функции table_suffixes и загружаем её на стек
                    if let Some(&function_index) = self.scope.globals.get("table_suffixes") {
                        // Загружаем функцию на стек
                        // Порядок на стеке: [left_suffix, right_suffix, table, function]
                        // При Call(3): извлекается function, table, right_suffix, left_suffix
                        // Реверсируется: [left_suffix, right_suffix, table] - неправильно!
                        // Нужно: [table, left_suffix, right_suffix]
                        // Поэтому нужно переставить аргументы

                        // Удаляем аргументы со стека
                        for _ in 0..3 {
                            self.chunk.write_with_line(OpCode::Pop, *line);
                        }

                        // Загружаем в правильном порядке: table, left_suffix, right_suffix
                        self.chunk
                            .write_with_line(OpCode::LoadLocal(temp_object_slot), *line);
                        // Компилируем аргументы заново
                        for arg in args {
                            match arg {
                                Arg::Positional(expr) => self.compile_expr(expr)?,
                                Arg::Named { value, .. } => self.compile_expr(value)?,
                                Arg::UnpackObject(expr) | Arg::UnpackArray(expr) => {
                                    self.compile_expr(expr)?
                                }
                            }
                        }

                        // Загружаем функцию на стек
                        self.chunk
                            .write_with_line(OpCode::LoadGlobal(function_index), *line);
                        // Вызываем функцию с 3 аргументами: table, left_suffix, right_suffix
                        self.chunk.write_with_line(OpCode::Call(3), *line);
                    } else {
                        self.scope.release_method_object_temp();
                        return Err(LangError::ParseError {
                            message: "Function 'table_suffixes' not found".to_string(),
                            line: *line,
                            file: None,
                        });
                    }
                    self.scope.release_method_object_temp();
                } else if matches!(
                    method.as_str(),
                    "inner_join"
                        | "left_join"
                        | "right_join"
                        | "full_join"
                        | "cross_join"
                        | "semi_join"
                        | "anti_join"
                        | "zip_join"
                        | "asof_join"
                        | "apply_join"
                        | "join_on"
                ) {
                    // JOIN методы для таблиц
                    // Объект уже на стеке. Нужно вызвать функцию с объектом как первым аргументом.
                    // Сохраняем объект во временную локальную переменную
                    let temp_object_slot = self.scope.begin_method_object_temp();
                    self.chunk
                        .write_with_line(OpCode::StoreLocalKeepView(temp_object_slot), *line);

                    // Компилируем аргументы в нормальном порядке
                    for arg in args {
                        match arg {
                            Arg::Positional(expr) => self.compile_expr(expr)?,
                            Arg::Named { value, .. } => self.compile_expr(value)?,
                            Arg::UnpackObject(expr) | Arg::UnpackArray(expr) => {
                                self.compile_expr(expr)?
                            }
                        }
                    }

                    // Загружаем объект обратно (он должен быть первым аргументом)
                    self.chunk
                        .write_with_line(OpCode::LoadLocal(temp_object_slot), *line);

                    // Определяем имя функции для вызова
                    let function_name = match method.as_str() {
                        "inner_join" => "inner_join",
                        "left_join" => "left_join",
                        "right_join" => "right_join",
                        "full_join" => "full_join",
                        "cross_join" => "cross_join",
                        "semi_join" => "semi_join",
                        "anti_join" => "anti_join",
                        "zip_join" => "zip_join",
                        "asof_join" => "asof_join",
                        "apply_join" => "apply_join",
                        "join_on" => "join_on",
                        _ => unreachable!(),
                    };

                    // Находим индекс функции
                    if let Some(&function_index) = self.scope.globals.get(function_name) {
                        // На стеке сейчас: [object, arg_n, ..., arg_2, arg_1]
                        // При вызове функции аргументы извлекаются в обратном порядке: [arg_1, arg_2, ..., arg_n, object]
                        // Но нам нужно [object, arg_1, arg_2, ..., arg_n]
                        // Поэтому нужно переставить: компилируем аргументы в обратном порядке

                        // Перекомпилируем аргументы в обратном порядке
                        // Удаляем текущие аргументы со стека (кроме объекта)
                        for _ in 0..args.len() {
                            self.chunk.write_with_line(OpCode::Pop, *line);
                        }

                        // Компилируем аргументы в обратном порядке
                        for arg in args.iter().rev() {
                            match arg {
                                Arg::Positional(expr) => self.compile_expr(expr)?,
                                Arg::Named { value, .. } => self.compile_expr(value)?,
                                Arg::UnpackObject(expr) | Arg::UnpackArray(expr) => {
                                    self.compile_expr(expr)?
                                }
                            }
                        }

                        // Загружаем объект обратно
                        self.chunk
                            .write_with_line(OpCode::LoadLocal(temp_object_slot), *line);

                        // Загружаем функцию на стек
                        self.chunk
                            .write_with_line(OpCode::LoadGlobal(function_index), *line);

                        // Вызываем функцию с количеством аргументов (object + args)
                        self.chunk
                            .write_with_line(OpCode::Call(args.len() + 1), *line);
                    } else {
                        self.scope.release_method_object_temp();
                        return Err(LangError::ParseError {
                            message: format!("Function '{}' not found", function_name),
                            line: *line,
                            file: None,
                        });
                    }
                    self.scope.release_method_object_temp();
                } else {
                    // Общий случай: метод может быть нативной функцией или обычной функцией в объекте
                    // Объект уже на стеке. Нужно получить свойство (метод) и вызвать его.
                    // Для обычных объектов: получаем свойство объекта
                    // Сначала сохраняем объект во временную переменную
                    let temp_object_slot = self.scope.begin_method_object_temp();
                    self.chunk
                        .write_with_line(OpCode::StoreLocalKeepView(temp_object_slot), *line);

                    // Проверяем, является ли это методом объекта (например, axis.imshow)
                    // Методы объектов (Axis) нуждаются в объекте как первом аргументе,
                    // а функции модулей (plot) - нет
                    // Определяем это по имени метода
                    let is_axis_method = matches!(method.as_str(), "imshow" | "set_title" | "axis");

                    if is_axis_method {
                        // Для методов Axis компилируем аргументы сразу (они не поддерживают именованные аргументы через разрешение)
                        for arg in args {
                            match arg {
                                Arg::Positional(expr) => self.compile_expr(expr)?,
                                Arg::Named { value, .. } => self.compile_expr(value)?,
                                Arg::UnpackObject(expr) | Arg::UnpackArray(expr) => {
                                    self.compile_expr(expr)?
                                }
                            }
                        }
                        // Теперь на стеке: [arg_n, ..., arg_1]
                        // Для методов Axis: нужно изменить порядок аргументов так, чтобы объект был первым
                        // Удаляем текущие аргументы со стека
                        for _ in 0..args.len() {
                            self.chunk.write_with_line(OpCode::Pop, *line);
                        }

                        // Загружаем объект первым
                        self.chunk
                            .write_with_line(OpCode::LoadLocal(temp_object_slot), *line);
                        // Теперь на стеке: [object]

                        // Компилируем аргументы в нормальном порядке (они будут после объекта)
                        for arg in args {
                            match arg {
                                Arg::Positional(expr) => self.compile_expr(expr)?,
                                Arg::Named { value, .. } => self.compile_expr(value)?,
                                Arg::UnpackObject(expr) | Arg::UnpackArray(expr) => {
                                    self.compile_expr(expr)?
                                }
                            }
                        }
                        // Теперь на стеке: [object, arg_1, ..., arg_n]

                        // Получаем свойство объекта по имени метода
                        // Загружаем объект еще раз для получения метода
                        self.chunk
                            .write_with_line(OpCode::LoadLocal(temp_object_slot), *line);
                        // Теперь на стеке: [object, arg_1, ..., arg_n, object]

                        let method_name_index =
                            self.chunk.add_constant(Value::String(method.clone()));
                        self.chunk
                            .write_with_line(OpCode::Constant(method_name_index), *line);
                        self.chunk.write_with_line(OpCode::GetArrayElement, *line);
                        // Теперь на стеке: [object, arg_1, ..., arg_n, NativeFunction]

                        // Вызываем метод
                        self.chunk
                            .write_with_line(OpCode::Call(args.len() + 1), *line);
                    } else {
                        // Default method call: receiver + args, then get method; Call(1 + n) so method receives (self, arg_1, ...).
                        let resolved_args =
                            match self.resolve_function_args(method, args, None, *line, None) {
                                Ok(resolved) => resolved,
                                Err(e) => {
                                    // Проверяем, является ли это ошибкой "not supported"
                                    let error_msg = match &e {
                                        LangError::ParseError { message, .. } => message,
                                        _ => "",
                                    };

                                    if error_msg.contains("not supported")
                                        || error_msg.contains("Named arguments are not supported")
                                    {
                                        // Fallback: компилируем аргументы как есть (именованные аргументы будут преобразованы в объекты)
                                        args.iter()
                                            .map(|a| match a {
                                                Arg::Positional(e) => Arg::Positional(e.clone()),
                                                Arg::Named { value, .. } => {
                                                    Arg::Positional(value.clone())
                                                }
                                                Arg::UnpackObject(e) | Arg::UnpackArray(e) => {
                                                    Arg::Positional(e.clone())
                                                }
                                            })
                                            .collect()
                                    } else {
                                        return Err(e);
                                    }
                                }
                            };

                        // Push receiver first so stack becomes [receiver, arg_1, ..., arg_n] for Call(1 + n)
                        self.chunk
                            .write_with_line(OpCode::LoadLocal(temp_object_slot), *line);
                        // Компилируем разрешенные аргументы
                        for arg in &resolved_args {
                            match arg {
                                Arg::Positional(expr) => self.compile_expr(expr)?,
                                Arg::Named { value, .. } => self.compile_expr(value)?,
                                Arg::UnpackObject(expr) | Arg::UnpackArray(expr) => {
                                    self.compile_expr(expr)?
                                }
                            }
                        }
                        // Теперь на стеке: [receiver, arg_1, ..., arg_n]

                        // Загружаем объект обратно для получения метода
                        self.chunk
                            .write_with_line(OpCode::LoadLocal(temp_object_slot), *line);
                        // Теперь на стеке: [receiver, arg_1, ..., arg_n, object]

                        // Получаем свойство объекта по имени метода
                        let method_name_index =
                            self.chunk.add_constant(Value::String(method.clone()));
                        self.chunk
                            .write_with_line(OpCode::Constant(method_name_index), *line);
                        self.chunk.write_with_line(OpCode::GetArrayElement, *line);
                        // Теперь на стеке: [receiver, arg_1, ..., arg_n, method]

                        // Call(1 + n): method receives (receiver, arg_1, ...)
                        self.chunk
                            .write_with_line(OpCode::Call(1 + resolved_args.len()), *line);
                    }
                    self.scope.release_method_object_temp();
                }
            }
            Expr::InterpolatedString { segments, line } => {
                use crate::parser::ast::InterpolatedSegment;
                for (i, seg) in segments.iter().enumerate() {
                    match seg {
                        InterpolatedSegment::Literal(s) => {
                            let idx = self.chunk.add_constant(Value::String(s.clone()));
                            self.chunk.write_with_line(OpCode::Constant(idx), *line);
                        }
                        InterpolatedSegment::Expr { expr: e, .. } => {
                            self.compile_expr(e)?;
                        }
                    }
                    if i > 0 {
                        self.chunk.write_with_line(OpCode::Add, *line);
                    }
                }
            }
            Expr::Lambda { .. }
            | Expr::CallValue { .. }
            | Expr::ExprReturn { .. }
            | Expr::Ireturn { .. }
            | Expr::If { .. } => {
                let mut ctx = self.create_context();
                expr::compile_expr(&mut ctx, expr)?;
            }
        }
        Ok(())
    }

    fn begin_scope(&mut self) {
        self.scope.begin_scope();
    }

    fn end_scope(&mut self) {
        self.scope.end_scope();
    }

    fn declare_local(&mut self, name: &str) -> usize {
        self.scope.declare_local(name)
    }

    fn resolve_local(&self, name: &str) -> Option<usize> {
        self.scope.resolve_local(name)
    }
}
