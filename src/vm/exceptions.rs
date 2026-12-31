// Exception handling for VM (Stage 1: stack as Vec<ValueId>, store error string as ValueId)

use crate::common::{
    error::{ErrorType, LangError, StackTraceEntry},
    value::Value,
    value_store::ValueStore,
    TaggedValue,
};
use crate::vm::frame::CallFrame;
use crate::vm::heavy_store::HeavyStore;
use crate::vm::store_convert::store_value;
use crate::vm::types::VMStatus;

// Структура для обработчика исключений в VM
pub struct ExceptionHandler {
    pub catch_ips: Vec<usize>,               // IP начала каждого catch блока
    pub error_types: Vec<Option<usize>>,     // Типы ошибок для каждого catch (None для catch всех)
    pub error_var_slots: Vec<Option<usize>>, // Слоты для переменных ошибок
    pub else_ip: Option<usize>,              // IP начала else блока
    pub finally_ip: Option<usize>,           // IP начала finally блока
    pub stack_height: usize,                 // Высота стека при входе в try
    pub had_error: bool,                     // Флаг, указывающий, была ли ошибка в try блоке
    pub frame_index: usize,                  // Индекс фрейма, к которому относится этот обработчик
}

impl ExceptionHandler {
    pub fn new(frame_index: usize, stack_height: usize) -> Self {
        Self {
            catch_ips: Vec::new(),
            error_types: Vec::new(),
            error_var_slots: Vec::new(),
            else_ip: None,
            finally_ip: None,
            stack_height,
            had_error: false,
            frame_index,
        }
    }

    pub fn build_stack_trace(frames: &[CallFrame]) -> Vec<StackTraceEntry> {
        let mut trace = Vec::new();
        for frame in frames {
            let line = if frame.ip > 0 {
                frame.function.chunk.get_line(frame.ip - 1)
            } else {
                0
            };
            trace.push(StackTraceEntry {
                function_name: frame.function.name.clone(),
                line,
                file: frame.function.chunk.source_name.clone(),
            });
        }
        trace.reverse(); // Начинаем с самой глубокой функции
        trace
    }

    pub fn runtime_error(frames: &[CallFrame], message: String, line: usize) -> LangError {
        let file = frames
            .last()
            .and_then(|f| f.function.chunk.source_name.as_deref());
        LangError::runtime_error_with_trace_and_file(
            message,
            line,
            file,
            Self::build_stack_trace(frames),
        )
    }

    pub fn runtime_error_with_type(
        frames: &[CallFrame],
        message: String,
        line: usize,
        error_type: ErrorType,
    ) -> LangError {
        let file = frames
            .last()
            .and_then(|f| f.function.chunk.source_name.as_deref());
        LangError::runtime_error_with_type_trace_and_file(
            message,
            line,
            error_type,
            file,
            Self::build_stack_trace(frames),
        )
    }

    /// Ошибка-обёртка с цепочкой причин; file/line берутся из корневой причины, stack_trace — из frames.
    pub fn runtime_error_with_source(
        frames: &[CallFrame],
        message: String,
        source: LangError,
    ) -> LangError {
        LangError::runtime_error_with_source_and_trace(
            message,
            source,
            Self::build_stack_trace(frames),
        )
    }

    /// Обрабатывает исключение - проверяет стек обработчиков и переходит к соответствующему catch блоку.
    /// vm_stack is Vec<TaggedValue>; error string stored in slot as ValueId via store_value.
    pub fn handle_exception(
        vm_stack: &mut Vec<crate::common::TaggedValue>,
        vm_frames: &mut Vec<CallFrame>,
        exception_handlers: &mut Vec<ExceptionHandler>,
        error: LangError,
        value_store: &mut ValueStore,
        heavy_store: &mut HeavyStore,
    ) -> Result<(), LangError> {
        // Получаем текущий IP для проверки, не находимся ли мы уже внутри catch блока
        let current_ip = if let Some(frame) = vm_frames.last() {
            frame.ip
        } else {
            0
        };

        let nested_ctx = crate::vm::execution_context::current_vm_context()
            .filter(|ctx| ctx.nested_depth != usize::MAX);

        // Проверяем стек обработчиков (сверху вниз)
        // Обработчики привязаны к конкретным фреймам через frame_index
        for handler in exception_handlers.iter_mut().rev() {
            let handler_frame_index = handler.frame_index;

            if handler_frame_index >= vm_frames.len() {
                continue;
            }
            // An exception raised inside a nested host->VM call must not be
            // caught by handlers belonging to frames below the nested call
            // boundary; it escapes back to the host call as `Err` instead.
            if let Some(ctx) = nested_ctx {
                if handler_frame_index < ctx.nested_depth {
                    continue;
                }
            }

            // Получаем chunk функции для этого фрейма
            let frame = &vm_frames[handler_frame_index];
            let chunk = &frame.function.chunk;

            // Проверяем, не находимся ли мы уже внутри catch блока этого обработчика
            if handler_frame_index == vm_frames.len() - 1 {
                let is_inside_catch = handler.catch_ips.iter().enumerate().any(|(i, &catch_ip)| {
                    if current_ip < catch_ip {
                        return false;
                    }
                    // Проверяем, не прошли ли мы этот catch блок
                    if let Some(&next_catch_ip) = handler.catch_ips.get(i + 1) {
                        current_ip < next_catch_ip
                    } else {
                        // Это последний catch блок, проверяем, что current_ip < else_ip (если есть)
                        if let Some(else_ip) = handler.else_ip {
                            current_ip < else_ip
                        } else {
                            true // Нет else блока, значит catch блок последний, и мы внутри него
                        }
                    }
                });

                // Если мы находимся внутри catch блока этого обработчика, пропускаем его
                if is_inside_catch {
                    continue;
                }
            }

            // Проверяем каждый catch блок
            for (i, catch_ip) in handler.catch_ips.iter().enumerate() {
                let error_type = handler.error_types.get(i);
                let error_var_slot = handler.error_var_slots.get(i);

                // Используем таблицу типов ошибок из chunk функции
                let error_type_table = &chunk.error_type_table;

                // Проверяем, подходит ли этот catch блок для данной ошибки
                let matches = match error_type {
                    Some(Some(expected_type_index)) => {
                        // Типизированный catch - проверяем тип ошибки
                        if let Some(error_type_name) = error_type_table.get(*expected_type_index) {
                            // Qualified names like `error.ValidationError` / `net.error.HTTPException`:
                            // match on the final segment (the error class name).
                            let short = error_type_name
                                .rsplit('.')
                                .next()
                                .unwrap_or(error_type_name);
                            if let Some(et) = ErrorType::from_name(short) {
                                error.is_instance_of(&et)
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    }
                    Some(None) => {
                        // catch всех
                        true
                    }
                    None => false,
                };

                if matches {
                    // Нашли подходящий catch блок
                    handler.had_error = true;

                    // Очищаем стек до нужной высоты (logical watermark + physical truncate)
                    if let Some(vm_ptr) = crate::vm::vm::current_vm_ptr() {
                        let vm = unsafe { &mut *vm_ptr };
                        crate::vm::stack::truncate_to(
                            vm_stack,
                            &mut vm.stack_sp,
                            handler.stack_height,
                        );
                    } else {
                        vm_stack.truncate(handler.stack_height);
                    }

                    // Удаляем все фреймы до фрейма с обработчиком
                    while vm_frames.len() > handler_frame_index + 1 {
                        vm_frames.pop();
                    }
                    // The catch block starts at the statement boundary of the handler's
                    // frame: drop any dangling expression value above its `stack_start`
                    // (e.g. a throw operand popped by `op_throw` or an aborted call's
                    // continuation slots) so the first statement sees a clean stack.
                    if let Some(frame) = vm_frames.last() {
                        let stack_start = frame.stack_start;
                        if crate::vm::stack::logical_len(vm_stack) > stack_start {
                            if let Some(vm_ptr) = crate::vm::vm::current_vm_ptr() {
                                let vm = unsafe { &mut *vm_ptr };
                                crate::vm::stack::truncate_to(
                                    vm_stack,
                                    &mut vm.stack_sp,
                                    stack_start,
                                );
                            } else {
                                vm_stack.truncate(stack_start);
                            }
                        }
                    }

                    // Сохраняем ошибку в переменную (если указана):
                    // - если брошенное значение было host-объектом ошибки (net.error), привязываем сам
                    //   объект, чтобы работали `e.status_code`, `e.message`, `e.details`, ...;
                    // - иначе — строковое представление ошибки.
                    if let Some(Some(slot)) = error_var_slot {
                        let caught_value = match error.error_value() {
                            Some(v) => v.clone(),
                            None => Value::String(format!("{}", error)),
                        };
                        let id = store_value(caught_value, value_store, heavy_store);
                        let frame = vm_frames.last_mut().unwrap();
                        if *slot >= frame.slots.len() {
                            frame.slots.resize(*slot + 1, TaggedValue::null());
                        }
                        frame.slots[*slot] = TaggedValue::from_heap(id);
                    }

                    // Переходим к catch блоку в правильном фрейме
                    let frame = vm_frames.last_mut().unwrap();
                    frame.ip = *catch_ip;
                    return Ok(());
                }
            }
        }

        // No in-VM handler caught the error. If we are inside a nested run (host->VM call:
        // HTTP handler, native callback) and the error escaped every frame of that nested
        // run, finish unwinding here: drop only the nested frames, restore the logical
        // stack top to the nested call watermark (preserving outer frames for native
        // callbacks invoked from a script) and leave the ephemeral call scope. The nested
        // run loop then sees the frame depth below its starting depth and returns
        // `Err(error)` with a clean VM.
        if let Some(ctx) = nested_ctx {
            if vm_frames.len() > ctx.nested_depth {
                let base = vm_frames
                    .get(ctx.nested_depth)
                    .map(|f| f.stack_start)
                    .or_else(|| vm_frames.first().map(|f| f.stack_start))
                    .unwrap_or(0);
                if let Some(vm_ptr) = crate::vm::vm::current_vm_ptr() {
                    let vm = unsafe { &mut *vm_ptr };
                    crate::vm::stack::truncate_to(vm_stack, &mut vm.stack_sp, base);
                    vm.restore_after_nested_unwind(ctx.nested_handlers_depth);
                } else {
                    vm_stack.truncate(base);
                    exception_handlers.truncate(ctx.nested_handlers_depth);
                }
                vm_frames.truncate(ctx.nested_depth);
            }
        }
        Err(error)
    }

    /// Like [`Self::handle_exception`], but maps `Ok(())` to [`VMStatus::Continue`] for opcode dispatch.
    pub fn handle_exception_vm(
        vm_stack: &mut Vec<TaggedValue>,
        vm_frames: &mut Vec<CallFrame>,
        exception_handlers: &mut Vec<ExceptionHandler>,
        error: LangError,
        value_store: &mut ValueStore,
        heavy_store: &mut HeavyStore,
    ) -> Result<VMStatus, LangError> {
        match Self::handle_exception(
            vm_stack,
            vm_frames,
            exception_handlers,
            error,
            value_store,
            heavy_store,
        ) {
            Ok(()) => Ok(VMStatus::Continue),
            Err(e) => Err(e),
        }
    }

    /// Like [`Self::handle_exception`], maps a caught exception to [`Value::Null`] (binary/unary ops).
    pub fn handle_exception_null_value(
        vm_stack: &mut Vec<TaggedValue>,
        vm_frames: &mut Vec<CallFrame>,
        exception_handlers: &mut Vec<ExceptionHandler>,
        error: LangError,
        value_store: &mut ValueStore,
        heavy_store: &mut HeavyStore,
    ) -> Result<Value, LangError> {
        match Self::handle_exception(
            vm_stack,
            vm_frames,
            exception_handlers,
            error,
            value_store,
            heavy_store,
        ) {
            Ok(()) => Ok(Value::Null),
            Err(e) => Err(e),
        }
    }
}
