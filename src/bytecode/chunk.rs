// Chunk - контейнер байт-кода и констант

use super::opcode::OpCode;
use crate::common::value::Value;

/// Информация об обработчике исключений для передачи из компилятора в VM
#[derive(Debug, Clone)]
pub struct ExceptionHandlerInfo {
    pub catch_ips: Vec<usize>,               // IP начала каждого catch блока
    pub error_types: Vec<Option<usize>>,     // Типы ошибок для каждого catch (None для catch всех)
    pub error_var_slots: Vec<Option<usize>>, // Слоты для переменных ошибок
    pub else_ip: Option<usize>,              // IP начала else блока
    pub finally_ip: Option<usize>,           // IP начала finally блока
    pub stack_height: usize,                 // Высота стека при входе в try
}

#[derive(Debug, Clone)]
pub struct Chunk {
    pub code: Vec<OpCode>,
    pub constants: Vec<Value>,
    pub lines: Vec<usize>, // Номер строки для каждой инструкции (для отладки и ошибок)
    pub exception_handlers: Vec<ExceptionHandlerInfo>, // Обработчики исключений
    pub error_type_table: Vec<String>, // Таблица типов ошибок для текущей функции
    pub global_names: std::collections::BTreeMap<usize, String>, // Маппинг индексов глобальных переменных на их имена (BTreeMap для детерминированного порядка итерации)
    pub explicit_global_names: std::collections::BTreeMap<usize, String>, // Маппинг индексов переменных, явно объявленных с ключевым словом 'global'
    pub source_name: Option<String>, // Путь к исходному файлу для сообщений об ошибках
    /// Dedup index for [`Chunk::add_constant`] (scalar constants -> index). Built lazily from
    /// `constants[..const_index_len]`, so chunks assembled elsewhere (e.g. from `.dcb`) need nothing.
    pub const_index: ConstIndex,
}

/// Hash index of scalar constants. Entries are verified on hit, so a constant changed in place
/// (function relocation) can only cause a missed dedup (a duplicate constant), never a wrong one.
#[derive(Debug, Clone, Default)]
pub struct ConstIndex {
    map: std::collections::HashMap<ConstKey, usize>,
    indexed_len: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ConstKey {
    Null,
    Bool(bool),
    Int(crate::common::numeric::IntValue),
    FloatBits(u64),
    NumberBits(u64),
    Str(String),
    Function(usize),
    Native(usize),
}

fn const_key(value: &Value) -> Option<ConstKey> {
    Some(match value {
        Value::Null => ConstKey::Null,
        Value::Bool(b) => ConstKey::Bool(*b),
        Value::Int(i) => ConstKey::Int(*i),
        Value::Float(f) => ConstKey::FloatBits(f.to_f64_bits_for_stack()),
        Value::Number(n) => ConstKey::NumberBits(n.to_bits()),
        Value::String(s) => ConstKey::Str(s.clone()),
        Value::Function(i) => ConstKey::Function(*i),
        Value::NativeFunction(i) => ConstKey::Native(*i),
        _ => return None,
    })
}

impl Chunk {
    pub fn new() -> Self {
        Self {
            code: Vec::with_capacity(256), // Предварительное резервирование памяти
            constants: Vec::with_capacity(64),
            lines: Vec::with_capacity(256),
            exception_handlers: Vec::new(),
            error_type_table: Vec::new(),
            global_names: std::collections::BTreeMap::new(),
            explicit_global_names: std::collections::BTreeMap::new(),
            source_name: None,
            const_index: ConstIndex::default(),
        }
    }

    pub fn set_source_name(&mut self, name: Option<&str>) {
        self.source_name = name.map(String::from);
    }

    pub fn write(&mut self, opcode: OpCode) {
        self.write_with_line(opcode, 0); // По умолчанию строка 0
    }

    pub fn write_with_line(&mut self, opcode: OpCode, line: usize) {
        self.code.push(opcode);
        self.lines.push(line);
    }

    pub fn get_line(&self, ip: usize) -> usize {
        if ip < self.lines.len() {
            self.lines[ip]
        } else {
            0
        }
    }

    pub fn add_constant(&mut self, value: Value) -> usize {
        // Dedup scalar constants through a hash index (a linear search made compiling long
        // literals O(n^2)). Object / Array: only dedupe by Rc identity — deep `==` can recurse on
        // cyclic graphs (e.g. SQLEnum class ↔ members), and separate Array Rc`s must not merge just
        // because contents compare equal (mutable RefCell<Vec> is shared across opcode refs).
        match &value {
            Value::Object(rc) => {
                if let Some(index) = self.constants.iter().position(|v| {
                    if let Value::Object(or) = v {
                        std::rc::Rc::ptr_eq(or, rc)
                    } else {
                        false
                    }
                }) {
                    return index;
                }
            }
            Value::Array(rc) => {
                if let Some(index) = self.constants.iter().position(|v| {
                    if let Value::Array(or) = v {
                        std::rc::Rc::ptr_eq(or, rc)
                    } else {
                        false
                    }
                }) {
                    return index;
                }
            }
            _ => {
                if let Some(key) = const_key(&value) {
                    self.index_new_constants();
                    if let Some(&index) = self.const_index.map.get(&key) {
                        if self.constants.get(index).and_then(const_key).as_ref() == Some(&key) {
                            return index;
                        }
                    }
                    self.constants.push(value);
                    let index = self.constants.len() - 1;
                    self.const_index.map.insert(key, index);
                    self.const_index.indexed_len = self.constants.len();
                    return index;
                }
                if let Some(index) = self.constants.iter().position(|v| v == &value) {
                    return index;
                }
            }
        }
        self.constants.push(value);
        self.constants.len() - 1
    }

    fn index_new_constants(&mut self) {
        let start = self.const_index.indexed_len.min(self.constants.len());
        for (i, c) in self.constants.iter().enumerate().skip(start) {
            if let Some(key) = const_key(c) {
                self.const_index.map.entry(key).or_insert(i);
            }
        }
        self.const_index.indexed_len = self.constants.len();
    }

    /// Returns true if every Constant(index) in code has index < constants.len().
    /// Used to reject corrupted or mismatched cached/DCB chunks and fall back to recompile.
    pub fn constant_indices_in_bounds(&self) -> bool {
        let len = self.constants.len();
        for op in &self.code {
            match op {
                OpCode::Constant(index) | OpCode::BinaryOp(index) => {
                    if *index >= len {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    /// Debug mode: дамп байт-кода
    pub fn disassemble(&self, name: &str) -> String {
        let mut result = format!("== {} ==\n", name);
        let mut offset = 0;
        while offset < self.code.len() {
            offset = self.disassemble_instruction(offset, &mut result);
        }
        result
    }

    fn disassemble_instruction(&self, offset: usize, output: &mut String) -> usize {
        let line = if offset < self.lines.len() {
            self.lines[offset]
        } else {
            0
        };

        output.push_str(&format!("{:04} ", offset));
        if offset > 0 && line == self.lines[offset - 1] {
            output.push_str("   | ");
        } else {
            output.push_str(&format!("{:4} ", line));
        }

        let instruction = &self.code[offset];
        match instruction {
            OpCode::Constant(index) => {
                let value = &self.constants[*index];
                output.push_str(&format!("CONSTANT {:4} '{}'\n", index, value.to_string()));
                offset + 1
            }
            OpCode::LoadLocal(index) => {
                output.push_str(&format!("LOAD_LOCAL {}\n", index));
                offset + 1
            }
            OpCode::LoadLocalPair(a, b) => {
                output.push_str(&format!("LOAD_LOCAL_PAIR {} {}\n", a, b));
                offset + 1
            }
            OpCode::StoreLocal(index) => {
                output.push_str(&format!("STORE_LOCAL {}\n", index));
                offset + 1
            }
            OpCode::StoreLocalKeepView(index) => {
                output.push_str(&format!("STORE_LOCAL_KEEP_VIEW {}\n", index));
                offset + 1
            }
            OpCode::LoadGlobal(index) => {
                output.push_str(&format!("LOAD_GLOBAL {}\n", index));
                offset + 1
            }
            OpCode::StoreGlobal(index) => {
                output.push_str(&format!("STORE_GLOBAL {}\n", index));
                offset + 1
            }
            OpCode::Add => {
                output.push_str("ADD\n");
                offset + 1
            }
            OpCode::Sub => {
                output.push_str("SUB\n");
                offset + 1
            }
            OpCode::Mul => {
                output.push_str("MUL\n");
                offset + 1
            }
            OpCode::MatMul => {
                output.push_str("MAT_MUL\n");
                offset + 1
            }
            OpCode::BinaryOp(idx) => {
                output.push_str(&format!("BINARY_OP {}\n", idx));
                offset + 1
            }
            OpCode::Div => {
                output.push_str("DIV\n");
                offset + 1
            }
            OpCode::IntDiv => {
                output.push_str("INT_DIV\n");
                offset + 1
            }
            OpCode::Mod => {
                output.push_str("MOD\n");
                offset + 1
            }
            OpCode::Pow => {
                output.push_str("POW\n");
                offset + 1
            }
            OpCode::Negate => {
                output.push_str("NEGATE\n");
                offset + 1
            }
            OpCode::BitAnd => {
                output.push_str("BIT_AND\n");
                offset + 1
            }
            OpCode::BitOr => {
                output.push_str("BIT_OR\n");
                offset + 1
            }
            OpCode::BitXor => {
                output.push_str("BIT_XOR\n");
                offset + 1
            }
            OpCode::ShiftLeft => {
                output.push_str("SHIFT_LEFT\n");
                offset + 1
            }
            OpCode::ShiftRight => {
                output.push_str("SHIFT_RIGHT\n");
                offset + 1
            }
            OpCode::BitNot => {
                output.push_str("BIT_NOT\n");
                offset + 1
            }
            OpCode::Not => {
                output.push_str("NOT\n");
                offset + 1
            }
            OpCode::Or => {
                output.push_str("OR\n");
                offset + 1
            }
            OpCode::And => {
                output.push_str("AND\n");
                offset + 1
            }
            OpCode::Equal => {
                output.push_str("EQUAL\n");
                offset + 1
            }
            OpCode::NotEqual => {
                output.push_str("NOT_EQUAL\n");
                offset + 1
            }
            OpCode::Greater => {
                output.push_str("GREATER\n");
                offset + 1
            }
            OpCode::Less => {
                output.push_str("LESS\n");
                offset + 1
            }
            OpCode::GreaterEqual => {
                output.push_str("GREATER_EQUAL\n");
                offset + 1
            }
            OpCode::LessEqual => {
                output.push_str("LESS_EQUAL\n");
                offset + 1
            }
            OpCode::In => {
                output.push_str("IN\n");
                offset + 1
            }
            OpCode::Jump8(rel_offset) => {
                output.push_str(&format!("JUMP8 {:+.4}\n", *rel_offset as i32));
                offset + 1 // Chunk is Vec<OpCode>: offset is inside the variant (not a separate byte).
            }
            OpCode::Jump16(rel_offset) => {
                output.push_str(&format!("JUMP16 {:+.6}\n", *rel_offset as i32));
                offset + 1
            }
            OpCode::Jump32(rel_offset) => {
                output.push_str(&format!("JUMP32 {:+.10}\n", *rel_offset));
                offset + 1
            }
            OpCode::JumpIfFalse8(rel_offset) => {
                output.push_str(&format!("JUMP_IF_FALSE8 {:+.4}\n", *rel_offset as i32));
                offset + 1
            }
            OpCode::JumpIfFalse16(rel_offset) => {
                output.push_str(&format!("JUMP_IF_FALSE16 {:+.6}\n", *rel_offset as i32));
                offset + 1
            }
            OpCode::JumpIfFalse32(rel_offset) => {
                output.push_str(&format!("JUMP_IF_FALSE32 {:+.10}\n", *rel_offset));
                offset + 1
            }
            OpCode::JumpLabel(label_id) => {
                output.push_str(&format!("JUMP_LABEL {}\n", label_id));
                offset + 1
            }
            OpCode::JumpIfFalseLabel(label_id) => {
                output.push_str(&format!("JUMP_IF_FALSE_LABEL {}\n", label_id));
                offset + 1
            }
            OpCode::JumpIfLocalHeapArrayEmptyLabel(slot, label_id) => {
                output.push_str(&format!(
                    "JUMP_IF_LOCAL_HEAP_ARRAY_EMPTY_LABEL slot={} label={}\n",
                    slot, label_id
                ));
                offset + 1
            }
            OpCode::JumpIfLocalHeapArrayEmpty8(slot, off) => {
                output.push_str(&format!(
                    "JUMP_IF_LOCAL_HEAP_ARRAY_EMPTY8 slot={} off={}\n",
                    slot, off
                ));
                offset + 1
            }
            OpCode::JumpIfLocalHeapArrayEmpty16(slot, off) => {
                output.push_str(&format!(
                    "JUMP_IF_LOCAL_HEAP_ARRAY_EMPTY16 slot={} off={}\n",
                    slot, off
                ));
                offset + 1
            }
            OpCode::JumpIfLocalHeapArrayEmpty32(slot, off) => {
                output.push_str(&format!(
                    "JUMP_IF_LOCAL_HEAP_ARRAY_EMPTY32 slot={} off={}\n",
                    slot, off
                ));
                offset + 1
            }
            OpCode::ForRange(var_slot, start_c, end_c, step_c, end_offset) => {
                output.push_str(&format!(
                    "FOR_RANGE slot={} start_c={} end_c={} step_c={} end_off={}\n",
                    var_slot, start_c, end_c, step_c, end_offset
                ));
                offset + 1
            }
            OpCode::ForRangeNext(back_offset) => {
                output.push_str(&format!("FOR_RANGE_NEXT back_off={}\n", back_offset));
                offset + 1
            }
            OpCode::PopForRange => {
                output.push_str("POP_FOR_RANGE\n");
                offset + 1
            }
            OpCode::CoerceForInIterable(slot) => {
                output.push_str(&format!("COERCE_FOR_IN_ITERABLE {}\n", slot));
                offset + 1
            }
            OpCode::ForIterableNext(slot) => {
                output.push_str(&format!("FOR_ITERABLE_NEXT {}\n", slot));
                offset + 1
            }
            OpCode::Call(arity) => {
                output.push_str(&format!("CALL {}\n", arity));
                offset + 1
            }
            OpCode::CallWithUnpack(arity) => {
                output.push_str(&format!("CALL_WITH_UNPACK {}\n", arity));
                offset + 1
            }
            OpCode::CallVariadic(packed) => {
                output.push_str(&format!("CALL_VARIADIC {}\n", packed));
                offset + 1
            }
            OpCode::Return => {
                output.push_str("RETURN\n");
                offset + 1
            }
            OpCode::Yield(st) => {
                output.push_str(&format!("YIELD {}\n", st));
                offset + 1
            }
            OpCode::YieldAwaitInput(st, slot) => {
                output.push_str(&format!("YIELD_AWAIT_INPUT {} slot={}\n", st, slot));
                offset + 1
            }
            OpCode::GeneratorDone => {
                output.push_str("GENERATOR_DONE\n");
                offset + 1
            }
            OpCode::GeneratorDoneWithFinal => {
                output.push_str("GENERATOR_DONE_WITH_FINAL\n");
                offset + 1
            }
            OpCode::MakeTuple(count) => {
                output.push_str(&format!("MAKE_TUPLE {}\n", count));
                offset + 1
            }
            OpCode::MakeObject(pair_count) => {
                output.push_str(&format!("MAKE_OBJECT {}\n", pair_count));
                offset + 1
            }
            OpCode::UnpackObject(slot) => {
                output.push_str(&format!("UNPACK_OBJECT slot={}\n", slot));
                offset + 1
            }
            OpCode::MakeObjectDynamic => {
                output.push_str("MAKE_OBJECT_DYNAMIC\n");
                offset + 1
            }
            OpCode::MakeSet(count) => {
                output.push_str(&format!("MAKE_SET {}\n", count));
                offset + 1
            }
            OpCode::MakeSetDynamic => {
                output.push_str("MAKE_SET_DYNAMIC\n");
                offset + 1
            }
            OpCode::MakeArray(count) => {
                output.push_str(&format!("MAKE_ARRAY {}\n", count));
                offset + 1
            }
            OpCode::MakeArrayDynamic => {
                output.push_str("MAKE_ARRAY_DYNAMIC\n");
                offset + 1
            }
            OpCode::GetArrayLength => {
                output.push_str("GET_ARRAY_LENGTH\n");
                offset + 1
            }
            OpCode::GetArrayElement => {
                output.push_str("GET_ARRAY_ELEMENT\n");
                offset + 1
            }
            OpCode::GetArraySlice => {
                output.push_str("GET_ARRAY_SLICE\n");
                offset + 1
            }
            OpCode::SetArrayElement => {
                output.push_str("SET_ARRAY_ELEMENT\n");
                offset + 1
            }
            OpCode::SetArraySlice => {
                output.push_str("SET_ARRAY_SLICE\n");
                offset + 1
            }
            OpCode::TableFilter => {
                output.push_str("TABLE_FILTER\n");
                offset + 1
            }
            OpCode::TableFilterPred(index) => {
                output.push_str(&format!("TABLE_FILTER_PRED {:4}\n", index));
                offset + 1
            }
            OpCode::Clone => {
                output.push_str("CLONE\n");
                offset + 1
            }
            OpCode::Pop => {
                output.push_str("POP\n");
                offset + 1
            }
            OpCode::Dup => {
                output.push_str("DUP\n");
                offset + 1
            }
            OpCode::FormatInterp(index) => {
                let fmt = &self.constants[*index];
                output.push_str(&format!(
                    "FORMAT_INTERP {:4} '{}'\n",
                    index,
                    fmt.to_string()
                ));
                offset + 1
            }
            OpCode::BeginTry(handler_index) => {
                output.push_str(&format!("BEGIN_TRY handler={}\n", handler_index));
                offset + 1
            }
            OpCode::EndTry => {
                output.push_str("END_TRY\n");
                offset + 1
            }
            OpCode::Catch(error_type) => {
                match error_type {
                    Some(et) => output.push_str(&format!("CATCH type={}\n", et)),
                    None => output.push_str("CATCH all\n"),
                }
                offset + 1
            }
            OpCode::EndCatch => {
                output.push_str("END_CATCH\n");
                offset + 1
            }
            OpCode::Throw(error_type) => {
                match error_type {
                    Some(et) => output.push_str(&format!("THROW type={}\n", et)),
                    None => output.push_str("THROW\n"),
                }
                offset + 1
            }
            OpCode::PopExceptionHandler => {
                output.push_str("POP_EXCEPTION_HANDLER\n");
                offset + 1
            }
            OpCode::Import(module_index) => {
                let module_name = &self.constants[*module_index];
                output.push_str(&format!(
                    "IMPORT {:4} '{}'\n",
                    module_index,
                    module_name.to_string()
                ));
                offset + 1
            }
            OpCode::ImportFrom(module_index, items_index) => {
                let module_name = &self.constants[*module_index];
                let items_array = &self.constants[*items_index];
                output.push_str(&format!(
                    "IMPORT_FROM {:4} '{}' items={}\n",
                    module_index,
                    module_name.to_string(),
                    items_array.to_string()
                ));
                offset + 1
            }
            OpCode::RegAdd(rd, r1, r2) => {
                output.push_str(&format!("REG_ADD {} {} {}\n", rd, r1, r2));
                offset + 1
            }
            OpCode::HeappopUnpack2(f_slot, n_slot) => {
                output.push_str(&format!("HEAPPOP_UNPACK2 f={} node={}\n", f_slot, n_slot));
                offset + 1
            }
            OpCode::HeappushFlat => {
                output.push_str("HEAPPUSH_FLAT\n");
                offset + 1
            }
            OpCode::DivmodUnpack2(q_slot, r_slot) => {
                output.push_str(&format!("DIVMOD_UNPACK2 q={} r={}\n", q_slot, r_slot));
                offset + 1
            }
            OpCode::ObjectGetIntegral => {
                output.push_str("OBJECT_GET_INTEGRAL\n");
                offset + 1
            }
            OpCode::HeappopFlat => {
                output.push_str("HEAPPOP_FLAT\n");
                offset + 1
            }
            OpCode::SetDiscardIntegral => {
                output.push_str("SET_DISCARD_INTEGRAL\n");
                offset + 1
            }
            OpCode::SetAddIntegral => {
                output.push_str("SET_ADD_INTEGRAL\n");
                offset + 1
            }
            OpCode::ObjectIndexIntegral => {
                output.push_str("OBJECT_INDEX_INTEGRAL\n");
                offset + 1
            }
            OpCode::ObjectClear => {
                output.push_str("OBJECT_CLEAR\n");
                offset + 1
            }
            OpCode::ObjectSetIntegral => {
                output.push_str("OBJECT_SET_INTEGRAL\n");
                offset + 1
            }
            OpCode::InIntegral => {
                output.push_str("IN_INTEGRAL\n");
                offset + 1
            }
            OpCode::NotInIntegral => {
                output.push_str("NOT_IN_INTEGRAL\n");
                offset + 1
            }
            OpCode::AbsI32 => {
                output.push_str("ABS_I32\n");
                offset + 1
            }
            OpCode::InGridBounds => {
                output.push_str("IN_GRID_BOUNDS\n");
                offset + 1
            }
            OpCode::InGridBoundsOut => {
                output.push_str("IN_GRID_BOUNDS_OUT\n");
                offset + 1
            }
            OpCode::FScoreStaleCheck => {
                output.push_str("FSCORE_STALE_CHECK\n");
                offset + 1
            }
            OpCode::DictGetIntegralLt => {
                output.push_str("DICT_GET_INTEGRAL_LT\n");
                offset + 1
            }
            OpCode::DictIndexIntegralAddImm(n) => {
                output.push_str(&format!("DICT_INDEX_INTEGRAL_ADD_IMM {n}\n"));
                offset + 1
            }
            OpCode::GridGetI32(a, b) => {
                output.push_str(&format!("GRID_GET_I32 buf={} idx={}\n", a, b));
                offset + 1
            }
            OpCode::GridSetI32(a, b, c) => {
                output.push_str(&format!("GRID_SET_I32 buf={} idx={} val={}\n", a, b, c));
                offset + 1
            }
            OpCode::GridGetU8(a, b) => {
                output.push_str(&format!("GRID_GET_U8 buf={} idx={}\n", a, b));
                offset + 1
            }
            OpCode::GridSetU8(a, b, c) => {
                output.push_str(&format!("GRID_SET_U8 buf={} idx={} val={}\n", a, b, c));
                offset + 1
            }
            OpCode::GridTestBlocked(a, b) => {
                output.push_str(&format!("GRID_TEST_BLOCKED bitmap={} idx={}\n", a, b));
                offset + 1
            }
            OpCode::GridHeapPush(h, n, f) => {
                output.push_str(&format!(
                    "GRID_HEAP_PUSH heap={} node={} f_buf={}\n",
                    h, n, f
                ));
                offset + 1
            }
            OpCode::GridHeapPopUnpack2(f, n, h) => {
                output.push_str(&format!(
                    "GRID_HEAP_POP_UNPACK2 f={} node={} heap={}\n",
                    f, n, h
                ));
                offset + 1
            }
            OpCode::GridHeapLen(h) => {
                output.push_str(&format!("GRID_HEAP_LEN heap={}\n", h));
                offset + 1
            }
            OpCode::InvokeSpecialInit(this_slot, param_count) => {
                output.push_str(&format!(
                    "INVOKE_SPECIAL_INIT this={} params={}\n",
                    this_slot, param_count
                ));
                offset + 1
            }
        }
    }
}

/// Peephole run on finished chunks (after jump layout is final): mark `LoadLocal(a); LoadLocal(b)`
/// by replacing the first instruction with [`OpCode::LoadLocalPair`]. Nothing is removed, so
/// code length and all jump offsets stay valid.
pub fn fuse_superinstructions(chunk: &mut Chunk) {
    let code = &mut chunk.code;
    for i in 0..code.len().saturating_sub(1) {
        if let (OpCode::LoadLocal(a), OpCode::LoadLocal(b)) = (&code[i], &code[i + 1]) {
            // Only fuse when the pair is not already the tail of an overlapping pair: the
            // executor skips the second instruction of a fused pair, so `LoadLocal(a); LoadLocal(b);
            // LoadLocal(c)` fused twice would execute `c` alone and corrupt the stack.
            let prev_is_pair = i > 0 && matches!(code[i - 1], OpCode::LoadLocalPair(_, _));
            if !prev_is_pair {
                code[i] = OpCode::LoadLocalPair(*a, *b);
            }
        }
    }
}
