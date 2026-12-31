// Виртуальная машина

use crate::abi::NativeAbiFn;
use crate::bytecode::Chunk;
use crate::common::{
    error::LangError,
    table::Table,
    value::Value,
    value_store::{ValueCell, ValueId, ValueStore, NULL_VALUE_ID},
    TaggedValue,
};
use crate::debug_println;
use crate::vm::calls;
use crate::vm::exceptions::ExceptionHandler;
use crate::vm::executor;
use crate::vm::frame::CallFrame;
use crate::vm::global_slot::{self, GlobalSlot};
use crate::vm::globals;
use crate::vm::heavy_store::HeavyStore;
use crate::vm::host::HostEntry;
use crate::vm::module_cache::CachedModule;
use crate::vm::module_object::ModuleObject;
use crate::vm::native_loader::{PluginHookNames, ResolvedNativeParamMeta, ResolvedOpaqueType};
use crate::vm::permission_policy::PermissionPolicy;
use crate::vm::store_convert::load_value;
use crate::vm::store_convert::tagged_to_value_id;
use crate::vm::types::{ExplicitPrimaryKey, ExplicitRelation, ModuleInfo, VMStatus};
use libloading::Library;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

pub(crate) use crate::vm::execution_context::{
    current_vm_ptr, VmExecutionContext, VM_CALL_CONTEXT,
};

/// Returns `true` when the Cargo build feature `feature` (lowercase, `-`
/// preserved, e.g. `archive-rar`) is enabled for the current build.
///
/// Cargo exposes enabled features to build scripts and proc-macros via
/// `CARGO_FEATURE_<UPPER_SNAKE>` environment variables; the lookup below maps a
/// feature name to that variable. Because runtime binaries do not embed
/// `CARGO_FEATURE_*` variables, this is only consulted for modules declared in
/// [`crate::vm::modules::FEATURE_GATED_MODULES`] (empty today). When a module
/// is added there, the gating should also be reflected with a compile-time
/// `cfg(feature = "...")` in the registration table.
pub(crate) fn cfg_feature_enabled(feature: &str) -> bool {
    let key = format!("CARGO_FEATURE_{}", feature.to_uppercase().replace('-', "_"));
    std::env::var_os(&key).is_some()
}

/// Legacy function pointer type for native functions. Host layer uses HostEntry (Builtin/Extended).
pub type NativeFn = fn(&[Value]) -> Value;

/// Restores VM's current_argv_value_id on drop so nested run() (e.g. from natives) does not leave it cleared.
/// Used by vm::run::execute_run.
pub(crate) struct RestoreArgvIdGuard(pub(crate) *mut Vm, pub(crate) Option<ValueId>);
impl Drop for RestoreArgvIdGuard {
    fn drop(&mut self) {
        unsafe {
            (*self.0).set_current_argv_value_id(self.1);
        }
    }
}

/// Restores [`VM_CALL_CONTEXT`] after [`Vm::step`] (so `operations::try_plugin_opaque_binop` and natives see the VM).
struct StepVmCallContextGuard {
    previous: Option<VmExecutionContext>,
}

impl Drop for StepVmCallContextGuard {
    fn drop(&mut self) {
        VM_CALL_CONTEXT.with(|ctx| {
            ctx.replace(self.previous);
        });
    }
}

/// Number of builtin global slots (0..BUILTIN_END). Indices >= this are module globals.
const BUILTIN_END: usize = crate::vm::globals::BUILTIN_GLOBAL_COUNT;

pub struct Vm {
    /// Stack of TaggedValues (immediates + heap refs; no store lookup for numbers in hot path)
    stack: Vec<TaggedValue>,
    /// Logical stack top (watermark); slots in `stack[stack_sp..]` are dead until truncate.
    pub(crate) stack_sp: usize,
    frames: Vec<CallFrame>,
    /// Builtin globals (indices 0..BUILTIN_END). Shared by all modules.
    builtins: Vec<GlobalSlot>,
    /// Module globals (indices >= BUILTIN_END). Used when no per-module isolation (legacy) or for __main__ before we switch fully.
    globals: Vec<GlobalSlot>,
    functions: Vec<crate::bytecode::Function>,
    natives: Vec<HostEntry>,
    exception_handlers: Vec<ExceptionHandler>,
    error_type_table: Vec<String>,
    global_names: std::collections::BTreeMap<usize, String>,
    explicit_global_names: std::collections::BTreeMap<usize, String>,
    explicit_relations: Vec<ExplicitRelation>,
    explicit_primary_keys: Vec<ExplicitPrimaryKey>,
    loaded_modules: std::collections::HashSet<String>,
    abi_natives: Vec<NativeAbiFn>,
    /// Parallel to [`Self::abi_natives`]: UTF-8 export name for each ABI native (for `isinstance(x, ctor)` vs plugin `opaque_type_name`).
    abi_native_export_names: Vec<String>,
    /// Merged from ABI 1.5+ root descriptors: full export name -> param metadata.
    abi_export_param_meta: HashMap<String, ResolvedNativeParamMeta>,
    loaded_native_libraries: Vec<Library>,
    base_path: Option<PathBuf>,
    /// Root directory of the project (entry script dir). Never overwritten; used for absolute imports.
    project_root: Option<PathBuf>,
    /// Set when a native module exports `native_plugin_call` **without** declaring
    /// `opaque_types`: legacy single-slot dispatch (used by `ml`).
    pub(crate) plugin_call_native: Option<usize>,
    /// Per-tag `native_plugin_call` for modules that declare `opaque_types` (ABI 1.5+).
    ///
    /// Several modules can own different [`Value::PluginOpaque`] tags at once; tag
    /// routing takes precedence over [`Self::plugin_call_native`].
    pub(crate) plugin_opaque_calls: std::collections::HashMap<u8, usize>,
    /// Per-tag `typeof` / `isinstance` names declared by `opaque_types`.
    pub(crate) plugin_opaque_type_names: std::collections::HashMap<u8, String>,
    /// Native indices of module `cleanup` hooks, called on run teardown.
    pub(crate) plugin_cleanup_hooks: Vec<usize>,
    /// Set when native plugin exports `opaque_type_name` for `typeof()` on `PluginOpaque`.
    pub(crate) plugin_typeof_opaque: Option<usize>,
    /// `ml.opaque_display` — короткая строка для `print` на `PluginOpaque` (например `<tensor tag=0 id=4>`).
    pub(crate) plugin_opaque_display: Option<usize>,
    /// `ml.dataset_len` native index (for `for x in dataset` / `len(dataset)` when dataset is `PluginOpaque`).
    pub(crate) plugin_dataset_len_native: Option<usize>,
    /// `ml.opaque_binop` — binary `+ - * @` on two `PluginOpaque` values (libml dispatches by op string).
    pub(crate) plugin_opaque_binop: Option<usize>,
    plot_context: Option<crate::plot::PlotContext>,
    value_store: ValueStore,
    /// Heavy values (Table, etc.) indexed by ValueCell::Heavy(usize)
    heavy_store: HeavyStore,
    /// Reusable buffer for native call arguments (avoids allocating Vec on every CallNative).
    native_args_buffer: Vec<Value>,
    /// Reusable buffer for native arg ValueIds (avoids Vec::with_capacity on every CallNative).
    reusable_native_arg_ids: Vec<ValueId>,
    /// Reusable buffer for db engine method popped values (avoids Vec::new on every db native call).
    reusable_all_popped: Vec<Value>,
    /// Pending relations from relate() native (VM-owned; natives push here when VM_CALL_CONTEXT is set).
    pub(crate) pending_relations: Vec<(Rc<RefCell<Table>>, String, Rc<RefCell<Table>>, String)>,
    /// Pending primary keys from primary_key() native (VM-owned).
    pub(crate) pending_primary_keys: Vec<(Rc<RefCell<Table>>, String)>,
    /// Runtime module cache: canonical path -> compiled (chunk + functions). Shared with child VMs so modules are singletons.
    module_cache: Rc<RefCell<HashMap<PathBuf, CachedModule>>>,
    /// Cache of loaded modules by canonical name (e.g. "core.config") or path. Each module has its own namespace.
    modules: RefCell<HashMap<String, Rc<RefCell<ModuleObject>>>>,
    /// `.dc` modules of this run (see [`crate::vm::program_modules`]). Entry 0 is the main script.
    /// The table of `current_module` is checked out into `globals` / `global_names` /
    /// `explicit_global_names` / `loaded_modules`; the others stay in their entries.
    pub(crate) program_modules: Vec<crate::vm::program_modules::ProgramModule>,
    /// Canonical module path -> index in `program_modules` (each module runs once per VM).
    pub(crate) module_by_path: HashMap<PathBuf, u32>,
    /// Program module whose global table is checked out (module of the executing frame).
    pub(crate) current_module: u32,
    /// Namespace object id (bound by `import m`) -> program module id.
    pub(crate) namespace_objects: HashMap<ValueId, u32>,
    /// When set (e.g. from run_with_vm_internal_with_args), update_chunk_indices_from_names will always map "argv" to this slot,
    /// so ImportFrom re-patch does not remap LoadGlobal(argv) to load_settings (slot 79) after merge.
    argv_slot_index: Option<usize>,
    /// Indices that meant "argv" in the main chunk before patching; LoadGlobal(any of these) should load script argv.
    argv_old_indices: Option<Vec<usize>>,
    /// During run(), when argv_patch is set, this holds the canonical argv value id so LoadGlobal(argv_slot) always loads it
    /// even if the slot was overwritten by ImportFrom or merge.
    current_argv_value_id: Option<ValueId>,
    /// Registry of merged modules: module_uid -> ModuleInfo. Resolves ModuleFunction { module_uid, local_index } -> functions[offset + local_index].
    module_registry: RefCell<HashMap<u64, ModuleInfo>>,
    /// Runtime registry of modules actually registered in this VM (introspection source of truth).
    registered_modules: crate::vm::module_registry::ModuleRegistry,
    /// True for the script VM; false for child VMs. Child VMs have wrong registry for shared modules, so we must not remap there.
    is_root: bool,
    /// Policy for the built-in `system` module (`fs`, `process.exec`, `set_env`).
    permission_policy: PermissionPolicy,
    /// Parse-time operator table snapshot (for `debug.operators()`); set by hosts that preload [`crate::vm::operator_registry::OperatorRegistry`].
    pub(crate) operator_registry_snapshot:
        Option<Arc<crate::vm::operator_registry::OperatorRegistry>>,
    /// Перед шагом VM: потребляет [`OpCode::YieldAwaitInput`].
    pub(crate) pending_generator_send: Option<crate::vm::types::PendingGeneratorSend>,
    /// RHS последнего `YieldAwaitInput` (пока слот не заполнен). Нужен при повторном входе в opcode: стек уже пуст.
    pub(crate) yield_await_resume_value: Option<Value>,
    /// Перед `Explicit`: RHS yield-await — возвращается из `send()`, сам следующий `Yield` идёт в `pending_deferred_yield`.
    pub(crate) pending_send_rhs_return: Option<Value>,
    /// Set by CallVariadic for a constructor whose arguments it already bound (`*args` packed):
    /// the closure call must not pack them again. Consumed by the next closure call.
    pub(crate) prebound_call_args: bool,
    /// CPU/GPU compute runtime (`system.process` device selection and numeric kernels).
    compute: crate::compute::runtime::ComputeRuntime,
    /// Web framework registry (`net.api` / `net.schema`), preserved across stateless resets.
    pub(crate) web_registry: RefCell<crate::vm::web_registry::WebRegistry>,
    /// Stable id used as key for the thread-local VM-bound task payload store.
    pub(crate) task_vm_id: u64,
}

/// Preallocated capacities for hot-path Vecs to reduce resize in loop-heavy runs.
const DEFAULT_STACK_CAPACITY: usize = 4096;
const DEFAULT_FRAMES_CAPACITY: usize = 64;
const DEFAULT_GLOBALS_CAPACITY: usize = 256;
const DEFAULT_NATIVE_BUF_CAPACITY: usize = 32;

// Runtime state is set via thread_locals (VM_CALL_CONTEXT, relations, etc.) and RunContext (base_path, file_import) at run().

/// Run a closure with the current VM's value_store and heavy_store. Call only from native code (VM_CALL_CONTEXT must be set).
pub fn with_current_stores<R, F>(f: F) -> R
where
    F: FnOnce(&ValueStore, &HeavyStore) -> R,
{
    VM_CALL_CONTEXT.with(|ctx| {
        let ptr = ctx
            .get()
            .expect("with_current_stores: VM context not set")
            .vm;
        unsafe { (*ptr).with_stores(f) }
    })
}

impl Vm {
    /// Run a closure with references to value_store and heavy_store. Used by with_current_stores.
    pub(crate) fn with_stores<R, F>(&self, f: F) -> R
    where
        F: FnOnce(&ValueStore, &HeavyStore) -> R,
    {
        f(&self.value_store, &self.heavy_store)
    }

    pub fn new() -> Self {
        let mut vm = Self {
            stack: Vec::with_capacity(DEFAULT_STACK_CAPACITY),
            stack_sp: 0,
            frames: Vec::with_capacity(DEFAULT_FRAMES_CAPACITY),
            builtins: Vec::with_capacity(BUILTIN_END),
            globals: Vec::with_capacity(DEFAULT_GLOBALS_CAPACITY),
            functions: Vec::new(),
            natives: Vec::new(),
            exception_handlers: Vec::new(),
            error_type_table: Vec::new(),
            global_names: std::collections::BTreeMap::new(),
            explicit_global_names: std::collections::BTreeMap::new(),
            explicit_relations: Vec::new(),
            explicit_primary_keys: Vec::new(),
            loaded_modules: std::collections::HashSet::new(),
            abi_natives: Vec::new(),
            abi_native_export_names: Vec::new(),
            abi_export_param_meta: HashMap::new(),
            loaded_native_libraries: Vec::new(),
            base_path: None,
            project_root: None,
            plugin_call_native: None,
            plugin_opaque_calls: std::collections::HashMap::new(),
            plugin_opaque_type_names: std::collections::HashMap::new(),
            plugin_cleanup_hooks: Vec::new(),
            plugin_typeof_opaque: None,
            plugin_opaque_display: None,
            plugin_dataset_len_native: None,
            plugin_opaque_binop: None,
            plot_context: Some(crate::plot::PlotContext::new()),
            value_store: ValueStore::new(),
            heavy_store: HeavyStore::new(),
            native_args_buffer: Vec::with_capacity(DEFAULT_NATIVE_BUF_CAPACITY),
            reusable_native_arg_ids: Vec::with_capacity(DEFAULT_NATIVE_BUF_CAPACITY),
            reusable_all_popped: Vec::with_capacity(DEFAULT_NATIVE_BUF_CAPACITY),
            pending_relations: Vec::new(),
            pending_primary_keys: Vec::new(),
            module_cache: Rc::new(RefCell::new(HashMap::new())),
            modules: RefCell::new(HashMap::new()),
            program_modules: vec![crate::vm::program_modules::ProgramModule::main()],
            module_by_path: HashMap::new(),
            current_module: 0,
            namespace_objects: HashMap::new(),
            argv_slot_index: None,
            argv_old_indices: None,
            current_argv_value_id: None,
            module_registry: RefCell::new(HashMap::new()),
            registered_modules: crate::vm::module_registry::ModuleRegistry::new(),
            is_root: true,
            permission_policy: PermissionPolicy::default(),
            operator_registry_snapshot: None,
            pending_generator_send: None,
            yield_await_resume_value: None,
            pending_send_rhs_return: None,
            prebound_call_args: false,
            compute: crate::compute::runtime::ComputeRuntime::new(),
            web_registry: RefCell::new(crate::vm::web_registry::WebRegistry::new()),
            task_vm_id: crate::infra::task_manager::vm_bridge::next_vm_id(),
        };
        vm.register_natives();
        vm
    }

    pub fn compute(&self) -> &crate::compute::runtime::ComputeRuntime {
        &self.compute
    }

    pub fn compute_mut(&mut self) -> &mut crate::compute::runtime::ComputeRuntime {
        &mut self.compute
    }

    /// Creates a child VM that shares module_cache
    pub fn set_operator_registry_snapshot(
        &mut self,
        snapshot: Option<Arc<crate::vm::operator_registry::OperatorRegistry>>,
    ) {
        self.operator_registry_snapshot = snapshot;
    }

    /// Set base path for resolving relative paths (e.g. in settings_env). Used at start of run() to set thread-local.
    pub fn set_base_path(&mut self, path: Option<PathBuf>) {
        self.base_path = path;
    }

    /// Base path for resolving relative paths (imports, load_env). Used by executor when thread-local may not be set.
    pub fn get_base_path(&self) -> Option<PathBuf> {
        self.base_path.clone()
    }

    /// Set project root for absolute imports. Set once at entry; never overwritten when loading nested modules.
    pub fn set_project_root(&mut self, path: Option<PathBuf>) {
        self.project_root = path;
    }

    /// Project root for absolute imports (e.g. from core.config). Used by module resolver.
    pub fn get_project_root(&self) -> Option<PathBuf> {
        self.project_root.clone()
    }

    /// Policy for `system.fs` / `system.process` / `system.env.set_env`.
    pub fn permission_policy(&self) -> PermissionPolicy {
        self.permission_policy
    }

    pub fn set_permission_policy(&mut self, p: PermissionPolicy) {
        self.permission_policy = p;
    }

    /// Whether a capability string (e.g. `"fs.read"`) is allowed under the current policy.
    pub fn can_system_permission(&self, perm: &str) -> bool {
        crate::vm::permission_policy::is_permission_allowed(self.permission_policy, perm)
    }

    /// Sorted list of module names loaded this run (`import` / built-ins).
    pub fn get_loaded_module_names(&self) -> Vec<String> {
        let mut v: Vec<String> = self.loaded_modules.iter().cloned().collect();
        v.sort();
        v
    }

    /// Snapshot of the runtime module registry (modules actually registered in
    /// this VM, sorted by name).
    pub fn registered_modules(&self) -> Vec<crate::vm::module_registry::ModuleMetadata> {
        self.registered_modules.snapshot()
    }

    /// Metadata of one registered module, if it was actually registered.
    pub fn registered_module(
        &self,
        name: &str,
    ) -> Option<crate::vm::module_registry::ModuleMetadata> {
        self.registered_modules.get(name).cloned()
    }

    /// Immutable view of the runtime module registry.
    pub fn module_registry(&self) -> &crate::vm::module_registry::ModuleRegistry {
        &self.registered_modules
    }

    /// Record metadata for a module that was successfully registered at runtime.
    /// Duplicate registrations are ignored (first one wins).
    pub(crate) fn record_registered_module(
        &mut self,
        meta: crate::vm::module_registry::ModuleMetadata,
    ) {
        let _ = self.registered_modules.register(meta);
    }

    /// Record built-in module metadata if it is not registered yet.
    pub(crate) fn record_builtin_module(&mut self, name: &str) {
        if self.registered_modules.contains(name) {
            return;
        }
        if let Some(meta) = crate::vm::modules::builtin_module_metadata(name) {
            let _ = self.registered_modules.register(meta);
        }
    }

    /// Record a native / external module loaded through `try_load_native_module`.
    pub(crate) fn record_native_module(
        &mut self,
        name: &str,
        exports: &std::collections::HashMap<String, Value>,
        sidecar: &crate::vm::native_loader::AbiModuleLoadSidecar,
        source: crate::vm::module_registry::ModuleSource,
    ) {
        let meta =
            crate::vm::module_registry::native_module_metadata(name, exports, sidecar, source);
        self.registered_modules.upsert(meta);
    }

    /// Try to load a native module (`<name>.dcmodule`, DPM package, `--lib`
    /// override, executable directory, …) and register it in the runtime module
    /// registry so introspection commands can discover it.
    ///
    /// Returns `false` when no native library for `name` is available or the
    /// library cannot be loaded; optional native modules (like `dataweb`) are
    /// skipped quietly.
    /// Public so the CLI binary (`main.rs`, a separate crate) can probe native
    /// modules during introspection; it is additive and returns `false` when
    /// the library is absent.
    pub fn try_register_native_module(&mut self, name: &str) -> bool {
        if self.registered_modules.contains(name) {
            return true;
        }
        let loaded = crate::vm::native_loader::try_load_native_module(
            name,
            self.base_path.as_deref(),
            self.natives.len(),
            &mut self.abi_natives,
            &mut self.loaded_native_libraries,
            Some(&mut self.abi_native_export_names),
        );
        let (module_object, mut sidecar) = match loaded {
            Ok(v) => v,
            Err(_) => return false,
        };
        // Defensive: a descriptor loaded under a candidate name may declare a
        // different module name (e.g. a `.dcmodule` archive). Never record the
        // same module twice and never collide with an already-registered name.
        let registered_name = sidecar
            .declared_name
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(name)
            .to_string();
        if self.registered_modules.contains(&registered_name) {
            return true;
        }
        self.register_plugin_native_indices_from_module(
            &registered_name,
            &module_object,
            sidecar.plugin_hooks.as_ref(),
            &sidecar.opaque_types,
        );
        self.merge_abi_export_param_meta(std::mem::take(&mut sidecar.export_param_meta));
        self.record_native_module(
            &registered_name,
            &module_object,
            &sidecar,
            crate::vm::module_registry::ModuleSource::Native,
        );
        // `.dcmodule` manifest fallback: when the native descriptor carries no
        // ABI 1.17 `description`/`category`, use the optional manifest fields.
        if let Some((desc, cat)) = self.dcmodule_manifest_metadata(name) {
            self.registered_modules.fill_missing_metadata(
                &registered_name,
                desc.as_deref(),
                cat.as_deref(),
            );
        }
        self.loaded_modules.insert(registered_name);
        true
    }

    /// Optional `description`/`category` from a `name.dcmodule` archive manifest.
    fn dcmodule_manifest_metadata(&self, name: &str) -> Option<(Option<String>, Option<String>)> {
        let mut candidates: Vec<PathBuf> = Vec::new();
        if let Some(p) = self.base_path.as_deref() {
            candidates.push(p.join(format!("{}.dcmodule", name)));
        }
        for pkg_root in crate::vm::file_import::get_dpm_package_paths() {
            candidates.push(crate::dpm::path_in_packages_directory(&pkg_root, name));
        }
        candidates.push(
            std::env::current_dir()
                .unwrap_or_default()
                .join(format!("{}.dcmodule", name)),
        );
        for zip_path in candidates {
            if !zip_path.is_file() {
                continue;
            }
            let Ok(bytes) = std::fs::read(&zip_path) else {
                continue;
            };
            let Ok(manifest) = crate::dcmodule::manifest_from_zip_bytes(&bytes) else {
                continue;
            };
            return Some((manifest.description, manifest.category));
        }
        None
    }

    /// Whether the main table has loaded `name`, even while a program module's
    /// table is active. Used to prebind optional external modules (`web`) into
    /// `.dc` module tables.
    pub(crate) fn main_table_loaded_module(&self, name: &str) -> bool {
        if self.current_module == 0 {
            self.loaded_modules.contains(name)
        } else {
            self.program_modules[0].table.loaded_modules.contains(name)
        }
    }

    /// Set the slot index used for argv so update_chunk_indices_from_names (e.g. after ImportFrom) always maps "argv" to this slot.
    pub fn set_argv_slot_index(&mut self, slot: Option<usize>) {
        self.argv_slot_index = slot;
    }

    /// Get the argv slot index if set.
    pub fn get_argv_slot_index(&self) -> Option<usize> {
        // The argv slot index belongs to the main script's global table.
        if self.current_module != 0 {
            return None;
        }
        self.argv_slot_index
    }

    /// Set the bytecode indices that meant "argv" in the main chunk (so LoadGlobal(any) is treated as argv).
    pub(crate) fn set_argv_old_indices(&mut self, indices: Option<Vec<usize>>) {
        self.argv_old_indices = indices;
    }

    /// Get the bytecode indices that mean "argv" for this run.
    pub(crate) fn get_argv_old_indices(&self) -> Option<&[usize]> {
        if self.current_module != 0 {
            return None;
        }
        self.argv_old_indices.as_deref()
    }

    /// Check out the global table of program module `to` (see `program_modules`). O(1): swaps vectors.
    pub(crate) fn switch_module_table(&mut self, to: u32) {
        if to == self.current_module || to as usize >= self.program_modules.len() {
            return;
        }
        let cur = self.current_module as usize;
        {
            let t = &mut self.program_modules[cur].table;
            std::mem::swap(&mut self.globals, &mut t.globals);
            std::mem::swap(&mut self.global_names, &mut t.global_names);
            std::mem::swap(
                &mut self.explicit_global_names,
                &mut t.explicit_global_names,
            );
            std::mem::swap(&mut self.loaded_modules, &mut t.loaded_modules);
        }
        {
            let t = &mut self.program_modules[to as usize].table;
            std::mem::swap(&mut self.globals, &mut t.globals);
            std::mem::swap(&mut self.global_names, &mut t.global_names);
            std::mem::swap(
                &mut self.explicit_global_names,
                &mut t.explicit_global_names,
            );
            std::mem::swap(&mut self.loaded_modules, &mut t.loaded_modules);
        }
        self.current_module = to;
    }

    /// Make the checked-out table match the executing frame (after a nested run loop returns).
    pub(crate) fn sync_module_table(&mut self) {
        let m = self
            .frames
            .last()
            .map(|f| f.function.module_id)
            .unwrap_or(0);
        if m != self.current_module {
            self.switch_module_table(m);
        }
    }

    /// Set the canonical argv value id for this run so LoadGlobal(argv_slot) always loads it.
    pub(crate) fn set_current_argv_value_id(&mut self, id: Option<ValueId>) {
        self.current_argv_value_id = id;
    }

    /// Get the current run's argv value id if set.
    pub(crate) fn get_current_argv_value_id(&self) -> Option<ValueId> {
        self.current_argv_value_id
    }

    // --- Run orchestration helpers (used by vm::run::execute_run) ---
    pub(crate) fn get_base_path_mut_ptr(&mut self) -> *mut Option<PathBuf> {
        &mut self.base_path as *mut _
    }
    /// Called when a native module is loaded; wires callable opaque handles.
    ///
    /// Modules that declare `opaque_types` (ABI 1.5+) are routed **per tag**, so a
    /// second module can own page/element handles without replacing `ml`. Modules
    /// without declarations keep the historical single-slot hooks.
    pub(crate) fn register_plugin_native_indices_from_module(
        &mut self,
        _module_name: &str,
        module_object: &std::collections::HashMap<String, Value>,
        hook_names: Option<&PluginHookNames>,
        opaque_types: &[ResolvedOpaqueType],
    ) {
        let call_export = hook_names
            .and_then(|h| h.native_plugin_call.as_deref())
            .unwrap_or("native_plugin_call");
        if let Some(Value::NativeFunction(i)) = module_object.get(call_export) {
            if opaque_types.is_empty() {
                self.plugin_call_native = Some(*i);
            } else {
                for declared in opaque_types {
                    self.plugin_opaque_calls.insert(declared.tag, *i);
                }
            }
        }
        for declared in opaque_types {
            self.plugin_opaque_type_names
                .insert(declared.tag, declared.type_name.clone());
        }
        // Teardown hooks are independent of opaque-type ownership and may be
        // provided by several modules at once.
        if let Some(Value::NativeFunction(i)) = module_object.get(
            hook_names
                .and_then(|h| h.cleanup.as_deref())
                .unwrap_or("cleanup"),
        ) {
            if !self.plugin_cleanup_hooks.contains(i) {
                self.plugin_cleanup_hooks.push(*i);
            }
        }
        // Legacy hooks stay single-slot and are only taken from modules that do
        // not declare opaque types. Otherwise a later module would steal
        // `typeof(tensor)` / `len(dataset)` from `ml`.
        if !opaque_types.is_empty() {
            return;
        }
        if let Some(Value::NativeFunction(i)) = module_object.get(
            hook_names
                .and_then(|h| h.opaque_type_name.as_deref())
                .unwrap_or("opaque_type_name"),
        ) {
            self.plugin_typeof_opaque = Some(*i);
        }
        if let Some(Value::NativeFunction(i)) = module_object.get(
            hook_names
                .and_then(|h| h.opaque_display.as_deref())
                .unwrap_or("opaque_display"),
        ) {
            self.plugin_opaque_display = Some(*i);
        }
        if let Some(Value::NativeFunction(i)) = module_object.get(
            hook_names
                .and_then(|h| h.dataset_len.as_deref())
                .unwrap_or("dataset_len"),
        ) {
            self.plugin_dataset_len_native = Some(*i);
        }
        if let Some(Value::NativeFunction(i)) = module_object.get(
            hook_names
                .and_then(|h| h.opaque_binop.as_deref())
                .unwrap_or("opaque_binop"),
        ) {
            self.plugin_opaque_binop = Some(*i);
        }
    }

    pub(crate) fn merge_abi_export_param_meta(
        &mut self,
        meta: std::collections::HashMap<String, ResolvedNativeParamMeta>,
    ) {
        self.abi_export_param_meta.extend(meta);
    }

    /// `native_plugin_call` index that owns `tag`, falling back to the legacy
    /// single-slot hook for modules that do not declare `opaque_types`.
    pub(crate) fn plugin_call_native_for_tag(&self, tag: u8) -> Option<usize> {
        self.plugin_opaque_calls
            .get(&tag)
            .copied()
            .or(self.plugin_call_native)
    }

    /// Declared `typeof` / `isinstance` name for a `PluginOpaque` tag.
    pub(crate) fn plugin_opaque_type_name(&self, tag: u8) -> Option<&str> {
        self.plugin_opaque_type_names
            .get(&tag)
            .map(|name| name.as_str())
    }

    /// Call every registered module teardown hook (idempotent for well-behaved modules).
    ///
    /// Runs on the thread that owns the VM, so module thread-local state is valid.
    pub(crate) fn run_native_cleanup_hooks(&mut self) {
        // Keep the hooks: a VM can be reused for another run, and the module
        // contract says repeated cleanup must be safe.
        let hooks = self.plugin_cleanup_hooks.clone();
        if hooks.is_empty() {
            return;
        }
        let builtin_count = self.builtin_natives_count();
        for idx in hooks {
            let Some(offset) = idx.checked_sub(builtin_count) else {
                continue;
            };
            let Some(func) = self.get_abi_natives().get(offset).copied() else {
                continue;
            };
            crate::vm::native_loader::clear_last_abi_error();
            let _ = crate::vm::native_loader::call_abi_native(
                func,
                &[],
                Some((&mut self.value_store, &mut self.heavy_store)),
            );
        }
    }

    pub(crate) fn take_plot_context(&mut self) -> Option<crate::plot::PlotContext> {
        self.plot_context.take()
    }
    pub(crate) fn get_plot_context_mut_ptr(&mut self) -> *mut Option<crate::plot::PlotContext> {
        &mut self.plot_context as *mut _
    }
    pub(crate) fn merge_global_names_from_chunk(&mut self, chunk: &crate::bytecode::Chunk) {
        globals::merge_global_names(
            &mut self.global_names,
            &mut self.explicit_global_names,
            &chunk.global_names,
            &chunk.explicit_global_names,
        );
    }
    /// Before running a script chunk: globals it assigns but has not assigned yet read as
    /// "used before assignment" (see [`crate::vm::global_slot::mark_unassigned_globals`]).
    pub(crate) fn mark_unassigned_globals(&mut self, chunk: &Chunk) {
        let functions = self
            .functions
            .iter()
            .filter(|f| f.module_id == 0)
            .map(|f| &f.chunk);
        crate::vm::global_slot::mark_unassigned_globals(
            &mut self.globals,
            &self.global_names,
            std::iter::once(chunk).chain(functions),
        );
    }

    pub(crate) fn global_names_contains(&self, name: &str) -> bool {
        self.global_names.values().any(|n| n == name)
    }
    pub(crate) fn ensure_global_slot(&mut self, name: &str) {
        let idx = self.globals.len();
        self.globals.push(global_slot::default_global_slot());
        self.global_names.insert(idx, name.to_string());
    }
    pub(crate) fn ensure_globals_len(&mut self, len: usize) {
        if self.globals.len() < len {
            self.globals.resize(len, global_slot::default_global_slot());
        }
    }
    pub(crate) fn set_global_slot(&mut self, index: usize, slot: GlobalSlot) {
        self.ensure_globals_len(index + 1);
        self.globals[index] = slot;
    }
    pub(crate) fn push_frame(&mut self, frame: CallFrame) {
        self.frames.push(frame);
    }

    pub(crate) fn frame_len(&self) -> usize {
        self.frames.len()
    }

    /// Снять фреймы выше `len` (после шага генератора не должно оставаться лишнего фрейма stream fn).
    pub(crate) fn truncate_frames_to(&mut self, len: usize) {
        if self.frames.len() > len {
            self.frames.truncate(len);
        }
    }

    /// Recycle heap-pair ids from dead stack slots (`deferred_stack_gc` feature only).
    pub(crate) fn sweep_dead_stack(&mut self, stack: &[TaggedValue], old_sp: usize, new_sp: usize) {
        crate::vm::memory::sweep_before_truncate(
            stack,
            old_sp,
            new_sp,
            &self.frames,
            &mut self.value_store,
        );
    }

    /// Clear stack storage and watermark before a new script run.
    pub(crate) fn reset_execution_stack(&mut self) {
        self.stack.clear();
        self.stack_sp = 0;
        self.frames.clear();
        self.exception_handlers.clear();
    }

    pub(crate) fn stack_len(&self) -> usize {
        self.stack_sp
    }

    /// Снять верхний фрейм после yield в stream fn (состояние копируется в [`GeneratorState`]).
    pub(crate) fn pop_last_frame_for_generator(&mut self) -> Option<CallFrame> {
        self.frames.pop()
    }

    pub(crate) fn stack_is_empty(&self) -> bool {
        self.stack_sp == 0
    }
    pub(crate) fn stack_pop(&mut self) -> Option<TaggedValue> {
        if self.stack_sp == 0 {
            return None;
        }
        self.stack_sp -= 1;
        Some(self.stack[self.stack_sp])
    }

    /// Mutable borrow of the runtime module cache (canonical path -> CachedModule). Used by file_import.
    pub fn get_module_cache_mut(&self) -> std::cell::RefMut<'_, HashMap<PathBuf, CachedModule>> {
        self.module_cache.borrow_mut()
    }

    /// Immutable borrow of module registry (for executor to read loaded module's submodules).
    pub fn get_module_registry(&self) -> std::cell::Ref<'_, HashMap<u64, ModuleInfo>> {
        self.module_registry.borrow()
    }

    /// Mutable borrow of module registry (for executor to insert ModuleInfo by uid on first import).
    pub fn get_module_registry_mut(&self) -> std::cell::RefMut<'_, HashMap<u64, ModuleInfo>> {
        self.module_registry.borrow_mut()
    }

    /// True for the script VM; false for child VMs.
    pub fn is_root(&self) -> bool {
        self.is_root
    }

    /// Resolve module_uid + local_index to real function index. Returns None if module_uid or local_index out of range.
    pub fn get_module_function_index(&self, module_uid: u64, local_index: usize) -> Option<usize> {
        let reg = self.module_registry.borrow();
        let info = reg.get(&module_uid)?;
        if local_index >= info.function_count {
            return None;
        }
        Some(info.function_offset + local_index)
    }

    /// Native index for ValueError::new_1 (constructor used by raise ValueError("...")).
    pub const VALUE_ERROR_NATIVE_INDEX: usize = crate::vm::native_indices::builtin::VALUE_ERROR;

    fn register_natives(&mut self) {
        crate::vm::native_registry::register_builtin_natives(&mut self.natives);
    }

    /// Добавляет в VM слоты для всех имён из chunk.global_names, которых ещё нет в VM.
    pub fn ensure_globals_from_chunk(&mut self, chunk: &crate::bytecode::Chunk) {
        crate::vm::module_system::linker::ensure_globals_from_chunk(
            &mut self.globals,
            &mut self.global_names,
            chunk,
        );
    }

    /// Как ensure_globals_from_chunk, но сохраняет индексы из chunk.
    pub fn ensure_globals_from_chunk_preserve_indices(&mut self, chunk: &crate::bytecode::Chunk) {
        crate::vm::module_system::linker::ensure_globals_from_chunk_preserve_indices(
            &mut self.globals,
            &mut self.global_names,
            chunk,
        );
    }

    /// Fills global slots at index >= `BUILTIN_GLOBAL_COUNT` whose name is a builtin (e.g. "str", "path").
    /// ensure_globals_from_chunk_preserve_indices adds (idx, name) from chunk and only resizes;
    /// register_native_globals only fills builtin slots, so high-index slots stay null and LoadGlobal(idx) returns null → "Can only call functions".
    pub fn ensure_builtin_globals_high_indices(&mut self) {
        crate::vm::module_system::linker::ensure_builtin_globals_high_indices(
            &mut self.globals,
            &self.global_names,
            &mut self.value_store,
            &self.heavy_store,
        );
    }

    /// Injects built-in exception constructors (e.g. ValueError::new_1) into slots that are still null after ensure_globals_from_chunk.
    /// Called from run_compiled_module so that raise ValueError("...") works in modules.
    pub fn ensure_exception_constructors(&mut self) {
        crate::vm::module_system::linker::ensure_exception_constructors(
            &mut self.globals,
            &self.global_names,
            &mut self.value_store,
            &self.heavy_store,
        );
    }

    /// Обновляет индексы глобальных переменных в chunk по VM.
    /// Перед патчем добавляет в VM.global_names все имена из chunk, которых там ещё нет,
    /// чтобы не получать "no match" и не оставлять LoadGlobal/StoreGlobal без ремаппинга.
    pub fn update_chunk_indices(&mut self, chunk: &mut crate::bytecode::Chunk) {
        for (idx, name) in &chunk.global_names.clone() {
            if crate::bytecode::is_undefined_global_sentinel(*idx) || name.as_str() == "argv" {
                continue;
            }
            if !self.global_names.values().any(|n| n == name) {
                let new_idx = self.globals.len();
                self.globals.push(global_slot::default_global_slot());
                self.global_names.insert(new_idx, name.clone());
                debug_println!("[DEBUG update_chunk_indices] Добавлен слот для '{}' в globals[{}] (отсутствовал в caller)", name, new_idx);
            }
        }
        crate::vm::module_system::chunk_patcher::update_chunk_indices_from_names(
            chunk,
            &self.global_names,
            Some(self.globals.as_mut_slice()),
            Some(&mut self.value_store),
            Some(&self.heavy_store),
            self.argv_slot_index,
            true, // resolve sentinel (normal pre-run patch)
        );
    }

    /// Устанавливает функции в VM. Патчит LoadGlobal/StoreGlobal, обновляет globals.
    pub fn set_functions(
        &mut self,
        functions: Vec<crate::bytecode::Function>,
        main_chunk: Option<&mut crate::bytecode::Chunk>,
        main_old_idx_to_name: Option<std::collections::HashMap<usize, String>>,
    ) {
        crate::vm::module_system::linker::set_functions(
            &mut self.globals,
            &mut self.global_names,
            &mut self.functions,
            &mut self.value_store,
            &mut self.explicit_global_names,
            self.argv_slot_index,
            functions,
            main_chunk,
            main_old_idx_to_name,
        );
    }

    /// Добавляет функции к существующим функциям в VM
    /// Возвращает начальный индекс добавленных функций
    pub fn add_functions(&mut self, functions: Vec<crate::bytecode::Function>) -> usize {
        let start_index = self.functions.len();
        self.functions.extend(functions);
        // Обновляем имена глобальных переменных из новых функций
        for function in self.functions.iter().skip(start_index) {
            for (idx, name) in &function.chunk.global_names {
                self.global_names.insert(*idx, name.clone());
            }
            for (idx, name) in &function.chunk.explicit_global_names {
                self.explicit_global_names.insert(*idx, name.clone());
            }
        }
        start_index
    }

    /// Adds functions to the VM without merging their global_names (for module isolation: __lib__).
    /// Returns the start index so caller can remap Value::Function in exported namespace.
    pub fn add_functions_only(&mut self, functions: Vec<crate::bytecode::Function>) -> usize {
        let start_index = self.functions.len();
        self.functions.extend(functions);
        start_index
    }

    /// Adds functions from a loaded module and sets their module_name so LoadGlobal/StoreGlobal
    /// resolve from that module's namespace. Returns the start index.
    pub fn add_functions_from_module(
        &mut self,
        mut functions: Vec<crate::bytecode::Function>,
        module_name: String,
    ) -> usize {
        let start_index = self.functions.len();
        for f in &mut functions {
            // Functions of modules the imported module itself imported keep their own module:
            // their globals (e.g. `mathx` used inside `wrapper`) live in that module's namespace.
            if f.module_name.is_none() {
                f.module_name = Some(module_name.clone());
            }
        }
        self.functions.extend(functions);
        start_index
    }

    /// Получает количество функций в VM
    pub fn functions_count(&self) -> usize {
        self.functions.len()
    }

    /// Получает функции VM (для использования при импорте модулей)
    pub fn get_functions(&self) -> &Vec<crate::bytecode::Function> {
        &self.functions
    }

    /// Мутабельный доступ к функциям VM (для обновления чанков после merge модуля)
    pub fn get_functions_mut(&mut self) -> &mut Vec<crate::bytecode::Function> {
        &mut self.functions
    }

    /// Immutable access to the web framework registry (`net.api` / `net.schema`).
    pub fn web_registry(&self) -> std::cell::Ref<'_, crate::vm::web_registry::WebRegistry> {
        self.web_registry.borrow()
    }

    /// Mutable access to the web framework registry.
    pub fn web_registry_mut(&self) -> std::cell::RefMut<'_, crate::vm::web_registry::WebRegistry> {
        self.web_registry.borrow_mut()
    }

    /// Stable per-VM id for VM-bound task payload storage.
    pub fn task_vm_id(&self) -> u64 {
        self.task_vm_id
    }

    /// Pump pending VM-bound tasks (DataCode callables submitted to `task.manager`).
    pub fn pump_pending_vm_tasks(&mut self) {
        let _ = crate::infra::task_manager::vm_bridge::pump_with_vm(self, 16);
    }

    pub fn register_native_globals(&mut self) {
        globals::register_native_globals(
            &mut self.globals,
            &mut self.global_names,
            &mut self.value_store,
        );
        self.builtins
            .resize(BUILTIN_END, global_slot::default_global_slot());
        for i in 0..BUILTIN_END.min(self.globals.len()) {
            self.builtins[i] = self.globals[i];
        }
    }

    /// Register all built-in modules (plot, settings_env, uuid, database_engine, …) so native indices are consistent
    /// across all VMs (main and sub-VMs used for module loading).
    ///
    /// The registration order comes from [`modules::BUILTIN_MODULE_NAMES`] (plus
    /// [`modules::FEATURE_GATED_MODULES`] enabled at build time); every module
    /// that registers successfully is recorded in the runtime module registry.
    /// The `ml` module is not registered here: it loads from a native `.dylib`/`.so` when present (`import ml`).
    pub fn register_all_builtin_modules(&mut self) -> Result<(), LangError> {
        use crate::vm::modules;
        let mut names: Vec<&'static str> = modules::BUILTIN_MODULE_NAMES.to_vec();
        for name in modules::feature_gated_modules(cfg_feature_enabled) {
            if !names.contains(&name) {
                names.push(name);
            }
        }
        for name in &names {
            modules::register_module(
                name,
                &mut self.natives,
                &mut self.globals,
                &mut self.global_names,
                &mut self.value_store,
                &mut self.heavy_store,
            )?;
            self.record_builtin_module(name);
        }
        // `web.browser` is provided by the optional external `dataweb` native
        // module. If it is not installed no `web` module is registered, so
        // `from web import browser` reports a missing optional module while
        // built-in `net` keeps working.
        self.attach_optional_web_module()?;
        // So `import plot` / `ensure_module_loaded` does not call register_module again and shift natives.len(),
        // which would desync ml native indices (builtin_count) from abi_natives indexing.
        for name in &names {
            self.loaded_modules.insert((*name).to_string());
        }
        Ok(())
    }

    /// Load the optional `dataweb` native module and expose its `browser`
    /// namespace through the external `web` module.
    ///
    /// The built-in `net` module is never touched: DataWeb only backs
    /// `web.browser`. A missing module is not an error; importing `web` later
    /// produces a missing-optional-module message.
    fn attach_optional_web_module(&mut self) -> Result<(), LangError> {
        use crate::vm::modules;

        if self.loaded_modules.contains(modules::DATAWEB_NATIVE_MODULE) {
            return Ok(());
        }
        let builtin_count = self.natives.len();
        let loaded = crate::vm::native_loader::try_load_native_module(
            modules::DATAWEB_NATIVE_MODULE,
            self.base_path.as_deref(),
            builtin_count,
            &mut self.abi_natives,
            &mut self.loaded_native_libraries,
            Some(&mut self.abi_native_export_names),
        );
        let (module_object, mut sidecar) = match loaded {
            Ok(v) => v,
            // Optional module: any load failure (missing file, ABI mismatch,
            // broken install) leaves `web.browser` absent instead of failing
            // every DataCode run.
            Err(_) => return Ok(()),
        };
        self.register_plugin_native_indices_from_module(
            modules::DATAWEB_NATIVE_MODULE,
            &module_object,
            sidecar.plugin_hooks.as_ref(),
            &sidecar.opaque_types,
        );
        self.merge_abi_export_param_meta(std::mem::take(&mut sidecar.export_param_meta));

        let browser = module_object.get("browser").cloned();
        let had_browser = browser.is_some();
        let module_exports = module_object.clone();
        let module_value = Value::legacy_object(module_object);
        let module_id = crate::vm::store_convert::store_value(
            module_value,
            &mut self.value_store,
            &mut self.heavy_store,
        );
        if let Some(idx) =
            executor::global_index_by_name(&self.global_names, modules::DATAWEB_NATIVE_MODULE)
        {
            if idx < self.globals.len() {
                self.globals[idx] = GlobalSlot::Heap(module_id);
            } else {
                self.globals
                    .resize(idx + 1, global_slot::default_global_slot());
                self.globals[idx] = GlobalSlot::Heap(module_id);
            }
        } else {
            let idx = self.globals.len();
            self.globals.push(GlobalSlot::Heap(module_id));
            self.global_names
                .insert(idx, modules::DATAWEB_NATIVE_MODULE.to_string());
        }

        // Only register the external `web` module when DataWeb actually
        // provides `browser`. There is deliberately no built-in fallback.
        if let Some(browser) = browser {
            modules::register_external_web_module(
                browser,
                &mut self.globals,
                &mut self.global_names,
                &mut self.value_store,
                &mut self.heavy_store,
            );
            self.loaded_modules
                .insert(modules::OPTIONAL_WEB_MODULE.to_string());
        }
        self.loaded_modules
            .insert(modules::DATAWEB_NATIVE_MODULE.to_string());
        self.record_native_module(
            modules::DATAWEB_NATIVE_MODULE,
            &module_exports,
            &sidecar,
            crate::vm::module_registry::ModuleSource::Native,
        );
        if had_browser {
            let version = self
                .registered_module(modules::DATAWEB_NATIVE_MODULE)
                .map(|m| m.version)
                .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
            let web_meta = crate::vm::module_registry::ModuleMetadata::new(
                modules::OPTIONAL_WEB_MODULE,
                version,
                crate::vm::module_registry::ModuleSource::Extension,
            )
            .with_description("Browser automation via the external DataWeb module (web.browser)")
            .with_category("automation")
            .with_exports(vec![crate::vm::module_registry::ModuleExport::new(
                "browser",
                crate::vm::module_registry::ExportKind::Namespace,
            )]);
            self.record_registered_module(web_meta);
        }
        Ok(())
    }

    // Exception handling methods moved to exceptions.rs

    /// argv_patch: when Some((argv_slot_index, old_indices, argv_value_id)), the chunk is cloned and any LoadGlobal(old_idx)
    /// in the clone is replaced with LoadGlobal(argv_slot_index). If argv_value_id is Some(id), that value is written
    /// to globals[argv_slot_index] immediately before the execution loop so the argv slot is never overwritten by earlier code.
    pub fn run(
        &mut self,
        chunk: &Chunk,
        argv_patch: Option<(usize, &[usize], Option<ValueId>)>,
    ) -> Result<Value, LangError> {
        crate::vm::run::execute_run(self, chunk, argv_patch)
    }

    /// Выполнить один шаг VM - получить следующую инструкцию и выполнить её.
    /// Pub(crate) for vm::run::execute_run.
    pub(crate) fn step(&mut self) -> Result<VMStatus, LangError> {
        let vm_ptr = self as *mut Vm;
        let _vm_call_ctx = {
            let previous = VM_CALL_CONTEXT.with(|ctx| {
                let prev = ctx.get();
                // Preserve an enclosing nested run's boundary: `step` runs inside a host->VM
                // call (nested_depth = frames below the active call) and must not reset it.
                ctx.replace(Some(VmExecutionContext {
                    vm: vm_ptr,
                    nested_depth: prev.map(|p| p.nested_depth).unwrap_or(usize::MAX),
                    nested_handlers_depth: prev.map(|p| p.nested_handlers_depth).unwrap_or(0),
                }))
            });
            StepVmCallContextGuard { previous }
        };
        // Keep executing while instructions just continue in the same frame: callers only act
        // on a non-`Continue` status or a change of frame depth (call / return / unwind), so
        // returning to them after every instruction only added per-instruction overhead.
        let depth = self.frames.len();
        loop {
            // A nested run (host->VM call, generator resume) starts a fresh frame whose
            // `stack_start` is the *logical* top. If an earlier unwind left dead slots in
            // the backing `Vec` while the watermark sits at 0, a push at index 0 would
            // overwrite a slot that is still referenced as the frame's `stack_start`
            // (present for every frame below it). Normalize the backing storage to the
            // watermark when it is below this frame's base.
            if let Some(frame) = self.frames.last() {
                if self.stack_sp < frame.stack_start && self.stack.len() > self.stack_sp {
                    self.stack.truncate(self.stack_sp);
                }
            }
            // Simple opcodes on immediates run inline; the general path below picks up at the
            // first instruction the fast path does not handle.
            #[cfg(not(feature = "profile"))]
            crate::vm::fast_ops::run_fast_ops(
                &mut self.stack,
                &mut self.stack_sp,
                &mut self.frames,
                &mut self.value_store,
            );
            // Fetch inline; `executor::step` only for the rare exhausted-frame case.
            let fetched = self.frames.last_mut().and_then(|frame| {
                let ip = frame.ip;
                let op = frame.function.chunk.code.get(ip)?.clone();
                frame.ip = ip + 1;
                Some((op, frame.function.chunk.get_line(ip)))
            });
            let (instruction, line) = match fetched {
                Some(fetched) => fetched,
                None => match executor::step(&mut self.frames)? {
                    Some((inst, ln)) => (inst, ln),
                    None => return Ok(VMStatus::FrameEnded),
                },
            };
            // Each program module has its own global table: use the one of the executing frame.
            if let Some(f) = self.frames.last() {
                if f.function.module_id != self.current_module {
                    self.switch_module_table(f.function.module_id);
                }
            }
            let status = executor::execute_instruction(
                instruction,
                line,
                &mut self.stack,
                &mut self.frames,
                &mut self.globals,
                &mut self.global_names,
                &self.explicit_global_names,
                &mut self.functions,
                &mut self.natives,
                &mut self.exception_handlers,
                &mut self.error_type_table,
                &mut self.explicit_relations,
                &mut self.explicit_primary_keys,
                &mut self.loaded_modules,
                &mut self.abi_natives,
                &mut self.loaded_native_libraries,
                &mut self.value_store,
                &mut self.heavy_store,
                &mut self.native_args_buffer,
                &mut self.reusable_native_arg_ids,
                &mut self.reusable_all_popped,
                vm_ptr,
            )?;
            if !matches!(status, VMStatus::Continue) || self.frames.len() != depth {
                return Ok(status);
            }
            // A nested run inside a native may have left another VM as the active context.
            VM_CALL_CONTEXT.with(|ctx| {
                let prev = ctx.get();
                ctx.set(Some(VmExecutionContext {
                    vm: vm_ptr,
                    nested_depth: prev.map(|p| p.nested_depth).unwrap_or(usize::MAX),
                    nested_handlers_depth: prev.map(|p| p.nested_handlers_depth).unwrap_or(0),
                }));
            });
        }
    }

    // execute_instruction moved to executor.rs
    // Stack operations moved to stack.rs
    // Binary and unary operations moved to operations.rs

    // Module registration methods moved to modules.rs

    /// Builtins (indices 0..BUILTIN_END). Shared by all modules.
    pub fn get_builtins(&self) -> &[GlobalSlot] {
        &self.builtins[..]
    }
    pub fn get_builtins_mut(&mut self) -> &mut Vec<GlobalSlot> {
        &mut self.builtins
    }

    /// Module cache: name/path -> ModuleObject. Used for import and isolated module globals.
    pub fn get_modules_mut(
        &self,
    ) -> std::cell::RefMut<'_, HashMap<String, Rc<RefCell<ModuleObject>>>> {
        self.modules.borrow_mut()
    }
    pub fn get_modules(&self) -> std::cell::Ref<'_, HashMap<String, Rc<RefCell<ModuleObject>>>> {
        self.modules.borrow()
    }

    /// Получить доступ к глобальным переменным (GlobalSlot; use resolve_to_value_id or store_convert::slot_to_value for Value)
    /// Combines builtins (0..BUILTIN_END) and module globals (BUILTIN_END+). Legacy: prefer per-module lookup.
    pub fn get_globals(&self) -> &[GlobalSlot] {
        &self.globals[..]
    }

    /// Получить мутабельный доступ к глобальным переменным
    pub fn get_globals_mut(&mut self) -> &mut Vec<GlobalSlot> {
        &mut self.globals
    }

    /// Resolve global slot at index to ValueId (Inline → materialize once and cache as Heap).
    pub fn resolve_global_to_value_id(&mut self, index: usize) -> ValueId {
        if index < self.globals.len() {
            self.globals[index].resolve_to_value_id(&mut self.value_store)
        } else {
            NULL_VALUE_ID
        }
    }

    /// ValueStore and HeavyStore for materializing Value from ValueId (e.g. at native boundaries)
    /// Number of allocated cells in the main store + arenas (diagnostics / regression tests).
    #[inline]
    pub fn value_store_len(&self) -> usize {
        self.value_store.len()
    }

    pub fn value_store(&self) -> &ValueStore {
        &self.value_store
    }
    pub fn heavy_store(&self) -> &HeavyStore {
        &self.heavy_store
    }
    pub fn value_store_mut(&mut self) -> &mut ValueStore {
        &mut self.value_store
    }
    pub fn heavy_store_mut(&mut self) -> &mut HeavyStore {
        &mut self.heavy_store
    }

    /// `[class_name, parent, …]` for a class instance (used by isinstance and param type checks).
    pub(crate) fn superclass_chain_for_instance_value(
        &mut self,
        value: &Value,
    ) -> Option<Vec<String>> {
        let cn = crate::vm::type_compat::instance_class_name(value)?;
        let global_names = self.global_names.clone();
        Some(crate::vm::global_utils::get_superclass_chain(
            &mut self.globals,
            &global_names,
            &cn,
            &mut self.value_store,
            &self.heavy_store,
        ))
    }

    /// Call a function with both stores mutably (avoids double mutable borrow).
    pub fn with_stores_mut<F, R>(&mut self, f: F) -> R
    where
        F: FnOnce(&mut ValueStore, &mut HeavyStore) -> R,
    {
        f(&mut self.value_store, &mut self.heavy_store)
    }

    /// Take pending relations pushed by relate() native (VM-owned storage; replaces thread-local take_relations).
    pub fn take_pending_relations(
        &mut self,
    ) -> Vec<(Rc<RefCell<Table>>, String, Rc<RefCell<Table>>, String)> {
        std::mem::take(&mut self.pending_relations)
    }

    /// Take pending primary keys pushed by primary_key() native (VM-owned storage; replaces thread-local take_primary_keys).
    pub fn take_pending_primary_keys(&mut self) -> Vec<(Rc<RefCell<Table>>, String)> {
        std::mem::take(&mut self.pending_primary_keys)
    }

    /// Переносит `relate()` / `primary_key()` из pending в explicit_relations / explicit_primary_keys.
    pub fn flush_pending_schema_metadata(&mut self) {
        use crate::vm::store_convert::load_value;
        let relations = self.take_pending_relations();
        let mut names = self.global_names.clone();
        for (idx, name) in &self.explicit_global_names {
            names.insert(*idx, name.clone());
        }

        let mut named_tables: Vec<(String, Rc<RefCell<crate::common::table::Table>>)> = Vec::new();
        for (index, slot) in self.globals.iter_mut().enumerate() {
            let Some(var_name) = names.get(&index) else {
                continue;
            };
            let value_id = slot.resolve_to_value_id(&mut self.value_store);
            let value = load_value(value_id, &self.value_store, &self.heavy_store);
            if let Value::Table(table) = value {
                named_tables.push((var_name.clone(), table));
            }
        }

        let resolve = |target: &Rc<RefCell<crate::common::table::Table>>| -> Option<String> {
            let mut matched: Vec<&str> = Vec::new();
            for (name, table) in &named_tables {
                if Rc::ptr_eq(table, target) || table.borrow().same_schema_binding(&target.borrow())
                {
                    matched.push(name.as_str());
                }
            }
            if matched.len() == 1 {
                return Some(matched[0].to_string());
            }
            if matched.len() > 1 {
                return Some(matched[0].to_string());
            }
            let headers = target.borrow().headers().clone();
            let header_hits: Vec<&str> = named_tables
                .iter()
                .filter(|(_, t)| t.borrow().headers().as_slice() == headers.as_slice())
                .map(|(n, _)| n.as_str())
                .collect();
            if header_hits.len() == 1 {
                Some(header_hits[0].to_string())
            } else {
                None
            }
        };

        for (table1_rc, col1_name, table2_rc, col2_name) in relations {
            if let (Some(table1_name), Some(table2_name)) =
                (resolve(&table1_rc), resolve(&table2_rc))
            {
                self.explicit_relations.push(ExplicitRelation {
                    source_table_name: table2_name,
                    source_column_name: col2_name,
                    target_table_name: table1_name,
                    target_column_name: col1_name,
                });
            }
        }
        let primary_keys = self.take_pending_primary_keys();
        for (table_rc, col_name) in primary_keys {
            if let Some(table_name) = resolve(&table_rc) {
                self.explicit_primary_keys.push(ExplicitPrimaryKey {
                    table_name,
                    column_name: col_name,
                });
            }
        }
    }

    /// Reset value_store and heavy_store and re-establish only function references in globals.
    /// Use when reusing the same VM for stateless runs (e.g. HTTP request handlers). Non-function
    /// globals (config, tables, etc.) are dropped; global state is not preserved between calls.
    pub fn reset_stores_and_globals_for_stateless(&mut self) {
        // Stateless request reset: no frame or operand may survive from the previous request.
        // The live global table must be `<main>`'s before anything below touches it.
        self.frames.clear();
        self.stack.clear();
        self.stack_sp = 0;
        self.exception_handlers.clear();
        self.error_type_table.clear();
        self.value_store.reset_ephemeral_scope();
        // Module state survives requests (as it did when modules lived in their own VMs): move
        // every program-module slot out of the store as a Value and back in after the clear.
        self.switch_module_table(0);
        // NOTE: the *live* table (`current_module`, normally 0) is handled below: every slot
        // whose cell is not a plain `Function` snapshot (native functions, module namespace
        // objects, etc.) is moved out as a `Value` and stored back after the clear. Only
        // `Function` cells are re-allocated by function index.
        let module_snapshots: Vec<Vec<Value>> = (1..self.program_modules.len())
            .map(|m| {
                let mut slots = std::mem::take(&mut self.program_modules[m].table.globals);
                let values = slots
                    .iter_mut()
                    .map(|slot| {
                        let id = slot.resolve_to_value_id(&mut self.value_store);
                        load_value(id, &self.value_store, &self.heavy_store)
                    })
                    .collect();
                values
            })
            .collect();
        for m in &mut self.program_modules {
            m.namespace_object = None;
        }
        self.namespace_objects.clear();
        let mut function_globals: Vec<(usize, usize)> = Vec::new();
        let mut native_globals: Vec<(usize, usize)> = Vec::new();
        let mut value_globals: Vec<(usize, Value)> = Vec::new();
        for (idx, slot) in self.globals.iter_mut().enumerate() {
            let id = slot.resolve_to_value_id(&mut self.value_store);
            match self.value_store.get(id) {
                Some(ValueCell::Function(fn_idx)) => function_globals.push((idx, *fn_idx)),
                // Builtin native functions (`print`, …) are re-allocated by index after the clear.
                Some(ValueCell::NativeFunction(native_idx)) => {
                    native_globals.push((idx, *native_idx))
                }
                // Module namespace objects (`net`, `settings_env`, …) would be lost by
                // `value_store.clear()` unless snapshotted as Values and re-stored; plain
                // null/unset slots stay null.
                Some(ValueCell::Null) | None => {}
                _ => {
                    let v = load_value(id, &self.value_store, &self.heavy_store);
                    if !matches!(v, Value::Null) {
                        value_globals.push((idx, v));
                    }
                }
            }
        }
        self.value_store.clear();
        self.heavy_store.clear();
        for i in 0..self.globals.len() {
            self.globals[i] = GlobalSlot::null();
        }
        for (global_idx, fn_idx) in function_globals {
            if global_idx < self.globals.len() {
                self.globals[global_idx] =
                    GlobalSlot::Heap(self.value_store.allocate_arena(ValueCell::Function(fn_idx)));
            }
        }
        for (global_idx, native_idx) in native_globals {
            if global_idx < self.globals.len() {
                self.globals[global_idx] = GlobalSlot::Heap(
                    self.value_store
                        .allocate_arena(ValueCell::NativeFunction(native_idx)),
                );
            }
        }
        for (global_idx, v) in value_globals {
            if global_idx < self.globals.len() {
                let id = crate::vm::store_convert::store_value(
                    v,
                    &mut self.value_store,
                    &mut self.heavy_store,
                );
                self.globals[global_idx] = GlobalSlot::Heap(id);
            }
        }
        for (m, values) in module_snapshots.into_iter().enumerate() {
            let slots: Vec<GlobalSlot> = values
                .into_iter()
                .map(|v| {
                    GlobalSlot::Heap(crate::vm::store_convert::store_value(
                        v,
                        &mut self.value_store,
                        &mut self.heavy_store,
                    ))
                })
                .collect();
            self.program_modules[m + 1].table.globals = slots;
        }
    }

    /// Количество встроенных нативов (natives.len()). Индексы >= этого — ABI-нативы.
    pub fn builtin_natives_count(&self) -> usize {
        self.natives.len()
    }

    /// Срез нативных функций (для merge: копирование нативов модуля в main VM).
    pub fn get_natives(&self) -> &[HostEntry] {
        &self.natives[..]
    }

    /// ABI-нативы (из загруженных .so/.dylib). Индекс в Value::NativeFunction = builtin_natives_count + индекс в этом векторе.
    pub fn get_abi_natives(&self) -> &[NativeAbiFn] {
        &self.abi_natives
    }

    /// Зарезервировано для будущего API (другие крейты, тесты).
    #[allow(dead_code)]
    pub(crate) fn get_abi_natives_mut(&mut self) -> &mut Vec<NativeAbiFn> {
        &mut self.abi_natives
    }

    /// Parallel names for [`Self::abi_natives`]; filled by [`crate::vm::native_loader::try_load_native_module`].
    pub(crate) fn get_abi_native_export_names_mut(&mut self) -> &mut Vec<String> {
        &mut self.abi_native_export_names
    }

    /// Export name for `Value::NativeFunction(i)` when `i >= builtin_natives_count` (ABI slot `i - builtin_natives_count`).
    pub fn abi_export_name_for_native_index(&self, native_index: usize) -> Option<&str> {
        let b = self.builtin_natives_count();
        if native_index < b {
            return None;
        }
        let off = native_index - b;
        self.abi_native_export_names.get(off).map(|s| s.as_str())
    }

    /// Зарезервировано для будущего API (другие крейты, тесты).
    #[allow(dead_code)]
    pub(crate) fn get_loaded_native_libraries_mut(&mut self) -> &mut Vec<Library> {
        &mut self.loaded_native_libraries
    }

    /// Получить доступ к именам глобальных переменных
    pub fn get_global_names(&self) -> &std::collections::BTreeMap<usize, String> {
        &self.global_names
    }

    /// Получить мутабельный доступ к именам глобальных переменных
    pub fn get_global_names_mut(&mut self) -> &mut std::collections::BTreeMap<usize, String> {
        &mut self.global_names
    }

    /// Получить доступ к именам переменных, явно объявленных с ключевым словом 'global'
    pub fn get_explicit_global_names(&self) -> &std::collections::BTreeMap<usize, String> {
        &self.explicit_global_names
    }

    /// Legacy: merges another VM's globals into this VM. Not used with module isolation (__lib__ is registered as a module instead).
    /// See [`crate::vm::module_system::legacy_merge`].
    #[allow(dead_code)]
    pub fn merge_globals_from(&mut self, other: &Vm) {
        crate::vm::module_system::legacy_merge::merge_globals_from(
            other.get_globals(),
            other.get_global_names(),
            other.get_natives(),
            other.get_functions(),
            other.value_store(),
            other.heavy_store(),
            &mut self.globals,
            &mut self.global_names,
            &mut self.functions,
            &mut self.natives,
            &mut self.value_store,
            &mut self.heavy_store,
        );
    }

    /// After merging a module into the caller, re-establish __main__ and main in the caller's globals.
    pub fn ensure_entry_point_slots(
        target_globals: &mut [GlobalSlot],
        target_global_names: &std::collections::BTreeMap<usize, String>,
        target_functions: &[crate::bytecode::Function],
        store: &mut ValueStore,
    ) {
        crate::vm::module_system::linker::ensure_entry_point_slots(
            target_globals,
            target_global_names,
            target_functions,
            store,
        );
    }

    /// Legacy: merge module VM into caller's buffers. Not used with module isolation (ImportFrom only adds requested items).
    /// See [`crate::vm::module_system::legacy_merge`].
    #[allow(dead_code)]
    pub fn merge_globals_from_into(
        other: &Vm,
        target_globals: &mut Vec<GlobalSlot>,
        target_global_names: &mut std::collections::BTreeMap<usize, String>,
        target_functions: &mut Vec<crate::bytecode::Function>,
        target_natives: &mut Vec<HostEntry>,
        store: &mut ValueStore,
        heap: &mut HeavyStore,
    ) {
        crate::vm::module_system::legacy_merge::merge_globals_from_into(
            other.get_globals(),
            other.get_global_names(),
            other.get_natives(),
            other.get_functions(),
            other.value_store(),
            other.heavy_store(),
            target_globals,
            target_global_names,
            target_functions,
            target_natives,
            store,
            heap,
        );
    }

    /// Merges exports from an already-executed module object into this VM's globals.
    #[allow(dead_code)]
    pub fn merge_module_exports_into_globals(&mut self, module_object: &Value) {
        crate::vm::module_system::linker::merge_module_exports_into_globals_into(
            module_object,
            &mut self.globals,
            &mut self.global_names,
            &mut self.value_store,
            &mut self.heavy_store,
        );
    }

    /// Merge module object exports into caller's globals (used from executor to avoid double mutable borrow).
    #[allow(dead_code)]
    pub fn merge_module_exports_into_globals_into(
        module_object: &Value,
        target_globals: &mut Vec<GlobalSlot>,
        target_global_names: &mut std::collections::BTreeMap<usize, String>,
        store: &mut ValueStore,
        heap: &mut HeavyStore,
    ) {
        crate::vm::module_system::linker::merge_module_exports_into_globals_into(
            module_object,
            target_globals,
            target_global_names,
            store,
            heap,
        );
    }

    /// Добавить явную связь между колонками таблиц
    pub fn add_explicit_relation(&mut self, relation: ExplicitRelation) {
        self.explicit_relations.push(relation);
    }

    /// Получить все явные связи
    pub fn get_explicit_relations(&self) -> &Vec<ExplicitRelation> {
        &self.explicit_relations
    }

    /// Добавить явный первичный ключ таблицы
    pub fn add_explicit_primary_key(&mut self, primary_key: ExplicitPrimaryKey) {
        self.explicit_primary_keys.push(primary_key);
    }

    /// Получить явные первичные ключи таблиц
    pub fn get_explicit_primary_keys(&self) -> &Vec<ExplicitPrimaryKey> {
        &self.explicit_primary_keys
    }

    /// Вызвать пользовательскую функцию по индексу с заданными аргументами
    /// Используется нативными функциями для вызова пользовательских функций
    pub fn call_function_by_index(
        &mut self,
        function_index: usize,
        args: &[Value],
    ) -> Result<Value, LangError> {
        // Setup function call (creates frame, handles cache, sets up captured variables)
        if let Some(cached_result) = calls::setup_function_call(
            function_index,
            args,
            &self.functions,
            &mut self.stack,
            &mut self.frames,
            &mut self.error_type_table,
            &mut self.value_store,
            &mut self.heavy_store,
            &mut self.globals,
            &self.global_names,
        )? {
            return Ok(cached_result);
        }

        // Execute the nested run: every frame the called function spawns runs here, and
        // the active VM context records the depth below this call so an error escaping
        // every frame of the nested run stops unwinding here instead of propagating into
        // the host-embedded frames underneath (e.g. `<main>` of a server app).
        let nested_depth = self.frames.len() - 1;
        let nested_handlers_depth = self.exception_handlers.len();
        let vm_ptr = self as *mut Vm;
        let previous_ctx = VM_CALL_CONTEXT.with(|ctx| {
            ctx.replace(Some(VmExecutionContext {
                vm: vm_ptr,
                nested_depth,
                nested_handlers_depth,
            }))
        });
        let result = self.run_nested_call_loop();
        // Restore the context that was active before this nested run (an enclosing nested
        // run's boundary, or none): follow-up host calls such as `@app.exception_handler`
        // must not keep pointing at this run's frame depth.
        VM_CALL_CONTEXT.with(|ctx| ctx.set(previous_ctx));
        // The nested run may leave another module's table checked out.
        self.sync_module_table();
        if result.is_err() {
            // The structured error payload may live in the ephemeral call arena the nested
            // run just left; promote it out so it stays readable while the handler / `catch`
            // inspects the error object.
            self.promote_pending_error_value();
            // If the nested run escaped a frame belonging to a *program module* (e.g. a
            // function imported from another file), the live table is that module's, not
            // `<main>`'s. Stateless reset snapshots module tables and clears the live global
            // table, so switch back first or the main app globals would be snapshotted into
            // the module's slot and wiped.
            self.switch_module_table(0);
        }
        result
    }

    /// Interpreter loop for one nested run (`call_function_by_index`): runs until the
    /// called function returns, its frame ends, or an error escapes every frame of the
    /// nested run (already unwound with stack/ephemeral state restored by
    /// `ExceptionHandler::handle_exception`).
    fn run_nested_call_loop(&mut self) -> Result<Value, LangError> {
        let initial_stack_size = self
            .frames
            .last()
            .map(|f| f.stack_start)
            .unwrap_or(self.stack_sp);
        let initial_frames_count = self.frames.len();

        loop {
            if self.frames.len() < initial_frames_count {
                break;
            }

            match self.step()? {
                VMStatus::Continue => {}
                VMStatus::Return(id) => {
                    return Ok(load_value(id, &self.value_store, &self.heavy_store));
                }
                VMStatus::FrameEnded => {
                    break;
                }
                VMStatus::GeneratorYield(_)
                | VMStatus::GeneratorYieldAwait(_, _)
                | VMStatus::GeneratorDone(_) => {
                    return Err(LangError::runtime_error(
                        "internal: generator opcode in call_function_by_index".to_string(),
                        0,
                    ));
                }
            }
        }

        if let Some(frame) = self.frames.last() {
            if self.stack_sp > frame.stack_start {
                let tv =
                    crate::vm::stack::pop_direct(&mut self.stack).unwrap_or(TaggedValue::null());
                let id = tagged_to_value_id(tv, &mut self.value_store);
                Ok(load_value(id, &self.value_store, &self.heavy_store))
            } else {
                Ok(load_value(
                    NULL_VALUE_ID,
                    &self.value_store,
                    &self.heavy_store,
                ))
            }
        } else if self.stack_sp > initial_stack_size {
            let tv = crate::vm::stack::pop_direct(&mut self.stack).unwrap_or(TaggedValue::null());
            let id = tagged_to_value_id(tv, &mut self.value_store);
            Ok(load_value(id, &self.value_store, &self.heavy_store))
        } else {
            Ok(load_value(
                NULL_VALUE_ID,
                &self.value_store,
                &self.heavy_store,
            ))
        }
    }

    /// Restore VM bookkeeping after an error escaped a nested run (`call_function_by_index`)
    /// without being caught: the nested run's frames are gone, its ephemeral scopes are
    /// left behind and the error type table is stale.
    /// Restore the active error-type table from the enclosing frame when it was cleared by an
    /// unwind (e.g. a nested run unwind), so later typed `catch` in that frame still resolves.
    pub(crate) fn restore_error_type_table_if_empty(&mut self, table: &[String]) {
        if self.error_type_table.is_empty() && !table.is_empty() {
            self.error_type_table = table.to_vec();
        }
    }

    pub(crate) fn restore_after_nested_unwind(&mut self, nested_handlers_depth: usize) {
        if self.exception_handlers.len() > nested_handlers_depth {
            self.exception_handlers.truncate(nested_handlers_depth);
        }
        self.error_type_table.clear();
        self.value_store.reset_ephemeral_scope();
    }

    /// Promote a structured error payload (`net.error` host object) that may live in the
    /// ephemeral call arena: store it in the main arena and swap the promoted copy into the
    /// pending native error, so the escaping `LangError` carries a readable object.
    pub fn promote_pending_error_value(&mut self) {
        let promoted = crate::infra::runtime_state::take_native_error_value().map(|v| {
            let id =
                crate::vm::memory::store_value(v, &mut self.value_store, &mut self.heavy_store);
            let promoted_id = self.value_store.promote_from_call_arena(id);
            load_value(promoted_id, &self.value_store, &self.heavy_store)
        });
        if let Some(v) = promoted {
            crate::infra::runtime_state::set_native_error_value_only(v);
        }
    }

    /// Like [`call_function_by_index`], but binds canonical [`ValueId`] arguments (special-method `this`).
    pub fn call_function_by_index_with_arg_ids(
        &mut self,
        function_index: usize,
        arg_ids: &[crate::common::value_store::ValueId],
    ) -> Result<Value, LangError> {
        let result = self.call_function_by_index_with_arg_ids_inner(function_index, arg_ids);
        // The nested run loop may leave another module's table checked out.
        self.sync_module_table();
        result
    }

    fn call_function_by_index_with_arg_ids_inner(
        &mut self,
        function_index: usize,
        arg_ids: &[crate::common::value_store::ValueId],
    ) -> Result<Value, LangError> {
        if let Some(cached_result) = calls::setup_function_call_with_arg_ids(
            function_index,
            arg_ids,
            &self.functions,
            &mut self.stack,
            &mut self.frames,
            &mut self.error_type_table,
            &mut self.value_store,
            &mut self.heavy_store,
            &mut self.globals,
            &self.global_names,
        )? {
            return Ok(cached_result);
        }

        let initial_stack_size = self.stack_sp;
        let initial_frames_count = self.frames.len();

        loop {
            if self.frames.len() < initial_frames_count {
                break;
            }

            match self.step()? {
                VMStatus::Continue => {}
                VMStatus::Return(id) => {
                    return Ok(load_value(id, &self.value_store, &self.heavy_store));
                }
                VMStatus::FrameEnded => {
                    break;
                }
                VMStatus::GeneratorYield(_)
                | VMStatus::GeneratorYieldAwait(_, _)
                | VMStatus::GeneratorDone(_) => {
                    return Err(LangError::runtime_error(
                        "internal: generator opcode in call_function_by_index_with_arg_ids"
                            .to_string(),
                        0,
                    ));
                }
            }
        }

        if let Some(frame) = self.frames.last() {
            if self.stack_sp > frame.stack_start {
                let tv =
                    crate::vm::stack::pop_direct(&mut self.stack).unwrap_or(TaggedValue::null());
                let id = tagged_to_value_id(tv, &mut self.value_store);
                Ok(load_value(id, &self.value_store, &self.heavy_store))
            } else {
                Ok(load_value(
                    NULL_VALUE_ID,
                    &self.value_store,
                    &self.heavy_store,
                ))
            }
        } else if self.stack_sp > initial_stack_size {
            let tv = crate::vm::stack::pop_direct(&mut self.stack).unwrap_or(TaggedValue::null());
            let id = tagged_to_value_id(tv, &mut self.value_store);
            Ok(load_value(id, &self.value_store, &self.heavy_store))
        } else {
            Ok(load_value(
                NULL_VALUE_ID,
                &self.value_store,
                &self.heavy_store,
            ))
        }
    }
}
