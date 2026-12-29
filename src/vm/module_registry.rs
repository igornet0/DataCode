//! Runtime module registry and introspection metadata.
//!
//! The registry records every module that was **actually registered in the
//! runtime** (built-in modules from [`crate::vm::modules`], native/extension
//! libraries loaded through the ABI loader, the optional `web` module backed
//! by the external `dataweb` plugin, and `.dc` program modules). It is the
//! single source of truth for CLI introspection (`--info`, `--list-modules`,
//! `--module-info`, `--json`); the CLI never hardcodes module lists.
//!
//! ## Discovery pipeline
//!
//! 1. **Build time** — the set of built-in modules is declared once in
//!    [`crate::vm::modules::BUILTIN_MODULE_NAMES`] (plus optional build
//!    features through [`crate::vm::modules::feature_gated_modules`]). Nothing
//!    else lists module names.
//! 2. **Runtime registration** — `Vm::register_all_builtin_modules`,
//!    `attach_optional_web_module`, `ensure_module_loaded` and the import
//!    handler record each successfully registered module here.
//! 3. **Introspection** — [`ModuleRegistry`] snapshots serialize to JSON via
//!    `serde` and are rendered by the CLI info commands.
//!
//! A module is listed **only** if it was registered: a library that merely
//! exists on disk (for example an uninstalled `.dcmodule` or a dylib that was
//! never loaded) is not part of the registry.

use crate::common::value::{ObjectKind, Value};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Where a registered module came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModuleSource {
    /// Shipped with the runtime and registered by `register_all_builtin_modules`.
    Builtin,
    /// Optional external module registered at runtime by another extension
    /// (for example `web`, backed by the external `dataweb` native module).
    Extension,
    /// Native dynamic library (`.dylib` / `.so` / `.dll` / `.dcmodule`) loaded
    /// through the datacode-abi loader.
    Native,
}

impl ModuleSource {
    /// Stable lowercase label used in human output and JSON.
    pub fn as_str(&self) -> &'static str {
        match self {
            ModuleSource::Builtin => "builtin",
            ModuleSource::Extension => "extension",
            ModuleSource::Native => "native",
        }
    }
}

/// Kind of a single exported symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ExportKind {
    /// Exported native function.
    Function,
    /// Exported class with methods (`Class.method` entries are `Method`).
    Class,
    /// Class method.
    Method,
    /// Module-level global binding.
    Global,
    /// Exported namespace / nested object (`net.http`, `net.api`, …).
    Namespace,
    /// Any other exported binding (constant, object member, …).
    Value,
}

impl ExportKind {
    /// Stable lowercase label used in human output and JSON.
    pub fn as_str(&self) -> &'static str {
        match self {
            ExportKind::Function => "function",
            ExportKind::Class => "class",
            ExportKind::Method => "method",
            ExportKind::Global => "global",
            ExportKind::Namespace => "namespace",
            ExportKind::Value => "value",
        }
    }
}

/// One exported symbol of a module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleExport {
    pub name: String,
    pub kind: ExportKind,
}

impl ModuleExport {
    pub fn new(name: impl Into<String>, kind: ExportKind) -> Self {
        Self {
            name: name.into(),
            kind,
        }
    }
}

/// Full metadata for one registered module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleMetadata {
    pub name: String,
    /// Version string. Built-in modules report the runtime package version;
    /// native modules report the ABI metadata `version` field when provided.
    pub version: String,
    pub description: String,
    pub category: String,
    pub source: ModuleSource,
    pub exports: Vec<ModuleExport>,
}

impl ModuleMetadata {
    /// Create metadata with empty description/category/exports.
    pub fn new(name: impl Into<String>, version: impl Into<String>, source: ModuleSource) -> Self {
        Self {
            name: name.into(),
            version: version.into(),
            description: String::new(),
            category: String::new(),
            source,
            exports: Vec::new(),
        }
    }

    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    pub fn with_category(mut self, category: impl Into<String>) -> Self {
        self.category = category.into();
        self
    }

    pub fn with_exports(mut self, exports: Vec<ModuleExport>) -> Self {
        self.exports = exports;
        self
    }

    /// Add exports in sorted order, skipping duplicates.
    pub fn set_exports_sorted(&mut self, mut exports: Vec<ModuleExport>) {
        exports.sort_by(|a, b| a.name.cmp(&b.name));
        exports.dedup();
        self.exports = exports;
    }

    /// `true` when every public field is non-empty and exports are present.
    pub fn is_complete(&self) -> bool {
        !self.name.is_empty()
            && !self.version.is_empty()
            && !self.description.is_empty()
            && !self.category.is_empty()
            && !self.exports.is_empty()
    }
}

/// Error raised when a module is registered twice under the same name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuplicateModuleError {
    pub name: String,
}

impl std::fmt::Display for DuplicateModuleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "module '{}' is already registered", self.name)
    }
}

impl std::error::Error for DuplicateModuleError {}

/// Runtime registry of modules actually registered in a VM.
///
/// Ordering is deterministic (sorted by module name) so CLI output and JSON
/// snapshots are stable.
#[derive(Debug, Clone, Default)]
pub struct ModuleRegistry {
    modules: BTreeMap<String, ModuleMetadata>,
}

impl ModuleRegistry {
    /// Create an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Number of registered modules.
    pub fn len(&self) -> usize {
        self.modules.len()
    }

    /// `true` when no module has been registered.
    pub fn is_empty(&self) -> bool {
        self.modules.is_empty()
    }

    /// True if a module with this exact name is registered.
    pub fn contains(&self, name: &str) -> bool {
        self.modules.contains_key(name)
    }

    /// Metadata for a registered module.
    pub fn get(&self, name: &str) -> Option<&ModuleMetadata> {
        self.modules.get(name)
    }

    /// Register a module. Fails if the name is already present: registration
    /// must happen once per module (no duplicate entries in the registry).
    pub fn register(&mut self, meta: ModuleMetadata) -> Result<(), DuplicateModuleError> {
        if self.modules.contains_key(&meta.name) {
            return Err(DuplicateModuleError { name: meta.name });
        }
        self.modules.insert(meta.name.clone(), meta);
        Ok(())
    }

    /// Replace an existing module's metadata, or insert it when absent.
    pub fn upsert(&mut self, meta: ModuleMetadata) {
        self.modules.insert(meta.name.clone(), meta);
    }

    /// Update only the still-empty descriptive fields of a registered module
    /// (for example metadata supplied by a `.dcmodule` manifest when the
    /// native descriptor itself carries no ABI 1.17 metadata). Existing values
    /// always win and no module is created if absent.
    pub fn fill_missing_metadata(
        &mut self,
        name: &str,
        description: Option<&str>,
        category: Option<&str>,
    ) {
        let Some(meta) = self.modules.get_mut(name) else {
            return;
        };
        if meta.description.is_empty() {
            if let Some(d) = description {
                meta.description = d.to_string();
            }
        }
        if meta.category.is_empty() {
            if let Some(c) = category {
                meta.category = c.to_string();
            }
        }
    }

    /// All modules sorted by name.
    pub fn list(&self) -> Vec<&ModuleMetadata> {
        self.modules.values().collect()
    }

    /// All module names sorted alphabetically.
    pub fn names(&self) -> Vec<String> {
        self.modules.keys().cloned().collect()
    }

    /// Snapshot for serialization / CLI output.
    pub fn snapshot(&self) -> Vec<ModuleMetadata> {
        self.modules.values().cloned().collect()
    }

    /// Merge another registry into this one (later entries win on name clash).
    pub fn merge(&mut self, other: ModuleRegistry) {
        for (name, meta) in other.modules {
            self.modules.insert(name, meta);
        }
    }
}

/// Stable error message for an unknown module (used by CLI `--module-info`).
pub fn unknown_module_error(name: &str) -> String {
    format!("Error: Module '{}' is not registered.", name)
}

/// Message printed by `--list-modules` / `--info` when the registry is empty.
pub const NO_MODULES_MESSAGE: &str = "No modules registered.";

/// Machine-readable JSON envelope for `--list-modules --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModuleListJson {
    /// Count of registered modules.
    pub count: usize,
    pub modules: Vec<ModuleMetadata>,
}

impl ModuleListJson {
    pub fn from_registry(registry: &ModuleRegistry) -> Self {
        let modules = registry.snapshot();
        Self {
            count: modules.len(),
            modules,
        }
    }
}

/// Machine-readable JSON envelope for `--info --json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeInfoJson {
    pub name: String,
    pub version: String,
    /// ABI contract version of the runtime (`datacode_abi::DATACODE_ABI_VERSION`).
    pub abi_version: String,
    /// Number of registered modules.
    pub module_count: usize,
    pub modules: Vec<ModuleMetadata>,
}

impl RuntimeInfoJson {
    pub fn new(
        name: impl Into<String>,
        version: impl Into<String>,
        abi_version: impl Into<String>,
        registry: &ModuleRegistry,
    ) -> Self {
        let modules = registry.snapshot();
        Self {
            name: name.into(),
            version: version.into(),
            abi_version: abi_version.into(),
            module_count: modules.len(),
            modules,
        }
    }
}

/// Derive export metadata from the runtime object returned by a native module.
///
/// Plain function entries become [`ExportKind::Function`]; nested namespaces
/// (objects) become [`ExportKind::Namespace`]. Class objects with native
/// constructors/methods are exposed as `Class` plus dotted `Class.method`
/// entries when the object carries a `methods` table; simple legacy maps stay
/// `Value`.
pub fn exports_from_module_object(
    exports: &std::collections::HashMap<String, Value>,
) -> Vec<ModuleExport> {
    let mut out = Vec::new();
    for (key, value) in exports {
        // Internal runtime markers injected by the ABI loader are not public
        // module exports (e.g. the typeof namespace marker on native modules).
        if key.starts_with("__") {
            continue;
        }
        match value {
            Value::NativeFunction(_) | Value::Function(_) | Value::ModuleFunction { .. } => {
                out.push(ModuleExport::new(key.clone(), ExportKind::Function));
            }
            Value::Object(obj) => match &*obj.borrow() {
                ObjectKind::Legacy(map) => {
                    if key
                        .chars()
                        .next()
                        .map(|c| c.is_uppercase())
                        .unwrap_or(false)
                    {
                        out.push(ModuleExport::new(key.clone(), ExportKind::Class));
                        for (member, member_value) in map {
                            if matches!(
                                member_value,
                                Value::NativeFunction(_)
                                    | Value::Function(_)
                                    | Value::ModuleFunction { .. }
                            ) {
                                out.push(ModuleExport::new(
                                    format!("{key}.{member}"),
                                    ExportKind::Method,
                                ));
                            } else if matches!(member_value, Value::Object(_)) {
                                out.push(ModuleExport::new(
                                    format!("{key}.{member}"),
                                    ExportKind::Namespace,
                                ));
                            }
                        }
                    } else {
                        out.push(ModuleExport::new(key.clone(), ExportKind::Namespace));
                        for (member, member_value) in map {
                            if matches!(
                                member_value,
                                Value::NativeFunction(_)
                                    | Value::Function(_)
                                    | Value::ModuleFunction { .. }
                            ) {
                                out.push(ModuleExport::new(
                                    format!("{key}.{member}"),
                                    ExportKind::Function,
                                ));
                            } else {
                                out.push(ModuleExport::new(
                                    format!("{key}.{member}"),
                                    ExportKind::Value,
                                ));
                            }
                        }
                    }
                }
                ObjectKind::Bucket(_) | ObjectKind::Inline(_) => {
                    out.push(ModuleExport::new(key.clone(), ExportKind::Value));
                }
            },
            _ => out.push(ModuleExport::new(key.clone(), ExportKind::Value)),
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out.dedup();
    out
}

/// Build registry metadata for a native / extension module from the loaded
/// export object, the ABI load sidecar and the runtime `source`.
///
/// ABI 1.17+ modules supply `description`/`version`/`category` through
/// [`AbiModuleLoadSidecar::metadata`]; older modules fall back to sensible
/// defaults (`"Native module"`, runtime package version, `"native"`).
pub fn native_module_metadata(
    name: &str,
    exports: &std::collections::HashMap<String, Value>,
    sidecar: &crate::vm::native_loader::AbiModuleLoadSidecar,
    source: ModuleSource,
) -> ModuleMetadata {
    let declared_name = sidecar
        .declared_name
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(name);
    let description = sidecar
        .metadata
        .description
        .clone()
        .unwrap_or_else(|| match source {
            ModuleSource::Extension => "External extension module".to_string(),
            _ => "Native module".to_string(),
        });
    let version = sidecar
        .metadata
        .version
        .clone()
        .unwrap_or_else(|| env!("CARGO_PKG_VERSION").to_string());
    let category = sidecar
        .metadata
        .category
        .clone()
        .unwrap_or_else(|| match source {
            ModuleSource::Extension => "extension".to_string(),
            _ => "native".to_string(),
        });
    let mut meta = ModuleMetadata::new(declared_name, version, source)
        .with_description(description)
        .with_category(category);
    let mut exports = exports_from_module_object(exports);
    // Plugin hook exports (ABI 1.5+ `plugin_hooks`) are runtime dispatch
    // hooks rather than user-facing module members; keep them out of the
    // public export list so `--module-info` reflects callable API surface.
    // Only non-empty names are filtered: "not declared" is represented as
    // None/empty by the loader.
    if let Some(hooks) = &sidecar.plugin_hooks {
        let hook_names: [&str; 6] = [
            hooks.native_plugin_call.as_deref().unwrap_or(""),
            hooks.opaque_type_name.as_deref().unwrap_or(""),
            hooks.opaque_display.as_deref().unwrap_or(""),
            hooks.dataset_len.as_deref().unwrap_or(""),
            hooks.opaque_binop.as_deref().unwrap_or(""),
            hooks.cleanup.as_deref().unwrap_or(""),
        ];
        exports.retain(|e| {
            !hook_names
                .iter()
                .any(|h| !h.is_empty() && *h == e.name.as_str())
        });
    }
    meta.set_exports_sorted(exports);
    meta
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(name: &str) -> ModuleMetadata {
        ModuleMetadata::new(name, "1.0.0", ModuleSource::Builtin)
            .with_description("sample module")
            .with_category("test")
            .with_exports(vec![ModuleExport::new("run", ExportKind::Function)])
    }

    #[test]
    fn empty_registry_reports_no_modules() {
        let reg = ModuleRegistry::new();
        assert!(reg.is_empty());
        assert_eq!(reg.len(), 0);
        assert_eq!(reg.list().len(), 0);
        assert_eq!(NO_MODULES_MESSAGE, "No modules registered.");
    }

    #[test]
    fn register_rejects_duplicate_names() {
        let mut reg = ModuleRegistry::new();
        reg.register(sample("alpha")).unwrap();
        let err = reg.register(sample("alpha")).unwrap_err();
        assert_eq!(err.name, "alpha");
        assert_eq!(reg.len(), 1);
    }

    #[test]
    fn list_is_sorted_and_snapshot_serializes() {
        let mut reg = ModuleRegistry::new();
        reg.register(sample("zeta")).unwrap();
        reg.register(sample("alpha")).unwrap();
        assert_eq!(reg.names(), vec!["alpha", "zeta"]);

        let json = serde_json::to_value(ModuleListJson::from_registry(&reg)).unwrap();
        assert_eq!(json["count"], 2);
        assert_eq!(json["modules"][0]["name"], "alpha");
        assert_eq!(json["modules"][0]["source"], "builtin");
        assert_eq!(json["modules"][0]["exports"][0]["kind"], "function");
    }

    #[test]
    fn unknown_module_message_matches_contract() {
        assert_eq!(
            unknown_module_error("unknown"),
            "Error: Module 'unknown' is not registered."
        );
    }

    #[test]
    fn metadata_json_roundtrip() {
        let meta = sample("alpha");
        let text = serde_json::to_string(&meta).unwrap();
        let back: ModuleMetadata = serde_json::from_str(&text).unwrap();
        assert_eq!(meta, back);
    }
}
