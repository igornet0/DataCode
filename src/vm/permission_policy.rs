//! Sandbox policy for the built-in `system` module (Phase A: default allow-all; Restricted blocks unsafe ops).

/// Policy applied by [`crate::vm::Vm::can_system_permission`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PermissionPolicy {
    /// All `system` capabilities allowed (default, matches pre-sandbox behavior).
    #[default]
    AllowAll,
    /// Denies `fs.read`, `fs.write`, `process.exec`, and `env.write` (`set_env`).
    Restricted,
}

impl PermissionPolicy {
    /// Known permission keys used by `system.permissions` and internal checks.
    pub const FS_READ: &'static str = "fs.read";
    pub const FS_WRITE: &'static str = "fs.write";
    pub const PROCESS_EXEC: &'static str = "process.exec";
    pub const ENV_WRITE: &'static str = "env.write";
    /// Outbound HTTP via the built-in `net.http` namespace.
    pub const NET_HTTP: &'static str = "net.http";
    /// Browser automation via the external `web.browser` module (DataWeb).
    pub const NET_BROWSER: &'static str = "net.browser";
}

const RESTRICTED_DENIED: &[&str] = &[
    PermissionPolicy::FS_READ,
    PermissionPolicy::FS_WRITE,
    PermissionPolicy::PROCESS_EXEC,
    PermissionPolicy::ENV_WRITE,
    PermissionPolicy::NET_HTTP,
    PermissionPolicy::NET_BROWSER,
];

/// True if `perm` is allowed under `policy` (used by [`crate::vm::Vm::can_system_permission`]).
///
/// Permission keys are `net.http` for built-in networking and `net.browser` for
/// browser automation. There are no `web.*` aliases: `web` is a separate
/// optional module and key spellings follow the single `net.*` policy.
pub fn is_permission_allowed(policy: PermissionPolicy, perm: &str) -> bool {
    match policy {
        PermissionPolicy::AllowAll => true,
        PermissionPolicy::Restricted => !RESTRICTED_DENIED.contains(&perm),
    }
}
