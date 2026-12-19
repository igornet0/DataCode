//! `net.schema` — validator descriptors (`Int`, `Float`, `Str`, `Bool`, `Optional`, `List`, `Dict`).
//!
//! Validators are host objects carrying constraints; used as parameter annotations and as
//! runtime validators for path/query/body fields (invalid data → 422).

pub mod natives;
pub mod validation;

pub use natives::*;
