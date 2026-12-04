// SPDX-License-Identifier: GPL-3.0-or-later
//! Upstream MESA `26.4.1` radial `LOGS/profileN.data` and `LOGS/profiles.index`
//! column parser, evaluator, and priority-evicting index manager
//! (`star/private/profile.f90`, `star/private/profile_getval.f90`,
//! and `star/defaults/profile_columns.list`).

pub mod columns;
pub mod eval;
pub mod writer;

pub use self::columns::{
    default_star_profile_specs, parse_star_profile_columns,
    resolve_star_profile_columns, ProfileColumnSpec,
    DEFAULT_STAR_PROFILE_COLUMNS_TEXT,
};
pub use self::writer::{
    format_star_profile_text, format_star_profile_text_checked,
    format_star_profile_text_with_extras, ProfilesIndex, ProfilesIndexEntry,
};
