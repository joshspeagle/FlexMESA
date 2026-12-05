// SPDX-License-Identifier: GPL-3.0-or-later
//! Physics table `SHA-256` manifest, `.safetensors` I/O, and MESA converters.
//!
//! Provides:
//! 1. [`TableArtifact`] and [`parse_manifest_text`], [`parse_manifest_file`],
//!    and [`load_default_manifest`] for parsing `manifest.toml` table
//!    integrity declarations.
//! 2. [`sha256`] for pure Safe Rust FIPS 180-4 `SHA-256` hashing and file
//!    verification.
//! 3. [`safetensors`] for reading and writing `F64` (`f64`) and `I64` (`i64`)
//!    `.safetensors` bundles byte-for-byte compatible with Python
//!    `safetensors.numpy`.
//! 4. [`converters`] for converting MESA `lodders03.data`, `isotopes.data`, and
//!    `helm_table.dat` ASCII tables into row-major `.safetensors` bundles.

pub mod converters;
mod error;
mod json_cursor;
mod manifest;
pub mod safetensors;
pub mod sha256;

pub use error::DataError;
pub use manifest::{
    load_default_manifest, parse_manifest_file, parse_manifest_text,
    TableArtifact,
};
