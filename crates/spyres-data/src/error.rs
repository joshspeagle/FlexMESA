// SPDX-License-Identifier: GPL-3.0-or-later
//! Error enum for physics table manifest, `SHA-256`, and `.safetensors` operations.

use std::fmt;

/// Error returned by manifest parsing, `SHA-256` checks, or `.safetensors` I/O.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DataError {
    /// File could not be read or written on disk.
    IoError {
        /// File path string.
        path: String,
        /// Underlying OS I/O error message.
        message: String,
    },
    /// Syntax error while parsing `manifest.toml`, JSON, or ASCII tables.
    ParseError(String),
    /// Schema, dtype, shape, or finiteness validation failure.
    ValidationError(String),
    /// Computed `SHA-256` digest did not match the expected manifest digest.
    ChecksumMismatch {
        /// File path string.
        path: String,
        /// Expected 64-character lowercase hex digest.
        expected: String,
        /// Actual computed 64-character lowercase hex digest.
        actual: String,
    },
}

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IoError { path, message } => {
                write!(f, "failed to access {path:?}: {message}")
            }
            Self::ParseError(msg) => write!(f, "data parse error: {msg}"),
            Self::ValidationError(msg) => {
                write!(f, "data validation error: {msg}")
            }
            Self::ChecksumMismatch {
                path,
                expected,
                actual,
            } => write!(
                f,
                "SHA-256 mismatch for {path:?}: \
                 expected {expected}, got {actual}"
            ),
        }
    }
}

impl std::error::Error for DataError {}
