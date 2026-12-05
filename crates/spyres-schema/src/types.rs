// SPDX-License-Identifier: GPL-3.0-or-later
//! Core schema types and error definitions for MESA `.defaults` and `*_columns.list` files.

use std::fmt;

/// Fortran scalar control type in a MESA `.defaults` or `inlist` file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlType {
    /// Fortran `logical` (`.true.` or `.false.`).
    Logical,
    /// Fortran `integer` (`i64`).
    Integer,
    /// Fortran `real(dp)` (`f64`).
    Float,
    /// Fortran `character(len=*)` (`String`).
    String,
}

/// Parsed scalar control value from a MESA `.defaults` or `inlist` file.
#[derive(Clone, Debug, PartialEq)]
pub enum ControlValue {
    /// Boolean control value.
    Logical(bool),
    /// 64-bit signed integer control value.
    Integer(i64),
    /// IEEE-754 double-precision (`f64`) control value.
    Float(f64),
    /// String control value.
    String(String),
}

impl ControlValue {
    /// Return the [`ControlType`] corresponding to this [`ControlValue`].
    #[must_use]
    pub const fn control_type(&self) -> ControlType {
        match self {
            Self::Logical(_) => ControlType::Logical,
            Self::Integer(_) => ControlType::Integer,
            Self::Float(_) => ControlType::Float,
            Self::String(_) => ControlType::String,
        }
    }
}

/// Single control parameter definition parsed from a MESA `.defaults` file.
#[derive(Clone, Debug, PartialEq)]
pub struct ControlDefault {
    /// Canonical control identifier (for example, `use_PC`).
    pub name: String,
    /// Parsed [`ControlType`] of the default literal.
    pub control_type: ControlType,
    /// Default scalar or broadcast value.
    pub default_value: ControlValue,
    /// Whether the control is declared as an array (`(:)` or `(idx)`).
    pub is_array: bool,
    /// Per-index element overrides `(subscript, value)`.
    pub element_overrides: Vec<(String, ControlValue)>,
    /// Active underlined section heading preceding this control.
    pub section: String,
    /// Documentation comment block preceding this control.
    pub doc: String,
    /// 1-based line number in the `.defaults` file.
    pub line_number: usize,
}

/// Single active column or directive from a MESA `*_columns.list` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ColumnEntry {
    /// Column name or directive (for example, `model_number` or `star_age`).
    pub name: String,
    /// Active `!#` or `!##` section heading preceding this column.
    pub section: String,
    /// Inline trailing comment describing units or meaning.
    pub comment: String,
    /// 1-based line number in the `*_columns.list` file.
    pub line_number: usize,
}

/// Error returned when parsing or validating `.defaults` or `inlist` files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchemaError {
    /// An I/O error occurred while reading a file from disk.
    IoError {
        /// Human-readable I/O error message.
        message: String,
    },
    /// A `.defaults` or `inlist` line could not be parsed.
    ParseError {
        /// 1-based line number where parsing failed.
        line_number: usize,
        /// Description of the syntax or literal error.
        message: String,
    },
    /// A namelist assignment referenced an unknown control name.
    UnknownControl {
        /// Namelist block name.
        namelist: String,
        /// Unrecognized control name.
        control: String,
        /// 1-based line number of the assignment.
        line_number: usize,
    },
    /// A namelist assignment violated the control's type or dimensionality.
    ValidationError {
        /// Control parameter name.
        control: String,
        /// 1-based line number of the assignment.
        line_number: usize,
        /// Detailed reason for the type or subscript failure.
        message: String,
    },
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IoError { message } => write!(f, "I/O error: {message}"),
            Self::ParseError {
                line_number,
                message,
            } => write!(f, "line {line_number}: {message}"),
            Self::UnknownControl {
                namelist,
                control,
                line_number,
            } => write!(
                f,
                "unknown control {control:?} in '&{namelist}' at line \
                 {line_number}"
            ),
            Self::ValidationError {
                control,
                line_number,
                message,
            } => {
                write!(
                    f,
                    "control {control:?} at line {line_number}: {message}"
                )
            }
        }
    }
}

impl std::error::Error for SchemaError {}
