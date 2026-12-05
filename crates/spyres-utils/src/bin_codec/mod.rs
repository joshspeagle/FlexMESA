// SPDX-License-Identifier: GPL-3.0-or-later
//! Deterministic IEEE-754 little-endian binary `serde` codec for exact
//! checkpoint serialization without hand-enumerated field codecs.

use std::fmt;

use serde::de::{self, DeserializeOwned};
use serde::ser::{self, Serialize};

mod decode;
mod encode;

use decode::BinDeserializer;
use encode::BinSerializer;

/// Errors produced by [`to_bytes`] and [`from_bytes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BinCodecError {
    /// Serializer or deserializer hit a custom `serde` error message.
    Message(String),
    /// Input byte slice ended before a complete value could be decoded.
    UnexpectedEof,
    /// Trailing unconsumed bytes remained after decoding the root value.
    TrailingBytes {
        /// Number of trailing bytes after the decoded payload.
        remaining: usize,
    },
    /// Malformed discriminant, sequence length, boolean, char, or UTF-8 string.
    InvalidEncoding(String),
    /// Sequence/map length missing during serialization.
    UnknownLength,
}

impl fmt::Display for BinCodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Message(msg) => f.write_str(msg),
            Self::UnexpectedEof => {
                f.write_str("unexpected end of binary stream")
            }
            Self::TrailingBytes { remaining } => write!(
                f,
                "trailing garbage bytes in binary stream ({remaining} bytes)"
            ),
            Self::InvalidEncoding(msg) => {
                write!(f, "invalid binary encoding: {msg}")
            }
            Self::UnknownLength => {
                f.write_str("binary codec requires known-length sequences/maps")
            }
        }
    }
}

impl std::error::Error for BinCodecError {}

impl ser::Error for BinCodecError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::Message(msg.to_string())
    }
}

impl de::Error for BinCodecError {
    fn custom<T: fmt::Display>(msg: T) -> Self {
        Self::Message(msg.to_string())
    }
}

/// Encodes `value` into deterministic IEEE-754 little-endian binary bytes.
///
/// # Errors
/// Returns [`BinCodecError`] if `value` contains unknown-length sequences/maps
/// or fails `Serialize`.
pub fn to_bytes<T: Serialize + ?Sized>(
    value: &T,
) -> Result<Vec<u8>, BinCodecError> {
    let mut ser = BinSerializer {
        out: Vec::with_capacity(256),
    };
    value.serialize(&mut ser)?;
    Ok(ser.out)
}

/// Decodes an instance of `T` from exact bytes produced by [`to_bytes`],
/// rejecting truncated inputs or trailing unconsumed bytes.
///
/// # Errors
/// Returns [`BinCodecError`] on EOF, malformed encoding, or trailing bytes.
pub fn from_bytes<T: DeserializeOwned>(
    bytes: &[u8],
) -> Result<T, BinCodecError> {
    let mut de = BinDeserializer {
        input: bytes,
        pos: 0,
    };
    let val = T::deserialize(&mut de)?;
    if de.pos != de.input.len() {
        return Err(BinCodecError::TrailingBytes {
            remaining: de.input.len() - de.pos,
        });
    }
    Ok(val)
}

/// Byte length of the shared versioned checkpoint envelope (`magic[8] + version[4] + mode_tag[1]`).
const FRAMED_HEADER_LEN: usize = 8 + 4 + 1;

/// Prepends the 13-byte versioned envelope (`magic + version_le + mode_tag`) to
/// serialized checkpoint payload bytes.
#[must_use]
pub fn encode_framed_bytes(
    magic: &[u8; 8],
    version: u32,
    mode_tag: u8,
    payload: &[u8],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(FRAMED_HEADER_LEN + payload.len());
    out.extend_from_slice(magic);
    out.extend_from_slice(&version.to_le_bytes());
    out.push(mode_tag);
    out.extend_from_slice(payload);
    out
}

/// Validates a 13-byte checkpoint envelope against `expected_magic` and
/// `expected_version`, returning `(mode_tag, payload_slice)`.
///
/// # Errors
/// Returns a descriptive error naming `label` if the header is truncated,
/// magic bytes do not match, or the stored format version differs.
pub fn decode_framed_header<'a>(
    bytes: &'a [u8],
    expected_magic: &[u8; 8],
    expected_version: u32,
    label: &str,
) -> Result<(u8, &'a [u8]), String> {
    if bytes.len() < FRAMED_HEADER_LEN {
        return Err(format!("{label} EOF header"));
    }
    if &bytes[..8] != expected_magic {
        return Err(format!("invalid {label} magic bytes"));
    }
    let ver_bytes: [u8; 4] = bytes[8..12]
        .try_into()
        .map_err(|_| format!("{label} EOF version"))?;
    let version = u32::from_le_bytes(ver_bytes);
    if version != expected_version {
        return Err(format!(
            "unsupported {label} version {version} (expected {expected_version})"
        ));
    }
    Ok((bytes[12], &bytes[FRAMED_HEADER_LEN..]))
}
