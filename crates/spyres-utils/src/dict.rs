// SPDX-License-Identifier: GPL-3.0-or-later
//! String-keyed (`IntegerDict`) and integer-pair-keyed (`IntegerIdict`) dictionaries.

use std::collections::BTreeMap;

/// Stored key length, `maxlen_key_string` (`utils/public/utils_def.f90:33`).
pub const MAXLEN_KEY_STRING: usize = 50;

/// String-keyed integer dictionary matching upstream MESA `integer_dict`.
///
/// `node% key = key` stores the key in `character(len=50)`, truncating a
/// longer key, and `node% key == key` compares with blank padding
/// (`utils/private/utils_dict.f90:101-141, 273-310`). So a key is stored as
/// its first 50 bytes without trailing blanks, a lookup key matches when it
/// equals that after removing trailing blanks (tabs are significant), and a
/// lookup key longer than 50 bytes after that never matches (#665).
/// Upstream's comment `error if len_trim(key) > maxlen_key_string`
/// (`utils/public/utils_lib.f90:677, 687`) is not implemented upstream;
/// the truncation is reproduced (deferred #677).
///
/// # Examples
/// ```
/// use spyres_utils::IntegerDict;
///
/// let mut dict = IntegerDict::new();
/// assert!(!dict.define_and_report_duplicates("he4", 1));
/// assert!(dict.define_and_report_duplicates("he4", 2));
/// assert_eq!(dict.lookup("he4"), Some(2));
/// ```
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IntegerDict {
    map: BTreeMap<String, i64>,
}

impl IntegerDict {
    /// Construct an empty [`IntegerDict`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
        }
    }

    /// Define `key -> value` and return `true` if `key` was already present.
    ///
    /// When `key` already exists, its previous value is overwritten by `value`
    /// without allocating a new key string.
    pub fn define_and_report_duplicates(
        &mut self,
        key: &str,
        value: i64,
    ) -> bool {
        let stored = stored_key(key);
        if let Some(slot) = self.map.get_mut(&stored) {
            *slot = value;
            return true;
        }
        self.map.insert(stored, value);
        false
    }

    /// Define `key -> value`, overwriting any existing value.
    pub fn define(&mut self, key: &str, value: i64) {
        let _ = self.define_and_report_duplicates(key, value);
    }

    /// Compatibility hook for upstream MESA `integer_dict_create_hash`.
    pub const fn create_hash(&mut self) {}

    /// Look up the integer value associated with `key`.
    #[must_use]
    pub fn lookup(&self, key: &str) -> Option<i64> {
        let probe = key.trim_end_matches(' ');
        if probe.len() > MAXLEN_KEY_STRING {
            return None;
        }
        self.map.get(probe).copied()
    }

    /// Return the number of entries in the dictionary.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Return `true` if the dictionary contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Return all `(key, value)` pairs in lexicographical key order.
    #[must_use]
    pub fn entries(&self) -> Vec<(String, i64)> {
        self.map.iter().map(|(k, &v)| (k.clone(), v)).collect()
    }
}

/// `node% key = key` into `character(len=maxlen_key_string)`: the first 50
/// bytes, without the blank padding.
fn stored_key(key: &str) -> String {
    let bytes = key.as_bytes();
    let cut = &bytes[..bytes.len().min(MAXLEN_KEY_STRING)];
    String::from_utf8_lossy(cut)
        .trim_end_matches(' ')
        .to_owned()
}

/// Ordered integer-pair `(k1, k2)` dictionary matching upstream MESA
/// `integer_idict`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct IntegerIdict {
    map: BTreeMap<(i64, i64), i64>,
}

impl IntegerIdict {
    /// Construct an empty [`IntegerIdict`].
    #[must_use]
    pub const fn new() -> Self {
        Self {
            map: BTreeMap::new(),
        }
    }

    /// Define `(k1, k2) -> value` and return `true` if `(k1, k2)` was already
    /// present.
    pub fn define_and_report_duplicates(
        &mut self,
        k1: i64,
        k2: i64,
        value: i64,
    ) -> bool {
        self.map.insert((k1, k2), value).is_some()
    }

    /// Define `(k1, k2) -> value`, overwriting any existing value.
    pub fn define(&mut self, k1: i64, k2: i64, value: i64) {
        let _ = self.define_and_report_duplicates(k1, k2, value);
    }

    /// Compatibility hook for upstream MESA `integer_idict_create_hash`.
    pub const fn create_hash(&mut self) {}

    /// Look up the integer value associated with `(k1, k2)`.
    #[must_use]
    pub fn lookup(&self, k1: i64, k2: i64) -> Option<i64> {
        self.map.get(&(k1, k2)).copied()
    }

    /// Return the number of entries in the dictionary.
    #[must_use]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Return `true` if the dictionary contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Return all `(k1, k2, value)` entries in lexicographical key order.
    #[must_use]
    pub fn entries(&self) -> Vec<(i64, i64, i64)> {
        self.map.iter().map(|(&(k1, k2), &v)| (k1, k2, v)).collect()
    }
}
