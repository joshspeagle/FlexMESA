// SPDX-License-Identifier: GPL-3.0-or-later
//! Environment flag helpers for runtime caching and zero-skip checks.

/// Return `true` when `SPYRES_DISABLE_RUNTIME_CACHE` disables derived runtime caches.
#[must_use]
pub fn is_runtime_cache_disabled() -> bool {
    std::env::var("SPYRES_DISABLE_RUNTIME_CACHE").is_ok_and(|val| {
        matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// Return `true` when an environment override explicitly disables zero-skip
/// enforcement (`"0"`, `"false"`, `"no"`, or `"off"`).
#[must_use]
pub fn is_zero_skips_opt_out(raw: Option<&str>) -> bool {
    raw.is_some_and(|val| {
        matches!(
            val.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    })
}

/// Return `true` unless `SPYRES_REQUIRE_ZERO_SKIPS` is explicitly opted out.
#[must_use]
pub fn require_zero_skips_enabled() -> bool {
    let val = std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").ok();
    !is_zero_skips_opt_out(val.as_deref())
}
