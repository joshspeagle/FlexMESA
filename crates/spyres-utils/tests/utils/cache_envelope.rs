// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration tests for versioned, SHA-256-verified runtime cache envelopes
//! and cache/data directory separation.

use std::fs;
use std::io::Read;
use std::sync::Mutex;

use spyres_utils::cache_envelope::{
    open_preverified_cache_streaming, open_verified_cache_streaming,
    read_verified_cache, write_verified_cache_atomic,
    CACHE_ENVELOPE_HEADER_BYTES,
};
use spyres_utils::sha256::compute_sha256_bytes;
use spyres_utils::{
    is_runtime_cache_disabled, resolve_spyres_cache_dir,
    resolve_spyres_data_dir,
};

static ENV_LOCK: Mutex<()> = Mutex::new(());

#[test]
fn test_verified_cache_roundtrip_and_corruption_detection() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_cenv_test_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    let cache_file = dir.join("sample.bin");
    let src_sha = compute_sha256_bytes(b"upstream-raw-slice-v1");
    let payload = b"FMDT4D01_PAYLOAD_DATA";

    write_verified_cache_atomic(&cache_file, 1, b"FMDT4D01", &src_sha, payload)
        .expect("write verified cache");
    let recovered = read_verified_cache(&cache_file, 1, b"FMDT4D01", &src_sha)
        .expect("read verified cache");
    assert_eq!(recovered, payload);

    // Wrong source hash rejected
    let other_src = compute_sha256_bytes(b"other");
    let err = read_verified_cache(&cache_file, 1, b"FMDT4D01", &other_src)
        .expect_err("source mismatch must fail");
    assert!(err.contains("source SHA-256 mismatch"));

    // Wrong builder version rejected
    let err = read_verified_cache(&cache_file, 2, b"FMDT4D01", &src_sha)
        .expect_err("builder version mismatch must fail");
    assert!(err.contains("builder version mismatch"));

    // Wrong payload tag rejected
    let err = read_verified_cache(&cache_file, 1, b"FMCMS001", &src_sha)
        .expect_err("tag mismatch must fail");
    assert!(err.contains("payload tag mismatch"));

    // Single-bit payload flip detected
    let mut flipped = fs::read(&cache_file).expect("read raw");
    let last = flipped.len() - 1;
    flipped[last] ^= 0x01;
    fs::write(&cache_file, &flipped).expect("write flipped");
    let err = read_verified_cache(&cache_file, 1, b"FMDT4D01", &src_sha)
        .expect_err("bit flip must fail");
    assert!(err.contains("SHA-256 mismatch"));

    // Trailing bytes rejected
    write_verified_cache_atomic(&cache_file, 1, b"FMDT4D01", &src_sha, payload)
        .expect("rewrite");
    let mut extended = fs::read(&cache_file).expect("read");
    extended.push(0xAA);
    fs::write(&cache_file, &extended).expect("write extended");
    let err = read_verified_cache(&cache_file, 1, b"FMDT4D01", &src_sha)
        .expect_err("trailing byte must fail");
    assert!(err.contains("length mismatch"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_resolve_cache_dir_separate_from_data_dir_and_disable_flag() {
    let _guard = ENV_LOCK.lock().expect("env lock");
    let prev_data = std::env::var_os("SPYRES_DATA_DIR");
    let prev_cache = std::env::var_os("SPYRES_CACHE_DIR");
    let prev_dis = std::env::var_os("SPYRES_DISABLE_RUNTIME_CACHE");

    let fake_data = std::env::temp_dir().join("fm_data_only");
    let fake_cache = std::env::temp_dir().join("fm_cache_root");
    std::env::set_var("SPYRES_DATA_DIR", &fake_data);
    std::env::remove_var("SPYRES_CACHE_DIR");
    std::env::remove_var("SPYRES_DISABLE_RUNTIME_CACHE");

    assert_eq!(resolve_spyres_data_dir(), fake_data);
    let cache = resolve_spyres_cache_dir().expect("cache enabled");
    assert!(!cache.starts_with(&fake_data));
    assert!(cache.ends_with("v1"));
    assert!(!is_runtime_cache_disabled());

    std::env::set_var("SPYRES_CACHE_DIR", &fake_cache);
    assert_eq!(resolve_spyres_cache_dir(), Some(fake_cache.join("v1")));
    std::env::set_var("SPYRES_CACHE_DIR", fake_cache.join("v1"));
    assert_eq!(resolve_spyres_cache_dir(), Some(fake_cache.join("v1")));

    // Overlapping cache_dir and data_dir must never resolve inside data_dir
    std::env::set_var("SPYRES_CACHE_DIR", &fake_data);
    assert_eq!(resolve_spyres_cache_dir(), None);
    std::env::set_var("SPYRES_CACHE_DIR", fake_data.join("sub"));
    assert_eq!(resolve_spyres_cache_dir(), None);
    std::env::set_var("SPYRES_CACHE_DIR", &fake_cache);
    std::env::set_var("SPYRES_DATA_DIR", fake_cache.join("v1").join("data"));
    assert_eq!(resolve_spyres_cache_dir(), None);
    std::env::set_var("SPYRES_DATA_DIR", &fake_data);

    std::env::set_var("SPYRES_DISABLE_RUNTIME_CACHE", "1");
    assert!(is_runtime_cache_disabled());
    assert_eq!(resolve_spyres_cache_dir(), None);

    // Restore env
    match prev_data {
        Some(v) => std::env::set_var("SPYRES_DATA_DIR", v),
        None => std::env::remove_var("SPYRES_DATA_DIR"),
    }
    match prev_cache {
        Some(v) => std::env::set_var("SPYRES_CACHE_DIR", v),
        None => std::env::remove_var("SPYRES_CACHE_DIR"),
    }
    match prev_dis {
        Some(v) => std::env::set_var("SPYRES_DISABLE_RUNTIME_CACHE", v),
        None => std::env::remove_var("SPYRES_DISABLE_RUNTIME_CACHE"),
    }
}

#[test]
fn test_streaming_cache_verification_roundtrip_and_corruption_detection() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_cenv_stream_test_{}", std::process::id()));
    let _ = fs::create_dir_all(&dir);
    let cache_file = dir.join("stream_sample.bin");
    let src_sha = compute_sha256_bytes(b"upstream-raw-slice-v1");
    let payload = vec![0x5A_u8; 300 * 1024 + 17];

    write_verified_cache_atomic(
        &cache_file,
        1,
        b"FMDT4D01",
        &src_sha,
        &payload,
    )
    .expect("write verified cache");

    let (mut reader, payload_len) =
        open_verified_cache_streaming(&cache_file, 1, b"FMDT4D01", &src_sha)
            .expect("streaming open verified cache");
    assert_eq!(payload_len, payload.len() as u64);
    let mut recovered = Vec::new();
    reader.read_to_end(&mut recovered).expect("read payload");
    assert_eq!(recovered, payload);

    let (mut pre_reader, pre_len) =
        open_preverified_cache_streaming(&cache_file, 1, b"FMDT4D01")
            .expect("preverified open");
    assert_eq!(pre_len, payload.len() as u64);
    let mut pre_recovered = Vec::new();
    pre_reader
        .read_to_end(&mut pre_recovered)
        .expect("read preverified");
    assert_eq!(pre_recovered, payload);

    let other_src = compute_sha256_bytes(b"other");
    let err =
        open_verified_cache_streaming(&cache_file, 1, b"FMDT4D01", &other_src)
            .expect_err("source mismatch must fail");
    assert!(err.contains("source SHA-256 mismatch"));

    // Single-bit payload flip detected during streaming hash.
    let mut flipped = fs::read(&cache_file).expect("read raw");
    let mid = CACHE_ENVELOPE_HEADER_BYTES + 128 * 1024;
    flipped[mid] ^= 0x01;
    fs::write(&cache_file, &flipped).expect("write flipped");
    let err =
        open_verified_cache_streaming(&cache_file, 1, b"FMDT4D01", &src_sha)
            .expect_err("bit flip must fail");
    assert!(err.contains("SHA-256 mismatch"));

    // Truncated header rejected.
    fs::write(&cache_file, &flipped[..16]).expect("write short");
    let err =
        open_verified_cache_streaming(&cache_file, 1, b"FMDT4D01", &src_sha)
            .expect_err("truncated header must fail");
    assert!(err.contains("truncated runtime cache header"));

    let _ = fs::remove_dir_all(&dir);
}
