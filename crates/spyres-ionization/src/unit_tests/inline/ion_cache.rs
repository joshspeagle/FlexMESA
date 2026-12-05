use std::fs;
use std::path::{Path, PathBuf};

use spyres_utils::cache_envelope::write_verified_cache_atomic;
use spyres_utils::sha256::compute_sha256_bytes;

use crate::ion_ascii::ion_table_filename;
use crate::ion_table_load::{IonTableGrid, ION_HEADER_TINY, ION_MIN_VERSION};
use crate::{IonError, ION_XS, ION_ZS, NUM_ION_XS_FOR_Z};

use super::*;

#[test]
fn test_ion_cache_isolates_from_data_dir_and_rejects_corruption() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_ion_cache_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let data_dir = dir.join("data");
    let cache_dir = dir.join("cache");
    let cache_v1 = cache_dir.join("v1");
    fs::create_dir_all(&data_dir).expect("mkdir data");

    let g_uncached = IonTableGrid::load_or_verify_cache_in(None, None)
        .expect("build embedded ion grid with cache disabled");
    assert!(!cache_dir.exists());
    assert!(!data_dir.join("ionization_full.bin").exists());

    let g1 = IonTableGrid::load_or_verify_cache_in(None, Some(&cache_v1))
        .expect("build and cache embedded ion grid");
    assert_eq!(g_uncached.num_log_qs, g1.num_log_qs);
    assert!(!data_dir.join("ionization_full.bin").exists());

    let ion_cache_dir = cache_v1.join("ionization");
    let entries: Vec<PathBuf> = fs::read_dir(&ion_cache_dir)
        .expect("read ion cache dir")
        .filter_map(|e| e.ok().map(|x| x.path()))
        .collect();
    assert_eq!(entries.len(), 1);

    let g2 = IonTableGrid::load_or_verify_cache_in(None, Some(&cache_v1))
        .expect("reload verified ion cache");
    assert_eq!(g1.num_log_qs, g2.num_log_qs);

    // Corrupt 1 byte in runtime cache -> must error instead of panicking
    let mut corrupt = fs::read(&entries[0]).expect("read ion cache");
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0x01;
    fs::write(&entries[0], &corrupt).expect("write corrupt cache");
    let err = IonTableGrid::load_or_verify_cache_in(None, Some(&cache_v1))
        .expect_err("corrupt ion cache must error");
    assert!(
        matches!(err, IonError::Io(_)),
        "expected IonError::Io, got {err:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_ion_cache_v2_path_ignores_stale_v1_and_rejects_v2_builder_mismatch() {
    let dir = std::env::temp_dir()
        .join(format!("spyres_ion_cache_v2_{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    let cache_v1 = dir.join("cache").join("v1");
    let sha = compute_sha256_bytes(ION_TABLES_FULL_BIN);

    // Plant a legacy v1 filename (without `.v2.`); v2 loader must ignore it
    // rather than failing or reading stale pre-fix spline coefficients.
    let ion_dir = cache_v1.join("ionization");
    fs::create_dir_all(&ion_dir).expect("mkdir ion cache dir");
    let stale_v1_path =
        ion_dir.join(format!("ionization_full.{}.bin", &sha[..16]));
    fs::write(&stale_v1_path, b"stale_v1_pre_2206693f_payload")
        .expect("write stale v1");

    let grid = IonTableGrid::load_or_verify_cache_in(None, Some(&cache_v1))
        .expect("rebuild v2 ion cache ignoring stale v1");
    assert!(
        stale_v1_path.is_file(),
        "stale v1 file should remain intact"
    );

    let v2_path = ion_cache_path(&cache_v1, &sha);
    assert!(v2_path.is_file(), "expected v2 cache file at {v2_path:?}");
    assert!(
        v2_path
            .file_name()
            .is_some_and(|n| n.to_string_lossy().ends_with(".v2.bin")),
        "unexpected v2 filename: {v2_path:?}"
    );

    // Overwrite the `.v2.bin` path with builder_version = 1 inside a valid
    // envelope -> verified reader must still fail loudly on version mismatch.
    write_verified_cache_atomic(
        &v2_path,
        1,
        ION_CACHE_MAGIC,
        &sha,
        &grid.encode_cache_payload().expect("encode ion payload"),
    )
    .expect("overwrite v2 cache with builder_version=1");
    let err = IonTableGrid::load_or_verify_cache_in(None, Some(&cache_v1))
        .expect_err("v2 path with builder_version=1 must fail loudly");
    assert!(
        matches!(err, IonError::Io(ref msg) if msg.contains("builder version mismatch")),
        "expected IonError::Io builder version mismatch, got {err:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn test_ion_decode_cache_payload_rejects_malformed_inputs_without_panic() {
    assert!(matches!(
        IonTableGrid::decode_cache_payload(&[]),
        Err(IonError::Io(_))
    ));
    assert!(matches!(
        IonTableGrid::decode_cache_payload(b"BADMAGIC_PADDING"),
        Err(IonError::Io(_))
    ));
}

fn populate_all_22_ion_tables(dir: &Path) {
    fs::create_dir_all(dir).expect("mkdir ion dir");
    for (&z, &n_xs) in ION_ZS.iter().zip(NUM_ION_XS_FOR_Z.iter()) {
        for &x in ION_XS.iter().take(n_xs) {
            let p = ion_table_filename(dir, "ion", "", z, x);
            fs::write(p, b"placeholder\n").expect("write ion stub");
        }
    }
}

fn table_parse_detail(err: &IonError) -> (String, String) {
    match err {
        IonError::TableParse { path, detail } => (path.clone(), detail.clone()),
        other => panic!("expected IonError::TableParse, got {other:?}"),
    }
}

#[test]
fn test_embedded_manifest_matches_fmion001_payload_and_sha256() {
    let m = embedded_ion_manifest().expect("embedded manifest parses");
    assert_eq!(m.sha256, compute_sha256_bytes(ION_TABLES_FULL_BIN));
    assert_eq!(m.size_bytes, ION_TABLES_FULL_BIN.len());
    assert_eq!(
        parse_fmion001_header(ION_TABLES_FULL_BIN).expect("header"),
        (m.num_tables, m.num_vals, m.num_log_qs, m.num_log_ts)
    );
    // MESA star_job.defaults:2813 sets ionization_Z1_suffix = '', the
    // suffix used by resolve_ion_data_dir_from for external tables.
    assert_eq!(m.z1_suffix, "");
    assert!(m.ion_version >= ION_MIN_VERSION);
    assert_eq!(m.value_scale, 1000);
    // Grid nodes implied by min, spacing and count reach the recorded
    // maxima of the MESA 26.4.1 headers within upstream tiny.
    #[allow(clippy::cast_precision_loss)]
    let (q_end, t_end) = (
        m.log_q_min + (m.num_log_qs - 1) as f64 * m.del_log_q,
        m.log_t_min + (m.num_log_ts - 1) as f64 * m.del_log_t,
    );
    assert!((q_end - m.log_q_max).abs() <= ION_HEADER_TINY);
    assert!((t_end - m.log_t_max).abs() <= ION_HEADER_TINY);
    let grid = IonTableGrid::try_from_embedded_full().expect("embedded");
    assert_eq!(grid.log_q_min.to_bits(), m.log_q_min.to_bits());
    assert_eq!(grid.del_log_q.to_bits(), m.del_log_q.to_bits());
    assert_eq!(grid.log_t_min.to_bits(), m.log_t_min.to_bits());
    assert_eq!(grid.del_log_t.to_bits(), m.del_log_t.to_bits());
}

#[test]
fn test_manifest_parser_rejects_missing_or_non_finite_fields() {
    let good = ION_TABLES_FULL_MANIFEST;
    assert!(EmbeddedIonManifest::parse(good).is_ok());
    for (from, to) in [
        ("format = \"FMION001\"", "format = \"FMION999\""),
        ("del_log_q = 0.09", "del_log_q = nan"),
        ("log_t_min = 2.1", "log_t_min = inf"),
        ("value_scale = 1000", "value_scale = 0"),
        ("num_log_qs = 175", "num_log_qs = -175"),
        ("z1_suffix = \"\"", "z1_suffix = ''"),
        ("ion_version = 51\n", ""),
    ] {
        assert!(good.contains(from), "fixture lacks '{from}'");
        let bad = good.replacen(from, to, 1);
        let err = EmbeddedIonManifest::parse(&bad)
            .expect_err("malformed manifest must be rejected");
        let (path, _) = table_parse_detail(&err);
        assert_eq!(path, ION_TABLES_MANIFEST_NAME);
    }
}

#[test]
fn test_fmion001_decoder_rejects_corrupt_payloads_without_panic() {
    let m = embedded_ion_manifest().expect("manifest").clone();
    let bin = ION_TABLES_FULL_BIN;
    let mut bad_flag = bin.to_vec();
    bad_flag[FMION_HEADER_BYTES] = 7;
    let mut trailing = bin.to_vec();
    trailing.push(0);
    let mut trailing_m = m.clone();
    trailing_m.size_bytes += 1;
    let mut bad_dims = bin.to_vec();
    bad_dims[16] = 174;
    let cases: [(&[u8], &EmbeddedIonManifest, &str); 6] = [
        (&bin[..10], &m, "invalid FMION001 header"),
        (b"FMION002_PADDING_PADDING", &m, "invalid FMION001 header"),
        (&bin[..bin.len() - 3], &m, "size_bytes"),
        (&bad_flag, &m, "unknown column flag 7"),
        (&trailing, &trailing_m, "trailing bytes"),
        (&bad_dims, &m, "num_log_qs = 174"),
    ];
    for (bytes, manifest, needle) in cases {
        let err = IonTableGrid::from_fmion001_bytes(bytes, manifest)
            .expect_err("corrupt FMION001 must be rejected");
        let (path, detail) = table_parse_detail(&err);
        assert_eq!(path, ION_TABLES_FULL_NAME);
        assert!(detail.contains(needle), "'{needle}' not in '{detail}'");
    }
    // Truncation inside the body is reported as EOF, not a panic.
    let mut trunc_m = m;
    trunc_m.size_bytes = bin.len() - 3;
    let err =
        IonTableGrid::from_fmion001_bytes(&bin[..bin.len() - 3], &trunc_m)
            .expect_err("truncated body must be rejected");
    assert!(table_parse_detail(&err).1.contains("unexpected EOF"));
}

/// `f64::from(n) / 1000.0` (embedded decode) equals the correctly rounded
/// parse of the `%.3f` token printed for `n` thousandths (ASCII decode)
/// for every value range spanned by the MESA 26.4.1 tables
/// (`[-59.829, 28.403]`, checked here over `[-100, 100]`).
#[test]
fn test_thousandths_division_matches_decimal_parse_bit_for_bit() {
    for n in -100_000_i32..=100_000 {
        let sign = if n < 0 { "-" } else { "" };
        let a = n.unsigned_abs();
        let token = format!("{sign}{}.{:03}", a / 1000, a % 1000);
        let parsed: f64 = token.parse().expect("parse %.3f token");
        let divided = f64::from(n) / 1000.0;
        assert_eq!(
            parsed.to_bits(),
            divided.to_bits(),
            "n = {n}, token {token}"
        );
    }
}

#[test]
fn test_resolve_ion_data_dir_errors_on_incomplete_dirs_without_fallback() {
    let root = std::env::temp_dir()
        .join(format!("spyres_ion_resolve_{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    let flex_data = root.join("data");
    let mesa_test_only = root.join("mesa_test_inputs");
    fs::create_dir_all(&flex_data).expect("mkdir flex_data");
    fs::create_dir_all(mesa_test_only.join("data").join("star_data"))
        .expect("mkdir star_data");

    // 1. Standard data-v1 + mesa_test_inputs layout (no ionization_data) -> Ok(None)
    assert_eq!(
        resolve_ion_data_dir_from(&flex_data, Some(&mesa_test_only))
            .expect("absent ionization_data resolves to None"),
        None
    );

    // 2. Empty $SPYRES_DATA_DIR/ionization_data/ -> loud error naming dir + file
    let sub = flex_data.join("ionization_data");
    fs::create_dir_all(&sub).expect("mkdir empty ionization_data");
    let err_empty =
        resolve_ion_data_dir_from(&flex_data, Some(&mesa_test_only))
            .expect_err("empty ionization_data must error");
    let msg_empty = err_empty.to_string();
    assert!(msg_empty.contains("ionization_data"), "got: {msg_empty}");
    assert!(msg_empty.contains("ion_00z00x.data"), "got: {msg_empty}");

    // 3. Partial $SPYRES_DATA_DIR/ionization_data/ (missing non-sentinel ion_20z80x.data)
    populate_all_22_ion_tables(&sub);
    let missing = sub.join("ion_20z80x.data");
    fs::remove_file(&missing).expect("remove one non-sentinel ion file");
    let err_partial =
        resolve_ion_data_dir_from(&flex_data, Some(&mesa_test_only))
            .expect_err("partial ionization_data must error");
    let msg_partial = err_partial.to_string();
    assert!(
        msg_partial.contains("ionization_data"),
        "got: {msg_partial}"
    );
    assert!(
        msg_partial.contains("ion_20z80x.data"),
        "got: {msg_partial}"
    );

    // Restore missing file -> complete 22-file directory resolves cleanly
    fs::write(&missing, b"placeholder\n").expect("restore missing");
    assert_eq!(
        resolve_ion_data_dir_from(&flex_data, Some(&mesa_test_only))
            .expect("complete ionization_data resolves"),
        Some(sub.clone())
    );
    fs::remove_dir_all(&sub).expect("remove sub");

    // 4. Incomplete $MESA_DIR/data/ionization_data/ -> loud error naming dir + file
    let mesa_full = root.join("mesa_full");
    let mesa_ion = mesa_full.join("data").join("ionization_data");
    populate_all_22_ion_tables(&mesa_ion);
    fs::remove_file(mesa_ion.join("ion_04z40x.data"))
        .expect("remove mesa ion_04z40x.data");
    let err_mesa = resolve_ion_data_dir_from(&flex_data, Some(&mesa_full))
        .expect_err("incomplete MESA_DIR ionization_data must error");
    let msg_mesa = err_mesa.to_string();
    assert!(msg_mesa.contains("ionization_data"), "got: {msg_mesa}");
    assert!(msg_mesa.contains("ion_04z40x.data"), "got: {msg_mesa}");

    // 5. Partial ion_*.data placed directly in $SPYRES_DATA_DIR (missing ion_00z00x.data)
    fs::write(flex_data.join("ion_02z60x.data"), b"placeholder\n")
        .expect("write direct stub");
    let err_direct = resolve_ion_data_dir_from(&flex_data, None)
        .expect_err("partial direct ion_*.data must error");
    assert!(
        err_direct.to_string().contains("ion_00z00x.data"),
        "got: {err_direct}"
    );
    fs::remove_file(flex_data.join("ion_02z60x.data")).expect("rm direct");

    // 6. Non-directory file at $SPYRES_DATA_DIR/ionization_data -> loud error
    fs::write(&sub, b"not a directory").expect("write file at sub");
    let err_file = resolve_ion_data_dir_from(&flex_data, None)
        .expect_err("file at ionization_data must error");
    assert!(
        err_file.to_string().contains("not a directory"),
        "got: {err_file}"
    );

    let _ = fs::remove_dir_all(&root);
}
