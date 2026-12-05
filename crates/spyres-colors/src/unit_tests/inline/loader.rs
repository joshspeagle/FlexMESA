// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests extracted from `crates/spyres-colors/src/loader.rs`.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::atmosphere::{
    load_lookup_table_entries, load_vega_file, VegaSpectrum,
};
use super::filters_csv::{
    builtin_gaia_loaded_filters, builtin_johnson_loaded_filters,
    load_instrument_filters,
};
use super::*;
use crate::sed_cube::{builtin_sed_cube, builtin_sed_cube_arc};

static TEST_TMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let id = TEST_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "spyres_colors_loader_{tag}_{}_{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp test dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn builtin_sed_cube_arc_shares_singleton_allocation() {
    let static_ref = builtin_sed_cube();
    let arc_ref = builtin_sed_cube_arc();
    assert!(std::ptr::eq(static_ref, arc_ref.as_ref()));
}

#[test]
fn builtin_johnson_propagates_custom_vega_zero_point_error() {
    let narrow_vega = VegaSpectrum {
        wavelengths: vec![4000.0, 5000.0],
        fluxes: vec![1.0e-8, 1.0e-8],
    };
    let err = builtin_johnson_loaded_filters(Some(&narrow_vega))
        .expect_err("narrow Vega SED must error instead of falling back");
    assert!(matches!(err, ColorsError::NonPositiveFlux { .. }));
}

#[test]
fn load_instrument_filters_on_disk_johnson_requires_vega_sed() {
    let temp = TempDirGuard::new("disk_johnson");
    let inst_dir = temp.path().join("data/colors_data/filters/Generic/Johnson");
    fs::create_dir_all(&inst_dir).expect("create disk Johnson dir");
    let err = load_instrument_filters(
        "data/colors_data/filters/Generic/Johnson",
        None,
        Some(temp.path()),
    )
    .expect_err("on-disk Johnson dir without disk Vega SED must error");
    assert!(matches!(err, ColorsError::IoError { .. }));
}

#[test]
fn load_lookup_table_rejects_malformed_present_columns_and_allows_absent_columns(
) {
    let temp = TempDirGuard::new("lookup_validation");
    let absent_path = temp.path().join("absent_cols.csv");
    fs::write(&absent_path, "#file_name, teff\na.txt, 5000.0\n")
        .expect("write absent-cols lookup table");
    let rows =
        load_lookup_table_entries(&absent_path).expect("parse 2-col table");
    assert_eq!(rows.len(), 1);
    assert!((rows[0].teff - 5000.0).abs() < 1.0e-12);
    assert!((rows[0].logg + 999.0).abs() < 1.0e-12);
    assert!(rows[0].meta.abs() < 1.0e-12);

    let invalid_cases = [
        (
            "non_numeric",
            "file_name, teff, logg, meta\na.txt, abc, 4.0, 0.0\n",
        ),
        (
            "blank_cell",
            "file_name, teff, logg, meta\na.txt, 5000.0, , 0.0\n",
        ),
        ("truncated", "file_name, teff, logg, meta\na.txt, 5000.0\n"),
        (
            "nan_cell",
            "file_name, teff, logg, meta\na.txt, NaN, 4.0, 0.0\n",
        ),
        (
            "inf_cell",
            "file_name, teff, logg, meta\na.txt, 5000.0, inf, 0.0\n",
        ),
    ];
    for (tag, contents) in invalid_cases {
        let p = temp.path().join(format!("{tag}.csv"));
        fs::write(&p, contents).expect("write invalid lookup table");
        let err = load_lookup_table_entries(&p)
            .expect_err("malformed present lookup cell must fail");
        assert!(
            matches!(err, ColorsError::InvalidData { .. }),
            "expected InvalidData for case {tag}, got {err:?}"
        );
    }
}

#[test]
fn builtin_gaia_filters_parse_propagate_error_and_match_disk() {
    let filters = builtin_gaia_loaded_filters(None)
        .expect("built-in Gaia filters must load");
    let names: Vec<&str> = filters.iter().map(|f| f.name.as_str()).collect();
    assert_eq!(names, ["G", "Gbp", "Grp", "Grvs"]);
    let counts: Vec<usize> =
        filters.iter().map(|f| f.wavelengths.len()).collect();
    assert_eq!(counts, [731, 426, 471, 963]);
    for f in &filters {
        assert!(f.vega_zero_point.is_finite() && f.vega_zero_point > 0.0);
        assert!(f.ab_zero_point.is_finite() && f.ab_zero_point > 0.0);
        assert!(f.st_zero_point.is_finite() && f.st_zero_point > 0.0);
    }

    let off_band_vega = VegaSpectrum {
        wavelengths: vec![20000.0, 30000.0],
        fluxes: vec![1.0e-8, 1.0e-8],
    };
    let err = builtin_gaia_loaded_filters(Some(&off_band_vega))
        .expect_err("off-band Vega SED must error for built-in Gaia");
    assert!(matches!(err, ColorsError::NonPositiveFlux { .. }));

    if let Some(mesa_dir) = std::env::var_os("MESA_DIR") {
        let mesa_root = PathBuf::from(mesa_dir);
        let gaia_index =
            mesa_root.join("data/colors_data/filters/GAIA/GAIA/GAIA");
        let vega_path =
            mesa_root.join("data/colors_data/stellar_models/vega_flam.csv");
        if gaia_index.is_file() && vega_path.is_file() {
            let vega = load_vega_file(&vega_path).expect("load MESA Vega");
            let disk_filters = load_instrument_filters(
                "data/colors_data/filters/GAIA/GAIA",
                Some(&vega),
                None,
            )
            .expect("load disk Gaia filters");
            assert_eq!(disk_filters.len(), filters.len());
            for (builtin, disk) in filters.iter().zip(disk_filters.iter()) {
                assert_eq!(builtin.name, disk.name);
                assert_eq!(
                    builtin.vega_zero_point.to_bits(),
                    disk.vega_zero_point.to_bits()
                );
                assert_eq!(
                    builtin.ab_zero_point.to_bits(),
                    disk.ab_zero_point.to_bits()
                );
                assert_eq!(
                    builtin.st_zero_point.to_bits(),
                    disk.st_zero_point.to_bits()
                );
            }
        }
    }
}

#[test]
fn load_instrument_filters_on_disk_gaia_requires_vega_sed() {
    let temp = TempDirGuard::new("disk_gaia");
    let inst_dir = temp.path().join("data/colors_data/filters/GAIA/GAIA");
    fs::create_dir_all(&inst_dir).expect("create disk Gaia dir");
    let err = load_instrument_filters(
        "data/colors_data/filters/GAIA/GAIA",
        None,
        Some(temp.path()),
    )
    .expect_err("on-disk Gaia dir without disk Vega SED must error");
    assert!(matches!(err, ColorsError::IoError { .. }));
}
