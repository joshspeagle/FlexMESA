//! Unit tests for the crate-root ionization evaluation and typical-charge API.

use crate::*;

/// Verify `eval_charge_of_fe56_in_he4` against `test_output`.
///
/// Checks all three golden $(\log_{10} n_e, \log_{10} T)$ points from
/// upstream MESA `ionization/test/src/test_ionization.f90`.
#[test]
fn test_fe56_in_he4_matches_mesa_golden_output() {
    let cases = [
        (30.5, 7.9, 25.895_386_9),
        (26.0, 7.0, 19.099_324_7),
        (24.5, 6.1, 11.231_852_4),
    ];
    for (lne, lt, expected) in cases {
        let z = eval_charge_of_fe56_in_he4(lne, lt).expect("eval");
        assert!(
            (z - expected).abs() < 1e-7,
            "at ({lne}, {lt}): got {z}, expected {expected}"
        );
    }
}

/// Verify `eval_ionization` against all 28 golden values in `test_output`.
#[test]
fn test_eval_ionization_matches_mesa_golden_output() {
    let z = 0.0188;
    let x = 0.725;
    let t = 3.234_552_959_158_798_9e4;
    let rho = 9.076_877_520_606_785_8e-6;
    let res = eval_ionization(z, x, Some(rho), None, Some(t), None)
        .expect("eval_ionization");

    let expected: [f64; 28] = [
        7.571_288_983_310_772_4e0,
        7.249_798_734_689_492_5e0,
        6.295_307_644_551_021_7e0,
        2.327_522_341_939_101_6e0,
        1.763_835_741_518_751_8e0,
        2.633_371_341_521_088_2e0,
        1.869_281_541_521_129_7e0,
        1.438_824_941_517_523_6e0,
        1.589_669_941_532_439_6e0,
        1.323_525_141_524_150_9e0,
        9.634_304_690_432_556_9e-1,
        6.715_630_933_782_363_9e-1,
        1.142_408_918_941_255_8e0,
        1.089_862_068_046_478_6e0,
        1.008_894_828_491_671_4e0,
        2.483_115_534_518_743_7e0,
        1.940_356_414_576_985_2e0,
        1.839_216_924_010_597_8e0,
        1.971_759_495_053_324_6e0,
        3.656_953_095_671_257_3e-2,
        3.284_281_731_970_192_2e-1,
        1.032_730_409_056_921_6e-2,
        1.050_463_337_973_329_8e-2,
        3.903_958_595_612_055_2e-2,
        2.486_397_698_827_527_5e-3,
        1.001_464_231_564_128_2e-5,
        9.654_071_204_560_319_2e-4,
        4.446_083_247_970_579_0e-6,
    ];
    for (k, (&got, &exp)) in res.iter().zip(expected.iter()).enumerate() {
        let rel = (got - exp).abs() / exp.abs().max(1e-30);
        assert!(
            rel < 1e-14,
            "channel {} ({}): got {got:.16e}, expected {exp:.16e} \
             (rel={rel:.2e})",
            k,
            ION_RESULT_NAMES[k]
        );
    }
}

/// Verify `chi_info`, `chi_effective`, and `eval_typical_charge` on C12 and
/// Fe56 across solar-core and white-dwarf conditions, plus `DualOrder1` AD.
#[test]
fn test_typical_charge_and_dual_autodiff() {
    let cat = spyres_chem::NuclideCatalog::builtin();
    let ic12 = cat.get_nuclide_index("c12").expect("c12");
    let ife56 = cat.get_nuclide_index("fe56").expect("fe56");

    // Hot dense plasma (T = 1e7 K, rho = 100 g/cm^3): C12 fully ionized (6)
    let z_c12 =
        eval_typical_charge(&cat, ic12, 1.3, 0.85, 1.0e7, 7.0, 100.0, 2.0)
            .expect("c12 charge");
    assert!((z_c12 - 6.0).abs() < 1e-15);

    // Cool envelope (T = 1e4 K, rho = 1e-6 g/cm^3): Fe56 singly ionized (1)
    let z_fe56 =
        eval_typical_charge(&cat, ife56, 1.3, 0.5, 1.0e4, 4.0, 1.0e-6, -6.0)
            .expect("fe56 charge");
    assert!((z_fe56 - 1.0).abs() < 1e-15);

    // Verify DualOrder1<2> forward-mode AD on chi_info / chi_effective
    let t_d = DualOrder1::<2>::independent(1.0e6, 0);
    let lt_d = t_d.log10();
    let rho_d = DualOrder1::<2>::independent(10.0, 1);
    let lrho_d = rho_d.log10();
    let a1 = DualOrder1::<2>::constant(4.0);
    let z1 = DualOrder1::<2>::constant(2.0);
    let z2 = DualOrder1::<2>::constant(6.0);
    let (chi, c0, c1, c2) = chi_info(a1, z1, t_d, lt_d, rho_d, lrho_d);
    let ceff = chi_effective(chi, c0, c1, c2, z1, z2);
    assert!(ceff.val > 0.0 && ceff.d1[0].is_finite() && ceff.d1[1].is_finite());
}

/// Verify full $175 \times 102$ $(\log Q, \log T)$ grid coverage across all
/// $(Z, X)$ tables without $2 \times 2$ cell clamping, and parity between
/// embedded binary and ASCII/cached tables.
#[test]
fn test_full_175x102_grid_and_embedded_parity() {
    let grid = IonTableGrid::builtin();
    assert_eq!(grid.num_log_qs, 175);
    assert_eq!(grid.num_log_ts, 102);
    assert!((grid.log_q_min - (-10.0)).abs() < 1e-14);
    assert!((grid.log_t_min - 2.10).abs() < 1e-14);

    let embedded = IonTableGrid::from_embedded_full();
    assert_eq!(embedded.num_log_qs, 175);
    assert_eq!(embedded.num_log_ts, 102);
    for iz in 0..NUM_ION_ZS {
        for ix in 0..NUM_ION_XS {
            assert_eq!(grid.coeffs[iz][ix].len(), NUM_ION_VALS);
            for v in 0..NUM_ION_VALS {
                assert_eq!(grid.coeffs[iz][ix][v].len(), 175 * 102 * 4);
                for (&a, &b) in grid.coeffs[iz][ix][v]
                    .iter()
                    .zip(embedded.coeffs[iz][ix][v].iter())
                {
                    assert!((a - b).abs() <= 1e-14);
                }
            }
        }
    }

    // Cool vs hot plasma must yield distinct ionization states (no 2x2 clamping)
    let cool = eval_ionization(0.02, 0.70, None, Some(-7.0), None, Some(3.5))
        .expect("cool eval");
    let hot = eval_ionization(0.02, 0.70, None, Some(-1.0), None, Some(7.5))
        .expect("hot eval");
    assert!(
        cool[10] < 0.05,
        "H should be mostly neutral at logT=3.5: {}",
        cool[10]
    );
    assert!(
        (hot[10] - 1.0).abs() < 1e-2,
        "H should be ionized at logT=7.5: {}",
        hot[10]
    );
    assert!(
        hot[18] > 20.0,
        "Fe should be highly ionized at logT=7.5: {}",
        hot[18]
    );
}
