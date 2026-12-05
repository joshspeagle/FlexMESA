// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `eval/ratios_chi2.rs`.

use spyres_star::controls::StarError;

use crate::eval::ratios_chi2::*;

#[test]
fn get_max_sequence_matches_mesa_oracle_edge_cases() {
    let normal = [900.0, 960.0, 1060.0, 1160.0, 1260.0, 1360.0, 1520.0];
    assert_eq!(get_max_sequence(&normal, 100.0), (1, 6));
    assert_eq!(get_max_sequence(&[], 100.0), (0, 0));
    assert_eq!(get_max_sequence(&normal[..1], 100.0), (0, 0));

    // Non-positive delta_nu causes every spacing > 1.5 * dnu -> length 1.
    assert_eq!(get_max_sequence(&normal[..5], 0.0), (1, 1));
    assert_eq!(get_max_sequence(&normal[..5], -1.0), (1, 1));

    // Upstream skips one element (`seq_i + seq_n + 1`) after each gap.
    let gap = [900.0, 1100.0, 1200.0, 1300.0, 1400.0];
    assert_eq!(get_max_sequence(&gap[..4], 100.0), (3, 2));
    assert_eq!(get_max_sequence(&gap, 100.0), (3, 3));

    // Ties keep the earliest sequence (`seq_n > max_seq_n`).
    let tie = [900.0, 1000.0, 1200.0, 1300.0, 1400.0];
    assert_eq!(get_max_sequence(&tie, 100.0), (1, 2));
}

#[test]
fn eval_frequency_ratios_with_trimming_handles_empty_and_single_mode() {
    let l0 = [900.0, 1000.0, 1100.0, 1200.0];
    let s0 = [0.1; 4];

    // `nl1 == 0` returns empty ratios cleanly (`astero_support.f90:339`).
    let no_l1 = eval_frequency_ratios_with_trimming(
        &l0,
        &s0,
        &[],
        &[],
        100.0,
        true,
        0,
        0,
        0,
    )
    .expect("nl1 == 0 should return Ok(default)");
    assert_eq!(no_l1.n, 0);

    // `nl0 == 1` or `nl1 == 1` returns explicit deferred #169 error.
    let l1 = [950.0, 1050.0, 1150.0, 1250.0];
    let s1 = [0.1; 4];
    let err_l0 = eval_frequency_ratios_with_trimming(
        &l0[..1],
        &s0[..1],
        &l1,
        &s1,
        100.0,
        true,
        0,
        0,
        0,
    )
    .expect_err("nl0 == 1 with trim_for_obs must error");
    assert!(
        matches!(err_l0, StarError::InvalidInput(ref msg) if msg.contains("#169")),
        "expected #169 citation, got {err_l0:?}"
    );
    let err_l1 = eval_frequency_ratios_with_trimming(
        &l0,
        &s0,
        &l1[..1],
        &s1[..1],
        100.0,
        true,
        0,
        0,
        0,
    )
    .expect_err("nl1 == 1 with trim_for_obs must error");
    assert!(
        matches!(err_l1, StarError::InvalidInput(ref msg) if msg.contains("#169")),
        "expected #169 citation, got {err_l1:?}"
    );

    // `nl0 == 2, nl1 == 2` exits with `n == 0` (`astero_support.f90:389`).
    let too_short = eval_frequency_ratios_with_trimming(
        &l0[..2],
        &s0[..2],
        &l1[..2],
        &s1[..2],
        100.0,
        true,
        0,
        0,
        0,
    )
    .expect("nl0 == 2, nl1 == 2 should return Ok(default)");
    assert_eq!(too_short.n, 0);
}

#[test]
fn interpolate_ratio_r010_matches_mesa_oracle_bit_exact() {
    let freqs = [1800.0, 1935.0, 2070.0, 2205.0];
    let vals = [
        0.0123456789012345,
        -0.0234567890123456,
        0.0345678901234567,
        -0.0456789012345678,
    ];
    assert_eq!(
        interpolate_ratio_r010(1750.0, &freqs, &vals).to_bits(),
        0x3F89_48B0_F905_91BF
    );
    assert_eq!(
        interpolate_ratio_r010(1800.0, &freqs, &vals).to_bits(),
        0x3F89_48B0_F905_91BF
    );
    assert_eq!(
        interpolate_ratio_r010(1999.1234567, &freqs, &vals).to_bits(),
        0x3F70_CFA3_A7CC_C6F2
    );
    assert_eq!(
        interpolate_ratio_r010(2205.0, &freqs, &vals).to_bits(),
        0xBFA7_6339_95D6_E0A7
    );
    assert_eq!(
        interpolate_ratio_r010(2300.0, &freqs, &vals).to_bits(),
        0xBFA7_6339_95D6_E0A7
    );
    assert_eq!(
        interpolate_ratio_r010(f64::NAN, &freqs, &vals).to_bits(),
        0.0_f64.to_bits()
    );

    // `ratios_n == 0` and `ratios_n == 1` cases.
    assert_eq!(interpolate_ratio_r010(1900.0, &[], &[]).to_bits(), 0);
    assert_eq!(
        interpolate_ratio_r010(2500.0, &freqs[..1], &vals[..1]).to_bits(),
        0x3F89_48B0_F905_91BF
    );
    assert_eq!(
        interpolate_ratio_r010(f64::NAN, &freqs[..1], &vals[..1]).to_bits(),
        0
    );

    // Duplicate and non-monotonic model frequencies follow upstream scan.
    let dup_f = [100.0, 200.0, 200.0, 300.0];
    let dup_v = [10.0, 20.0, 30.0, 40.0];
    assert_eq!(
        interpolate_ratio_r010(200.0, &dup_f, &dup_v).to_bits(),
        0x403E_0000_0000_0000
    );
    let nm_f1 = [100.0, 300.0, 200.0, 400.0];
    assert_eq!(
        interpolate_ratio_r010(250.0, &nm_f1, &dup_v).to_bits(),
        0x4031_8000_0000_0000
    );
    let nm_f2 = [100.0, 200.0, 200.0, 150.0];
    assert_eq!(
        interpolate_ratio_r010(160.0, &nm_f2, &dup_v).to_bits(),
        0x4044_0000_0000_0000
    );
}

#[test]
fn eval_frequency_ratios_with_trimming_matches_v4_fast_from_file_sigmas() {
    // Inputs verbatim from `fast_from_file/inlist_astero_search_controls:57-93`.
    let l0_obs = [
        3223.0092, 3373.5686, 3524.4001, 3675.2321, 3826.1363, 3977.6098,
    ];
    let l0_sig = [0.2; 6];
    let l1_obs = [
        3142.8886, 3293.3513, 3444.3341, 3595.1199, 3746.1932, 3897.3967,
        4049.0662,
    ];
    let l1_sig = [0.2; 7];
    let res = eval_frequency_ratios_with_trimming(
        &l0_obs, &l0_sig, &l1_obs, &l1_sig, 157.0, true, 0, 0, 0,
    )
    .expect("fast_from_file ratios");
    assert_eq!((res.n, res.l0_first, res.l1_first), (4, 0, 1));
    // Expected ratio values and propagated uncertainties from both the
    // compiled MESA 26.4.1 Fortran oracle (`astero/private/astero_support.f90:393-416`,
    // `benchmarks/fortran_mesa/astero_surface_ratios_oracle/expected.txt`)
    // and MESA 26.4.1 v4 `fast_from_file/outputs/from_file_results.data:7`.
    let want_r01_bits: [u64; 4] = [
        0x3FA0_2433_6979_A6BD,
        0x3F9F_BC61_E99F_0F8F,
        0x3F9F_1334_1195_A723,
        0x3F9D_E20B_AF70_EC8F,
    ];
    let want_s01_bits: [u64; 4] = [
        0x3F56_B7E2_57F5_C13C,
        0x3F56_BF4E_18FC_6D01,
        0x3F56_B403_5628_D622,
        0x3F56_AEA4_1BE0_7F75,
    ];
    let want_r10_bits: [u64; 4] = [
        0x3F9F_BCE5_AEE3_C44F,
        0x3F9F_A379_53E8_1DFB,
        0x3F9E_5D4A_94FC_1BAD,
        0x3F9D_DE14_52DE_31C5,
    ];
    let want_s10_bits: [u64; 4] = [
        0x3F56_BD8A_948A_D4B8,
        0x3F56_BD7D_79C5_9FC0,
        0x3F56_BA4E_025B_AD81,
        0x3F56_A449_3DCF_A68C,
    ];
    let want_r01: [f64; 4] = [
        3.1526190400496180E-02,
        3.0992059597124529E-02,
        3.0346692631986315E-02,
        2.9182608206821000E-02,
    ];
    let want_s01: [f64; 4] = [
        1.3866148363739913E-03,
        1.3883841201678961E-03,
        1.3856918891525035E-03,
        1.3844111085816433E-03,
    ];
    let want_r10: [f64; 4] = [
        3.0994023131772071E-02,
        3.0897041078814507E-02,
        2.9652753203688032E-02,
        2.9167478139741982E-02,
    ];
    let want_s10: [f64; 4] = [
        1.3879636118592619E-03,
        1.3879514072758642E-03,
        1.3871919449524874E-03,
        1.3819422958882025E-03,
    ];
    for k in 0..4 {
        assert_eq!(res.ratios_r01[k].to_bits(), want_r01_bits[k]);
        assert_eq!(res.sigmas_r01[k].to_bits(), want_s01_bits[k]);
        assert_eq!(res.ratios_r10[k].to_bits(), want_r10_bits[k]);
        assert_eq!(res.sigmas_r10[k].to_bits(), want_s10_bits[k]);
        assert_eq!(res.ratios_r01[k].to_bits(), want_r01[k].to_bits());
        assert_eq!(res.sigmas_r01[k].to_bits(), want_s01[k].to_bits());
        assert_eq!(res.ratios_r10[k].to_bits(), want_r10[k].to_bits());
        assert_eq!(res.sigmas_r10[k].to_bits(), want_s10[k].to_bits());
    }
}
