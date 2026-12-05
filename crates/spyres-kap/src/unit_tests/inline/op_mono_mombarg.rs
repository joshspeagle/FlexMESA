use super::*;

#[test]
fn mixture_fk_cuts_names_to_four_characters_and_normalises() {
    let fk = mixture_fk([
        ("h1", 1.0, 0.5),
        ("he3", 3.0, 0.1),
        ("he4", 4.0, 0.4),
        ("fe56x", 2.0, 0.2),
    ]);
    // he3 has no slot; "fe56x" is cut to "fe56".
    let sum = 0.5 + 0.1 + 0.1;
    assert_eq!(fk[0], 0.5 / sum);
    assert_eq!(fk[1], 0.1 / sum);
    assert_eq!(fk[15], 0.1 / sum);
    assert_eq!(fk.iter().filter(|&&v| v != 0.0).count(), 3);
}

#[test]
fn maxval_skips_nan_and_masked_entries() {
    let nan = f64::NAN;
    assert_eq!(maxval_masked(&[1.0, nan, 3.0], &[true; 3]), 3.0);
    assert_eq!(maxval_masked(&[nan, 2.0, nan], &[true; 3]), 2.0);
    assert!(maxval_masked(&[nan, nan], &[true; 2]).is_nan());
    assert_eq!(maxval_masked(&[5.0, 1.0], &[false, true]), 1.0);
    assert_eq!(maxval_masked(&[5.0, 1.0], &[false, false]), -f64::MAX);
    assert_eq!(
        maxval_masked(&[f64::INFINITY, 1.0], &[true, true]),
        f64::INFINITY
    );
}

#[test]
fn minloc_takes_first_minimum_and_skips_nan() {
    assert_eq!(minloc(&[3.0, 1.0, 1.0, 2.0]), 1);
    assert_eq!(minloc(&[f64::NAN, 2.0, 1.0]), 2);
    assert_eq!(minloc(&[f64::NAN, f64::NAN]), 0);
}

#[test]
fn rel_change_of_first_call_is_minus_huge_and_zero_sum_rule() {
    let fk = [1.0 / 17.0; NEL];
    assert_eq!(rel_change(&fk, &[0.0; NEL]), -f64::MAX);
    assert_eq!(rel_change(&fk, &fk), 0.0);
}

#[test]
fn cells_outside_nzm_are_an_explicit_error() {
    assert!(matches!(cell_index(0), Err(OpMonoError::Unset(_))));
    assert!(matches!(cell_index(NZM + 1), Err(OpMonoError::Unset(_))));
    assert_eq!(cell_index(NZM).unwrap(), NZM - 1);
    let state = MombargKap::new();
    assert!(matches!(state.cell(3001), Err(OpMonoError::Unset(_))));
}

#[test]
fn fk_pcg_and_lkap_ross_pcg_start_zeroed_matching_kap_lib() {
    let state = MombargKap::new();
    assert_eq!(state.fk_pcg(), [0.0; NEL]);
    assert!(state.lkap_ross_pcg().is_none());
}

/// `call_compute_kappa_mombarg` at cell 3001 (and 0) returns an explicit
/// error before touching the cache or the grid (`#905`).
#[test]
fn call_at_cell_3001_is_an_explicit_error_naming_905() {
    use std::io::BufReader;

    use crate::op_mono::master_grid::{read_master_grid, Dims};

    // A 1-element, 1-point, 1-frequency grid: never read here.
    let record = format!(
        "{:02} {:03} {:03} {:>14} {:>14} {:>12} {:>13}",
        1,
        140,
        14,
        "001.0000000000",
        "001.0000000000",
        "1.000000e+00",
        "-1.000000e+99"
    );
    let dims = Dims {
        nel: 1,
        np: 1,
        nptot: 1,
    };
    let grid =
        read_master_grid(BufReader::new(record.as_bytes()), dims).unwrap();
    let state = MombargKap::new();
    let fk = [1.0 / 17.0; NEL];
    for k in [3001, 0] {
        let err = state
            .call_compute_kappa_mombarg(
                &grid,
                &KapConfig::default(),
                k,
                &fk,
                5.0,
                -6.0,
                1.0,
            )
            .unwrap_err();
        match err {
            OpMonoError::Unset(msg) => {
                assert!(msg.contains("#905"), "{msg}");
                assert!(msg.contains(&format!("k = {k}")), "{msg}");
            }
            other => panic!("expected Unset, got {other:?}"),
        }
    }
}

/// A regular (ite, jne) lattice with `ite` in 4..=40 step 2 and `jne` in
/// 10..=60 step 2: the stencil is the 4x4 block around the cell.
fn lattice() -> (Vec<i32>, Vec<i32>, Vec<f64>, Vec<f64>) {
    let mut ite = Vec::new();
    let mut jne = Vec::new();
    for t in (4..=40).step_by(2) {
        for j in (10..=60).step_by(2) {
            ite.push(t);
            jne.push(j);
        }
    }
    let log_t = ite.iter().map(|&t| 0.025 * f64::from(t)).collect();
    let log_rho = jne.iter().map(|&j| 0.25 * f64::from(j) - 10.0).collect();
    (ite, jne, log_t, log_rho)
}

#[test]
fn stencil_brackets_an_interior_cell() {
    let (ite, jne, lt, lr) = lattice();
    // Nearest point ite = 20 (logT 0.5), jne = 30 (logRho -2.5), below
    // and left of the cell: (ii_min, jj_min) = (2, 2).
    let st = select_stencil(
        StencilRule::Compute,
        7,
        &ite,
        &jne,
        &lt,
        &lr,
        0.51,
        -2.4,
    )
    .unwrap();
    assert_eq!(st.tries, 1);
    assert_eq!(st.log_t[1][1], 0.025 * 20.0);
    assert_eq!(st.log_rho[1][1], -2.5);
    assert_eq!(st.log_t[0][0], 0.025 * 18.0);
    assert_eq!(st.log_t[3][3], 0.025 * 24.0);
    assert_eq!(st.log_rho[0][3], 0.25 * 34.0 - 10.0);
}

#[test]
fn stencil_at_the_edge_shifts_and_gives_up_like_upstream() {
    let (ite, jne, lt, lr) = lattice();
    // Next to the low-jne edge: the first pass misses jj = 1 and the
    // stencil shifts.
    let st = select_stencil(
        StencilRule::Compute,
        3,
        &ite,
        &jne,
        &lt,
        &lr,
        0.51,
        -7.4,
    )
    .unwrap();
    assert_eq!(st.tries, 2);
    // A 3x3 lattice never holds a 4x4 stencil: both routines give up.
    let (mut ite3, mut jne3) = (Vec::new(), Vec::new());
    for t in [4, 6, 8] {
        for j in [10, 12, 14] {
            ite3.push(t);
            jne3.push(j);
        }
    }
    let lt3: Vec<f64> = ite3.iter().map(|&t| 0.025 * f64::from(t)).collect();
    let lr3: Vec<f64> = jne3.iter().map(|&j| 0.25 * f64::from(j)).collect();
    for rule in [StencilRule::Compute, StencilRule::Fast] {
        let err = select_stencil(rule, 3, &ite3, &jne3, &lt3, &lr3, 0.16, 3.1)
            .unwrap_err();
        assert!(
            matches!(err, StencilFailure::CannotFindPoints(_)),
            "{err:?}"
        );
    }
}

#[test]
fn unset_ii_min_is_an_explicit_error() {
    let (ite, jne, lt, lr) = lattice();
    // Equal logT and larger logRho at the nearest point: no branch.
    let err = select_stencil(
        StencilRule::Compute,
        3,
        &ite,
        &jne,
        &lt,
        &lr,
        0.5,
        -2.51,
    )
    .unwrap_err();
    assert!(matches!(err, StencilFailure::Unset(_)), "{err:?}");
}
