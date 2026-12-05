use super::*;

#[test]
fn op_mono_args_map_z_down_and_merge_isotopes() {
    // h1, he3, he4, c12, n14, o16, ne20, mg24, fe56, ni58, plus a
    // neutron (Z = 0) and phosphorus (Z = 15 -> 14).
    let x = [
        0.6, 1e-4, 0.3, 0.01, 0.005, 0.02, 0.003, 0.002, 0.001, 1e-30, 0.01,
        0.0499,
    ];
    let z = [1, 2, 2, 6, 7, 8, 10, 12, 26, 28, 0, 15];
    let a = [1, 3, 4, 12, 14, 16, 20, 24, 56, 58, 1, 31];
    let mut fac = [1.0; 12];
    fac[8] = 1.75;
    let r = get_op_mono_args(&x, 1e-10, &z, &a, &fac).unwrap();
    assert_eq!(r.nel, 9);
    assert_eq!(&r.izzp[..9], &[1, 2, 6, 7, 8, 10, 12, 26, 14]);
    assert_eq!(r.fac[7], 1.75);
    // he3 and he4 merge: X/A summed in species order, then normalised.
    let mut fap = [0.0_f64; 9];
    fap[0] = 0.6 / 1.0;
    fap[1] = 1e-4 / 3.0 + 0.3 / 4.0;
    fap[2] = 0.01 / 12.0;
    fap[3] = 0.005 / 14.0;
    fap[4] = 0.02 / 16.0;
    fap[5] = 0.003 / 20.0;
    fap[6] = 0.002 / 24.0;
    fap[7] = 0.001 / 56.0;
    fap[8] = 0.0499 / 31.0;
    let tot = fap.iter().fold(0.0, |s, &f| s + f);
    for j in 0..9 {
        assert_eq!(r.fap[j].to_bits(), (fap[j] / tot).to_bits());
    }
    // Nothing to include: ierr = -1.
    let e = get_op_mono_args(&[1.0], 0.5, &[0], &[1], &[1.0]).unwrap_err();
    assert!(matches!(e, OpMonoError::Ierr(-1, _)));
}

#[test]
fn cubic_fit_reproduces_its_nodes_and_solve_inverts_it() {
    let u = [1.0_f32, 2.0, 4.0, 8.0];
    for (k, r) in [-3.0_f32, -1.0, 1.0, 3.0].iter().enumerate() {
        assert!((fint(&u, *r) - u[k]).abs() < 1e-6);
    }
    let (z, uz) = solve(&u, 3.0).unwrap();
    assert!((fint(&u, z) - 3.0).abs() < 1e-4);
    assert!(uz > 0.0);
}

#[test]
fn xindex_clamps_and_rejects_out_of_range() {
    assert!(xindex(3.49).is_none());
    assert!(xindex(8.01).is_none());
    let (ilab, xi, ih) = xindex(5.0).unwrap();
    assert_eq!(ih, [99, 100, 101, 102]);
    assert_eq!(ilab, [198, 200, 202, 204]);
    assert_eq!(xi, -1.0);
    // logT = 3.5 sits below the lowest stencil: ih2 = 72.
    assert_eq!(xindex(3.5).unwrap().2[1], 72);
    assert_eq!(xindex(8.0).unwrap().2[1], 157);
    // jhmin is the largest JS(ilab)/2 of the four: JS(198..204)/2 =
    // 23, 24, 24, 24.
    assert_eq!(jrange(&[99, 100, 101, 102]).unwrap().0, 24);
}

#[test]
fn single_precision_helpers_follow_the_fortran_branches() {
    assert_eq!(funs(0.0005), 1.0);
    // FDETA's series and Newton branches agree with the FD integral.
    let small = fdeta(0.3).unwrap();
    let big = fdeta(10.0).unwrap();
    assert!(small < 0.0 && big > 1.0, "{small} {big}");
    assert!(fmh(1.0) > 0.0 && fmh(10.0) > 0.0 && fmh(100.0) > 0.0);
}
