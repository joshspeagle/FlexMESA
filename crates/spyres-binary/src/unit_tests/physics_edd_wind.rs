// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `physics/edd_wind.rs`.

use spyres_const::{MSUN, SECYER};

use crate::physics::edd_wind::*;

/// Verifies bitwise parity with `benchmarks/fortran_mesa/binary_edd_oracle/gen_binary_edd_oracle.f90`
/// (`gfortran -O2 -ffp-contract=off -std=f2008` linked against MESA `26.4.1`
/// `const_def`/`math_lib`, `binary/private/binary_mdot.f90:460-474, 581-592`):
/// left-to-right `clight * 0.2d0 * (1d0 + surface_h1) * mdot_edd_eta`
/// rather than `clight * (0.2 * (1 + surface_h1)) * eta` (which drifts
/// by 1-3 ULP at `x = 0.69999960709523112`).
#[test]
fn test_eval_point_mass_edd_matches_upstream_left_to_right_associativity() {
    let m_eq = bh_initial_equatorial_mass(10.0 * MSUN, 1.0);
    let m_pm = 10.166_772_267_148_604 * MSUN;
    let surf_h1 = 0.699_999_607_095_231_12;
    let ret = eval_point_mass_edd_and_retention(
        m_pm,
        m_eq,
        surf_h1,
        0.34,
        true,
        -1.0,
        -1.0,
        true,
        true,
        0.0,
        -1.0e-5 * (MSUN / SECYER),
        0.0,
        0.0,
        0.0,
    );
    // Bits from `benchmarks/fortran_mesa/binary_edd_oracle/gen_binary_edd_oracle.f90`:
    assert_eq!(ret.mdot_edd_eta.to_bits(), 0x3FDB_0CB1_74DF_99C6);
    assert_eq!(ret.mdot_edd.to_bits(), 0x43CB_4F3F_699E_BA4D);
    assert_eq!(ret.accretion_luminosity.to_bits(), 0x4811_92E8_20C7_8858);
    assert_eq!(ret.component_mdot_accretor.to_bits(), 0x43BF_88CC_2843_1251);
}
