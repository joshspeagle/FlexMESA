// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests for `crate::pycno`.

#[test]
fn test_eval_fl_epsnuc_3alf_with_derivs_mesa_hex_zero_ulp() {
    use crate::{eval_fl_epsnuc_3alf, eval_fl_epsnuc_3alf_with_derivs};
    use spyres_math::{with_numerics_mode, NumericsMode};

    let cases = [
        (
            7.943_282_347_242_821_8e7_f64,
            3.162_277_691_791_155_8e9_f64,
            0x4428_3AEE_9D5C_6665_u64,
            0x42CA_AACB_9AA9_45FA_u64,
            0x4269_3EE0_FF7E_73DA_u64,
        ),
        (
            1.0e8_f64,
            5.0e8_f64,
            0x4333_B486_40DD_E653_u64,
            0x41D6_EC6D_E5F2_81CB_u64,
            0x4175_2884_50EB_FEF7_u64,
        ),
        (
            spyres_math::exp10(8.191366),
            spyres_math::exp10(9.893157),
            0x44DE_BCD8_F480_6EAF_u64,
            0x4344_21E3_9F5C_E493_u64,
            0x42E0_E24A_7605_ABC1_u64,
        ),
    ];
    with_numerics_mode(NumericsMode::Strict, || {
        for (i, &(t, rho, exp_r, exp_dt, exp_drho)) in cases.iter().enumerate()
        {
            let r_only = eval_fl_epsnuc_3alf(t, rho, 1.0, 2.0);
            let (r, dr_dt, dr_drho) =
                eval_fl_epsnuc_3alf_with_derivs(t, rho, 1.0, 2.0);
            assert_eq!(r_only.to_bits(), exp_r, "case {i} r_only");
            assert_eq!(r.to_bits(), exp_r, "case {i} r");
            assert_eq!(dr_dt.to_bits(), exp_dt, "case {i} dr_dt");
            assert_eq!(dr_drho.to_bits(), exp_drho, "case {i} dr_drho");
        }
    });
}
