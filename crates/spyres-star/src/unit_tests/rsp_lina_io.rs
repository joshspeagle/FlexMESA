// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `rsp/lina_io.rs`.

use crate::rsp::lina_io::Cpx;

#[test]
#[allow(clippy::unreadable_literal, clippy::too_many_lines)]
fn rsp_lina_cpx_and_vrrs_match_gfortran_oracle_bit_exact() {
    struct OracleCase {
        label: &'static str,
        vr_re: u64,
        vr_im: u64,
        r_surf: u64,
        r_i: u64,
        vrr_re: u64,
        vrr_im: u64,
        dvr: u64,
        want_vrrs: u64,
        want_scale_re: u64,
        want_scale_im: u64,
        want_dvrr_re: u64,
        want_dvrr_im: u64,
        want_abs_vrr: u64,
        want_dv0_re: u64,
        want_dv0_im: u64,
        want_cdiv_re: u64,
        want_cdiv_im: u64,
    }

    let cases = [
        // |re| < |im|, where sqrt(re^2 + im^2) and hypot/cabs differ by 1 ULP.
        OracleCase {
            label: "lt_branch_hypot_diff",
            vr_re: 0x3FC3CE302AB0EB60,
            vr_im: 0xBFC4591C61CF29D2,
            r_surf: 0x42537A1C83F34B51,
            r_i: 0x424914608F9A4588,
            vrr_re: 0xBF8948B0F90591E5,
            vrr_im: 0x3FA7633995D6E0B4,
            dvr: 0xBFD6666666666666,
            want_vrrs: 0x3FCC6539CEE12F5C,
            want_scale_re: 0x426E9E70CAF7650C,
            want_scale_im: 0x426F753693A22CA6,
            want_dvrr_re: 0xBFD286BD42BB66CB,
            want_dvrr_im: 0x3FC49FE910190CB6,
            want_abs_vrr: 0x3FA83A0B2E97BA32,
            want_dv0_re: 0x421453E32A7D75B5,
            want_dv0_im: 0xC206A149F6BCCA78,
            want_cdiv_re: 0xBFC7DAFFA3A4CEEE,
            want_cdiv_im: 0x3FBA8EB029594D56,
        },
        // |re| > |im| branch.
        OracleCase {
            label: "gt_branch",
            vr_re: 0xBFDF35BA7837D370,
            vr_im: 0x3F8948B0F90591E5,
            r_surf: 0x42537A1C83F34B51,
            r_i: 0x4238727CDA000000,
            vrr_re: 0x3F6644A671BED04B,
            vrr_im: 0xBF69BC65B68B71C2,
            dvr: 0x3FF4000000000000,
            want_vrrs: 0x3FDF3849D3B735CC,
            want_scale_re: 0xC263F5114A17F7DB,
            want_scale_im: 0xC2102AFDCB584CA7,
            want_dvrr_re: 0xBF92B5D7C9533D87,
            want_dvrr_im: 0x3F948C926BF93244,
            want_abs_vrr: 0x3F71042804B3EF38,
            want_dv0_re: 0xC1E1DE2751CC4916,
            want_dv0_im: 0x41E39FAF7924BAB1,
            want_cdiv_re: 0xBF777C22778A18DA,
            want_cdiv_im: 0x3F79CAFC7A8FB36C,
        },
        // |re| == |im| boundary.
        OracleCase {
            label: "eq_branch",
            vr_re: 0x3FA1EB851EB851EC,
            vr_im: 0xBFA1EB851EB851EC,
            r_surf: 0x4282309CE5400000,
            r_i: 0x4272309CE5400000,
            vrr_re: 0x3FC0000000000000,
            vrr_im: 0x3FD8000000000000,
            dvr: 0x3FE0000000000000,
            want_vrrs: 0x3FA957BBA5FF2442,
            want_scale_re: 0x42C03DB0A81DB6DB,
            want_scale_im: 0x42C03DB0A81DB6DB,
            want_dvrr_re: 0xC01C924924924924,
            want_dvrr_im: 0x402C924924924924,
            want_abs_vrr: 0x3FD94C583ADA5B53,
            want_dv0_re: 0xC2903DB0A81DB6DA,
            want_dv0_im: 0x42A03DB0A81DB6DB,
            want_cdiv_re: 0xC00C924924924924,
            want_cdiv_im: 0x401C924924924924,
        },
        // Pure imaginary operand and signed-zero bit preservation.
        OracleCase {
            label: "pure_imag_signed_zero",
            vr_re: 0x0000000000000000,
            vr_im: 0xC010CCCCCCCCCCCD,
            r_surf: 0x428840D131AAAAAB,
            r_i: 0x4239DEBD01C71C72,
            vrr_re: 0x0000000000000000,
            vrr_im: 0xBFF8000000000000,
            dvr: 0xC004000000000000,
            want_vrrs: 0x4010CCCCCCCCCCCD,
            want_scale_re: 0x8000000000000000,
            want_scale_im: 0x42671928C1965966,
            want_dvrr_re: 0x40256DB6DB6DB6DC,
            want_dvrr_im: 0x0000000000000000,
            want_abs_vrr: 0x3FF8000000000000,
            want_dv0_re: 0xC285A796357CF3D0,
            want_dv0_im: 0x0000000000000000,
            want_cdiv_re: 0x3FD6DB6DB6DB6DB7,
            want_cdiv_im: 0x8000000000000000,
        },
        // Large exponent: Smith cdiv/real_div & cabs avoid overflow while
        // explicit sqrt(re^2 + im^2) overflows identically to Fortran VRRS.
        OracleCase {
            label: "large_scale_smith_vs_sqrt",
            vr_re: 0x6126C2D4256FFCC3,
            vr_im: 0x6136C2D4256FFCC3,
            r_surf: 0x425176592E000000,
            r_i: 0x424176592E000000,
            vrr_re: 0x6112357684599702,
            vrr_im: 0xE10B5031C6866284,
            dvr: 0x3DDB7CDFD9D7BDBB,
            want_vrrs: 0x7FF0000000000000,
            want_scale_re: 0x20F3A3ED8FAFAF58,
            want_scale_im: 0xA103A3ED8FAFAF58,
            want_dvrr_re: 0xBFB47AE147AE147C,
            want_dvrr_im: 0xBFDC28F5C28F5C29,
            want_abs_vrr: 0x6116C2D4256FFCC3,
            want_dv0_re: 0xBFF3333333333338,
            want_dv0_im: 0xC01A666666666667,
            want_cdiv_re: 0xBFA47AE147AE147C,
            want_cdiv_im: 0xBFCC28F5C28F5C28,
        },
    ];

    for c in cases {
        let vtts = Cpx::new(f64::from_bits(c.vr_re), f64::from_bits(c.vr_im));
        let r_surf = f64::from_bits(c.r_surf);
        let r_i = f64::from_bits(c.r_i);
        let vrr = Cpx::new(f64::from_bits(c.vrr_re), f64::from_bits(c.vrr_im));
        let dvr = f64::from_bits(c.dvr);

        let vrrs = (vtts.re * vtts.re + vtts.im * vtts.im).sqrt();
        if c.label == "lt_branch_hypot_diff" {
            assert_ne!(
                vrrs.to_bits(),
                vtts.abs().to_bits(),
                "oracle fixture must distinguish sqrt(re^2+im^2) from hypot"
            );
        }
        let scale = Cpx::real_div(r_surf, vtts);
        let dvrr = vrr.div_real(r_i).mul(scale);
        let abs_vrr = vrr.abs();
        let dv0 = vrr.mul_real(dvr).mul(scale);
        let cdiv = cpx_div(vrr, vtts);

        assert_eq!(vrrs.to_bits(), c.want_vrrs, "{}: vrrs", c.label);
        assert_eq!(
            scale.re.to_bits(),
            c.want_scale_re,
            "{}: scale.re",
            c.label
        );
        assert_eq!(
            scale.im.to_bits(),
            c.want_scale_im,
            "{}: scale.im",
            c.label
        );
        assert_eq!(dvrr.re.to_bits(), c.want_dvrr_re, "{}: dvrr.re", c.label);
        assert_eq!(dvrr.im.to_bits(), c.want_dvrr_im, "{}: dvrr.im", c.label);
        assert_eq!(abs_vrr.to_bits(), c.want_abs_vrr, "{}: abs_vrr", c.label);
        assert_eq!(dv0.re.to_bits(), c.want_dv0_re, "{}: dv0.re", c.label);
        assert_eq!(dv0.im.to_bits(), c.want_dv0_im, "{}: dv0.im", c.label);
        assert_eq!(cdiv.re.to_bits(), c.want_cdiv_re, "{}: cdiv.re", c.label);
        assert_eq!(cdiv.im.to_bits(), c.want_cdiv_im, "{}: cdiv.im", c.label);
    }
}
fn cpx_div(lhs: Cpx, rhs: Cpx) -> Cpx {
    if rhs.re.abs() < rhs.im.abs() {
        let ratio = rhs.re / rhs.im;
        let div = rhs.im + rhs.re * ratio;
        let tr = lhs.im + lhs.re * ratio;
        let ti = lhs.im * ratio - lhs.re;
        Cpx {
            re: tr / div,
            im: ti / div,
        }
    } else {
        let ratio = rhs.im / rhs.re;
        let div = rhs.re + rhs.im * ratio;
        let tr = lhs.re + lhs.im * ratio;
        let ti = lhs.im - lhs.re * ratio;
        Cpx {
            re: tr / div,
            im: ti / div,
        }
    }
}
