// SPDX-License-Identifier: GPL-3.0-or-later
//! Complex arithmetic helper (`Cpx`) and ASCII log writers (`LINA_period_growth.data`,
//! `LINA_work*.data`, `LINA_eigen*.data`) for `do_LINA` (`rsp_lina.f90:1010-1166`).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::controls::controls::StarError;
use crate::rsp::grid::RspEnvGrid;

/// Minimal double-precision complex scalar for `LINA` eigenfunction post-processing.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Cpx {
    pub re: f64,
    pub im: f64,
}

impl Cpx {
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Complex modulus via `spyres_math::libm_hypot`, matching glibc `cabs`
    /// (`__hypot_finite`) called by upstream `abs(complex)`
    /// (`rsp_lina.f90:1029,1039,1071,1138-1141`, `#823`, `DECISIONS #82`).
    pub fn abs(self) -> f64 {
        spyres_math::libm_hypot(self.re, self.im)
    }

    pub fn arg(self) -> f64 {
        spyres_math::atan2(self.im, self.re)
    }

    pub fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }

    pub fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }

    /// Complex-by-real product matching GCC `-fcx-fortran-rules` lowering
    /// (`r * z`, keeping `(r, 0)` zero cross-terms for signed-zero parity).
    pub fn mul_real(self, r: f64) -> Self {
        Self {
            re: r * self.re - self.im * 0.0,
            im: self.re * 0.0 + r * self.im,
        }
    }

    pub fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }

    /// Complex-by-real quotient (`z / r`) using GCC `-fcx-fortran-rules`
    /// Smith lowering with `rhs_im = 0` (`rsp_lina.f90:1010,1019,1118`).
    pub fn div_real(self, r: f64) -> Self {
        let ratio = 0.0 / r;
        let div = r + ratio * 0.0;
        let tr = self.re + self.im * ratio;
        let ti = self.im - self.re * ratio;
        Self {
            re: tr / div,
            im: ti / div,
        }
    }

    /// Real-by-complex quotient (`r / rhs`) using GCC `-fcx-fortran-rules`
    /// Smith lowering with `lhs_im = 0` (`rsp_lina.f90:990`).
    pub fn real_div(r: f64, rhs: Self) -> Self {
        if rhs.re.abs() < rhs.im.abs() {
            let ratio = rhs.re / rhs.im;
            let div = rhs.im + rhs.re * ratio;
            let tr = r * ratio + 0.0;
            let ti = ratio * 0.0 - r;
            Self {
                re: tr / div,
                im: ti / div,
            }
        } else {
            let ratio = rhs.im / rhs.re;
            let div = rhs.re + rhs.im * ratio;
            let tr = r + ratio * 0.0;
            let ti = 0.0 - r * ratio;
            Self {
                re: tr / div,
                im: ti / div,
            }
        }
    }

    /// Complex-by-complex quotient using GCC `-fcx-fortran-rules` Smith
    /// scaled division (`expand_complex_div_wide`).
    #[cfg(test)]
    pub fn div(self, rhs: Self) -> Self {
        if rhs.re.abs() < rhs.im.abs() {
            let ratio = rhs.re / rhs.im;
            let div = rhs.im + rhs.re * ratio;
            let tr = self.im + self.re * ratio;
            let ti = self.im * ratio - self.re;
            Self {
                re: tr / div,
                im: ti / div,
            }
        } else {
            let ratio = rhs.im / rhs.re;
            let div = rhs.re + rhs.im * ratio;
            let tr = self.re + self.im * ratio;
            let ti = self.im - self.re * ratio;
            Self {
                re: tr / div,
                im: ti / div,
            }
        }
    }

    pub fn conj_mul_imag(self, rhs: Self) -> f64 {
        self.re * rhs.im - self.im * rhs.re
    }
}

/// Writes `LINA_period_growth.data` (`rsp_build.f90:234-245`).
pub(crate) fn write_lina_summary(
    dir: &Path,
    periods_sec: &[f64],
    growth_rates: &[f64],
) -> Result<(), StarError> {
    fs::create_dir_all(dir).map_err(|e| {
        StarError::IoError(format!("create_dir_all {}: {e}", dir.display()))
    })?;
    let mut s = String::new();
    for (idx, (&p_s, &g)) in
        periods_sec.iter().zip(growth_rates.iter()).enumerate()
    {
        let _ = writeln!(s, "{idx:3}  {:16.5E}{:16.5E}", p_s / 86_400.0, g);
    }
    fs::write(dir.join("LINA_period_growth.data"), s).map_err(|e| {
        StarError::IoError(format!("write LINA_period_growth.data: {e}"))
    })
}

/// Writes `LINA_work<mode>.data` and `LINA_eigen<mode>.data` (`rsp_lina.f90:1010-1166`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn write_lina_mode_logs(
    dir: &Path,
    mode_1b: usize,
    nzn: usize,
    l0: f64,
    ek: f64,
    normc: f64,
    scale: Cpx,
    grid: &RspEnvGrid,
    elr: &[f64],
    elrm: &[f64],
    elrp: &[f64],
    elt: &[f64],
    eltp: &[f64],
    elz0: &[f64],
    elzp: &[f64],
    vrr: &[Cpx],
    vrt: &[Cpx],
    vrc: &[Cpx],
    qwk: &[f64],
    qwkev: &[f64],
    qwkpt: &[f64],
) -> Result<(), StarError> {
    fs::create_dir_all(dir).map_err(|e| {
        StarError::IoError(format!("create_dir_all {}: {e}", dir.display()))
    })?;
    let mut w_buf = String::from(
        "#ZONE  log(T)         X              WORK(P)         WORK(P_NU)      WORK(P_T)        CWORK(P)        CWORK(P_NU)        CWORK(P_T)\n",
    );
    let (mut cw_p, mut cw_ev, mut cw_pt) = (0.0, 0.0, 0.0);
    for i in 1..=nzn {
        cw_p += qwk[i];
        cw_ev += qwkev[i];
        cw_pt += qwkpt[i];
        let _ = writeln!(
            w_buf,
            "{:3} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E}",
            nzn + 1 - i,
            // `star/private/rsp_lina.f90:1098` calls `dlog10` (#198).
            spyres_math::libm_log10(grid.t[i]),
            grid.r[i] / grid.r[nzn],
            qwk[i] / ek,
            qwkev[i] / ek,
            qwkpt[i] / ek,
            cw_p / ek,
            cw_ev / ek,
            cw_pt / ek,
        );
    }
    let _ = writeln!(w_buf, "#KINETIC ENERGY:{ek:15.8E}");
    fs::write(dir.join(format!("LINA_work{mode_1b}.data")), w_buf)
        .map_err(|e| StarError::IoError(format!("write LINA_work: {e}")))?;

    let mut e_buf = String::from(
        "#ZONE  TEMP.           FRAC. RADIUS  ABS(dR/R)       PH(dR/R)        ABS(dT/T)       PH(dT/T)        ABS(dL/L)       PH(dL/L)        ABS(dE_T)       PH(dE_T)\n",
    );
    for i in 1..=nzn {
        let mut vrl = vrt[i]
            .mul_real(elt[i])
            .add(vrr[i].mul_real(elr[i]))
            .add(vrc[i].mul_real(elz0[i]));
        if i > 1 {
            vrl = vrl.add(vrr[i - 1].mul_real(elrm[i]));
        }
        if i < nzn {
            vrl = vrl
                .add(vrt[i + 1].mul_real(eltp[i]))
                .add(vrr[i + 1].mul_real(elrp[i]))
                .add(vrc[i + 1].mul_real(elzp[i]));
        }
        let dvrr = vrr[i].div_real(grid.r[i]).mul(scale);
        let dvrt = vrt[i].div_real(grid.t[i]).mul(scale);
        let dvrl = vrl.div_real(l0).mul(scale);
        let _ = writeln!(
            e_buf,
            "{:3} {:15.6E} {:15.6E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E} {:15.8E}",
            nzn + 1 - i,
            grid.t[i],
            grid.r[i] / grid.r[nzn],
            dvrr.abs(),
            dvrr.arg(),
            dvrt.abs(),
            dvrt.arg(),
            dvrl.abs(),
            dvrl.arg(),
            vrc[i].abs() / normc,
            vrc[i].arg(),
        );
    }
    fs::write(dir.join(format!("LINA_eigen{mode_1b}.data")), e_buf)
        .map_err(|e| StarError::IoError(format!("write LINA_eigen: {e}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::Cpx;

    /// Verifies `rsp_lina` complex arithmetic and `VRRS` bit-for-bit against
    /// gfortran (`-O2 -fprotect-parens -fno-sign-zero -std=f2008`,
    /// `-fcx-fortran-rules` Smith division + glibc `cabs` + explicit
    /// `sqrt(re^2 + im^2)`).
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
            let vtts =
                Cpx::new(f64::from_bits(c.vr_re), f64::from_bits(c.vr_im));
            let r_surf = f64::from_bits(c.r_surf);
            let r_i = f64::from_bits(c.r_i);
            let vrr =
                Cpx::new(f64::from_bits(c.vrr_re), f64::from_bits(c.vrr_im));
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
            let cdiv = vrr.div(vtts);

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
            assert_eq!(
                dvrr.re.to_bits(),
                c.want_dvrr_re,
                "{}: dvrr.re",
                c.label
            );
            assert_eq!(
                dvrr.im.to_bits(),
                c.want_dvrr_im,
                "{}: dvrr.im",
                c.label
            );
            assert_eq!(
                abs_vrr.to_bits(),
                c.want_abs_vrr,
                "{}: abs_vrr",
                c.label
            );
            assert_eq!(dv0.re.to_bits(), c.want_dv0_re, "{}: dv0.re", c.label);
            assert_eq!(dv0.im.to_bits(), c.want_dv0_im, "{}: dv0.im", c.label);
            assert_eq!(
                cdiv.re.to_bits(),
                c.want_cdiv_re,
                "{}: cdiv.re",
                c.label
            );
            assert_eq!(
                cdiv.im.to_bits(),
                c.want_cdiv_im,
                "{}: cdiv.im",
                c.label
            );
        }
    }
}
