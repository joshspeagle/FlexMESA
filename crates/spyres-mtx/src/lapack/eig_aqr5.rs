// SPDX-License-Identifier: GPL-3.0-or-later
//! Reference LAPACK 3.12.0 `DLAQR1` (`SRC/dlaqr1.f`) and `DLAQR5`
//! (`SRC/dlaqr5.f`): the first column of the double-shift polynomial and
//! the multishift QR sweep with chains of 3x3 bulges (`#814`), double
//! precision, transcribed in upstream's order of operations.
//!
//! Fortran `DO` loops whose bounds can be zero or negative (`INCOL` starts at
//! `KTOP - 2*NBMPS + 1`) are written with `isize` counters; array elements
//! are reached through 1-based `(i, j)` indices converted by `at`.

#![allow(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    clippy::int_plus_one
)]

use super::aux::{dlacpy, dlarfg, fmax, fmin};
use super::blas::dgemm;
use super::eig::dlaset;
use super::{dlamch, LapackError};

/// Column-major offset of 1-based element `(i, j)` with leading dimension
/// `ld`; `i, j >= 1`.
#[inline]
#[allow(clippy::cast_sign_loss)]
fn at(i: isize, j: isize, ld: usize) -> usize {
    debug_assert!(i >= 1 && j >= 1);
    (i - 1) as usize + (j - 1) as usize * ld
}

/// `DLAQR1` (`SRC/dlaqr1.f:120-183`): a scalar multiple of the first column
/// of `(H - (sr1 + i si1) I)(H - (sr2 + i si2) I)` for `n = 2` or `3`;
/// any other `n` returns without writing `v` (`dlaqr1.f:150-152`).
#[allow(clippy::float_cmp)]
pub fn dlaqr1(
    n: usize,
    h: &[f64],
    ldh: usize,
    sr1: f64,
    si1: f64,
    sr2: f64,
    si2: f64,
    v: &mut [f64],
) {
    let hh = |i: usize, j: usize| h[(i - 1) + (j - 1) * ldh];
    if n != 2 && n != 3 {
        return;
    }
    if n == 2 {
        // dlaqr1.f:155-164
        let s = (hh(1, 1) - sr2).abs() + si2.abs() + hh(2, 1).abs();
        if s == 0.0 {
            v[0] = 0.0;
            v[1] = 0.0;
        } else {
            let h21s = hh(2, 1) / s;
            v[0] = h21s * hh(1, 2) + (hh(1, 1) - sr1) * ((hh(1, 1) - sr2) / s)
                - si1 * (si2 / s);
            v[1] = h21s * (hh(1, 1) + hh(2, 2) - sr1 - sr2);
        }
    } else {
        // dlaqr1.f:166-181
        let s = (hh(1, 1) - sr2).abs()
            + si2.abs()
            + hh(2, 1).abs()
            + hh(3, 1).abs();
        if s == 0.0 {
            v[0] = 0.0;
            v[1] = 0.0;
            v[2] = 0.0;
        } else {
            let h21s = hh(2, 1) / s;
            let h31s = hh(3, 1) / s;
            v[0] = (hh(1, 1) - sr1) * ((hh(1, 1) - sr2) / s) - si1 * (si2 / s)
                + hh(1, 2) * h21s
                + hh(1, 3) * h31s;
            v[1] = h21s * (hh(1, 1) + hh(2, 2) - sr1 - sr2) + hh(2, 3) * h31s;
            v[2] = h31s * (hh(1, 1) + hh(3, 3) - sr1 - sr2) + h21s * hh(3, 2);
        }
    }
}

/// Deflation check shared by the two bulge loops of `DLAQR5`
/// (`dlaqr5.f:484-518` and `:672-704`, identical code): sets `H(K+1,K)` to
/// zero when the traditional and the Ahues-Tisseur criteria both hold.
#[allow(clippy::float_cmp)]
fn deflate_check(
    h: &mut [f64],
    ldh: usize,
    k: isize,
    ktop: isize,
    kbot: isize,
    smlnum: f64,
    ulp: f64,
) {
    if h[at(k + 1, k, ldh)] != 0.0 {
        let mut tst1 = h[at(k, k, ldh)].abs() + h[at(k + 1, k + 1, ldh)].abs();
        if tst1 == 0.0 {
            if k >= ktop + 1 {
                tst1 += h[at(k, k - 1, ldh)].abs();
            }
            if k >= ktop + 2 {
                tst1 += h[at(k, k - 2, ldh)].abs();
            }
            if k >= ktop + 3 {
                tst1 += h[at(k, k - 3, ldh)].abs();
            }
            if k <= kbot - 2 {
                tst1 += h[at(k + 2, k + 1, ldh)].abs();
            }
            if k <= kbot - 3 {
                tst1 += h[at(k + 3, k + 1, ldh)].abs();
            }
            if k <= kbot - 4 {
                tst1 += h[at(k + 4, k + 1, ldh)].abs();
            }
        }
        if h[at(k + 1, k, ldh)].abs() <= fmax(smlnum, ulp * tst1) {
            let h12 =
                fmax(h[at(k + 1, k, ldh)].abs(), h[at(k, k + 1, ldh)].abs());
            let h21 =
                fmin(h[at(k + 1, k, ldh)].abs(), h[at(k, k + 1, ldh)].abs());
            let h11 = fmax(
                h[at(k + 1, k + 1, ldh)].abs(),
                (h[at(k, k, ldh)] - h[at(k + 1, k + 1, ldh)]).abs(),
            );
            let h22 = fmin(
                h[at(k + 1, k + 1, ldh)].abs(),
                (h[at(k, k, ldh)] - h[at(k + 1, k + 1, ldh)]).abs(),
            );
            let scl = h11 + h12;
            let tst2 = h22 * (h11 / scl);
            if tst2 == 0.0 || h21 * (h12 / scl) <= fmax(smlnum, ulp * tst2) {
                h[at(k + 1, k, ldh)] = 0.0;
            }
        }
    }
}

/// `DLAQR5` (`SRC/dlaqr5.f:262-835`): one small-bulge multishift QR sweep
/// on the active block `H(KTOP:KBOT, KTOP:KBOT)` with `nshfts` shifts
/// `SR(j) + i SI(j)` (reordered in place as upstream does,
/// `dlaqr5.f:329-342`). `v` (`3 x NSHFTS/2`), `u` (`KDU x KDU`), `wv`
/// (`NV x KDU`) and `wh` (`KDU x NH`) are workspace.
///
/// `KACC22 = 1` or `2` accumulates the reflections in `U` and applies them
/// with `DGEMM` (`dlaqr5.f:361`, `:785-830`); 3.12.0 has no separate
/// `KACC22 = 2` branch.
///
/// # Errors
///
/// Propagates `DGEMM` argument errors.
#[allow(
    clippy::too_many_lines,
    clippy::float_cmp,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn dlaqr5(
    wantt: bool,
    wantz: bool,
    kacc22: i32,
    n: usize,
    ktop: usize,
    kbot: usize,
    nshfts: usize,
    sr: &mut [f64],
    si: &mut [f64],
    h: &mut [f64],
    ldh: usize,
    iloz: usize,
    ihiz: usize,
    z: &mut [f64],
    ldz: usize,
    v: &mut [f64],
    ldv: usize,
    u: &mut [f64],
    ldu: usize,
    nv: usize,
    wv: &mut [f64],
    ldwv: usize,
    nh: usize,
    wh: &mut [f64],
    ldwh: usize,
) -> Result<(), LapackError> {
    // dlaqr5.f:315-322
    if nshfts < 2 {
        return Ok(());
    }
    if ktop >= kbot {
        return Ok(());
    }
    let n_i = n as isize;
    let ktop = ktop as isize;
    let kbot = kbot as isize;
    let iloz_i = iloz as isize;
    let ihiz_i = ihiz as isize;
    let nv_i = nv as isize;
    let nh_i = nh as isize;

    // dlaqr5.f:329-342: shuffle shifts into pairs of real shifts and pairs
    // of complex conjugate shifts.
    let mut i = 1_usize;
    while i + 2 <= nshfts {
        if si[i - 1] != -si[i] {
            let swap = sr[i - 1];
            sr[i - 1] = sr[i];
            sr[i] = sr[i + 1];
            sr[i + 1] = swap;

            let swap = si[i - 1];
            si[i - 1] = si[i];
            si[i] = si[i + 1];
            si[i + 1] = swap;
        }
        i += 2;
    }

    // dlaqr5.f:349: NSHFTS is supposed to be even, but if it is odd, then
    // simply reduce it by one.
    let ns = (nshfts - nshfts % 2) as isize;

    // dlaqr5.f:353-356 (SAFMAX is computed but unused upstream)
    let safmin = dlamch::SFMIN;
    let ulp = dlamch::PREC;
    let smlnum = safmin * (n as f64 / ulp);

    // dlaqr5.f:361
    let accum = kacc22 == 1 || kacc22 == 2;

    // dlaqr5.f:365-366: clear trash
    if ktop + 2 <= kbot {
        h[at(ktop + 2, ktop, ldh)] = 0.0;
    }

    // dlaqr5.f:370-374
    let nbmps = ns / 2;
    let kdu = 4 * nbmps;

    // dlaqr5.f:378: create and chase chains of NBMPS bulges
    let mut incol = ktop - 2 * nbmps + 1;
    while incol <= kbot - 2 {
        // dlaqr5.f:382-388
        let mut jtop = if accum {
            ktop.max(incol)
        } else if wantt {
            1
        } else {
            ktop
        };

        let ndcol = incol + kdu;
        if accum {
            dlaset(b'A', kdu as usize, kdu as usize, 0.0, 1.0, u, ldu);
        }

        // dlaqr5.f:406: near-the-diagonal bulge chase
        let mut krcol = incol;
        let krcol_end = (incol + 2 * nbmps - 1).min(kbot - 2);
        while krcol <= krcol_end {
            // dlaqr5.f:415-419
            let mtop = 1.max((ktop - krcol) / 2 + 1);
            let mbot = nbmps.min((kbot - krcol - 1) / 2);
            let m22 = mbot + 1;
            let bmp22 = (mbot < nbmps) && (krcol + 2 * (m22 - 1)) == (kbot - 2);

            // dlaqr5.f:424-541: generate reflection to move the 2x2 bulge
            if bmp22 {
                let k = krcol + 2 * (m22 - 1);
                if k == ktop - 1 {
                    // dlaqr5.f:431-435
                    dlaqr1(
                        2,
                        &h[at(k + 1, k + 1, ldh)..],
                        ldh,
                        sr[(2 * m22 - 2) as usize],
                        si[(2 * m22 - 2) as usize],
                        sr[(2 * m22 - 1) as usize],
                        si[(2 * m22 - 1) as usize],
                        &mut v[at(1, m22, ldv)..],
                    );
                    let mut beta = v[at(1, m22, ldv)];
                    let tau =
                        dlarfg(2, &mut beta, &mut v[at(2, m22, ldv)..], 1);
                    v[at(1, m22, ldv)] = tau;
                } else {
                    // dlaqr5.f:437-441
                    let mut beta = h[at(k + 1, k, ldh)];
                    v[at(2, m22, ldv)] = h[at(k + 2, k, ldh)];
                    let tau =
                        dlarfg(2, &mut beta, &mut v[at(2, m22, ldv)..], 1);
                    v[at(1, m22, ldv)] = tau;
                    h[at(k + 1, k, ldh)] = beta;
                    h[at(k + 2, k, ldh)] = 0.0;
                }

                // dlaqr5.f:448-454: perform update from right within
                // computational window
                let t1 = v[at(1, m22, ldv)];
                let t2 = t1 * v[at(2, m22, ldv)];
                let v2 = v[at(2, m22, ldv)];
                let mut j = jtop;
                while j <= kbot.min(k + 3) {
                    let refsum =
                        h[at(j, k + 1, ldh)] + v2 * h[at(j, k + 2, ldh)];
                    h[at(j, k + 1, ldh)] = h[at(j, k + 1, ldh)] - refsum * t1;
                    h[at(j, k + 2, ldh)] = h[at(j, k + 2, ldh)] - refsum * t2;
                    j += 1;
                }

                // dlaqr5.f:459-472: perform update from left within
                // computational window
                let jbot = if accum {
                    ndcol.min(kbot)
                } else if wantt {
                    n_i
                } else {
                    kbot
                };
                let t1 = v[at(1, m22, ldv)];
                let t2 = t1 * v[at(2, m22, ldv)];
                let v2 = v[at(2, m22, ldv)];
                let mut j = k + 1;
                while j <= jbot {
                    let refsum =
                        h[at(k + 1, j, ldh)] + v2 * h[at(k + 2, j, ldh)];
                    h[at(k + 1, j, ldh)] = h[at(k + 1, j, ldh)] - refsum * t1;
                    h[at(k + 2, j, ldh)] = h[at(k + 2, j, ldh)] - refsum * t2;
                    j += 1;
                }

                // dlaqr5.f:483-519: the following convergence test requires
                // that the traditional small-compared-to-nearby-diagonals
                // criterion and the Ahues & Tisseur (LAWN 122, 1997)
                // criteria both be satisfied.
                if k >= ktop {
                    deflate_check(h, ldh, k, ktop, kbot, smlnum, ulp);
                }

                // dlaqr5.f:523-540: accumulate orthogonal transformations
                if accum {
                    let kms = k - incol;
                    let t1 = v[at(1, m22, ldv)];
                    let t2 = t1 * v[at(2, m22, ldv)];
                    let v2 = v[at(2, m22, ldv)];
                    let mut j = 1.max(ktop - incol);
                    while j <= kdu {
                        let refsum = u[at(j, kms + 1, ldu)]
                            + v2 * u[at(j, kms + 2, ldu)];
                        u[at(j, kms + 1, ldu)] =
                            u[at(j, kms + 1, ldu)] - refsum * t1;
                        u[at(j, kms + 2, ldu)] =
                            u[at(j, kms + 2, ldu)] - refsum * t2;
                        j += 1;
                    }
                } else if wantz {
                    let t1 = v[at(1, m22, ldv)];
                    let t2 = t1 * v[at(2, m22, ldv)];
                    let v2 = v[at(2, m22, ldv)];
                    let mut j = iloz_i;
                    while j <= ihiz_i {
                        let refsum =
                            z[at(j, k + 1, ldz)] + v2 * z[at(j, k + 2, ldz)];
                        z[at(j, k + 1, ldz)] =
                            z[at(j, k + 1, ldz)] - refsum * t1;
                        z[at(j, k + 2, ldz)] =
                            z[at(j, k + 2, ldz)] - refsum * t2;
                        j += 1;
                    }
                }
            }

            // dlaqr5.f:545-705: normal case: chain of 3-by-3 reflections
            let mut m = mbot;
            while m >= mtop {
                let k = krcol + 2 * (m - 1);
                if k == ktop - 1 {
                    // dlaqr5.f:548-552
                    dlaqr1(
                        3,
                        &h[at(ktop, ktop, ldh)..],
                        ldh,
                        sr[(2 * m - 2) as usize],
                        si[(2 * m - 2) as usize],
                        sr[(2 * m - 1) as usize],
                        si[(2 * m - 1) as usize],
                        &mut v[at(1, m, ldv)..],
                    );
                    let mut alpha = v[at(1, m, ldv)];
                    let tau = dlarfg(3, &mut alpha, &mut v[at(2, m, ldv)..], 1);
                    v[at(1, m, ldv)] = tau;
                } else {
                    // dlaqr5.f:559-565: perform delayed transformation of
                    // row below Mth bulge. Exploit fact that first two
                    // elements of row are actually zero.
                    let t1 = v[at(1, m, ldv)];
                    let t2 = t1 * v[at(2, m, ldv)];
                    let t3 = t1 * v[at(3, m, ldv)];
                    let refsum = v[at(3, m, ldv)] * h[at(k + 3, k + 2, ldh)];
                    h[at(k + 3, k, ldh)] = -refsum * t1;
                    h[at(k + 3, k + 1, ldh)] = -refsum * t2;
                    h[at(k + 3, k + 2, ldh)] =
                        h[at(k + 3, k + 2, ldh)] - refsum * t3;

                    // dlaqr5.f:570-573: calculate reflection to move Mth
                    // bulge one step.
                    let mut beta = h[at(k + 1, k, ldh)];
                    v[at(2, m, ldv)] = h[at(k + 2, k, ldh)];
                    v[at(3, m, ldv)] = h[at(k + 3, k, ldh)];
                    let tau = dlarfg(3, &mut beta, &mut v[at(2, m, ldv)..], 1);
                    v[at(1, m, ldv)] = tau;

                    // dlaqr5.f:580-632: a bulge may collapse because of
                    // vigilant deflation or destructive underflow. In the
                    // underflow case, try the two-small-subdiagonals trick
                    // to try to reinflate the bulge.
                    if h[at(k + 3, k, ldh)] != 0.0
                        || h[at(k + 3, k + 1, ldh)] != 0.0
                        || h[at(k + 3, k + 2, ldh)] == 0.0
                    {
                        // dlaqr5.f:585-587: typical case: not collapsed
                        // (yet).
                        h[at(k + 1, k, ldh)] = beta;
                        h[at(k + 2, k, ldh)] = 0.0;
                        h[at(k + 3, k, ldh)] = 0.0;
                    } else {
                        // dlaqr5.f:596-631: atypical case: collapsed.
                        // Attempt to reintroduce, ignoring H(K+1,K) and
                        // H(K+2,K). If the fill resulting from the new
                        // reflector is too large, then abandon it.
                        // Otherwise, use the new one.
                        let mut vt = [0.0_f64; 3];
                        dlaqr1(
                            3,
                            &h[at(k + 1, k + 1, ldh)..],
                            ldh,
                            sr[(2 * m - 2) as usize],
                            si[(2 * m - 2) as usize],
                            sr[(2 * m - 1) as usize],
                            si[(2 * m - 1) as usize],
                            &mut vt,
                        );
                        let mut alpha = vt[0];
                        let tau = dlarfg(3, &mut alpha, &mut vt[1..], 1);
                        vt[0] = tau;
                        let t1 = vt[0];
                        let t2 = t1 * vt[1];
                        let t3 = t1 * vt[2];
                        let refsum =
                            h[at(k + 1, k, ldh)] + vt[1] * h[at(k + 2, k, ldh)];

                        if (h[at(k + 2, k, ldh)] - refsum * t2).abs()
                            + (refsum * t3).abs()
                            > ulp
                                * (h[at(k, k, ldh)].abs()
                                    + h[at(k + 1, k + 1, ldh)].abs()
                                    + h[at(k + 2, k + 2, ldh)].abs())
                        {
                            // dlaqr5.f:615-617: starting a new bulge here
                            // would create non-negligible fill. Use the old
                            // one with trepidation.
                            h[at(k + 1, k, ldh)] = beta;
                            h[at(k + 2, k, ldh)] = 0.0;
                            h[at(k + 3, k, ldh)] = 0.0;
                        } else {
                            // dlaqr5.f:625-630: starting a new bulge here
                            // would create only negligible fill. Replace the
                            // old reflector with the new one.
                            h[at(k + 1, k, ldh)] =
                                h[at(k + 1, k, ldh)] - refsum * t1;
                            h[at(k + 2, k, ldh)] = 0.0;
                            h[at(k + 3, k, ldh)] = 0.0;
                            v[at(1, m, ldv)] = vt[0];
                            v[at(2, m, ldv)] = vt[1];
                            v[at(3, m, ldv)] = vt[2];
                        }
                    }
                }

                // dlaqr5.f:641-650: apply reflection from the right and the
                // first column of update from the left. These updates are
                // required for the vigilant deflation check. We still delay
                // most of the updates from the left for efficiency.
                let t1 = v[at(1, m, ldv)];
                let t2 = t1 * v[at(2, m, ldv)];
                let t3 = t1 * v[at(3, m, ldv)];
                let v2 = v[at(2, m, ldv)];
                let v3 = v[at(3, m, ldv)];
                let mut j = jtop;
                while j <= kbot.min(k + 3) {
                    let refsum = h[at(j, k + 1, ldh)]
                        + v2 * h[at(j, k + 2, ldh)]
                        + v3 * h[at(j, k + 3, ldh)];
                    h[at(j, k + 1, ldh)] = h[at(j, k + 1, ldh)] - refsum * t1;
                    h[at(j, k + 2, ldh)] = h[at(j, k + 2, ldh)] - refsum * t2;
                    h[at(j, k + 3, ldh)] = h[at(j, k + 3, ldh)] - refsum * t3;
                    j += 1;
                }

                // dlaqr5.f:655-659: perform update from left for subsequent
                // column.
                let refsum = h[at(k + 1, k + 1, ldh)]
                    + v2 * h[at(k + 2, k + 1, ldh)]
                    + v3 * h[at(k + 3, k + 1, ldh)];
                h[at(k + 1, k + 1, ldh)] =
                    h[at(k + 1, k + 1, ldh)] - refsum * t1;
                h[at(k + 2, k + 1, ldh)] =
                    h[at(k + 2, k + 1, ldh)] - refsum * t2;
                h[at(k + 3, k + 1, ldh)] =
                    h[at(k + 3, k + 1, ldh)] - refsum * t3;

                // dlaqr5.f:670-704: the following convergence test requires
                // that the traditional small-compared-to-nearby-diagonals
                // criterion and the Ahues & Tisseur (LAWN 122, 1997)
                // criteria both be satisfied (`CYCLE` when K < KTOP).
                if k >= ktop {
                    deflate_check(h, ldh, k, ktop, kbot, smlnum, ulp);
                }
                m -= 1;
            }

            // dlaqr5.f:709-729: multiply H by reflections from the left
            let jbot = if accum {
                ndcol.min(kbot)
            } else if wantt {
                n_i
            } else {
                kbot
            };

            let mut m = mbot;
            while m >= mtop {
                let k = krcol + 2 * (m - 1);
                let t1 = v[at(1, m, ldv)];
                let t2 = t1 * v[at(2, m, ldv)];
                let t3 = t1 * v[at(3, m, ldv)];
                let v2 = v[at(2, m, ldv)];
                let v3 = v[at(3, m, ldv)];
                let mut j = ktop.max(krcol + 2 * m);
                while j <= jbot {
                    let refsum = h[at(k + 1, j, ldh)]
                        + v2 * h[at(k + 2, j, ldh)]
                        + v3 * h[at(k + 3, j, ldh)];
                    h[at(k + 1, j, ldh)] = h[at(k + 1, j, ldh)] - refsum * t1;
                    h[at(k + 2, j, ldh)] = h[at(k + 2, j, ldh)] - refsum * t2;
                    h[at(k + 3, j, ldh)] = h[at(k + 3, j, ldh)] - refsum * t3;
                    j += 1;
                }
                m -= 1;
            }

            // dlaqr5.f:733-775: accumulate orthogonal transformations.
            if accum {
                // dlaqr5.f:739-755: accumulate U. (If needed, update Z
                // later with an efficient matrix-matrix multiply.)
                let mut m = mbot;
                while m >= mtop {
                    let k = krcol + 2 * (m - 1);
                    let kms = k - incol;
                    let mut i2 = 1.max(ktop - incol);
                    i2 = i2.max(kms - (krcol - incol) + 1);
                    let i4 = kdu.min(krcol + 2 * (mbot - 1) - incol + 5);
                    let t1 = v[at(1, m, ldv)];
                    let t2 = t1 * v[at(2, m, ldv)];
                    let t3 = t1 * v[at(3, m, ldv)];
                    let v2 = v[at(2, m, ldv)];
                    let v3 = v[at(3, m, ldv)];
                    let mut j = i2;
                    while j <= i4 {
                        let refsum = u[at(j, kms + 1, ldu)]
                            + v2 * u[at(j, kms + 2, ldu)]
                            + v3 * u[at(j, kms + 3, ldu)];
                        u[at(j, kms + 1, ldu)] =
                            u[at(j, kms + 1, ldu)] - refsum * t1;
                        u[at(j, kms + 2, ldu)] =
                            u[at(j, kms + 2, ldu)] - refsum * t2;
                        u[at(j, kms + 3, ldu)] =
                            u[at(j, kms + 3, ldu)] - refsum * t3;
                        j += 1;
                    }
                    m -= 1;
                }
            } else if wantz {
                // dlaqr5.f:762-774: U is not accumulated, so update Z now
                // by multiplying by reflections from the right.
                let mut m = mbot;
                while m >= mtop {
                    let k = krcol + 2 * (m - 1);
                    let t1 = v[at(1, m, ldv)];
                    let t2 = t1 * v[at(2, m, ldv)];
                    let t3 = t1 * v[at(3, m, ldv)];
                    let v2 = v[at(2, m, ldv)];
                    let v3 = v[at(3, m, ldv)];
                    let mut j = iloz_i;
                    while j <= ihiz_i {
                        let refsum = z[at(j, k + 1, ldz)]
                            + v2 * z[at(j, k + 2, ldz)]
                            + v3 * z[at(j, k + 3, ldz)];
                        z[at(j, k + 1, ldz)] =
                            z[at(j, k + 1, ldz)] - refsum * t1;
                        z[at(j, k + 2, ldz)] =
                            z[at(j, k + 2, ldz)] - refsum * t2;
                        z[at(j, k + 3, ldz)] =
                            z[at(j, k + 3, ldz)] - refsum * t3;
                        j += 1;
                    }
                    m -= 1;
                }
            }

            // dlaqr5.f:779: end of near-the-diagonal bulge chase.
            krcol += 1;
        }

        // dlaqr5.f:785-830: use U (if accumulated) to update far-from-
        // diagonal entries in H. If required, use U to update Z as well.
        if accum {
            let jbot;
            if wantt {
                jtop = 1;
                jbot = n_i;
            } else {
                jtop = ktop;
                jbot = kbot;
            }
            let k1 = 1.max(ktop - incol);
            let nu = (kdu - 0.max(ndcol - kbot)) - k1 + 1;

            // dlaqr5.f:798-805: horizontal multiply
            let mut jcol = ndcol.min(kbot) + 1;
            while jcol <= jbot {
                let jlen = nh_i.min(jbot - jcol + 1);
                dgemm(
                    b'C',
                    b'N',
                    nu as usize,
                    jlen as usize,
                    nu as usize,
                    1.0,
                    &u[at(k1, k1, ldu)..],
                    ldu,
                    &h[at(incol + k1, jcol, ldh)..],
                    ldh,
                    0.0,
                    wh,
                    ldwh,
                )?;
                dlacpy(
                    b'A',
                    nu as usize,
                    jlen as usize,
                    wh,
                    ldwh,
                    &mut h[at(incol + k1, jcol, ldh)..],
                    ldh,
                );
                jcol += nh_i;
            }

            // dlaqr5.f:809-816: vertical multiply
            let mut jrow = jtop;
            while jrow <= ktop.max(incol) - 1 {
                let jlen = nv_i.min(ktop.max(incol) - jrow);
                dgemm(
                    b'N',
                    b'N',
                    jlen as usize,
                    nu as usize,
                    nu as usize,
                    1.0,
                    &h[at(jrow, incol + k1, ldh)..],
                    ldh,
                    &u[at(k1, k1, ldu)..],
                    ldu,
                    0.0,
                    wv,
                    ldwv,
                )?;
                dlacpy(
                    b'A',
                    jlen as usize,
                    nu as usize,
                    wv,
                    ldwv,
                    &mut h[at(jrow, incol + k1, ldh)..],
                    ldh,
                );
                jrow += nv_i;
            }

            // dlaqr5.f:820-829: Z multiply (also vertical)
            if wantz {
                let mut jrow = iloz_i;
                while jrow <= ihiz_i {
                    let jlen = nv_i.min(ihiz_i - jrow + 1);
                    dgemm(
                        b'N',
                        b'N',
                        jlen as usize,
                        nu as usize,
                        nu as usize,
                        1.0,
                        &z[at(jrow, incol + k1, ldz)..],
                        ldz,
                        &u[at(k1, k1, ldu)..],
                        ldu,
                        0.0,
                        wv,
                        ldwv,
                    )?;
                    dlacpy(
                        b'A',
                        jlen as usize,
                        nu as usize,
                        wv,
                        ldwv,
                        &mut z[at(jrow, incol + k1, ldz)..],
                        ldz,
                    );
                    jrow += nv_i;
                }
            }
        }

        incol += 2 * nbmps;
    }
    Ok(())
}
