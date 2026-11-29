// SPDX-License-Identifier: GPL-3.0-or-later
//! Reference LAPACK 3.12.0 small-bulge multishift QR drivers `DLAQR0`
//! (`SRC/dlaqr0.f`) and `DLAQR4` (`SRC/dlaqr4.f`), and the tuning function
//! `IPARMQ` (`SRC/iparmq.f`) that `ILAENV` forwards to for `ISPEC` 12 to 17
//! (`SRC/ilaenv.f:188-189, 744`), double precision, as the MESA SDK `26.6.1`
//! builds them (`gfortran -O2 -fPIC`; `iparmq` CRMATH-patched, so its binary32
//! `LOG` is the correctly rounded `log_r_sp`).
//!
//! `DLAQR0` and `DLAQR4` differ only in the aggressive-early-deflation routine
//! they call (`DLAQR3` / `DLAQR2`), in the name they pass to `ILAENV`, and in
//! the eigenvalue solve used for the shifts (`DLAQR0` calls `DLAQR4` when
//! `NS > NMIN`, `DLAQR4` always calls `DLAHQR`); one body transcribes both,
//! with the variant selecting those three points.
//!
//! # Scratch arrays
//!
//! Upstream passes sub-blocks of `H` itself as workspace to `DLAQR3`/`DLAQR2`
//! (`V = H(KV,1)`, `T = H(KV,KT)`, `WV = H(KWV,1)`; `dlaqr0.f:519-522`) and to
//! `DLAQR5` (`U = H(KU,1)`, `WV = H(KWV,1)`, `WH = H(KU,KWH)`;
//! `dlaqr0.f:707-710`), and copies the shift block into `H(KT,1)` for the
//! shift computation (`dlaqr0.f:583-594`). These regions lie strictly below
//! the subdiagonal (and below the bulges, which reach `H(K+3,K)`), the callee
//! writes them before it reads them, and `DLAQR0` never reads them afterwards,
//! so this port gives each its own zero-initialised temporary of the same
//! shape. Leading dimensions do not enter the arithmetic, so the results are
//! unchanged; only the junk upstream leaves below the subdiagonal differs
//! (`DHSEQR` clears it, `dhseqr.f:502-503`). The justifying first writes in
//! the callees are cited at each call.

#![allow(clippy::fn_params_excessive_bools)]

use super::eig::{dlahqr, dlanv2};
use super::eig_aqr23::{dlaqr2, dlaqr3};
use super::eig_aqr5::dlaqr5;
use super::{ix, LapackError};

/// `NTINY` (`dlaqr0.f:277-278`).
const NTINY: usize = 15;
/// `KEXNW` (`dlaqr0.f:283-284`).
const KEXNW: isize = 5;
/// `KEXSH` (`dlaqr0.f:289-290`).
const KEXSH: isize = 6;
/// `WILK1` (`dlaqr0.f:294-295`).
const WILK1: f64 = 0.75;
/// `WILK2` (`dlaqr0.f:294-295`).
const WILK2: f64 = -0.4375;

/// Binary32 natural logarithm as the SDK's CRMATH `log_r_sp` computes it:
/// correctly rounded. The crlibm binary64 `log` rounded to binary32 is the
/// correctly rounded binary32 value whenever the binary64 result is not
/// within a binary64 ulp of a binary32 rounding midpoint; the unit test
/// `log_r_sp_matches_correct_rounding_for_iparmq_arguments` checks that for
/// every argument `IPARMQ` can pass here (`REAL(NH)` with `NH <= 100_000`,
/// and `2.0`).
#[allow(clippy::cast_possible_truncation)]
fn log_r_sp(x: f32) -> f32 {
    flexmesa_math::log(f64::from(x)) as f32
}

/// `NINT` of a binary32 value (round half away from zero).
#[allow(clippy::cast_possible_truncation)]
fn nint_r(x: f32) -> i32 {
    x.round() as i32
}

/// Fortran `MOD` for integers (sign of the dividend).
const fn imod(a: isize, b: isize) -> isize {
    a % b
}

/// `IPARMQ` (`SRC/iparmq.f:259-343`): tuning parameters for `xHSEQR` and the
/// `xLAQR*` family. `ILAENV(ISPEC, NAME, OPTS, N1, N2, N3, N4)` with
/// `12 <= ISPEC <= 17` returns `IPARMQ(ISPEC, NAME, OPTS, N1, N2, N3, N4)`
/// unchanged (`ilaenv.f:188-189, 744`), so `n`, `ilo`, `ihi`, `lwork` are
/// `ILAENV`'s `N1` to `N4`. `OPTS`, `N` and `LWORK` are not read.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn iparmq(
    ispec: i32,
    name: &str,
    _opts: &str,
    _n: i32,
    ilo: i32,
    ihi: i32,
    _lwork: i32,
) -> i32 {
    const INMIN: i32 = 12;
    const INWIN: i32 = 13;
    const INIBL: i32 = 14;
    const ISHFTS: i32 = 15;
    const IACC22: i32 = 16;
    const ICOST: i32 = 17;
    const NMIN: i32 = 75;
    const K22MIN: i32 = 14;
    const KACMIN: i32 = 14;
    const NIBBLE: i32 = 14;
    const KNWSWP: i32 = 500;
    const RCOST: i32 = 10;
    const TWO: f32 = 2.0;
    // NH and NS are set only on the ISHFTS/INWIN/IACC22 path
    // (iparmq.f:259-279), the only paths that read them.
    let mut nh = 0_i32;
    let mut ns = 0_i32;
    if ispec == ISHFTS || ispec == INWIN || ispec == IACC22 {
        // iparmq.f:264-278
        nh = ihi - ilo + 1;
        ns = 2;
        if nh >= 30 {
            ns = 4;
        }
        if nh >= 60 {
            ns = 10;
        }
        if nh >= 150 {
            // iparmq.f:271: REAL(4) LOG (CRMATH log_r_sp), REAL division, NINT.
            let q = log_r_sp(nh as f32) / log_r_sp(TWO);
            ns = 10.max(nh / nint_r(q));
        }
        if nh >= 590 {
            ns = 64;
        }
        if nh >= 3000 {
            ns = 128;
        }
        if nh >= 6000 {
            ns = 256;
        }
        ns = 2.max(ns - ns % 2);
    }
    if ispec == INMIN {
        // iparmq.f:281-288
        NMIN
    } else if ispec == INIBL {
        NIBBLE
    } else if ispec == ISHFTS {
        ns
    } else if ispec == INWIN {
        // iparmq.f:296-302
        if nh <= KNWSWP {
            ns
        } else {
            3 * ns / 2
        }
    } else if ispec == IACC22 {
        // iparmq.f:304-339: upper-case NAME (the ASCII branch, ICHAR('Z') = 90,
        // iparmq.f:310-319), then test SUBNAM.
        let mut subnam = [b' '; 6];
        for (k, c) in name.bytes().take(6).enumerate() {
            subnam[k] = c;
        }
        if subnam[0].is_ascii_lowercase() {
            for c in &mut subnam {
                if c.is_ascii_lowercase() {
                    *c -= 32;
                }
            }
        }
        let mut v = 0;
        if &subnam[1..6] == b"GGHRD" || &subnam[1..6] == b"GGHD3" {
            v = 1;
            if nh >= K22MIN {
                v = 2;
            }
        } else if &subnam[3..6] == b"EXC" {
            if nh >= KACMIN {
                v = 1;
            }
            if nh >= K22MIN {
                v = 2;
            }
        } else if &subnam[1..6] == b"HSEQR" || &subnam[1..5] == b"LAQR" {
            if ns >= KACMIN {
                v = 1;
            }
            if ns >= K22MIN {
                v = 2;
            }
        }
        v
    } else if ispec == ICOST {
        RCOST
    } else {
        -1
    }
}

/// Which of the two identical drivers is running.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Variant {
    /// `DLAQR0`: `DLAQR3` deflation, `DLAQR4` for large shift blocks.
    Q0,
    /// `DLAQR4`: `DLAQR2` deflation, `DLAHQR` for the shifts.
    Q4,
}

/// `DLAQR0` (`SRC/dlaqr0.f:322-733`): Schur factorization of a Hessenberg
/// matrix by multishift QR with aggressive early deflation. Returns `INFO`;
/// `WORK(1)` (`LWKOPT`) is written to `work[0]`.
///
/// # Errors
///
/// Propagates errors of the routines it calls.
pub fn dlaqr0(
    wantt: bool,
    wantz: bool,
    n: usize,
    ilo: usize,
    ihi: usize,
    h: &mut [f64],
    ldh: usize,
    wr: &mut [f64],
    wi: &mut [f64],
    iloz: usize,
    ihiz: usize,
    z: &mut [f64],
    ldz: usize,
    work: &mut [f64],
    lwork: isize,
) -> Result<usize, LapackError> {
    dlaqr04(
        Variant::Q0,
        wantt,
        wantz,
        n,
        ilo,
        ihi,
        h,
        ldh,
        wr,
        wi,
        iloz,
        ihiz,
        z,
        ldz,
        work,
        lwork,
    )
}

/// `DLAQR4` (`SRC/dlaqr4.f:328-732`): as [`dlaqr0`] but with `DLAQR2` for
/// the deflation and `DLAHQR` for the shifts (it is the routine `DLAQR0`
/// and `DLAQR3` call recursively). Returns `INFO`; `WORK(1)` in `work[0]`.
///
/// # Errors
///
/// Propagates errors of the routines it calls.
pub fn dlaqr4(
    wantt: bool,
    wantz: bool,
    n: usize,
    ilo: usize,
    ihi: usize,
    h: &mut [f64],
    ldh: usize,
    wr: &mut [f64],
    wi: &mut [f64],
    iloz: usize,
    ihiz: usize,
    z: &mut [f64],
    ldz: usize,
    work: &mut [f64],
    lwork: isize,
) -> Result<usize, LapackError> {
    dlaqr04(
        Variant::Q4,
        wantt,
        wantz,
        n,
        ilo,
        ihi,
        h,
        ldh,
        wr,
        wi,
        iloz,
        ihiz,
        z,
        ldz,
        work,
        lwork,
    )
}

/// The aggressive-early-deflation call of the variant (`DLAQR3` for
/// `DLAQR0`, `DLAQR2` for `DLAQR4`). Returns `(LS, LD)`.
fn deflate(
    variant: Variant,
    wantt: bool,
    wantz: bool,
    n: usize,
    ktop: usize,
    kbot: usize,
    nw: usize,
    h: &mut [f64],
    ldh: usize,
    iloz: usize,
    ihiz: usize,
    z: &mut [f64],
    ldz: usize,
    sr: &mut [f64],
    si: &mut [f64],
    v: &mut [f64],
    ldv: usize,
    nh: usize,
    t: &mut [f64],
    ldt: usize,
    nv: usize,
    wv: &mut [f64],
    ldwv: usize,
    work: &mut [f64],
    lwork: isize,
) -> Result<(usize, usize), LapackError> {
    match variant {
        Variant::Q0 => dlaqr3(
            wantt, wantz, n, ktop, kbot, nw, h, ldh, iloz, ihiz, z, ldz, sr,
            si, v, ldv, nh, t, ldt, nv, wv, ldwv, work, lwork,
        ),
        Variant::Q4 => dlaqr2(
            wantt, wantz, n, ktop, kbot, nw, h, ldh, iloz, ihiz, z, ldz, sr,
            si, v, ldv, nh, t, ldt, nv, wv, ldwv, work, lwork,
        ),
    }
}

/// `ILAENV(ispec, NAME, JBCMPZ, N, ILO, IHI, LWORK)` for `12 <= ispec <= 16`
/// as called from `DLAQR0`/`DLAQR4` (`dlaqr0.f:367, 376, 401, 406, 412`):
/// forwarded unchanged to [`iparmq`] (`ilaenv.f:744`).
#[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
fn ilaenv_q(
    ispec: i32,
    name: &str,
    jbcmpz: &str,
    n: usize,
    ilo: usize,
    ihi: usize,
    lwork: isize,
) -> isize {
    iparmq(
        ispec,
        name,
        jbcmpz,
        n as i32,
        ilo as i32,
        ihi as i32,
        lwork as i32,
    ) as isize
}

/// Shared body of `DLAQR0` and `DLAQR4`. Line numbers cite `dlaqr0.f`; the
/// same statements are 6 lines later in `dlaqr4.f` up to the shift solve
/// (`dlaqr0.f:585-594` / `dlaqr4.f:591-593`) and 1 line earlier after it.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::float_cmp,
    clippy::int_plus_one,
    clippy::too_many_lines
)]
fn dlaqr04(
    variant: Variant,
    wantt: bool,
    wantz: bool,
    n: usize,
    ilo: usize,
    ihi: usize,
    h: &mut [f64],
    ldh: usize,
    wr: &mut [f64],
    wi: &mut [f64],
    iloz: usize,
    ihiz: usize,
    z: &mut [f64],
    ldz: usize,
    work: &mut [f64],
    lwork: isize,
) -> Result<usize, LapackError> {
    let name = match variant {
        Variant::Q0 => "DLAQR0",
        Variant::Q4 => "DLAQR4",
    };
    // dlaqr0.f:322-329
    let mut info: usize = 0;
    if n == 0 {
        work[0] = 1.0;
        return Ok(info);
    }
    let lwkopt: isize;
    if n <= NTINY {
        // dlaqr0.f:331-338
        lwkopt = 1;
        if lwork != -1 {
            info = dlahqr(
                wantt, wantz, n, ilo, ihi, h, ldh, wr, wi, iloz, ihiz, z, ldz,
            );
        }
    } else {
        // dlaqr0.f:350-359
        let jbcmpz = match (wantt, wantz) {
            (true, true) => "SV",
            (true, false) => "SN",
            (false, true) => "EV",
            (false, false) => "EN",
        };
        let ni = n as isize;
        let iloi = ilo as isize;
        let ihii = ihi as isize;

        // dlaqr0.f:367-369
        let mut nwr = ilaenv_q(13, name, jbcmpz, n, ilo, ihi, lwork);
        nwr = nwr.max(2);
        nwr = (ihii - iloi + 1).min((ni - 1) / 3).min(nwr);

        // dlaqr0.f:376-378
        let mut nsr = ilaenv_q(15, name, jbcmpz, n, ilo, ihi, lwork);
        nsr = nsr.min((ni - 3) / 6).min(ihii - iloi);
        nsr = 2.max(nsr - imod(nsr, 2));

        // dlaqr0.f:384-386: workspace query of DLAQR3 with NW = NWR+1 and
        // V, T, WV all H (LDH, N). A query reads none of V, T, WV, so
        // stand-ins whose leading dimension admits JW <= NWR+1 rows are
        // passed.
        {
            let nwq = (nwr + 1) as usize;
            let mut qv = vec![0.0_f64; nwq * nwq];
            let mut qt = vec![0.0_f64; nwq * nwq];
            let mut qwv = vec![0.0_f64; nwq * nwq];
            deflate(
                variant, wantt, wantz, n, ilo, ihi, nwq, h, ldh, iloz, ihiz, z,
                ldz, wr, wi, &mut qv, nwq, n, &mut qt, nwq, n, &mut qwv, nwq,
                work, -1,
            )?;
        }

        // dlaqr0.f:390
        lwkopt = (3 * nsr / 2).max(work[0] as isize);

        // dlaqr0.f:394-397
        if lwork == -1 {
            work[0] = lwkopt as f64;
            return Ok(info);
        }

        // dlaqr0.f:401-414
        let mut nmin = ilaenv_q(12, name, jbcmpz, n, ilo, ihi, lwork);
        nmin = (NTINY as isize).max(nmin);
        let mut nibble = ilaenv_q(14, name, jbcmpz, n, ilo, ihi, lwork);
        nibble = 0.max(nibble);
        let mut kacc22 = ilaenv_q(16, name, jbcmpz, n, ilo, ihi, lwork);
        kacc22 = 0.max(kacc22);
        kacc22 = 2.min(kacc22);

        // dlaqr0.f:419-420
        let nwmax = ((ni - 1) / 3).min(lwork / 2);
        let mut nw = nwmax;

        // dlaqr0.f:425-426
        let mut nsmax = ((ni - 3) / 6).min(2 * lwork / 3);
        nsmax -= imod(nsmax, 2);

        // dlaqr0.f:430
        let mut ndfl: isize = 1;

        // dlaqr0.f:434
        let itmax = (30_isize.max(2 * KEXSH)) * 10_isize.max(ihii - iloi + 1);

        // dlaqr0.f:438
        let mut kbot: isize = ihii;
        // NDEC is first read at dlaqr0.f:493, only after dlaqr0.f:492 has set
        // it (NDFL < KEXNW on the first pass).
        let mut ndec: isize = -1;
        let mut converged = false;

        // dlaqr0.f:442
        for _it in 1..=itmax {
            // dlaqr0.f:446-447
            if kbot < iloi {
                converged = true;
                break;
            }
            // dlaqr0.f:451-457
            let mut k = kbot;
            let mut found = false;
            while k > iloi {
                if h[ix(k as usize, (k - 1) as usize, ldh)] == 0.0 {
                    found = true;
                    break;
                }
                k -= 1;
            }
            if !found {
                k = iloi;
            }
            let ktop = k;

            // dlaqr0.f:475-490
            let nh = kbot - ktop + 1;
            let nwupbd = nh.min(nwmax);
            if ndfl < KEXNW {
                nw = nwupbd.min(nwr);
            } else {
                nw = nwupbd.min(2 * nw);
            }
            if nw < nwmax {
                if nw >= nh - 1 {
                    nw = nh;
                } else {
                    let kwtop = kbot - nw + 1;
                    if h[ix(kwtop as usize, (kwtop - 1) as usize, ldh)].abs()
                        > h[ix((kwtop - 1) as usize, (kwtop - 2) as usize, ldh)]
                            .abs()
                    {
                        nw += 1;
                    }
                }
            }
            // dlaqr0.f:491-498
            if ndfl < KEXNW {
                ndec = -1;
            } else if ndec >= 0 || nw >= nwupbd {
                ndec += 1;
                if nw - ndec < 2 {
                    ndec = 0;
                }
                nw -= ndec;
            }

            // dlaqr0.f:511-515 (KV, KWV only locate the scratch in H)
            let kt = nw + 1;
            let nho = (ni - nw - 1) - kt + 1;
            let kwv = nw + 2;
            let nve = (ni - nw) - kwv + 1;

            // dlaqr0.f:519-522: V = H(KV,1) (NW x NW), T = H(KV,KT)
            // (NW x NHO), WV = H(KWV,1) (NVE x NW). In DLAQR3/DLAQR2, V is
            // set by DLASET before any read (dlaqr3.f:410), T by the
            // DLACPY/DCOPY of the window (dlaqr3.f:407-408; the rest of T
            // below its subdiagonal is cleared by DLAHQR before it is read,
            // or used as DLAQR4 scratch, and zeroed at dlaqr3.f:423-427), and
            // WV only as a DGEMM product with BETA = 0 (dlaqr3.f:642-643,
            // 664-665) before its DLACPY reads. All three are pure scratch:
            // fresh temporaries.
            let nwu = nw as usize;
            let nhou = nho.max(0) as usize;
            let nveu = nve.max(0) as usize;
            let ldv = nwu.max(1);
            let ldt = nwu.max(1);
            let ldwv = nveu.max(1);
            let mut v = vec![0.0_f64; ldv * nwu.max(1)];
            let mut t = vec![0.0_f64; ldt * nhou.max(nwu).max(1)];
            let mut wv = vec![0.0_f64; ldwv * nwu.max(1)];
            let (ls, ld) = deflate(
                variant,
                wantt,
                wantz,
                n,
                ktop as usize,
                kbot as usize,
                nwu,
                h,
                ldh,
                iloz,
                ihiz,
                z,
                ldz,
                wr,
                wi,
                &mut v,
                ldv,
                nhou,
                &mut t,
                ldt,
                nveu,
                &mut wv,
                ldwv,
                work,
                lwork,
            )?;
            let ls = ls as isize;
            let ld = ld as isize;

            // dlaqr0.f:526
            kbot -= ld;

            // dlaqr0.f:530
            let mut ks = kbot - ls + 1;

            // dlaqr0.f:538-539
            if ld == 0
                || (100 * ld <= nw * nibble
                    && kbot - ktop + 1 > nmin.min(nwmax))
            {
                // dlaqr0.f:545-546
                let mut ns = nsmax.min(nsr).min(2.max(kbot - ktop));
                ns -= imod(ns, 2);

                if imod(ndfl, KEXSH) == 0 {
                    // dlaqr0.f:555-571: exceptional shifts.
                    ks = kbot - ns + 1;
                    let ilast = (ks + 1).max(ktop + 2);
                    let mut i = kbot;
                    while i >= ilast {
                        let iu = i as usize;
                        let ss = h[ix(iu, iu - 1, ldh)].abs()
                            + h[ix(iu - 1, iu - 2, ldh)].abs();
                        let aa = WILK1 * ss + h[ix(iu, iu, ldh)];
                        let bb = ss;
                        let cc = WILK2 * ss;
                        let dd = aa;
                        let r = dlanv2(aa, bb, cc, dd);
                        wr[iu - 2] = r.rt1r;
                        wi[iu - 2] = r.rt1i;
                        wr[iu - 1] = r.rt2r;
                        wi[iu - 1] = r.rt2i;
                        i -= 2;
                    }
                    if ks == ktop {
                        let k1 = ks as usize;
                        wr[k1] = h[ix(k1 + 1, k1 + 1, ldh)];
                        wi[k1] = 0.0;
                        wr[k1 - 1] = wr[k1];
                        wi[k1 - 1] = wi[k1];
                    }
                } else {
                    // dlaqr0.f:580-611: not enough shifts from the deflation
                    // window; compute them from the trailing NS x NS block.
                    if kbot - ks + 1 <= ns / 2 {
                        ks = kbot - ns + 1;
                        // dlaqr0.f:582-584: the block is copied to H(KT,1)
                        // (rows N-NS+1..N, columns 1..NS, below the bulge
                        // region) and only that copy is used by the solve and
                        // then dropped; a fresh NS x NS copy is equivalent.
                        let nsu = ns as usize;
                        let ksu = ks as usize;
                        let ldk = nsu.max(1);
                        let mut hk = vec![0.0_f64; ldk * nsu.max(1)];
                        for jj in 1..=nsu {
                            for ii in 1..=nsu {
                                hk[ix(ii, jj, ldk)] =
                                    h[ix(ksu + ii - 1, ksu + jj - 1, ldh)];
                            }
                        }
                        let mut zdum = [0.0_f64; 1];
                        let inf = if variant == Variant::Q0 && ns > nmin {
                            // dlaqr0.f:585-589
                            dlaqr4(
                                false,
                                false,
                                nsu,
                                1,
                                nsu,
                                &mut hk,
                                ldk,
                                &mut wr[ksu - 1..],
                                &mut wi[ksu - 1..],
                                1,
                                1,
                                &mut zdum,
                                1,
                                work,
                                lwork,
                            )?
                        } else {
                            // dlaqr0.f:591-593 (dlaqr4.f:591-593)
                            dlahqr(
                                false,
                                false,
                                nsu,
                                1,
                                nsu,
                                &mut hk,
                                ldk,
                                &mut wr[ksu - 1..],
                                &mut wi[ksu - 1..],
                                1,
                                1,
                                &mut zdum,
                                1,
                            )
                        };
                        // dlaqr0.f:595
                        ks += inf as isize;

                        // dlaqr0.f:601-610
                        if ks >= kbot {
                            let kb = kbot as usize;
                            let aa = h[ix(kb - 1, kb - 1, ldh)];
                            let cc = h[ix(kb, kb - 1, ldh)];
                            let bb = h[ix(kb - 1, kb, ldh)];
                            let dd = h[ix(kb, kb, ldh)];
                            let r = dlanv2(aa, bb, cc, dd);
                            wr[kb - 2] = r.rt1r;
                            wi[kb - 2] = r.rt1i;
                            wr[kb - 1] = r.rt2r;
                            wi[kb - 1] = r.rt2i;
                            ks = kbot - 1;
                        }
                    }

                    if kbot - ks + 1 > ns {
                        // dlaqr0.f:619-639: bubble sort by decreasing
                        // |WR| + |WI|.
                        let mut sorted = false;
                        let mut kk = kbot;
                        while kk > ks {
                            if sorted {
                                break;
                            }
                            sorted = true;
                            for i in ks..kk {
                                let iu = (i - 1) as usize;
                                if wr[iu].abs() + wi[iu].abs()
                                    < wr[iu + 1].abs() + wi[iu + 1].abs()
                                {
                                    sorted = false;
                                    wr.swap(iu, iu + 1);
                                    wi.swap(iu, iu + 1);
                                }
                            }
                            kk -= 1;
                        }
                    }

                    // dlaqr0.f:648-661: shuffle so complex conjugate pairs
                    // stay together.
                    let mut i = kbot;
                    while i >= ks + 2 {
                        let iu = (i - 1) as usize;
                        if wi[iu] != -wi[iu - 1] {
                            let swap = wr[iu];
                            wr[iu] = wr[iu - 1];
                            wr[iu - 1] = wr[iu - 2];
                            wr[iu - 2] = swap;

                            let swap = wi[iu];
                            wi[iu] = wi[iu - 1];
                            wi[iu - 1] = wi[iu - 2];
                            wi[iu - 2] = swap;
                        }
                        i -= 2;
                    }
                }

                // dlaqr0.f:667-676: two real shifts become one double shift.
                if kbot - ks + 1 == 2 {
                    let kb = kbot as usize;
                    if wi[kb - 1] == 0.0 {
                        if (wr[kb - 1] - h[ix(kb, kb, ldh)]).abs()
                            < (wr[kb - 2] - h[ix(kb, kb, ldh)]).abs()
                        {
                            wr[kb - 2] = wr[kb - 1];
                        } else {
                            wr[kb - 1] = wr[kb - 2];
                        }
                    }
                }

                // dlaqr0.f:683-685
                ns = ns.min(kbot - ks + 1);
                ns -= imod(ns, 2);
                ks = kbot - ns + 1;

                // dlaqr0.f:698-703 (KU, KWH only locate the scratch in H)
                let kdu = 2 * ns;
                let nho = (ni - kdu + 1 - 4) - (kdu + 1) + 1;
                let kwv = kdu + 4;
                let nve = ni - kdu - kwv + 1;

                // dlaqr0.f:707-710: V = WORK (LDV = 3); U = H(KU,1)
                // (KDU x KDU), WV = H(KWV,1) (NVE x KDU), WH = H(KU,KWH)
                // (KDU x NHO). In DLAQR5, U is set by DLASET before use
                // (dlaqr5.f:392, under the same ACCUM test as every use) and
                // WH/WV only as DGEMM products with BETA = 0
                // (dlaqr5.f:800-801, 811-813, 823-825) before their DLACPY
                // reads: pure scratch, fresh temporaries.
                let kduu = kdu.max(0) as usize;
                let nhou = nho.max(0) as usize;
                let nveu = nve.max(0) as usize;
                let ldu = kduu.max(1);
                let ldwv = nveu.max(1);
                let ldwh = kduu.max(1);
                let mut u = vec![0.0_f64; ldu * kduu.max(1)];
                let mut wvq = vec![0.0_f64; ldwv * kduu.max(1)];
                let mut wh = vec![0.0_f64; ldwh * nhou.max(1)];
                let ksu = ks as usize;
                dlaqr5(
                    wantt,
                    wantz,
                    kacc22 as i32,
                    n,
                    ktop as usize,
                    kbot as usize,
                    ns as usize,
                    &mut wr[ksu - 1..],
                    &mut wi[ksu - 1..],
                    h,
                    ldh,
                    iloz,
                    ihiz,
                    z,
                    ldz,
                    work,
                    3,
                    &mut u,
                    ldu,
                    nveu,
                    &mut wvq,
                    ldwv,
                    nhou,
                    &mut wh,
                    ldwh,
                )?;
            }

            // dlaqr0.f:715-719
            if ld > 0 {
                ndfl = 1;
            } else {
                ndfl += 1;
            }
        }

        // dlaqr0.f:727-728
        if !converged {
            info = kbot.max(0) as usize;
        }
    }

    // dlaqr0.f:733
    work[0] = lwkopt as f64;
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::{iparmq, log_r_sp};

    /// Distance, in binary64 ulps at `y`, from `y` to the nearest binary32
    /// rounding midpoint (the halfway points between adjacent binary32
    /// values).
    #[allow(clippy::cast_possible_truncation)]
    fn ulps_to_f32_midpoint(y: f64) -> f64 {
        let f = y as f32;
        let up = f32::from_bits(f.to_bits() + 1);
        let down = f32::from_bits(f.to_bits() - 1);
        let m_up = (f64::from(f) + f64::from(up)) / 2.0;
        let m_down = (f64::from(f) + f64::from(down)) / 2.0;
        let d = (y - m_up).abs().min((y - m_down).abs());
        let ulp = f64::from_bits(y.to_bits() + 1) - y;
        d / ulp
    }

    /// `IPARMQ` line 271 (`iparmq.f:271`) evaluates the CRMATH binary32 log
    /// of `REAL(NH)` and of `2.0`. Rounding the crlibm binary64 log (error
    /// below one binary64 ulp) to binary32 gives the correctly rounded
    /// binary32 log whenever the binary64 value is more than one binary64
    /// ulp from a binary32 rounding midpoint; require more than 4.
    #[test]
    #[allow(clippy::cast_precision_loss)]
    fn log_r_sp_matches_correct_rounding_for_iparmq_arguments() {
        let mut worst = f64::INFINITY;
        for nh in 2..=100_000_u32 {
            let y = flexmesa_math::log(f64::from(nh as f32));
            worst = worst.min(ulps_to_f32_midpoint(y));
        }
        let y2 = flexmesa_math::log(2.0);
        worst = worst.min(ulps_to_f32_midpoint(y2));
        assert!(
            worst > 4.0,
            "binary64 log within {worst} ulps of a midpoint"
        );
        assert_eq!(log_r_sp(1.0).to_bits(), 0);
    }

    /// `IPARMQ` values worked by hand from `iparmq.f:259-343`.
    #[test]
    fn iparmq_returns_upstream_tuning_values() {
        // NH = 800 >= 590 -> NS = 64; INWIN: NH > 500 -> 3*64/2 = 96.
        assert_eq!(iparmq(15, "DLAQR0", "SV", 800, 1, 800, 2400), 64);
        assert_eq!(iparmq(13, "DLAQR0", "SV", 800, 1, 800, 2400), 96);
        assert_eq!(iparmq(12, "DLAQR0", "SV", 800, 1, 800, 2400), 75);
        assert_eq!(iparmq(14, "DLAQR0", "SV", 800, 1, 800, 2400), 14);
        assert_eq!(iparmq(16, "DLAQR0", "SV", 800, 1, 800, 2400), 2);
        // NH = 200: NS = MAX(10, 200/NINT(7.64)) = MAX(10, 25) = 25 -> 24.
        assert_eq!(iparmq(15, "DLAQR4", "EN", 200, 1, 200, 600), 24);
        // NH = 40 -> NS = 4; IACC22 with NS < 14 -> 0.
        assert_eq!(iparmq(15, "DLAQR4", "EN", 40, 1, 40, 120), 4);
        assert_eq!(iparmq(16, "dlaqr4", "EN", 40, 1, 40, 120), 0);
        assert_eq!(iparmq(17, "DLAQR0", "SV", 40, 1, 40, 120), 10);
        assert_eq!(iparmq(18, "DLAQR0", "SV", 40, 1, 40, 120), -1);
    }
}
