// SPDX-License-Identifier: GPL-3.0-or-later
//! Reference LAPACK 3.12.0 aggressive early deflation (`SRC/dlaqr2.f`,
//! `SRC/dlaqr3.f`), double precision, transcribed in upstream's order of
//! operations (`#814`).
//!
//! The two routines are identical except that `DLAQR3` includes the
//! `DLAQR4` workspace query in `LWKOPT` (`dlaqr3.f:338-344`) and calls
//! `DLAQR4` instead of `DLAHQR` when `JW > NMIN = ILAENV(12, ...)`
//! (`dlaqr3.f:411-418`); `DLAQR2` always uses `DLAHQR`
//! (`dlaqr2.f:407-408`). Both are one body here with that switch.

use super::aux::{dlacpy, dlarf, dlarfg, fmax};
use super::blas::{dcopy, dgemm};
use super::eig::{dgehrd, dlahqr, dlanv2, dlaset};
use super::eig_aqr04::{dlaqr4, iparmq};
use super::eig_swap::dtrexc;
use super::orm::dormhr;
use super::{dlamch, ix, LapackError};

/// `DLAQR3` (`SRC/dlaqr3.f:272-690`): aggressive early deflation of the
/// active block `H(ktop:kbot, ktop:kbot)` with a deflation window of size
/// `nw`. Returns `(NS, ND)`; `WORK(1)` (`LWKOPT`) is written to `work[0]`.
/// `lwork = -1` is a workspace query. `sr`/`si` are `SR(1..)`/`SI(1..)` as
/// the caller passes them. `V`, `T`, `WV` and `WORK` are the separate
/// arrays the caller passes (the caller resolves any aliasing with `H`).
///
/// # Errors
///
/// Errors from the callees (`DGEHRD`, `DORMHR`, `DLAQR4`, `DTREXC`,
/// `DLARF`, `DGEMM`).
pub fn dlaqr3(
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
    dlaqr23(
        true, wantt, wantz, n, ktop, kbot, nw, h, ldh, iloz, ihiz, z, ldz, sr,
        si, v, ldv, nh, t, ldt, nv, wv, ldwv, work, lwork,
    )
}

/// `DLAQR2` (`SRC/dlaqr2.f:270-680`): as [`dlaqr3`] but always computing
/// the Schur form of the deflation window with `DLAHQR`.
///
/// # Errors
///
/// Errors from the callees (`DGEHRD`, `DORMHR`, `DTREXC`, `DLARF`,
/// `DGEMM`).
pub fn dlaqr2(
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
    dlaqr23(
        false, wantt, wantz, n, ktop, kbot, nw, h, ldh, iloz, ihiz, z, ldz, sr,
        si, v, ldv, nh, t, ldt, nv, wv, ldwv, work, lwork,
    )
}

/// Shared body of `DLAQR2` and `DLAQR3` (`is3` selects `DLAQR3`). Line
/// numbers cite `dlaqr3.f`.
#[allow(
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::disallowed_names
)]
fn dlaqr23(
    is3: bool,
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
    // ==== Estimate optimal workspace. ==== (dlaqr3.f:320-345)
    let jw_q = (nw as isize).min(kbot as isize - ktop as isize + 1);
    let lwkopt: isize = if jw_q <= 2 {
        1
    } else {
        let jw = jw_q as usize;
        // Workspace query call to DGEHRD (dlaqr3.f:327-328); TAU and WORK
        // are not referenced by a query.
        let mut tau_q = [0.0_f64; 1];
        let lwk1 = dgehrd(jw, 1, jw - 1, t, ldt, &mut tau_q, -1)? as isize;
        // Workspace query call to DORMHR (dlaqr3.f:332-334)
        let lwk2 = dormhr(
            b'R',
            b'N',
            jw,
            jw,
            1,
            jw - 1,
            t,
            ldt,
            &tau_q,
            v,
            ldv,
            work,
            -1,
        )? as isize;
        let mut opt = jw as isize + lwk1.max(lwk2);
        if is3 {
            // Workspace query call to DLAQR4 (dlaqr3.f:338-340)
            let _infqr = dlaqr4(
                true, true, jw, 1, jw, t, ldt, sr, si, 1, jw, v, ldv, work, -1,
            )?;
            let lwk3 = work[0] as isize;
            opt = opt.max(lwk3);
        }
        opt
    };

    // ==== Quick return in case of workspace query. ==== (dlaqr3.f:349-352)
    if lwork == -1 {
        work[0] = lwkopt as f64;
        return Ok((0, 0));
    }

    // ==== Nothing to do ... (dlaqr3.f:356-363)
    let mut ns: usize;
    let mut nd: usize;
    work[0] = 1.0;
    if ktop > kbot {
        return Ok((0, 0));
    }
    // ... for an empty active block ... ====
    if nw < 1 {
        return Ok((0, 0));
    }

    // ==== Machine constants ==== (dlaqr3.f:367-370)
    let safmin = dlamch::SFMIN;
    let ulp = dlamch::PREC;
    let smlnum = safmin * (n as f64 / ulp);

    // ==== Setup deflation window ==== (dlaqr3.f:374-380)
    let jw = nw.min(kbot - ktop + 1);
    let kwtop = kbot - jw + 1;
    let mut s = if kwtop == ktop {
        0.0
    } else {
        h[ix(kwtop, kwtop - 1, ldh)]
    };

    if kbot == kwtop {
        // ==== 1-by-1 deflation window: not much to do ==== (dlaqr3.f:382-399)
        sr[kwtop - 1] = h[ix(kwtop, kwtop, ldh)];
        si[kwtop - 1] = 0.0;
        ns = 1;
        nd = 0;
        if s.abs() <= fmax(smlnum, ulp * h[ix(kwtop, kwtop, ldh)].abs()) {
            ns = 0;
            nd = 1;
            if kwtop > ktop {
                h[ix(kwtop, kwtop - 1, ldh)] = 0.0;
            }
        }
        work[0] = 1.0;
        return Ok((ns, nd));
    }

    // ==== Convert to spike-triangular form. ... ==== (dlaqr3.f:407-418)
    dlacpy(b'U', jw, jw, &h[ix(kwtop, kwtop, ldh)..], ldh, t, ldt);
    dcopy(
        jw - 1,
        &h[ix(kwtop + 1, kwtop, ldh)..],
        ldh + 1,
        &mut t[ix(2, 1, ldt)..],
        ldt + 1,
    );

    dlaset(b'A', jw, jw, 0.0, 1.0, v, ldv);
    let infqr: usize;
    let use_aqr4 = is3 && {
        let nmin =
            iparmq(12, "DLAQR3", "SV", jw as i32, 1, jw as i32, lwork as i32);
        jw as i32 > nmin
    };
    if use_aqr4 {
        infqr = dlaqr4(
            true,
            true,
            jw,
            1,
            jw,
            t,
            ldt,
            &mut sr[kwtop - 1..],
            &mut si[kwtop - 1..],
            1,
            jw,
            v,
            ldv,
            work,
            lwork,
        )?;
    } else {
        infqr = dlahqr(
            true,
            true,
            jw,
            1,
            jw,
            t,
            ldt,
            &mut sr[kwtop - 1..],
            &mut si[kwtop - 1..],
            1,
            jw,
            v,
            ldv,
        );
    }

    // ==== DTREXC needs a clean margin near the diagonal ==== (dlaqr3.f:422-427)
    if jw > 3 {
        for j in 1..=jw - 3 {
            t[ix(j + 2, j, ldt)] = 0.0;
            t[ix(j + 3, j, ldt)] = 0.0;
        }
    }
    if jw > 2 {
        t[ix(jw, jw - 2, ldt)] = 0.0;
    }

    // ==== Deflation check using Ritz values. ==== (dlaqr3.f:431-495)
    ns = jw;
    let mut ilst = infqr + 1;
    while ilst <= ns {
        let bulge = if ns == 1 {
            false
        } else {
            t[ix(ns, ns - 1, ldt)] != 0.0
        };
        if !bulge {
            // ==== Real eigenvalue ====
            let mut foo = t[ix(ns, ns, ldt)].abs();
            if foo == 0.0 {
                foo = s.abs();
            }
            if (s * v[ix(1, ns, ldv)]).abs() <= fmax(smlnum, ulp * foo) {
                // ==== Deflatable ====
                ns -= 1;
            } else {
                // ==== Undeflatable. Move it up out of the way.
                let ifst = ns;
                let (_ifst, ilst_new, _info) =
                    dtrexc(b'V', jw, t, ldt, v, ldv, ifst, ilst, work)?;
                ilst = ilst_new + 1;
            }
        } else {
            // ==== Complex conjugate pair ====
            let mut foo = t[ix(ns, ns, ldt)].abs()
                + t[ix(ns, ns - 1, ldt)].abs().sqrt()
                    * t[ix(ns - 1, ns, ldt)].abs().sqrt();
            if foo == 0.0 {
                foo = s.abs();
            }
            if fmax(
                (s * v[ix(1, ns, ldv)]).abs(),
                (s * v[ix(1, ns - 1, ldv)]).abs(),
            ) <= fmax(smlnum, ulp * foo)
            {
                // ==== Deflatable ====
                ns -= 2;
            } else {
                // ==== Undeflatable. Move them up out of the way.
                let ifst = ns;
                let (_ifst, ilst_new, _info) =
                    dtrexc(b'V', jw, t, ldt, v, ldv, ifst, ilst, work)?;
                ilst = ilst_new + 2;
            }
        }
    }

    // ==== Return to Hessenberg form ==== (dlaqr3.f:499-500)
    if ns == 0 {
        s = 0.0;
    }

    if ns < jw {
        // ==== sorting diagonal blocks of T improves accuracy for
        // .    graded matrices. ==== (dlaqr3.f:502-567)
        let mut sorted = false;
        let mut i = ns + 1;
        loop {
            // 30 CONTINUE
            if sorted {
                break;
            }
            sorted = true;
            let kend = i - 1;
            i = infqr + 1;
            let mut k = if i == ns || t[ix(i + 1, i, ldt)] == 0.0 {
                i + 1
            } else {
                i + 2
            };
            // 40 CONTINUE
            while k <= kend {
                let evi = if k == i + 1 {
                    t[ix(i, i, ldt)].abs()
                } else {
                    t[ix(i, i, ldt)].abs()
                        + t[ix(i + 1, i, ldt)].abs().sqrt()
                            * t[ix(i, i + 1, ldt)].abs().sqrt()
                };
                let evk = if k == kend || t[ix(k + 1, k, ldt)] == 0.0 {
                    t[ix(k, k, ldt)].abs()
                } else {
                    t[ix(k, k, ldt)].abs()
                        + t[ix(k + 1, k, ldt)].abs().sqrt()
                            * t[ix(k, k + 1, ldt)].abs().sqrt()
                };
                if evi >= evk {
                    i = k;
                } else {
                    sorted = false;
                    let ifst = i;
                    let ilst_in = k;
                    let (_ifst, ilst_out, info) =
                        dtrexc(b'V', jw, t, ldt, v, ldv, ifst, ilst_in, work)?;
                    if info == 0 {
                        i = ilst_out;
                    } else {
                        i = k;
                    }
                }
                k = if i == kend || t[ix(i + 1, i, ldt)] == 0.0 {
                    i + 1
                } else {
                    i + 2
                };
            }
        }
    }

    // ==== Restore shift/eigenvalue array from T ==== (dlaqr3.f:571-593)
    let mut i = jw;
    while i > infqr {
        if i == infqr + 1 || t[ix(i, i - 1, ldt)] == 0.0 {
            sr[kwtop + i - 2] = t[ix(i, i, ldt)];
            si[kwtop + i - 2] = 0.0;
            i -= 1;
        } else {
            let aa = t[ix(i - 1, i - 1, ldt)];
            let cc = t[ix(i, i - 1, ldt)];
            let bb = t[ix(i - 1, i, ldt)];
            let dd = t[ix(i, i, ldt)];
            let r = dlanv2(aa, bb, cc, dd);
            sr[kwtop + i - 3] = r.rt1r;
            si[kwtop + i - 3] = r.rt1i;
            sr[kwtop + i - 2] = r.rt2r;
            si[kwtop + i - 2] = r.rt2i;
            i -= 2;
        }
    }

    if ns < jw || s == 0.0 {
        if ns > 1 && s != 0.0 {
            // ==== Reflect spike back into lower triangle ==== (dlaqr3.f:596-615)
            dcopy(ns, v, ldv, work, 1);
            let mut beta = work[0];
            let tau = dlarfg(ns, &mut beta, &mut work[1..], 1);
            work[0] = 1.0;

            dlaset(
                b'L',
                jw - 2,
                jw - 2,
                0.0,
                0.0,
                &mut t[ix(3, 1, ldt)..],
                ldt,
            );

            // WORK(1:NS) is the reflector, WORK(JW+1:) the DLARF workspace;
            // they are disjoint because NS <= JW.
            let (wref, wrest) = work.split_at_mut(jw);
            dlarf(b'L', ns, jw, wref, 1, tau, t, ldt, wrest)?;
            dlarf(b'R', ns, ns, wref, 1, tau, t, ldt, wrest)?;
            dlarf(b'R', jw, ns, wref, 1, tau, v, ldv, wrest)?;

            // DGEHRD( JW, 1, NS, T, LDT, WORK, WORK( JW+1 ), LWORK-JW, INFO ):
            // TAU = WORK(1:JW-1) overwrites the reflector, which is no longer
            // needed (dlaqr3.f:614-615).
            dgehrd(jw, 1, ns, t, ldt, wref, lwork - jw as isize)?;
        }

        // ==== Copy updated reduced window into place ==== (dlaqr3.f:620-624)
        if kwtop > 1 {
            h[ix(kwtop, kwtop - 1, ldh)] = s * v[ix(1, 1, ldv)];
        }
        dlacpy(b'U', jw, jw, t, ldt, &mut h[ix(kwtop, kwtop, ldh)..], ldh);
        dcopy(
            jw - 1,
            &t[ix(2, 1, ldt)..],
            ldt + 1,
            &mut h[ix(kwtop + 1, kwtop, ldh)..],
            ldh + 1,
        );

        // ==== Accumulate orthogonal matrix in order to update
        // .    H and Z, if requested.  ==== (dlaqr3.f:629-631)
        if ns > 1 && s != 0.0 {
            let (wtau, wrest) = work.split_at_mut(jw);
            dormhr(
                b'R',
                b'N',
                jw,
                ns,
                1,
                ns,
                t,
                ldt,
                wtau,
                v,
                ldv,
                wrest,
                lwork - jw as isize,
            )?;
        }

        // ==== Update vertical slab in H ==== (dlaqr3.f:635-645)
        let ltop = if wantt { 1 } else { ktop };
        let mut krow = ltop;
        while krow < kwtop {
            let kln = nv.min(kwtop - krow);
            dgemm(
                b'N',
                b'N',
                kln,
                jw,
                jw,
                1.0,
                &h[ix(krow, kwtop, ldh)..],
                ldh,
                v,
                ldv,
                0.0,
                wv,
                ldwv,
            )?;
            dlacpy(
                b'A',
                kln,
                jw,
                wv,
                ldwv,
                &mut h[ix(krow, kwtop, ldh)..],
                ldh,
            );
            krow += nv;
        }

        // ==== Update horizontal slab in H ==== (dlaqr3.f:649-657)
        if wantt {
            let mut kcol = kbot + 1;
            while kcol <= n {
                let kln = nh.min(n - kcol + 1);
                dgemm(
                    b'C',
                    b'N',
                    jw,
                    kln,
                    jw,
                    1.0,
                    v,
                    ldv,
                    &h[ix(kwtop, kcol, ldh)..],
                    ldh,
                    0.0,
                    t,
                    ldt,
                )?;
                dlacpy(
                    b'A',
                    jw,
                    kln,
                    t,
                    ldt,
                    &mut h[ix(kwtop, kcol, ldh)..],
                    ldh,
                );
                kcol += nh;
            }
        }

        // ==== Update vertical slab in Z ==== (dlaqr3.f:661-669)
        if wantz {
            let mut krow = iloz;
            while krow <= ihiz {
                let kln = nv.min(ihiz - krow + 1);
                dgemm(
                    b'N',
                    b'N',
                    kln,
                    jw,
                    jw,
                    1.0,
                    &z[ix(krow, kwtop, ldz)..],
                    ldz,
                    v,
                    ldv,
                    0.0,
                    wv,
                    ldwv,
                )?;
                dlacpy(
                    b'A',
                    kln,
                    jw,
                    wv,
                    ldwv,
                    &mut z[ix(krow, kwtop, ldz)..],
                    ldz,
                );
                krow += nv;
            }
        }
    }

    // ==== Return the number of deflations ... ==== (dlaqr3.f:674)
    nd = jw - ns;

    // ==== ... and the number of shifts. (Subtracting
    // .    INFQR from the spike length takes care
    // .    of the case of a rare QR failure while
    // .    calculating eigenvalues of the deflation
    // .    window.)  ==== (dlaqr3.f:682)
    ns -= infqr;

    // ==== Return optimal workspace. ==== (dlaqr3.f:686)
    work[0] = lwkopt as f64;
    Ok((ns, nd))
}
