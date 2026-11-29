// SPDX-License-Identifier: GPL-3.0-or-later
//! Reference LAPACK 3.12.0 Schur-form reordering (`SRC/dtrexc.f`,
//! `SRC/dlaexc.f`, `SRC/dlasy2.f`) and the unrolled Householder application
//! `SRC/dlarfx.f`, double precision, transcribed in upstream's order of
//! operations (`#814`).

use super::aux::{dlacpy, dlange, dlarf, dlarfg, dlartg, fmax};
use super::blas::{drot_in, dswap_in, idamax};
use super::eig::dlanv2;
use super::{dlamch, ix, lsame, LapackError};

fn bad(routine: &'static str, info: i32) -> LapackError {
    LapackError::IllegalArgument { routine, info }
}

/// `DLARFX` (`SRC/dlarfx.f:119-694`): apply `H = I - tau * v * v**T` to
/// the `m x n` matrix `C` from the left (`side = 'L'`) or the right, with the
/// unrolled code for reflector orders 1 to 10 and `DLARF` otherwise. `work`
/// is referenced only by the `DLARF` fallback (`n` entries for `'L'`, `m`
/// for `'R'`).
///
/// Orders 2 to 10 share one loop: every unrolled block computes
/// `SUM = V1*C(1,J) + V2*C(2,J) + ...` left to right and then
/// `C(i,J) = C(i,J) - SUM*Ti` with `Ti = TAU*Vi` (`dlarfx.f:176-421`,
/// `442-687`), which the loop reproduces operation for operation. Order 1
/// is `C = (ONE - TAU*V(1)*V(1)) * C` (`dlarfx.f:167-175`, `433-441`).
///
/// # Errors
///
/// Propagates `DLARF` errors from the fallback (`dlarfx.f:165`, `431`).
#[allow(clippy::float_cmp, clippy::many_single_char_names)]
pub fn dlarfx(
    side: u8,
    m: usize,
    n: usize,
    v: &[f64],
    tau: f64,
    c: &mut [f64],
    ldc: usize,
    work: &mut [f64],
) -> Result<(), LapackError> {
    if tau == 0.0 {
        return Ok(());
    }
    if lsame(side, b'L') {
        // Form H * C, where H has order m (dlarfx.f:157-421).
        if m == 0 || m > 10 {
            return dlarf(side, m, n, v, 1, tau, c, ldc, work);
        }
        if m == 1 {
            let t1 = 1.0 - tau * v[0] * v[0];
            for j in 1..=n {
                c[ix(1, j, ldc)] = t1 * c[ix(1, j, ldc)];
            }
            return Ok(());
        }
        let mut tt = [0.0_f64; 10];
        for (i, t) in tt.iter_mut().enumerate().take(m) {
            *t = tau * v[i];
        }
        for j in 1..=n {
            let mut sum = v[0] * c[ix(1, j, ldc)];
            for i in 2..=m {
                sum += v[i - 1] * c[ix(i, j, ldc)];
            }
            for i in 1..=m {
                c[ix(i, j, ldc)] -= sum * tt[i - 1];
            }
        }
    } else {
        // Form C * H, where H has order n (dlarfx.f:422-687).
        if n == 0 || n > 10 {
            return dlarf(side, m, n, v, 1, tau, c, ldc, work);
        }
        if n == 1 {
            let t1 = 1.0 - tau * v[0] * v[0];
            for j in 1..=m {
                c[ix(j, 1, ldc)] = t1 * c[ix(j, 1, ldc)];
            }
            return Ok(());
        }
        let mut tt = [0.0_f64; 10];
        for (i, t) in tt.iter_mut().enumerate().take(n) {
            *t = tau * v[i];
        }
        for j in 1..=m {
            let mut sum = v[0] * c[ix(j, 1, ldc)];
            for i in 2..=n {
                sum += v[i - 1] * c[ix(j, i, ldc)];
            }
            for i in 1..=n {
                c[ix(j, i, ldc)] -= sum * tt[i - 1];
            }
        }
    }
    Ok(())
}

/// `DLASY2` (`SRC/dlasy2.f:172-479`): solve the 1x1 to 2x2 Sylvester
/// equation `op(TL)*X + ISGN*X*op(TR) = SCALE*B`. Returns
/// `(SCALE, XNORM, INFO)`; `SCALE = 1`, `XNORM = 0` on the quick return for
/// an empty problem (upstream leaves them unset).
#[allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
pub fn dlasy2(
    ltranl: bool,
    ltranr: bool,
    isgn: i32,
    n1: usize,
    n2: usize,
    tl: &[f64],
    ldtl: usize,
    tr: &[f64],
    ldtr: usize,
    b: &[f64],
    ldb: usize,
    x: &mut [f64],
    ldx: usize,
) -> (f64, f64, i32) {
    const LOCU12: [usize; 4] = [3, 4, 1, 2];
    const LOCL21: [usize; 4] = [2, 1, 4, 3];
    const LOCU22: [usize; 4] = [4, 3, 2, 1];
    const XSWPIV: [bool; 4] = [false, false, true, true];
    const BSWPIV: [bool; 4] = [false, true, false, true];
    const TWO: f64 = 2.0;
    const HALF: f64 = 0.5;
    const EIGHT: f64 = 8.0;
    let tlm = |i: usize, j: usize| tl[ix(i, j, ldtl)];
    let trm = |i: usize, j: usize| tr[ix(i, j, ldtr)];
    let bm = |i: usize, j: usize| b[ix(i, j, ldb)];

    let mut info = 0_i32;
    if n1 == 0 || n2 == 0 {
        return (1.0, 0.0, info);
    }
    let eps = dlamch::PREC;
    let smlnum = dlamch::SFMIN / eps;
    let sgn = f64::from(isgn);

    let k = n1 + n1 + n2 - 2;
    let mut tmp = [0.0_f64; 4];
    let mut btmp = [0.0_f64; 4];
    let smin;
    match k {
        1 => {
            // 1 x 1 (dlasy2.f:248-264)
            let mut tau1 = tlm(1, 1) + sgn * trm(1, 1);
            let mut bet = tau1.abs();
            if bet <= smlnum {
                tau1 = smlnum;
                bet = smlnum;
                info = 1;
            }
            let mut scale = 1.0_f64;
            let gam = bm(1, 1).abs();
            if smlnum * gam > bet {
                scale = 1.0 / gam;
            }
            x[ix(1, 1, ldx)] = (bm(1, 1) * scale) / tau1;
            let xnorm = x[ix(1, 1, ldx)].abs();
            return (scale, xnorm, info);
        }
        2 => {
            // 1 x 2 (dlasy2.f:270-286)
            smin = fmax(
                eps * fmax(
                    fmax(
                        fmax(
                            fmax(tlm(1, 1).abs(), trm(1, 1).abs()),
                            trm(1, 2).abs(),
                        ),
                        trm(2, 1).abs(),
                    ),
                    trm(2, 2).abs(),
                ),
                smlnum,
            );
            tmp[0] = tlm(1, 1) + sgn * trm(1, 1);
            tmp[3] = tlm(1, 1) + sgn * trm(2, 2);
            if ltranr {
                tmp[1] = sgn * trm(2, 1);
                tmp[2] = sgn * trm(1, 2);
            } else {
                tmp[1] = sgn * trm(1, 2);
                tmp[2] = sgn * trm(2, 1);
            }
            btmp[0] = bm(1, 1);
            btmp[1] = bm(1, 2);
        }
        3 => {
            // 2 x 1 (dlasy2.f:292-306)
            smin = fmax(
                eps * fmax(
                    fmax(
                        fmax(
                            fmax(trm(1, 1).abs(), tlm(1, 1).abs()),
                            tlm(1, 2).abs(),
                        ),
                        tlm(2, 1).abs(),
                    ),
                    tlm(2, 2).abs(),
                ),
                smlnum,
            );
            tmp[0] = tlm(1, 1) + sgn * trm(1, 1);
            tmp[3] = tlm(2, 2) + sgn * trm(1, 1);
            if ltranl {
                tmp[1] = tlm(1, 2);
                tmp[2] = tlm(2, 1);
            } else {
                tmp[1] = tlm(2, 1);
                tmp[2] = tlm(1, 2);
            }
            btmp[0] = bm(1, 1);
            btmp[1] = bm(2, 1);
        }
        _ => {
            // 2 x 2 (dlasy2.f:365-475)
            let mut sm = fmax(
                fmax(fmax(trm(1, 1).abs(), trm(1, 2).abs()), trm(2, 1).abs()),
                trm(2, 2).abs(),
            );
            sm = fmax(
                fmax(
                    fmax(fmax(sm, tlm(1, 1).abs()), tlm(1, 2).abs()),
                    tlm(2, 1).abs(),
                ),
                tlm(2, 2).abs(),
            );
            let smin2 = fmax(eps * sm, smlnum);
            // DCOPY( 16, BTMP, 0, T16, 1 ) with BTMP(1) = ZERO (dlasy2.f:371-372)
            let mut t16 = [0.0_f64; 16];
            let t = |i: usize, j: usize| ix(i, j, 4);
            t16[t(1, 1)] = tlm(1, 1) + sgn * trm(1, 1);
            t16[t(2, 2)] = tlm(2, 2) + sgn * trm(1, 1);
            t16[t(3, 3)] = tlm(1, 1) + sgn * trm(2, 2);
            t16[t(4, 4)] = tlm(2, 2) + sgn * trm(2, 2);
            if ltranl {
                t16[t(1, 2)] = tlm(2, 1);
                t16[t(2, 1)] = tlm(1, 2);
                t16[t(3, 4)] = tlm(2, 1);
                t16[t(4, 3)] = tlm(1, 2);
            } else {
                t16[t(1, 2)] = tlm(1, 2);
                t16[t(2, 1)] = tlm(2, 1);
                t16[t(3, 4)] = tlm(1, 2);
                t16[t(4, 3)] = tlm(2, 1);
            }
            if ltranr {
                t16[t(1, 3)] = sgn * trm(1, 2);
                t16[t(2, 4)] = sgn * trm(1, 2);
                t16[t(3, 1)] = sgn * trm(2, 1);
                t16[t(4, 2)] = sgn * trm(2, 1);
            } else {
                t16[t(1, 3)] = sgn * trm(2, 1);
                t16[t(2, 4)] = sgn * trm(2, 1);
                t16[t(3, 1)] = sgn * trm(1, 2);
                t16[t(4, 2)] = sgn * trm(1, 2);
            }
            btmp[0] = bm(1, 1);
            btmp[1] = bm(2, 1);
            btmp[2] = bm(1, 2);
            btmp[3] = bm(2, 2);

            // Gaussian elimination with complete pivoting (dlasy2.f:406-437)
            let mut jpiv = [0_usize; 4];
            for i in 1..=3 {
                let mut xmax = 0.0_f64;
                let mut ipsv = i;
                let mut jpsv = i;
                for ip in i..=4 {
                    for jp in i..=4 {
                        if t16[t(ip, jp)].abs() >= xmax {
                            xmax = t16[t(ip, jp)].abs();
                            ipsv = ip;
                            jpsv = jp;
                        }
                    }
                }
                if ipsv != i {
                    dswap_in(4, &mut t16, t(ipsv, 1), 4, t(i, 1), 4);
                    btmp.swap(i - 1, ipsv - 1);
                }
                if jpsv != i {
                    dswap_in(4, &mut t16, t(1, jpsv), 1, t(1, i), 1);
                }
                jpiv[i - 1] = jpsv;
                if t16[t(i, i)].abs() < smin2 {
                    info = 1;
                    t16[t(i, i)] = smin2;
                }
                for j in i + 1..=4 {
                    t16[t(j, i)] /= t16[t(i, i)];
                    btmp[j - 1] -= t16[t(j, i)] * btmp[i - 1];
                    for kk in i + 1..=4 {
                        t16[t(j, kk)] -= t16[t(j, i)] * t16[t(i, kk)];
                    }
                }
            }
            if t16[t(4, 4)].abs() < smin2 {
                info = 1;
                t16[t(4, 4)] = smin2;
            }
            let mut scale = 1.0_f64;
            if (EIGHT * smlnum) * btmp[0].abs() > t16[t(1, 1)].abs()
                || (EIGHT * smlnum) * btmp[1].abs() > t16[t(2, 2)].abs()
                || (EIGHT * smlnum) * btmp[2].abs() > t16[t(3, 3)].abs()
                || (EIGHT * smlnum) * btmp[3].abs() > t16[t(4, 4)].abs()
            {
                scale = (1.0 / EIGHT)
                    / fmax(
                        fmax(fmax(btmp[0].abs(), btmp[1].abs()), btmp[2].abs()),
                        btmp[3].abs(),
                    );
                btmp[0] *= scale;
                btmp[1] *= scale;
                btmp[2] *= scale;
                btmp[3] *= scale;
            }
            for i in 1..=4 {
                let kk = 5 - i;
                let temp = 1.0 / t16[t(kk, kk)];
                tmp[kk - 1] = btmp[kk - 1] * temp;
                for j in kk + 1..=4 {
                    tmp[kk - 1] -= (temp * t16[t(kk, j)]) * tmp[j - 1];
                }
            }
            for i in 1..=3 {
                let p = 4 - i;
                if jpiv[p - 1] != p {
                    tmp.swap(p - 1, jpiv[p - 1] - 1);
                }
            }
            x[ix(1, 1, ldx)] = tmp[0];
            x[ix(2, 1, ldx)] = tmp[1];
            x[ix(1, 2, ldx)] = tmp[2];
            x[ix(2, 2, ldx)] = tmp[3];
            let xnorm =
                fmax(tmp[0].abs() + tmp[2].abs(), tmp[1].abs() + tmp[3].abs());
            return (scale, xnorm, info);
        }
    }

    // Solve the 2x2 system with complete pivoting (dlasy2.f:307-356)
    let ipiv = idamax(4, &tmp, 1);
    let mut u11 = tmp[ipiv - 1];
    if u11.abs() <= smin {
        info = 1;
        u11 = smin;
    }
    let u12 = tmp[LOCU12[ipiv - 1] - 1];
    let l21 = tmp[LOCL21[ipiv - 1] - 1] / u11;
    let mut u22 = tmp[LOCU22[ipiv - 1] - 1] - u12 * l21;
    let xswap = XSWPIV[ipiv - 1];
    let bswap = BSWPIV[ipiv - 1];
    if u22.abs() <= smin {
        info = 1;
        u22 = smin;
    }
    if bswap {
        let temp = btmp[1];
        btmp[1] = btmp[0] - l21 * temp;
        btmp[0] = temp;
    } else {
        btmp[1] -= l21 * btmp[0];
    }
    let mut scale = 1.0_f64;
    if (TWO * smlnum) * btmp[1].abs() > u22.abs()
        || (TWO * smlnum) * btmp[0].abs() > u11.abs()
    {
        scale = HALF / fmax(btmp[0].abs(), btmp[1].abs());
        btmp[0] *= scale;
        btmp[1] *= scale;
    }
    let mut x2 = [0.0_f64; 2];
    x2[1] = btmp[1] / u22;
    x2[0] = btmp[0] / u11 - (u12 / u11) * x2[1];
    if xswap {
        x2.swap(0, 1);
    }
    x[ix(1, 1, ldx)] = x2[0];
    let xnorm;
    if n1 == 1 {
        x[ix(1, 2, ldx)] = x2[1];
        xnorm = x[ix(1, 1, ldx)].abs() + x[ix(1, 2, ldx)].abs();
    } else {
        x[ix(2, 1, ldx)] = x2[1];
        xnorm = fmax(x[ix(1, 1, ldx)].abs(), x[ix(2, 1, ldx)].abs());
    }
    (scale, xnorm, info)
}

/// `DLAEXC` (`SRC/dlaexc.f:136-433`): swap adjacent diagonal blocks
/// `T11` (order `n1`) and `T22` (order `n2`) of the upper quasi-triangular
/// `T` starting at row and column `j1`, and update `Q` if `wantq`. Returns
/// `INFO` (`1` when the swap is rejected because the result would be too
/// far from upper quasi-triangular). `work` is passed to `DLARFX`, which
/// references it only for orders above 10 (never here).
#[allow(
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
pub fn dlaexc(
    wantq: bool,
    n: usize,
    t: &mut [f64],
    ldt: usize,
    q: &mut [f64],
    ldq: usize,
    j1: usize,
    n1: usize,
    n2: usize,
    work: &mut [f64],
) -> i32 {
    const LDD: usize = 4;
    const LDX: usize = 2;
    const TEN: f64 = 10.0;
    if n == 0 || n1 == 0 || n2 == 0 {
        return 0;
    }
    if j1 + n1 > n {
        return 0;
    }
    let j2 = j1 + 1;
    let j3 = j1 + 2;
    let j4 = j1 + 3;

    if n1 == 1 && n2 == 1 {
        // Swap two 1 by 1 blocks (dlaexc.f:197-223)
        let t11 = t[ix(j1, j1, ldt)];
        let t22 = t[ix(j2, j2, ldt)];
        let (cs, sn, _temp) = dlartg(t[ix(j1, j2, ldt)], t22 - t11);
        if j3 <= n {
            drot_in(
                n - j1 - 1,
                t,
                ix(j1, j3, ldt),
                ldt,
                ix(j2, j3, ldt),
                ldt,
                cs,
                sn,
            );
        }
        drot_in(j1 - 1, t, ix(1, j1, ldt), 1, ix(1, j2, ldt), 1, cs, sn);
        t[ix(j1, j1, ldt)] = t22;
        t[ix(j2, j2, ldt)] = t11;
        if wantq {
            drot_in(n, q, ix(1, j1, ldq), 1, ix(1, j2, ldq), 1, cs, sn);
        }
        return 0;
    }

    // Swapping involves at least one 2 by 2 block (dlaexc.f:225-421).
    // Copy the diagonal block of order N1+N2 to the local array D and
    // compute its norm (dlaexc.f:232-234).
    let nd = n1 + n2;
    let mut d = [0.0_f64; LDD * 4];
    dlacpy(b'F', nd, nd, &t[ix(j1, j1, ldt)..], ldt, &mut d, LDD);
    let dnorm = dlange(b'M', nd, nd, &d, LDD).unwrap_or(0.0);
    let eps = dlamch::PREC;
    let smlnum = dlamch::SFMIN / eps;
    let thresh = fmax(TEN * eps * dnorm, smlnum);

    // Solve T11*X - X*T22 = scale*T12 for X (dlaexc.f:245-247).
    let mut x = [0.0_f64; LDX * 2];
    let (scale, _xnorm, _ierr) = dlasy2(
        false,
        false,
        -1,
        n1,
        n2,
        &d,
        LDD,
        &d[ix(n1 + 1, n1 + 1, LDD)..],
        LDD,
        &d[ix(1, n1 + 1, LDD)..],
        LDD,
        &mut x,
        LDX,
    );
    let xm = |i: usize, j: usize| x[ix(i, j, LDX)];

    let k = n1 + n1 + n2 - 3;
    match k {
        1 => {
            // N1 = 1, N2 = 2 (dlaexc.f:254-292)
            let mut u = [scale, xm(1, 1), xm(1, 2)];
            let tau;
            {
                let (lo, hi) = u.split_at_mut(2);
                tau = dlarfg(3, &mut hi[0], lo, 1);
            }
            u[2] = 1.0;
            let t11 = t[ix(j1, j1, ldt)];
            let _ = dlarfx(b'L', 3, 3, &u, tau, &mut d, LDD, work);
            let _ = dlarfx(b'R', 3, 3, &u, tau, &mut d, LDD, work);
            if fmax(
                fmax(d[ix(3, 1, LDD)].abs(), d[ix(3, 2, LDD)].abs()),
                (d[ix(3, 3, LDD)] - t11).abs(),
            ) > thresh
            {
                return 1;
            }
            let _ = dlarfx(
                b'L',
                3,
                n - j1 + 1,
                &u,
                tau,
                &mut t[ix(j1, j1, ldt)..],
                ldt,
                work,
            );
            let _ = dlarfx(
                b'R',
                j2,
                3,
                &u,
                tau,
                &mut t[ix(1, j1, ldt)..],
                ldt,
                work,
            );
            t[ix(j3, j1, ldt)] = 0.0;
            t[ix(j3, j2, ldt)] = 0.0;
            t[ix(j3, j3, ldt)] = t11;
            if wantq {
                let _ = dlarfx(
                    b'R',
                    n,
                    3,
                    &u,
                    tau,
                    &mut q[ix(1, j1, ldq)..],
                    ldq,
                    work,
                );
            }
        }
        2 => {
            // N1 = 2, N2 = 1 (dlaexc.f:294-334)
            let mut u = [-xm(1, 1), -xm(2, 1), scale];
            let tau;
            {
                let (lo, hi) = u.split_at_mut(1);
                tau = dlarfg(3, &mut lo[0], hi, 1);
            }
            u[0] = 1.0;
            let t33 = t[ix(j3, j3, ldt)];
            let _ = dlarfx(b'L', 3, 3, &u, tau, &mut d, LDD, work);
            let _ = dlarfx(b'R', 3, 3, &u, tau, &mut d, LDD, work);
            if fmax(
                fmax(d[ix(2, 1, LDD)].abs(), d[ix(3, 1, LDD)].abs()),
                (d[ix(1, 1, LDD)] - t33).abs(),
            ) > thresh
            {
                return 1;
            }
            let _ = dlarfx(
                b'R',
                j3,
                3,
                &u,
                tau,
                &mut t[ix(1, j1, ldt)..],
                ldt,
                work,
            );
            let _ = dlarfx(
                b'L',
                3,
                n - j1,
                &u,
                tau,
                &mut t[ix(j1, j2, ldt)..],
                ldt,
                work,
            );
            t[ix(j1, j1, ldt)] = t33;
            t[ix(j2, j1, ldt)] = 0.0;
            t[ix(j3, j1, ldt)] = 0.0;
            if wantq {
                let _ = dlarfx(
                    b'R',
                    n,
                    3,
                    &u,
                    tau,
                    &mut q[ix(1, j1, ldq)..],
                    ldq,
                    work,
                );
            }
        }
        _ => {
            // N1 = 2, N2 = 2 (dlaexc.f:336-389)
            let mut u1 = [-xm(1, 1), -xm(2, 1), scale];
            let tau1;
            {
                let (lo, hi) = u1.split_at_mut(1);
                tau1 = dlarfg(3, &mut lo[0], hi, 1);
            }
            u1[0] = 1.0;
            let temp = -tau1 * (xm(1, 2) + u1[1] * xm(2, 2));
            let mut u2 = [-temp * u1[1] - xm(2, 2), -temp * u1[2], scale];
            let tau2;
            {
                let (lo, hi) = u2.split_at_mut(1);
                tau2 = dlarfg(3, &mut lo[0], hi, 1);
            }
            u2[0] = 1.0;
            let _ = dlarfx(b'L', 3, 4, &u1, tau1, &mut d, LDD, work);
            let _ = dlarfx(b'R', 4, 3, &u1, tau1, &mut d, LDD, work);
            let _ = dlarfx(
                b'L',
                3,
                4,
                &u2,
                tau2,
                &mut d[ix(2, 1, LDD)..],
                LDD,
                work,
            );
            let _ = dlarfx(
                b'R',
                4,
                3,
                &u2,
                tau2,
                &mut d[ix(1, 2, LDD)..],
                LDD,
                work,
            );
            if fmax(
                fmax(
                    fmax(d[ix(3, 1, LDD)].abs(), d[ix(3, 2, LDD)].abs()),
                    d[ix(4, 1, LDD)].abs(),
                ),
                d[ix(4, 2, LDD)].abs(),
            ) > thresh
            {
                return 1;
            }
            let _ = dlarfx(
                b'L',
                3,
                n - j1 + 1,
                &u1,
                tau1,
                &mut t[ix(j1, j1, ldt)..],
                ldt,
                work,
            );
            let _ = dlarfx(
                b'R',
                j4,
                3,
                &u1,
                tau1,
                &mut t[ix(1, j1, ldt)..],
                ldt,
                work,
            );
            let _ = dlarfx(
                b'L',
                3,
                n - j1 + 1,
                &u2,
                tau2,
                &mut t[ix(j2, j1, ldt)..],
                ldt,
                work,
            );
            let _ = dlarfx(
                b'R',
                j4,
                3,
                &u2,
                tau2,
                &mut t[ix(1, j2, ldt)..],
                ldt,
                work,
            );
            t[ix(j3, j1, ldt)] = 0.0;
            t[ix(j3, j2, ldt)] = 0.0;
            t[ix(j4, j1, ldt)] = 0.0;
            t[ix(j4, j2, ldt)] = 0.0;
            if wantq {
                let _ = dlarfx(
                    b'R',
                    n,
                    3,
                    &u1,
                    tau1,
                    &mut q[ix(1, j1, ldq)..],
                    ldq,
                    work,
                );
                let _ = dlarfx(
                    b'R',
                    n,
                    3,
                    &u2,
                    tau2,
                    &mut q[ix(1, j2, ldq)..],
                    ldq,
                    work,
                );
            }
        }
    }

    // 40 CONTINUE (dlaexc.f:391-420)
    if n2 == 2 {
        // Standardize new 2-by-2 block T11
        let r = dlanv2(
            t[ix(j1, j1, ldt)],
            t[ix(j1, j2, ldt)],
            t[ix(j2, j1, ldt)],
            t[ix(j2, j2, ldt)],
        );
        t[ix(j1, j1, ldt)] = r.a;
        t[ix(j1, j2, ldt)] = r.b;
        t[ix(j2, j1, ldt)] = r.c;
        t[ix(j2, j2, ldt)] = r.d;
        drot_in(
            n - j1 - 1,
            t,
            ix(j1, j1 + 2, ldt),
            ldt,
            ix(j2, j1 + 2, ldt),
            ldt,
            r.cs,
            r.sn,
        );
        drot_in(j1 - 1, t, ix(1, j1, ldt), 1, ix(1, j2, ldt), 1, r.cs, r.sn);
        if wantq {
            drot_in(n, q, ix(1, j1, ldq), 1, ix(1, j2, ldq), 1, r.cs, r.sn);
        }
    }
    if n1 == 2 {
        // Standardize new 2-by-2 block T22
        let j3 = j1 + n2;
        let j4 = j3 + 1;
        let r = dlanv2(
            t[ix(j3, j3, ldt)],
            t[ix(j3, j4, ldt)],
            t[ix(j4, j3, ldt)],
            t[ix(j4, j4, ldt)],
        );
        t[ix(j3, j3, ldt)] = r.a;
        t[ix(j3, j4, ldt)] = r.b;
        t[ix(j4, j3, ldt)] = r.c;
        t[ix(j4, j4, ldt)] = r.d;
        if j3 + 2 <= n {
            drot_in(
                n - j3 - 1,
                t,
                ix(j3, j3 + 2, ldt),
                ldt,
                ix(j4, j3 + 2, ldt),
                ldt,
                r.cs,
                r.sn,
            );
        }
        drot_in(j3 - 1, t, ix(1, j3, ldt), 1, ix(1, j4, ldt), 1, r.cs, r.sn);
        if wantq {
            drot_in(n, q, ix(1, j3, ldq), 1, ix(1, j4, ldq), 1, r.cs, r.sn);
        }
    }
    0
}

/// `DTREXC` (`SRC/dtrexc.f:146-425`): reorder the real Schur factorization
/// so that the diagonal block of `T` at row `ifst` moves to row `ilst`,
/// updating `Q` if `compq = 'V'`. Returns `(IFST, ILST, INFO)` on exit.
/// `INFO` is the value the last `DLAEXC` call left, as upstream (the calls
/// at `dtrexc.f:298, 322, 324, 384, 408, 410` are not tested). `work`
/// needs `n` entries.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for the invalid arguments upstream
/// rejects through `XERBLA` (`dtrexc.f:185-203`).
#[allow(clippy::float_cmp, clippy::too_many_lines)]
pub fn dtrexc(
    compq: u8,
    n: usize,
    t: &mut [f64],
    ldt: usize,
    q: &mut [f64],
    ldq: usize,
    ifst: usize,
    ilst: usize,
    work: &mut [f64],
) -> Result<(usize, usize, i32), LapackError> {
    let mut ifst = ifst;
    let mut ilst = ilst;
    let wantq = lsame(compq, b'V');
    if !wantq && !lsame(compq, b'N') {
        return Err(bad("DTREXC", -1));
    } else if ldt < n.max(1) {
        return Err(bad("DTREXC", -4));
    } else if ldq < 1 || (wantq && ldq < n.max(1)) {
        return Err(bad("DTREXC", -6));
    } else if (ifst < 1 || ifst > n) && n > 0 {
        return Err(bad("DTREXC", -7));
    } else if (ilst < 1 || ilst > n) && n > 0 {
        return Err(bad("DTREXC", -8));
    }
    let mut info = 0_i32;
    if n <= 1 {
        return Ok((ifst, ilst, info));
    }

    // Determine the first row of specified block and find out if it is
    // 1 by 1 or 2 by 2 (dtrexc.f:213-221).
    if ifst > 1 && t[ix(ifst, ifst - 1, ldt)] != 0.0 {
        ifst -= 1;
    }
    let mut nbf = 1_usize;
    if ifst < n && t[ix(ifst + 1, ifst, ldt)] != 0.0 {
        nbf = 2;
    }
    // Same for the final block (dtrexc.f:226-234).
    if ilst > 1 && t[ix(ilst, ilst - 1, ldt)] != 0.0 {
        ilst -= 1;
    }
    let mut nbl = 1_usize;
    if ilst < n && t[ix(ilst + 1, ilst, ldt)] != 0.0 {
        nbl = 2;
    }
    if ifst == ilst {
        return Ok((ifst, ilst, info));
    }

    let mut here = ifst;
    if ifst < ilst {
        // Update ILST (dtrexc.f:243-246)
        if nbf == 2 && nbl == 1 {
            ilst -= 1;
        }
        if nbf == 1 && nbl == 2 {
            ilst += 1;
        }
        loop {
            // 10 CONTINUE: swap block with next one below (dtrexc.f:250-331)
            if nbf == 1 || nbf == 2 {
                // Current block either 1 by 1 or 2 by 2
                let mut nbnext = 1_usize;
                if here + nbf < n
                    && t[ix(here + nbf + 1, here + nbf, ldt)] != 0.0
                {
                    nbnext = 2;
                }
                info =
                    dlaexc(wantq, n, t, ldt, q, ldq, here, nbf, nbnext, work);
                if info != 0 {
                    ilst = here;
                    return Ok((ifst, ilst, info));
                }
                here += nbnext;
                // Test if 2 by 2 block breaks into two 1 by 1 blocks
                if nbf == 2 && t[ix(here + 1, here, ldt)] == 0.0 {
                    nbf = 3;
                }
            } else {
                // Current block consists of two 1 by 1 blocks each of which
                // must be swapped individually
                let mut nbnext = 1_usize;
                if here + 3 <= n && t[ix(here + 3, here + 2, ldt)] != 0.0 {
                    nbnext = 2;
                }
                info =
                    dlaexc(wantq, n, t, ldt, q, ldq, here + 1, 1, nbnext, work);
                if info != 0 {
                    ilst = here;
                    return Ok((ifst, ilst, info));
                }
                if nbnext == 1 {
                    // Swap two 1 by 1 blocks, no problems possible
                    info =
                        dlaexc(wantq, n, t, ldt, q, ldq, here, 1, nbnext, work);
                    here += 1;
                } else {
                    // Recompute NBNEXT in case 2 by 2 split
                    if t[ix(here + 2, here + 1, ldt)] == 0.0 {
                        nbnext = 1;
                    }
                    if nbnext == 2 {
                        // 2 by 2 Block did not split
                        info = dlaexc(
                            wantq, n, t, ldt, q, ldq, here, 1, nbnext, work,
                        );
                        if info != 0 {
                            ilst = here;
                            return Ok((ifst, ilst, info));
                        }
                        here += 2;
                    } else {
                        // 2 by 2 Block did split
                        let _ =
                            dlaexc(wantq, n, t, ldt, q, ldq, here, 1, 1, work);
                        info = dlaexc(
                            wantq,
                            n,
                            t,
                            ldt,
                            q,
                            ldq,
                            here + 1,
                            1,
                            1,
                            work,
                        );
                        here += 2;
                    }
                }
            }
            if here >= ilst {
                break;
            }
        }
    } else {
        loop {
            // 20 CONTINUE: swap block with next one above (dtrexc.f:336-417)
            if nbf == 1 || nbf == 2 {
                // Current block either 1 by 1 or 2 by 2
                let mut nbnext = 1_usize;
                if here >= 3 && t[ix(here - 1, here - 2, ldt)] != 0.0 {
                    nbnext = 2;
                }
                info = dlaexc(
                    wantq,
                    n,
                    t,
                    ldt,
                    q,
                    ldq,
                    here - nbnext,
                    nbnext,
                    nbf,
                    work,
                );
                if info != 0 {
                    ilst = here;
                    return Ok((ifst, ilst, info));
                }
                here -= nbnext;
                // Test if 2 by 2 block breaks into two 1 by 1 blocks
                if nbf == 2 && t[ix(here + 1, here, ldt)] == 0.0 {
                    nbf = 3;
                }
            } else {
                // Current block consists of two 1 by 1 blocks each of which
                // must be swapped individually
                let mut nbnext = 1_usize;
                if here >= 3 && t[ix(here - 1, here - 2, ldt)] != 0.0 {
                    nbnext = 2;
                }
                info = dlaexc(
                    wantq,
                    n,
                    t,
                    ldt,
                    q,
                    ldq,
                    here - nbnext,
                    nbnext,
                    1,
                    work,
                );
                if info != 0 {
                    ilst = here;
                    return Ok((ifst, ilst, info));
                }
                if nbnext == 1 {
                    // Swap two 1 by 1 blocks, no problems possible
                    info =
                        dlaexc(wantq, n, t, ldt, q, ldq, here, nbnext, 1, work);
                    here -= 1;
                } else {
                    // Recompute NBNEXT in case 2 by 2 split
                    if t[ix(here, here - 1, ldt)] == 0.0 {
                        nbnext = 1;
                    }
                    if nbnext == 2 {
                        // 2 by 2 Block did not split
                        info = dlaexc(
                            wantq,
                            n,
                            t,
                            ldt,
                            q,
                            ldq,
                            here - 1,
                            2,
                            1,
                            work,
                        );
                        if info != 0 {
                            ilst = here;
                            return Ok((ifst, ilst, info));
                        }
                        here -= 2;
                    } else {
                        // 2 by 2 Block did split
                        let _ =
                            dlaexc(wantq, n, t, ldt, q, ldq, here, 1, 1, work);
                        info = dlaexc(
                            wantq,
                            n,
                            t,
                            ldt,
                            q,
                            ldq,
                            here - 1,
                            1,
                            1,
                            work,
                        );
                        here -= 2;
                    }
                }
            }
            if here <= ilst {
                break;
            }
        }
    }
    ilst = here;
    Ok((ifst, ilst, info))
}
