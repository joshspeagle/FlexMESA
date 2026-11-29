// SPDX-License-Identifier: GPL-3.0-or-later
//! Reference LAPACK 3.12.0 multiplication by the orthogonal factor of a QR
//! or Hessenberg reduction (`SRC/dorm2r.f`, `SRC/dormqr.f`, `SRC/dormhr.f`),
//! double precision, transcribed in upstream's order of operations (`#814`).

use super::aux::dlarf;
use super::larfb::{dlarfb, dlarft};
use super::{ix, lsame, LapackError};

fn bad(routine: &'static str, info: i32) -> LapackError {
    LapackError::IllegalArgument { routine, info }
}

/// `ILAENV( 1, 'DORMQR', ... )` (`SRC/ilaenv.f:405-418`: `C2 = 'OR'`,
/// `C3(1:1) = 'M'`, `C4 = 'QR'` gives `NB = 32`).
const ILAENV1_DORMQR: isize = 32;
/// `ILAENV( 2, 'DORMQR', ... )` (`SRC/ilaenv.f:572-585`: `NBMIN = 2`).
const ILAENV2_DORMQR: isize = 2;

/// `DORM2R` (`SRC/dorm2r.f:157-279`): overwrite `C` with `Q*C`, `Q**T*C`,
/// `C*Q` or `C*Q**T`, where `Q` is the product of `k` elementary reflectors
/// stored in the columns of `A` as returned by `DGEQRF`. `A` is restored on
/// exit (its diagonal entries are set to one temporarily, `dorm2r.f:269-273`).
/// `work` needs `n` entries for `side = 'L'`, `m` for `'R'`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dorm2r.f:197-226`), or
/// `DLARF` errors.
pub fn dorm2r(
    side: u8,
    trans: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    c: &mut [f64],
    ldc: usize,
    work: &mut [f64],
) -> Result<(), LapackError> {
    let left = lsame(side, b'L');
    let notran = lsame(trans, b'N');
    let nq = if left { m } else { n };
    if !left && !lsame(side, b'R') {
        return Err(bad("DORM2R", -1));
    } else if !notran && !lsame(trans, b'T') {
        return Err(bad("DORM2R", -2));
    } else if k > nq {
        return Err(bad("DORM2R", -5));
    } else if lda < nq.max(1) {
        return Err(bad("DORM2R", -7));
    } else if ldc < m.max(1) {
        return Err(bad("DORM2R", -10));
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    let forward = (left && !notran) || (!left && notran);
    let (mut mi, mut ni, mut ic, mut jc) = (0_usize, 0_usize, 1_usize, 1_usize);
    if left {
        ni = n;
        jc = 1;
    } else {
        mi = m;
        ic = 1;
    }
    for step in 0..k {
        let i = if forward { 1 + step } else { k - step };
        if left {
            // H(i) is applied to C(i:m,1:n)
            mi = m - i + 1;
            ic = i;
        } else {
            // H(i) is applied to C(1:m,i:n)
            ni = n - i + 1;
            jc = i;
        }
        let aii = a[ix(i, i, lda)];
        a[ix(i, i, lda)] = 1.0;
        dlarf(
            side,
            mi,
            ni,
            &a[ix(i, i, lda)..],
            1,
            tau[i - 1],
            &mut c[ix(ic, jc, ldc)..],
            ldc,
            work,
        )?;
        a[ix(i, i, lda)] = aii;
    }
    Ok(())
}

/// `DORMQR` (`SRC/dormqr.f:165-337`): blocked version of [`dorm2r`].
/// `lwork = -1` is a workspace query. Returns `WORK(1)` (`LWKOPT`).
///
/// With `LWORK < LWKOPT` the block size is reduced to
/// `NB = (LWORK - TSIZE)/LDWORK` and the unblocked code is used when that
/// is below `NBMIN` (`dormqr.f:263-278`).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dormqr.f:207-254`), or
/// errors from the callees.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn dormqr(
    side: u8,
    trans: u8,
    m: usize,
    n: usize,
    k: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    c: &mut [f64],
    ldc: usize,
    work: &mut [f64],
    lwork: isize,
) -> Result<f64, LapackError> {
    const NBMAX: isize = 64;
    const LDT: usize = 65;
    const TSIZE: isize = 65 * 64;
    let left = lsame(side, b'L');
    let notran = lsame(trans, b'N');
    let lquery = lwork == -1;
    let (nq, nw) = if left { (m, n.max(1)) } else { (n, m.max(1)) };
    if !left && !lsame(side, b'R') {
        return Err(bad("DORMQR", -1));
    } else if !notran && !lsame(trans, b'T') {
        return Err(bad("DORMQR", -2));
    } else if k > nq {
        return Err(bad("DORMQR", -5));
    } else if lda < nq.max(1) {
        return Err(bad("DORMQR", -7));
    } else if ldc < m.max(1) {
        return Err(bad("DORMQR", -10));
    } else if lwork < nw as isize && !lquery {
        return Err(bad("DORMQR", -12));
    }
    // Compute the workspace requirements (dormqr.f:239-247)
    let mut nb = NBMAX.min(ILAENV1_DORMQR);
    let lwkopt = nw as isize * nb + TSIZE;
    if lquery {
        return Ok(lwkopt as f64);
    }
    if m == 0 || n == 0 || k == 0 {
        return Ok(1.0);
    }
    let mut nbmin: isize = 2;
    let ldwork = nw;
    if nb > 1 && nb < k as isize && lwork < lwkopt {
        nb = (lwork - TSIZE) / ldwork as isize;
        nbmin = 2.max(ILAENV2_DORMQR);
    }
    if nb < nbmin || nb >= k as isize {
        // Use unblocked code (dormqr.f:273-278)
        dorm2r(side, trans, m, n, k, a, lda, tau, c, ldc, work)?;
    } else {
        // Use blocked code (dormqr.f:279-331)
        let nbu = nb as usize;
        let iwt = 1 + nw * nbu;
        let (wlo, wt) = work.split_at_mut(iwt - 1);
        let forward = (left && !notran) || (!left && notran);
        let (i1, i2, i3): (isize, isize, isize) = if forward {
            (1, k as isize, nb)
        } else {
            ((((k as isize) - 1) / nb) * nb + 1, 1, -nb)
        };
        let (mut mi, mut ni, mut ic, mut jc) =
            (0_usize, 0_usize, 1_usize, 1_usize);
        if left {
            ni = n;
            jc = 1;
        } else {
            mi = m;
            ic = 1;
        }
        let trips = ((i2 - i1 + i3) / i3).max(0);
        let mut ii = i1;
        for _ in 0..trips {
            let i = ii as usize;
            let ib = nbu.min(k - i + 1);
            // Form the triangular factor of the block reflector
            // H = H(i) H(i+1) . . . H(i+ib-1) (dormqr.f:309-310)
            dlarft(
                b'F',
                b'C',
                nq - i + 1,
                ib,
                &a[ix(i, i, lda)..],
                lda,
                &tau[i - 1..],
                wt,
                LDT,
            )?;
            if left {
                // H or H**T is applied to C(i:m,1:n)
                mi = m - i + 1;
                ic = i;
            } else {
                // H or H**T is applied to C(1:m,i:n)
                ni = n - i + 1;
                jc = i;
            }
            dlarfb(
                side,
                trans,
                b'F',
                b'C',
                mi,
                ni,
                ib,
                &a[ix(i, i, lda)..],
                lda,
                wt,
                LDT,
                &mut c[ix(ic, jc, ldc)..],
                ldc,
                wlo,
                ldwork,
            )?;
            ii += i3;
        }
    }
    Ok(lwkopt as f64)
}

/// `DORMHR` (`SRC/dormhr.f:176-291`): overwrite `C` with `Q*C`, `Q**T*C`,
/// `C*Q` or `C*Q**T`, where `Q` is the orthogonal matrix of order `nq`
/// determined by `DGEHRD` (reflectors `ilo` to `ihi-1`). `lwork = -1` is a
/// workspace query. Returns `WORK(1)` (`LWKOPT = NW*NB`).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dormhr.f:212-262`), or
/// [`dormqr`] errors.
#[allow(
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn dormhr(
    side: u8,
    trans: u8,
    m: usize,
    n: usize,
    ilo: usize,
    ihi: usize,
    a: &mut [f64],
    lda: usize,
    tau: &[f64],
    c: &mut [f64],
    ldc: usize,
    work: &mut [f64],
    lwork: isize,
) -> Result<f64, LapackError> {
    let left = lsame(side, b'L');
    let lquery = lwork == -1;
    let (nq, nw) = if left { (m, n.max(1)) } else { (n, m.max(1)) };
    if !left && !lsame(side, b'R') {
        return Err(bad("DORMHR", -1));
    } else if !lsame(trans, b'N') && !lsame(trans, b'T') {
        return Err(bad("DORMHR", -2));
    } else if ilo < 1 || ilo > nq.max(1) {
        return Err(bad("DORMHR", -5));
    } else if ihi < ilo.min(nq) || ihi > nq {
        return Err(bad("DORMHR", -6));
    } else if lda < nq.max(1) {
        return Err(bad("DORMHR", -8));
    } else if ldc < m.max(1) {
        return Err(bad("DORMHR", -11));
    } else if lwork < nw as isize && !lquery {
        return Err(bad("DORMHR", -13));
    }
    let nh = ihi - ilo;
    // ILAENV( 1, 'DORMQR', SIDE // TRANS, ... ) = 32 for either side
    // (dormhr.f:248-253; ilaenv.f:405-418).
    let nb = ILAENV1_DORMQR;
    let lwkopt = nw as isize * nb;
    if lquery {
        return Ok(lwkopt as f64);
    }
    if m == 0 || n == 0 || nh == 0 {
        return Ok(1.0);
    }
    let (mi, ni, i1, i2) = if left {
        (nh, n, ilo + 1, 1)
    } else {
        (m, nh, 1, ilo + 1)
    };
    dormqr(
        side,
        trans,
        mi,
        ni,
        nh,
        &mut a[ix(ilo + 1, ilo, lda)..],
        lda,
        &tau[ilo - 1..],
        &mut c[ix(i1, i2, ldc)..],
        ldc,
        work,
        lwork,
    )?;
    Ok(lwkopt as f64)
}
