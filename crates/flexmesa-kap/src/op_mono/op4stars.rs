// SPDX-License-Identifier: GPL-3.0-or-later
//! Loader of the OP4STARS monochromatic opacity data (`#286`, package P1b),
//! which `op_mono_method = 'hu'` evaluates.
//!
//! Ports `op_dload` (`kap/private/op_load.f:33-394`), called through
//! `load_op_mono_data` (`kap/public/kap_lib.f90:420-430`) from
//! `setup_for_op_mono` (`star/private/kap_support.f90:85-86`) and the
//! radiative-acceleration setup (`star/private/diffusion.f90:192-201`), and
//! the mesh routines it calls or that read what it fills: `IMESH`
//! (`op_load.f:397-443`) and `msh` (`op_load.f:446-472`).
//!
//! # What is loaded
//! [`Op4Stars`] holds the module arrays of `op_def` (`kap/private/op_def.f90:64-74`)
//! and the common blocks `/mesh/` (`op_load.f:49`) and `/cimesh/`
//! (`op_load.f:400`), in upstream's types (`REAL` is `f32`, `INTEGER` is
//! `i32`), sizes and Fortran (column-major) order:
//! - `epatom`, `oplnck`, `ne1p`, `ne2p`, `np`, `kp1`, `kp2`, `kp3`, `npp`
//!   are `(17, 91, 25)`: `(n, itt, jnn)` lives at
//!   `(n-1) + 17*((itt-1) + 91*(jnn-1))` ([`idx3`]).
//! - `fionp` is `(-1:28, 28, 91, 25)`: `(ne, n, itt, jnn)` lives at
//!   `(ne+1) + 30*((n-1) + 28*((itt-1) + 91*(jnn-1)))` ([`idx4`]).
//! - `yy2` (`30000*10000` values), `nx` and `yx` (`19305000` values each) are
//!   flat, 1-based upstream; element `k` lives at `k-1`.
//!
//! Entries upstream never writes keep the zero they were allocated with
//! (`op_load.f:74-76`), or the zero of static storage for the module and
//! common arrays: `kp1` is never written by any routine, and `yy2` beyond the
//! last cross section, `fionp` outside each `ne1p..ne2p`, and every
//! `(n, itt, jnn)` outside the loaded density ranges stay zero.
//!
//! # File format
//! The `.index` files are formatted and read list-directed
//! (`op_load.f:142-146,188-192`; `fortran_read::ListDirected`).
//! The `.mesh` files and the per-temperature `mZZ.TTT` and `aZZ.TTT` files
//! are sequential unformatted (`op_load.f:169,223,250,257`;
//! `fortran_unformatted`). The cross sections are interpolated
//! linearly onto the full frequency mesh in single precision, in upstream's
//! order of operations (`op_load.f:299-321`).
//!
//! # The cache
//! Upstream first tries to read an unformatted cache file holding every array
//! above (`op_load.f:96-118`), and writes it after loading the text data
//! (`op_load.f:353-361`). FlexMESA neither reads nor writes it: it always
//! loads the data files. The cache only shortens loading, and its contents
//! are bit-identical to what the data files give (checked against a cache
//! MESA 26.4.1 wrote; `benchmarks/fortran_mesa/op_mono_op4stars/README.md`);
//! parsing the data files takes seconds. Upstream keys its cache by
//! `op_cache_version` alone (deferred enhancement #913).
//!
//! # Where FlexMESA errors and upstream does not
//! Upstream returns `ierr` for a missing first index file, a missing mesh or
//! data file, and the consistency checks of `op_load.f:148-234,273-277`; these
//! are [`OpMonoError::Ierr`] with upstream's code. It opens the later index
//! files and reads every file without `iostat` (`op_load.f:187-192,267-329`),
//! so a missing index file, a short record or an unparsable value stops the
//! run; these are [`OpMonoError::Stop`] (#912). Writes and reads outside an
//! array's bounds, which upstream does not check, are [`OpMonoError::Unset`]
//! (`DECISIONS #43`; #912 for `op_dload`, #914 for `IMESH`); the OP4STARS 1.3
//! data reach none of them. Upstream never checks that a density record is
//! the one the loop expects (#911).
//!
//! # Process-global state
//! [`load_op_mono_data`] reproduces the `have_loaded_op` guard
//! (`op_load.f:29,82,86`): the first successful load is kept for the life of
//! the process and every later call gets it back without its path being looked
//! at, so a later call naming a different directory silently keeps the first
//! data, as upstream (deferred enhancement #913).

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use super::fortran_read::{list_int, list_real_f32, ListDirected};
use super::fortran_unformatted::{Record, SeqUnformatted};
use super::master_grid::load_once;
use super::OpMonoError;

/// Frequency-mesh points, `nptot` (`op_def.f90:25`).
pub const NPTOT: usize = 10000;
/// Elements, `ipe` (`op_def.f90:27`).
pub const IPE: usize = 17;
/// `nrad` (`op_def.f90:26`).
pub const NRAD: usize = 17;
/// Temperature points, the second dimension of the `(17, 91, 25)` arrays
/// (`op_def.f90:65,68-69`).
pub const NT: usize = 91;
/// Density points, the third dimension (`op_def.f90:68-69`).
pub const NJ: usize = 25;
/// Extent of the ion-stage dimension of `fionp`, `-1:28` (`op_def.f90:70`).
pub const NION: usize = 30;
/// Extent of the element dimension of `fionp`, `28` (`op_def.f90:70`).
pub const NZ_FION: usize = 28;
/// Length of `yy2` as allocated (`op_load.f:72`).
pub const YY2_LEN: usize = 30000 * 10000;
/// Length of `nx` and `yx` as allocated (`op_load.f:72`).
pub const NX_LEN: usize = 19_305_000;
/// Points of the uniform `/cimesh/` mesh `U` (`op_load.f:400,406`).
pub const NU: usize = 100;
/// Atomic numbers of the 17 elements, `kz` (`op_load.f:61-62`,
/// `op_def.f90:56`).
pub const KZ: [i32; IPE] = [
    1, 2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 18, 20, 24, 25, 26, 28,
];
/// Version stamp of upstream's cache, `op_cache_version` (`op_def.f90:74`).
pub const OP_CACHE_VERSION: i32 = 1;

const N3: usize = IPE * NT * NJ;
const N4: usize = NION * NZ_FION * NT * NJ;

/// Flat index of `(n, itt, jnn)` in a `(17, 91, 25)` array, 1-based.
#[must_use]
pub const fn idx3(n: usize, itt: usize, jnn: usize) -> usize {
    (n - 1) + IPE * ((itt - 1) + NT * (jnn - 1))
}

/// Flat index of `fionp(ne, n, itt, jnn)`, `ne` in `-1..=28`, the rest
/// 1-based.
#[must_use]
pub fn idx4(ne: i32, n: usize, itt: usize, jnn: usize) -> usize {
    let ne = usize::try_from(ne + 1).expect("ne >= -1");
    ne + NION * ((n - 1) + NZ_FION * ((itt - 1) + NT * (jnn - 1)))
}

/// The OP4STARS data as `op_dload` leaves them (module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct Op4Stars {
    /// The directory the data were read from.
    pub path: PathBuf,
    // ---- common /mesh/ (op_load.f:49) ----
    /// `ntotv`: points of the frequency mesh.
    pub ntotv: i32,
    /// `dv`: mesh spacing as read from the first `.mesh` file.
    pub dv: f32,
    /// `dv1`: copy of `dv` the later mesh files are checked against.
    pub dv1: f32,
    /// `umesh(1:nptot)`: frequency mesh, `u = h nu / k T`.
    pub umesh: Vec<f32>,
    /// `semesh(1:nptot)`: `1 - exp(-u)` on the mesh (`op_load.f:366-369`).
    pub semesh: Vec<f32>,
    // ---- common /cimesh/ (op_load.f:400), set by IMESH ----
    /// `U(1:100)`.
    pub cu: Vec<f32>,
    /// `AA(1:nptot)`.
    pub aa: Vec<f32>,
    /// `BB(1:nptot)`.
    pub bb: Vec<f32>,
    /// `IN(1:nptot)`.
    pub cin: Vec<i32>,
    /// `ITOT`.
    pub itot: i32,
    /// `NN`.
    pub cnn: i32,
    // ---- module op_def (op_def.f90:64-72) ----
    /// `ite1`.
    pub ite1: i32,
    /// `ite2`.
    pub ite2: i32,
    /// `ite3`.
    pub ite3: i32,
    /// `jne3`.
    pub jne3: i32,
    /// `ntotp`.
    pub ntotp: i32,
    /// `nc` (last value read, `op_load.f:191,271`).
    pub nc: i32,
    /// `nf` (last value read, `op_load.f:191,271`).
    pub nf: i32,
    /// `jn1(1:91)`.
    pub jn1: Vec<i32>,
    /// `jn2(1:91)`.
    pub jn2: Vec<i32>,
    /// `int(1:17)`.
    pub int: Vec<i32>,
    /// `umin`.
    pub umin: f32,
    /// `umax`.
    pub umax: f32,
    /// `epatom(17, 91, 25)`.
    pub epatom: Vec<f32>,
    /// `oplnck(17, 91, 25)`.
    pub oplnck: Vec<f32>,
    /// `ne1p(17, 91, 25)`.
    pub ne1p: Vec<i32>,
    /// `ne2p(17, 91, 25)`.
    pub ne2p: Vec<i32>,
    /// `fionp(-1:28, 28, 91, 25)`.
    pub fionp: Vec<f32>,
    /// `np(17, 91, 25)`.
    pub np: Vec<i32>,
    /// `kp1(17, 91, 25)`: never written upstream, all zero.
    pub kp1: Vec<i32>,
    /// `kp2(17, 91, 25)`: offset of each cross section in `yy2`.
    pub kp2: Vec<i32>,
    /// `kp3(17, 91, 25)`: offset of each radiative-acceleration table in
    /// `nx`/`yx`.
    pub kp3: Vec<i32>,
    /// `npp(17, 91, 25)`.
    pub npp: Vec<i32>,
    /// `yy2(1:300000000)`.
    pub yy2: Vec<f32>,
    /// `nx(1:19305000)`.
    pub nx: Vec<i32>,
    /// `yx(1:19305000)`.
    pub yx: Vec<f32>,
}

/// What `msh` returns (`op_load.f:446-472`).
#[derive(Debug, Clone, PartialEq)]
pub struct Msh {
    /// `ntot`.
    pub ntot: i32,
    /// `dv`.
    pub dv: f32,
    /// `umesh(1:ntot)`.
    pub umesh: Vec<f32>,
    /// `semesh(1:ntot)`.
    pub semesh: Vec<f32>,
    /// `uf(0:100)`.
    pub uf: Vec<f32>,
    /// `dscat`.
    pub dscat: f32,
}

impl Op4Stars {
    /// Port of `msh` (`op_load.f:446-472`): the frequency mesh, and the
    /// 101-point uniform mesh `uf` with its spacing `dscat`.
    ///
    /// # Errors
    /// [`OpMonoError::Unset`] if `ntotv` is outside `1..=nptot` (the copy
    /// loops would leave the arrays).
    pub fn msh(&self) -> Result<Msh, OpMonoError> {
        let ntot = usize::try_from(self.ntotv)
            .ok()
            .filter(|&n| (1..=NPTOT).contains(&n))
            .ok_or_else(|| {
                OpMonoError::Unset(format!("msh: ntotv = {}", self.ntotv))
            })?;
        let umesh = self.umesh[..ntot].to_vec();
        let semesh = self.semesh[..ntot].to_vec();
        // msh's umin/umax are its own locals (op_load.f:452,465-466).
        let umin = umesh[0];
        let umax = umesh[ntot - 1];
        // `dscat = (umax - umin)*0.01` with a default-real literal (:467).
        let dscat = (umax - umin) * 0.01_f32;
        // `uf(i) = umin + i*dscat` (:469): real(i)*dscat, then the sum.
        let uf = (0..=100_u8).map(|i| umin + f32::from(i) * dscat).collect();
        Ok(Msh {
            ntot: self.ntotv,
            dv: self.dv,
            umesh,
            semesh,
            uf,
            dscat,
        })
    }
}

/// `load_op_mono_data` (`kap/public/kap_lib.f90:420-430`) through the
/// `have_loaded_op` guard of `op_dload` (`op_load.f:29,82,86`; deferred
/// enhancement #913).
///
/// The first successful load is kept for the process; every later call
/// returns it without looking at `path` (module docs). A failed load caches
/// nothing (upstream leaves `have_loaded_op` false too) and returns the
/// error. Upstream's `op_mono_data_cache_filename` argument is not taken:
/// FlexMESA never reads or writes the cache (module docs).
///
/// # Errors
/// See [`op_dload`].
pub fn load_op_mono_data(path: &Path) -> Result<Arc<Op4Stars>, OpMonoError> {
    load_once(&LOADED, path, op_dload)
}

/// The data loaded by [`load_op_mono_data`], if any.
#[must_use]
pub fn loaded_op4stars() -> Option<Arc<Op4Stars>> {
    LOADED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// `have_loaded_op` (`op_load.f:29`) and the data it guards.
static LOADED: Mutex<Option<Arc<Op4Stars>>> = Mutex::new(None);

fn stop(file: &Path, msg: &str) -> OpMonoError {
    OpMonoError::Stop(format!("op_dload: {}: {msg}", file.display()))
}

fn ierr(code: i32, msg: &str) -> OpMonoError {
    OpMonoError::Ierr(code, format!("op_dload: {msg}"))
}

/// An access outside an array, which upstream does not check: `op_dload`'s
/// arrays and counters (#912) or `IMESH`'s `U` (#914).
fn oob(what: &str, issue: &str) -> OpMonoError {
    OpMonoError::Unset(format!(
        "op_dload: {what} outside its array (DECISIONS #43, {issue})"
    ))
}

/// `zlab(n)` / `zlabp(n)` (`op_load.f:125,127`): prefix and two-digit
/// atomic number.
fn zlab(prefix: char, n: usize) -> String {
    format!("{prefix}{:02}", KZ[n - 1])
}

/// The five list-directed reads of an `.index` file
/// (`op_load.f:142-146,188-192`).
struct IndexHead {
    izz: i32,
    ite3: i32,
    umin: f32,
    umax: f32,
    nc: i32,
    nf: i32,
}

fn read_index(file: &Path, text: &[u8]) -> Result<IndexHead, OpMonoError> {
    let e = |m: &str| stop(file, m);
    let mut list = ListDirected::new(text);
    // read(1,*) IZZ, AMM
    let t = list.read_items(2).map_err(e)?;
    let izz = list_int(t[0]).map_err(e)?;
    list_real_f32(t[1]).map_err(e)?;
    // read(1,*) ITTE1, ITTE2, ITTE3
    let t = list.read_items(3).map_err(e)?;
    list_int(t[0]).map_err(e)?;
    list_int(t[1]).map_err(e)?;
    let ite3 = list_int(t[2]).map_err(e)?;
    // read(1,*) UMIN, UMAX
    let t = list.read_items(2).map_err(e)?;
    let umin = list_real_f32(t[0]).map_err(e)?;
    let umax = list_real_f32(t[1]).map_err(e)?;
    // read(1,*) NC, NF
    let t = list.read_items(2).map_err(e)?;
    let nc = list_int(t[0]).map_err(e)?;
    let nf = list_int(t[1]).map_err(e)?;
    // read(1,*) DPACK
    let t = list.read_items(1).map_err(e)?;
    list_real_f32(t[0]).map_err(e)?;
    Ok(IndexHead {
        izz,
        ite3,
        umin,
        umax,
        nc,
        nf,
    })
}

/// A file opened with `iostat` (`ierr = -1` when it cannot be opened).
fn open_checked(file: &Path) -> Result<Vec<u8>, OpMonoError> {
    std::fs::read(file).map_err(|err| {
        ierr(-1, &format!("failed to open {}: {err}", file.display()))
    })
}

/// A file opened without `iostat`: failure stops upstream (#912).
fn open_unchecked(file: &Path) -> Result<Vec<u8>, OpMonoError> {
    std::fs::read(file).map_err(|err| {
        stop(
            file,
            &format!(
                "cannot open: {err} (opened without iostat upstream, #912)"
            ),
        )
    })
}

fn record<'f>(
    f: &'f mut SeqUnformatted,
    file: &Path,
) -> Result<Record<'f>, OpMonoError> {
    f.next_record().map_err(|m| stop(file, m))
}

/// 1-based `yy2`/`nx` index `base + k` as a 0-based index, checked against
/// the allocation.
fn flat(
    base: i64,
    k: i64,
    len: usize,
    what: &str,
) -> Result<usize, OpMonoError> {
    usize::try_from(base + k - 1)
        .ok()
        .filter(|&i| i < len)
        .ok_or_else(|| oob(what, "#912"))
}

/// Fortran `DO` trip count of `lo, hi, step` (zero step is an error).
fn trips(lo: i32, hi: i32, step: i32) -> Result<i64, OpMonoError> {
    if step == 0 {
        return Err(OpMonoError::Stop(String::from(
            "op_dload: zero density step jne3",
        )));
    }
    let (lo, hi, step) = (i64::from(lo), i64::from(hi), i64::from(step));
    Ok(((hi - lo + step) / step).max(0))
}

/// Port of `op_dload` (`kap/private/op_load.f:33-394`) without the cache and
/// without the process-global guard: load the OP4STARS data in `path`.
///
/// # Errors
/// [`OpMonoError::Ierr`] with upstream's `ierr` where upstream returns one,
/// [`OpMonoError::Stop`] where upstream stops (unguarded open or read), and
/// [`OpMonoError::Unset`] for an access outside an array (module docs).
#[allow(clippy::too_many_lines)] // one upstream routine, kept whole
pub fn op_dload(path: &Path) -> Result<Op4Stars, OpMonoError> {
    let mut d = Op4Stars::zeroed(path);
    let p = |name: String| path.join(name);

    // op_load.f:120-122
    d.ite1 = 140;
    d.ite2 = 320;
    d.ite3 = 2;

    // ---- first index file, opened with iostat (op_load.f:134-164) ----
    let file = p(format!("{}.index", zlab('m', 1)));
    let head = read_index(&file, &open_checked(&file)?)?;
    d.umin = head.umin;
    d.umax = head.umax;
    d.nc = head.nc;
    d.nf = head.nf;
    if head.izz != KZ[0] {
        return Err(ierr(
            1,
            &format!("{} gives IZZ = {}", file.display(), head.izz),
        ));
    }
    d.ntotp = d.nf;
    if d.ntotp > NPTOT as i32 {
        return Err(ierr(2, &format!("NTOT = {} > nptot", d.ntotp)));
    }
    d.int[0] = 1;
    if head.ite3 != d.ite3 {
        return Err(ierr(
            3,
            &format!("ITE3 = {} in {}", head.ite3, file.display()),
        ));
    }

    // ---- first mesh file (op_load.f:169-179) ----
    let file = p(format!("{}.mesh", zlab('m', 1)));
    let mut f = SeqUnformatted::new(open_checked(&file)?);
    {
        // read(1) DV, NTOTV, (UMESH(N), N=1,NTOTV)
        let mut r = record(&mut f, &file)?;
        let e = |m| stop(&file, m);
        d.dv = r.f32().map_err(e)?;
        d.ntotv = r.i32().map_err(e)?;
        let ntotv = usize::try_from(d.ntotv).unwrap_or(0);
        if d.ntotv < 1 || ntotv > NPTOT {
            return Err(oob(&format!("umesh(1:{})", d.ntotv), "#912"));
        }
        for u in &mut d.umesh[..ntotv] {
            *u = r.f32().map_err(e)?;
        }
        d.umin = d.umesh[0];
        d.umax = d.umesh[ntotv - 1];
        d.dv1 = d.dv;
    }

    // ---- mesh for screen (op_load.f:182) ----
    imesh(&mut d)?;

    // ---- later index and mesh files (op_load.f:185-236) ----
    for n in 2..=IPE {
        // OPEN without iostat (op_load.f:187, #912).
        let file = p(format!("{}.index", zlab('m', n)));
        let head = read_index(&file, &open_unchecked(&file)?)?;
        d.nc = head.nc;
        d.nf = head.nf;
        if head.ite3 != d.ite3 {
            return Err(ierr(
                4,
                &format!("ITE3 = {} for element {n}", head.ite3),
            ));
        }
        if head.izz != KZ[n - 1] {
            return Err(ierr(
                5,
                &format!("{} gives IZZ = {}", file.display(), head.izz),
            ));
        }
        let ntott = d.nf;
        if ntott > d.ntotp {
            return Err(ierr(
                6,
                &format!("NTOTT = {ntott} > NTOT = {}", d.ntotp),
            ));
        }
        // INT(N) = NTOTP/NTOTT: integer division by zero stops upstream.
        if ntott == 0 {
            return Err(stop(&file, "NTOT = 0 (integer division by zero)"));
        }
        d.int[n - 1] = d.ntotp / ntott;
        if d.int[n - 1] * ntott != d.ntotp {
            return Err(ierr(
                7,
                &format!("NTOT = {} not a multiple of {ntott}", d.ntotp),
            ));
        }
        let file = p(format!("{}.mesh", zlab('m', n)));
        let mut f = SeqUnformatted::new(open_checked(&file)?);
        let dv = record(&mut f, &file)?.f32().map_err(|m| stop(&file, m))?;
        // `if (DV /= DV1)`: a real comparison, NaN included.
        #[allow(clippy::float_cmp)]
        if dv != d.dv1 {
            return Err(ierr(
                8,
                &format!("DV = {dv} differs from DV1 = {}", d.dv1),
            ));
        }
    }

    // ---- temperature loop (op_load.f:240-345) ----
    let ntotp = usize::try_from(d.ntotp).unwrap_or(0);
    let mut ncount2: i64 = 0;
    let mut ncount3: i64 = 0;
    let mut nx_temp = vec![0_i32; NPTOT];
    let mut y_temp = vec![0_f32; NPTOT];
    for it in (d.ite1..=d.ite2).step_by(2) {
        // OPEN FILES: every m-file, and the a-file for n > 2, in that order
        // (op_load.f:246-264).
        let tlab = format!(".{it:03}");
        let mut mfiles = Vec::with_capacity(IPE);
        let mut afiles = Vec::with_capacity(IPE);
        for n in 1..=IPE {
            let mf = p(format!("{}{tlab}", zlab('m', n)));
            let bytes = open_checked(&mf)?;
            mfiles.push((mf, SeqUnformatted::new(bytes)));
            if n > 2 {
                let af = p(format!("{}{tlab}", zlab('a', n)));
                let bytes = open_checked(&af)?;
                afiles.push(Some((af, SeqUnformatted::new(bytes))));
            } else {
                afiles.push(None);
            }
        }

        // READ HEADINGS (op_load.f:266-280).
        let (mut jne1, mut jne2);
        {
            let (file, f) = &mut mfiles[0];
            let mut r = record(f, file)?;
            let e = |m| stop(file, m);
            // IZZ, ITE, AM, UM, UX, NCCC, NFFF, DelP, JNE1, JNE2, JNE3
            r.i32().map_err(e)?;
            r.i32().map_err(e)?;
            for _ in 0..3 {
                r.f32().map_err(e)?;
            }
            r.i32().map_err(e)?;
            r.i32().map_err(e)?;
            r.f32().map_err(e)?;
            jne1 = r.i32().map_err(e)?;
            jne2 = r.i32().map_err(e)?;
            d.jne3 = r.i32().map_err(e)?;
        }
        for n in 2..=IPE {
            let (jne11, jne22, jne33);
            {
                let (file, f) = &mut mfiles[n - 1];
                let mut r = record(f, file)?;
                let e = |m| stop(file, m);
                // IZZ, ITE, AM, UM, UX, NC, NF, DelP, JNE11, JNE22, JNE33:
                // the module's NC and NF are overwritten here.
                r.i32().map_err(e)?;
                r.i32().map_err(e)?;
                for _ in 0..3 {
                    r.f32().map_err(e)?;
                }
                d.nc = r.i32().map_err(e)?;
                d.nf = r.i32().map_err(e)?;
                r.f32().map_err(e)?;
                jne11 = r.i32().map_err(e)?;
                jne22 = r.i32().map_err(e)?;
                jne33 = r.i32().map_err(e)?;
            }
            if n > 2 {
                // `read(iflp(n))`: skip the a-file's heading record.
                if let Some((file, f)) = afiles[n - 1].as_mut() {
                    record(f, file)?;
                }
            }
            if jne33 != d.jne3 {
                return Err(ierr(
                    9,
                    &format!("JNE3 = {jne33} for element {n}"),
                ));
            }
            jne1 = jne1.max(jne11);
            jne2 = jne2.min(jne22);
        }
        let itt = usize::try_from((it - d.ite1) / 2 + 1)
            .ok()
            .filter(|i| (1..=NT).contains(i))
            .ok_or_else(|| oob("jn1/jn2 temperature index", "#912"))?;
        d.jn1[itt - 1] = jne1;
        d.jn2[itt - 1] = jne2;

        // DENSITY LOOP (op_load.f:289-331).
        let ntrips = trips(jne1, jne2, d.jne3)?;
        for n in 1..=IPE {
            for trip in 0..ntrips {
                let jn = i64::from(jne1) + trip * i64::from(d.jne3);
                // jnn = (jn - jne1)/2 + 1: divided by 2, not by jne3.
                let jnn = usize::try_from((jn - i64::from(jne1)) / 2 + 1)
                    .ok()
                    .filter(|j| (1..=NJ).contains(j))
                    .ok_or_else(|| oob("density index jnn", "#912"))?;
                let k3 = idx3(n, itt, jnn);
                read_element(
                    &mut d,
                    &mut mfiles[n - 1],
                    (n, itt, jnn, k3),
                    ntotp,
                    &mut ncount2,
                    &mut nx_temp,
                    &mut y_temp,
                )?;
                if n > 2 {
                    if let Some((file, f)) = afiles[n - 1].as_mut() {
                        read_radacc(&mut d, file, f, k3, &mut ncount3)?;
                    }
                }
            }
        }
        // CLOSE FILES (op_load.f:340-343): unread records are left unread.
    }
    // `have_loaded_op = .true.` (op_load.f:348) is the caller's slot. The
    // cache write (op_load.f:353-361) is not ported (module docs).

    // pre-calculate semesh (op_load.f:366-369), over all nptot points.
    for (se, &u) in d.semesh.iter_mut().zip(&d.umesh) {
        // `semesh(n) = 1.d0 - exp(dble(-u))`: double precision, then
        // rounded once to the default real.
        *se = (1.0 - flexmesa_math::exp(f64::from(-u))) as f32;
    }
    Ok(d)
}

/// The three (or two) records of one element at one density
/// (`op_load.f:295-321`).
#[allow(clippy::too_many_arguments)]
fn read_element(
    d: &mut Op4Stars,
    (file, f): &mut (PathBuf, SeqUnformatted),
    (n, itt, jnn, k3): (usize, usize, usize, usize),
    ntotp: usize,
    ncount2: &mut i64,
    nx_temp: &mut [i32],
    y_temp: &mut [f32],
) -> Result<(), OpMonoError> {
    let file: &Path = file;
    let e = |m| stop(file, m);
    {
        // JNE, EPATOM, OPLNCK, ORSS, NE1P, NE2P,
        // (FIONP(NE,n,itt,jnn), NE=NE1P,NE2P)
        let mut r = record(f, file)?;
        // JNE is read and never compared with the loop's jn
        // (op_load.f:290-297, #911): records are taken in file order.
        r.i32().map_err(e)?;
        d.epatom[k3] = r.f32().map_err(e)?;
        d.oplnck[k3] = r.f32().map_err(e)?;
        r.f32().map_err(e)?;
        d.ne1p[k3] = r.i32().map_err(e)?;
        d.ne2p[k3] = r.i32().map_err(e)?;
        for ne in d.ne1p[k3]..=d.ne2p[k3] {
            if !(-1..=28).contains(&ne) {
                return Err(oob("fionp ion stage", "#912"));
            }
            d.fionp[idx4(ne, n, itt, jnn)] = r.f32().map_err(e)?;
        }
    }
    // read(ifl(n)) np(n,itt,jnn)
    d.np[k3] = record(f, file)?.i32().map_err(e)?;
    let np = d.np[k3];
    let mut r = record(f, file)?;
    if np > 0 {
        // (nx_temp(k), y_temp(k), k=1,np) into locals of size nptot.
        let npu = usize::try_from(np).unwrap_or(usize::MAX);
        if npu > NPTOT {
            return Err(oob("nx_temp/y_temp", "#912"));
        }
        for k in 0..npu {
            nx_temp[k] = r.i32().map_err(e)?;
            y_temp[k] = r.f32().map_err(e)?;
        }
        // Linear interpolation onto the full mesh, in single precision
        // (op_load.f:301-314).
        for nx_index in 2..=npu {
            let left_val = y_temp[nx_index - 2];
            let right_val = y_temp[nx_index - 1];
            let left_n = nx_temp[nx_index - 2];
            let right_n = nx_temp[nx_index - 1];
            // slope = (right_val - left_val)/float(right_n - left_n)
            let slope = (right_val - left_val) / (right_n - left_n) as f32;
            for n_index in left_n..=right_n {
                // cross_section = left_val + (n_index-left_n)*slope
                let cross_section =
                    left_val + (n_index - left_n) as f32 * slope;
                let i = flat(*ncount2, i64::from(n_index), YY2_LEN, "yy2")?;
                d.yy2[i] = cross_section;
            }
            let i = flat(*ncount2, i64::from(left_n), YY2_LEN, "yy2")?;
            d.yy2[i] = left_val;
            let i = flat(*ncount2, i64::from(right_n), YY2_LEN, "yy2")?;
            d.yy2[i] = right_val;
        }
    } else {
        // (yy2(k+ncount2), k=1,ntotp)
        for k in 1..=ntotp {
            let i = flat(*ncount2, k as i64, YY2_LEN, "yy2")?;
            d.yy2[i] = r.f32().map_err(e)?;
        }
    }
    d.kp2[k3] = i32::try_from(*ncount2).map_err(|_| oob("kp2", "#912"))?;
    *ncount2 += ntotp as i64;
    Ok(())
}

/// The radiative-acceleration records of one element at one density
/// (`op_load.f:322-329`).
fn read_radacc(
    d: &mut Op4Stars,
    file: &Path,
    f: &mut SeqUnformatted,
    k3: usize,
    ncount3: &mut i64,
) -> Result<(), OpMonoError> {
    let e = |m| stop(file, m);
    {
        // read(iflp(n)) ja, npp(n,itt,jnn)
        let mut r = record(f, file)?;
        r.i32().map_err(e)?;
        d.npp[k3] = r.i32().map_err(e)?;
    }
    let npp = d.npp[k3];
    if npp > 0 {
        // (nx(k+ncount3), yx(k+ncount3), k=1,npp)
        let mut r = record(f, file)?;
        for k in 1..=i64::from(npp) {
            let i = flat(*ncount3, k, NX_LEN, "nx/yx")?;
            d.nx[i] = r.i32().map_err(e)?;
            d.yx[i] = r.f32().map_err(e)?;
        }
        d.kp3[k3] = i32::try_from(*ncount3).map_err(|_| oob("kp3", "#912"))?;
        *ncount3 += i64::from(npp);
    }
    Ok(())
}

/// Port of `IMESH` (`op_load.f:397-443`): fill `/cimesh/` from the mesh.
///
/// `UMIN` and `UMAX` here are host-associated with `op_def`'s module
/// variables (IMESH declares neither), so IMESH sets them, to the values
/// `op_dload` has just given them (`op_load.f:176-177`).
fn imesh(d: &mut Op4Stars) -> Result<(), OpMonoError> {
    let ntot = usize::try_from(d.ntotv).unwrap_or(0);
    d.umin = d.umesh[0];
    d.umax = d.umesh[ntot - 1];
    let (umin, umax) = (d.umin, d.umax);
    // II = 100; A = (II*UMIN-UMAX)/REAL(II-1); B = (UMAX-UMIN)/REAL(II-1)
    let a = (100.0_f32 * umin - umax) / 99.0_f32;
    let b = (umax - umin) / 99.0_f32;
    for i in 1..=NU {
        // U(I) = A + B*I
        d.cu[i - 1] = a + b * i as f32;
    }
    // U(IB) for 1 <= IB <= 100; a larger IB is past the end of U (#914).
    let u = |cu: &[f32], ib: usize| -> Result<f32, OpMonoError> {
        cu.get(ib.wrapping_sub(1))
            .copied()
            .ok_or_else(|| oob("IMESH: U(IB)", "#914"))
    };
    let mut ib = 2_usize;
    let mut ub = u(&d.cu, ib)?;
    let mut ua = u(&d.cu, ib - 1)?;
    let mut dd = ub - ua;
    let mut found: Option<(usize, usize)> = None;
    for n in 2..=ntot {
        let um = d.umesh[n - 1];
        if um > ub {
            ua = ub;
            ib += 1;
            ub = u(&d.cu, ib)?;
            dd = ub - ua;
            if um > ub {
                // NN = N-1; IBB = IB-1; GOTO 1
                found = Some((n - 1, ib - 1));
                break;
            }
        }
        d.cin[n - 1] = ib as i32;
        d.aa[n - 1] = (ub - um) / dd;
        d.bb[n - 1] = (um - ua) / dd;
    }
    // Without the GOTO, NN keeps a value no statement of this load set
    // (DECISIONS #43, #914).
    let (nn, ibb) = found.ok_or_else(|| {
        OpMonoError::Unset(String::from(
            "IMESH: the mesh never outruns U, so NN is unset (DECISIONS #43, #914)",
        ))
    })?;
    d.cnn = nn as i32;
    // 1: IB = IBB; one U point per remaining mesh point.
    let mut ib = ibb;
    for n in nn + 1..=ntot {
        ib += 1;
        d.cin[n - 1] = ib as i32;
        *d.cu
            .get_mut(ib - 1)
            .ok_or_else(|| oob("IMESH: U(IB)", "#914"))? = d.umesh[n - 1];
    }
    d.itot = ib as i32;
    Ok(())
}

impl Op4Stars {
    /// Every array allocated and zero, as the allocation at `op_load.f:72-76`
    /// and static storage leave them.
    fn zeroed(path: &Path) -> Self {
        Self {
            path: path.to_path_buf(),
            ntotv: 0,
            dv: 0.0,
            dv1: 0.0,
            umesh: vec![0.0; NPTOT],
            semesh: vec![0.0; NPTOT],
            cu: vec![0.0; NU],
            aa: vec![0.0; NPTOT],
            bb: vec![0.0; NPTOT],
            cin: vec![0; NPTOT],
            itot: 0,
            cnn: 0,
            ite1: 0,
            ite2: 0,
            ite3: 0,
            jne3: 0,
            ntotp: 0,
            nc: 0,
            nf: 0,
            jn1: vec![0; NT],
            jn2: vec![0; NT],
            int: vec![0; IPE],
            umin: 0.0,
            umax: 0.0,
            epatom: vec![0.0; N3],
            oplnck: vec![0.0; N3],
            ne1p: vec![0; N3],
            ne2p: vec![0; N3],
            fionp: vec![0.0; N4],
            np: vec![0; N3],
            kp1: vec![0; N3],
            kp2: vec![0; N3],
            kp3: vec![0; N3],
            npp: vec![0; N3],
            yy2: vec![0.0; YY2_LEN],
            nx: vec![0; NX_LEN],
            yx: vec![0.0; NX_LEN],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::fortran_unformatted::{encode, words, Item};
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Synthetic data: mesh of `NTOT` log-spaced points, one density per
    /// temperature (`jne` 14..14), and per element either a sparse
    /// cross section (`np > 0`) or a full one (`np = 0`).
    const NTOT: usize = 300;

    struct Synth {
        dir: PathBuf,
    }

    impl Drop for Synth {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    fn mesh() -> Vec<f32> {
        (0..NTOT)
            .map(|i| {
                let t = i as f64 / (NTOT - 1) as f64;
                (0.0732_f64 * flexmesa_math::pow(20.0_f64 / 0.0732, t)) as f32
            })
            .collect()
    }

    fn index_text(z: i32, nf: usize) -> String {
        format!(
            "{z:10} 1.0080  : IZ, AMAMU\n       140  320    2  : ITE1, ITE2, ITE3\n  \
             7.32E-02  2.00E+01  : UMIN, UMAX\n {z:9} {nf:9}  : NCRSE,NTOT\n    1.00E-03  : DPACK\n"
        )
    }

    /// Header record of a per-temperature m-file.
    fn heading(z: i32, it: i32, nc: i32, jne: (i32, i32, i32)) -> Vec<u8> {
        words(&[
            Item::I(z),
            Item::I(it),
            Item::R(1.0),
            Item::R(0.07),
            Item::R(20.0),
            Item::I(nc),
            Item::I(NTOT as i32),
            Item::R(0.001),
            Item::I(jne.0),
            Item::I(jne.1),
            Item::I(jne.2),
        ])
    }

    /// The sparse cross section of element `n`: points 1, 7, 100, NTOT with
    /// a first value of -0.0, so the endpoint reassignments are exercised.
    fn sparse(n: usize) -> Vec<(i32, f32)> {
        let s = n as f32;
        vec![
            (1, -0.0),
            (7, 0.3 * s),
            (100, 1.0e-3 / s),
            (NTOT as i32, 2.5 + s),
        ]
    }

    fn write_synth(tweak: impl Fn(&Path)) -> Synth {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "flexmesa_op4stars_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let w = |name: &str, bytes: &[u8]| {
            std::fs::write(dir.join(name), bytes).unwrap();
        };
        let um = mesh();
        for (i, &z) in KZ.iter().enumerate() {
            let n = i + 1;
            w(&format!("m{z:02}.index"), index_text(z, NTOT).as_bytes());
            let mut items = vec![Item::R(0.001), Item::I(NTOT as i32)];
            items.extend(um.iter().map(|&u| Item::R(u)));
            w(&format!("m{z:02}.mesh"), &encode(&[words(&items)], 1 << 20));
            for it in (140..=320).step_by(2) {
                // Element 1 spans 12..16 so that jne1 = max(...) = 14 and
                // its first record is read for jn = 14, as upstream does.
                let jne = if n == 1 { (12, 16, 2) } else { (14, 14, 2) };
                let mut recs = vec![heading(z, it, 100 + z, jne)];
                let ndens = if n == 1 { 3 } else { 1 };
                for j in 0..ndens {
                    let ne2 = z.min(3) - 1;
                    let mut ion = vec![
                        Item::I(jne.0 + 2 * j),
                        Item::R(it as f32 + 0.5 * j as f32),
                        Item::R(-(n as f32)),
                        Item::R(9.0),
                        Item::I(-1),
                        Item::I(ne2),
                    ];
                    ion.extend((-1..=ne2).map(|ne| Item::R(ne as f32 + 0.25)));
                    recs.push(words(&ion));
                    if n % 2 == 1 {
                        let pts = sparse(n);
                        recs.push(words(&[Item::I(pts.len() as i32)]));
                        let pairs: Vec<Item> = pts
                            .iter()
                            .flat_map(|&(k, y)| [Item::I(k), Item::R(y)])
                            .collect();
                        recs.push(words(&pairs));
                    } else {
                        recs.push(words(&[Item::I(0)]));
                        let full: Vec<Item> = (1..=NTOT)
                            .map(|k| Item::R(k as f32 * 1.0e-2))
                            .collect();
                        recs.push(words(&full));
                    }
                }
                w(&format!("m{z:02}.{it}"), &encode(&recs, 1 << 20));
                if n > 2 {
                    let mut arecs =
                        vec![words(&[Item::I(0), Item::I(0), Item::I(0)])];
                    // npp = 2 at even temperatures index, 0 otherwise.
                    let npp = if (it / 2) % 2 == 0 { 2 } else { 0 };
                    arecs.push(words(&[Item::I(7), Item::I(npp)]));
                    if npp > 0 {
                        arecs.push(words(&[
                            Item::I(3),
                            Item::R(n as f32),
                            Item::I(9),
                            Item::R(-(it as f32)),
                        ]));
                    }
                    w(&format!("a{z:02}.{it}"), &encode(&arecs, 1 << 20));
                }
            }
        }
        tweak(&dir);
        Synth { dir }
    }

    #[test]
    fn synthetic_data_load_as_op_dload_lays_them_out() {
        let s = write_synth(|_| {});
        let d = op_dload(&s.dir).unwrap();
        let um = mesh();
        assert_eq!((d.ntotv, d.ntotp), (NTOT as i32, NTOT as i32));
        assert_eq!(d.dv.to_bits(), 0.001_f32.to_bits());
        assert_eq!((d.ite1, d.ite2, d.ite3, d.jne3), (140, 320, 2, 2));
        // nc and nf: the last element's last heading (op_load.f:271).
        assert_eq!((d.nc, d.nf), (100 + 28, NTOT as i32));
        assert_eq!(d.int, vec![1; IPE]);
        assert_eq!((d.umin, d.umax), (um[0], um[NTOT - 1]));
        assert!(
            d.jn1.iter().all(|&j| j == 14) && d.jn2.iter().all(|&j| j == 14)
        );
        // Element 1 is read from its first record (jne 12), as upstream
        // does without checking JNE.
        let k = idx3(1, 1, 1);
        assert_eq!(d.epatom[k].to_bits(), 140.0_f32.to_bits());
        assert_eq!(d.oplnck[idx3(5, 91, 1)], -5.0);
        assert_eq!(d.epatom[idx3(1, 1, 2)], 0.0);
        // fionp(-1:ne2p): carbon (n = 3) has ne2p = 2.
        assert_eq!((d.ne1p[idx3(3, 4, 1)], d.ne2p[idx3(3, 4, 1)]), (-1, 2));
        assert_eq!(d.fionp[idx4(-1, 3, 4, 1)], -0.75);
        assert_eq!(d.fionp[idx4(2, 3, 4, 1)], 2.25);
        assert_eq!(d.fionp[idx4(3, 3, 4, 1)], 0.0);
        // yy2 blocks: one per (it, n, jn), ntotp long, in read order.
        for itt in [1, 50, 91] {
            for n in 1..=IPE {
                let base = ((itt - 1) * IPE + (n - 1)) * NTOT;
                assert_eq!(d.kp2[idx3(n, itt, 1)], base as i32);
                let y = &d.yy2[base..base + NTOT];
                if n % 2 == 1 {
                    let pts = sparse(n);
                    // Endpoints restored exactly, -0.0 included.
                    assert_eq!(y[0].to_bits(), 0x8000_0000);
                    assert_eq!(y[6].to_bits(), pts[1].1.to_bits());
                    assert_eq!(y[99].to_bits(), pts[2].1.to_bits());
                    assert_eq!(y[NTOT - 1].to_bits(), pts[3].1.to_bits());
                    // Interior: left + (k-left)*slope in f32.
                    let slope = (pts[2].1 - pts[1].1) / (100 - 7) as f32;
                    let want = pts[1].1 + (50 - 7) as f32 * slope;
                    assert_eq!(y[49].to_bits(), want.to_bits());
                } else {
                    assert_eq!(y[41], 42.0 * 1.0e-2);
                }
            }
        }
        assert!(d.yy2[91 * IPE * NTOT..].iter().all(|&v| v == 0.0));
        // nx/yx: npp = 2 for elements 3..17 where it/2 is even.
        let it_even = (140..=320).step_by(2).filter(|it| (it / 2) % 2 == 0);
        let blocks = it_even.count() * (IPE - 2);
        assert_eq!(d.nx[..2], [3, 9]);
        assert_eq!(d.yx[..2], [3.0, -140.0]);
        assert_eq!(d.nx[2 * blocks - 1], 9);
        assert_eq!(d.nx[2 * blocks], 0);
        assert_eq!(d.kp3[idx3(4, 1, 1)], 2);
        assert_eq!(d.npp[idx3(4, 2, 1)], 0);
        assert!(d.kp1.iter().all(|&v| v == 0));
        // semesh = 1 - exp(-u) in double, rounded to f32 once.
        let se = (1.0 - flexmesa_math::exp(-f64::from(um[10]))) as f32;
        assert_eq!(d.semesh[10].to_bits(), se.to_bits());
        assert_eq!(d.semesh[NTOT], 0.0);
        // IMESH: the coarse tail of the mesh takes one U point each.
        assert!(d.cnn > 1 && (d.cnn as usize) < NTOT);
        assert_eq!(d.cin[NTOT - 1], d.itot);
        assert_eq!(d.cu[d.itot as usize - 1], um[NTOT - 1]);
        assert!(d.itot as usize <= NU);
        let m = d.msh().unwrap();
        assert_eq!(m.uf.len(), 101);
        assert_eq!(m.dscat, (um[NTOT - 1] - um[0]) * 0.01_f32);
        assert_eq!(m.uf[100], um[0] + 100.0 * m.dscat);
    }

    fn err_of(tweak: impl Fn(&Path)) -> OpMonoError {
        let s = write_synth(tweak);
        op_dload(&s.dir).unwrap_err()
    }

    #[test]
    fn missing_files_give_upstream_ierr_or_stop() {
        let e = err_of(|d| std::fs::remove_file(d.join("m01.index")).unwrap());
        assert!(matches!(e, OpMonoError::Ierr(-1, _)), "{e}");
        // Later index files are opened without iostat (op_load.f:187).
        let e = err_of(|d| std::fs::remove_file(d.join("m26.index")).unwrap());
        assert!(matches!(e, OpMonoError::Stop(_)), "{e}");
        let e = err_of(|d| std::fs::remove_file(d.join("m26.mesh")).unwrap());
        assert!(matches!(e, OpMonoError::Ierr(-1, _)), "{e}");
        let e = err_of(|d| std::fs::remove_file(d.join("m28.320")).unwrap());
        assert!(matches!(e, OpMonoError::Ierr(-1, _)), "{e}");
        let e = err_of(|d| std::fs::remove_file(d.join("a06.200")).unwrap());
        assert!(matches!(e, OpMonoError::Ierr(-1, _)), "{e}");
    }

    #[test]
    fn inconsistent_files_give_upstream_ierr() {
        let e = err_of(|d| {
            std::fs::write(d.join("m01.index"), index_text(2, NTOT)).unwrap();
        });
        assert!(matches!(e, OpMonoError::Ierr(1, _)), "{e}");
        let e = err_of(|d| {
            std::fs::write(d.join("m01.index"), index_text(1, NPTOT + 1))
                .unwrap();
        });
        assert!(matches!(e, OpMonoError::Ierr(2, _)), "{e}");
        let e = err_of(|d| {
            std::fs::write(d.join("m07.index"), index_text(8, NTOT)).unwrap();
        });
        assert!(matches!(e, OpMonoError::Ierr(5, _)), "{e}");
        let e = err_of(|d| {
            std::fs::write(d.join("m07.index"), index_text(7, NTOT / 7))
                .unwrap();
        });
        assert!(matches!(e, OpMonoError::Ierr(7, _)), "{e}");
        let e = err_of(|d| {
            let rec = words(&[Item::R(0.002), Item::I(1), Item::R(0.1)]);
            std::fs::write(d.join("m08.mesh"), encode(&[rec], 1 << 20))
                .unwrap();
        });
        assert!(matches!(e, OpMonoError::Ierr(8, _)), "{e}");
        let e = err_of(|d| {
            let mut recs = vec![heading(8, 200, 0, (14, 14, 4))];
            recs.push(Vec::new());
            std::fs::write(d.join("m08.200"), encode(&recs, 1 << 20)).unwrap();
        });
        assert!(matches!(e, OpMonoError::Ierr(9, _)), "{e}");
    }

    #[test]
    fn malformed_files_stop() {
        // A short record: the heading holds 10 items, not 11.
        let e = err_of(|d| {
            let mut h = heading(1, 140, 0, (12, 16, 2));
            h.truncate(40);
            std::fs::write(d.join("m01.140"), encode(&[h], 1 << 20)).unwrap();
        });
        assert!(
            matches!(e, OpMonoError::Stop(ref m) if m.contains("short record")),
            "{e}"
        );
        // A truncated file.
        let e = err_of(|d| {
            let f = d.join("m02.150");
            let b = std::fs::read(&f).unwrap();
            std::fs::write(&f, &b[..b.len() - 10]).unwrap();
        });
        assert!(matches!(e, OpMonoError::Stop(_)), "{e}");
        // An unparsable index value.
        let e = err_of(|d| {
            let t = index_text(2, NTOT).replace("7.32E-02", "7.32X-02");
            std::fs::write(d.join("m02.index"), t).unwrap();
        });
        assert!(matches!(e, OpMonoError::Stop(_)), "{e}");
        // A cross section pointing past yy2's block is still written
        // (upstream does not check), but a negative one leaves yy2.
        let e = err_of(|d| {
            let mut recs = vec![heading(1, 140, 0, (12, 16, 2))];
            recs.push(words(&[
                Item::I(12),
                Item::R(0.0),
                Item::R(0.0),
                Item::R(0.0),
                Item::I(0),
                Item::I(-1),
            ]));
            recs.push(words(&[Item::I(2)]));
            recs.push(words(&[
                Item::I(-5),
                Item::R(1.0),
                Item::I(3),
                Item::R(2.0),
            ]));
            std::fs::write(d.join("m01.140"), encode(&recs, 1 << 20)).unwrap();
        });
        assert!(matches!(e, OpMonoError::Unset(_)), "{e}");
    }

    #[test]
    fn the_first_load_is_kept_whatever_path_a_later_call_names() {
        let a = write_synth(|_| {});
        let b = write_synth(|d| {
            std::fs::write(d.join("m01.index"), index_text(2, NTOT)).unwrap();
        });
        let slot: Mutex<Option<Arc<Op4Stars>>> = Mutex::new(None);
        // A failed load caches nothing.
        assert!(load_once(&slot, &b.dir, op_dload).is_err());
        assert!(slot.lock().unwrap().is_none());
        let d1 = load_once(&slot, &a.dir, op_dload).unwrap();
        let d2 = load_once(&slot, &b.dir, op_dload).unwrap();
        let d3 = load_once(&slot, Path::new("/nonexistent"), op_dload).unwrap();
        assert!(Arc::ptr_eq(&d1, &d2) && Arc::ptr_eq(&d1, &d3));
        assert_eq!(d3.path, a.dir);
    }
}
