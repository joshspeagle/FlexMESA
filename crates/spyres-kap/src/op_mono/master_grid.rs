// SPDX-License-Identifier: GPL-3.0-or-later
//! Loader for the Mombarg OP monochromatic master grid (`#286`, package P1a).
//!
//! Ports `load_op_master` (`kap/private/op_load_master.f90:33-78`), which
//! `call_load_op_master` (`kap/public/kap_lib.f90:432-440`) calls to fill the
//! process-global arrays `izz`, `ite`, `jne`, `epatom`, `amamu`, `sig` and
//! `eumesh` (`kap/public/kap_lib.f90:31-33`).
//!
//! # File format
//! The grid (`OP_mono_master_grid_MESA_emesh.txt`) has `nel * np = 17 * 1648`
//! records, element `ke` outermost and record `n` inner
//! (`op_load_master.f90:61-65`). Each record is read with
//! `FMT = '(i2,1x,i3,1x,i3,1x,F14.10,1x,F14.10,10000(1x,E12.6E3),10000(1x,E13.6E3))'`
//! (`op_load_master.f90:55`) into `iz_f(ke,n), ite(n), jne(n), epatom(ke,n),
//! amamu_f(ke,n), sig(ke,n,1:10000), eumesh(ke,n,1:10000)`. Every field sits
//! at a fixed column; the `1x` separators are skipped unread, as on input
//! they are upstream. Fields are converted by the `fortran_read` module, which
//! reproduces gfortran's formatted input.
//!
//! # Upstream behaviour reproduced
//! - `ite(n)` and `jne(n)` are overwritten by every element, so the last
//!   element's values are kept (`op_load_master.f90:63`).
//! - `amamu(ke) = amamu_f(ke,1)` and `iz(ke) = iz_f(ke,1)`: only the first
//!   record of each element supplies them (`op_load_master.f90:69-72`).
//!
//! # Where SPYRES errors and upstream does not
//! Upstream opens and reads without `iostat` (`op_load_master.f90:57,63`), so
//! a missing file or an unparsable field aborts the run. gfortran's
//! formatted read pads a record shorter than the format with blanks
//! (`PAD='YES'`, the default for the unit opened at
//! `op_load_master.f90:57`), so its missing fields read as zeros; a longer
//! record has its tail ignored, and data after the last record is never
//! read. Here every one of these is an explicit [`KapError::TableIo`]: each
//! record must be exactly [`RECORD_LEN`] characters, every field must
//! convert, and the file must hold exactly `nel * np` records.
//!
//! # Memory layout
//! Arrays are stored flat in Fortran (column-major) order, keeping upstream's
//! 1-based `(ke, n, m)` indexing through the accessors:
//! `sig(ke, n, m)` lives at `(ke-1) + nel*((n-1) + np*(m-1))`, so the element
//! index is contiguous, as the Mombarg kernels read it
//! (`dot_product(fk, sig(:,i,m))`, `kap/private/op_eval_mombarg.f90:907`).
//! `epatom(ke, n)` lives at `(ke-1) + nel*(n-1)`.
//!
//! # Memory
//! `sig` and `eumesh` take 2.24 GB each; both are always stored, as
//! upstream stores them.
//!
//! # Process-global state
//! [`call_load_op_master`] reproduces upstream's `loaded_op_master` guard
//! (`op_load_master.f90:30,50`): the first successful load is kept for the
//! life of the process and returned to every later call, without looking at
//! the path that call names. A later call naming a different file therefore
//! silently gets the first file's data, exactly as upstream. In a
//! single-star run every call passes the same
//! `s% emesh_data_for_op_mono_path` (`star/private/micro.f90:137`,
//! `star/private/diffusion_procs.f90:1304`).

use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use rayon::prelude::*;

use super::fortran_read::{read_int, read_real};
use crate::types::KapError;

/// Number of elements, `nel` (`op_load_master.f90:47`).
pub const NEL: usize = 17;
/// Number of (temperature, electron density) points, `np`
/// (`op_load_master.f90:47`).
pub const NP: usize = 1648;
/// Number of frequency-mesh points, `nptot` (`op_load_master.f90:47`).
pub const NPTOT: usize = 10000;
/// Characters in one record, newline excluded:
/// `2+1+3+1+3+1+14+1+14 + nptot*(1+12) + nptot*(1+13)`.
pub const RECORD_LEN: usize = record_len(NPTOT);

/// Width and `d` of the edit descriptors in `FMT` (`op_load_master.f90:55`).
const W_IZ: usize = 2;
const W_ITE: usize = 3;
const W_JNE: usize = 3;
const W_EPATOM: usize = 14;
const W_AMAMU: usize = 14;
const D_F14: i64 = 10;
const W_SIG: usize = 12;
const W_EUMESH: usize = 13;
const D_E: i64 = 6;
/// Columns before the first `sig` field's separator.
const HEAD_LEN: usize =
    W_IZ + 1 + W_ITE + 1 + W_JNE + 1 + W_EPATOM + 1 + W_AMAMU;

/// One converted record: (head, sig, eumesh).
type Parsed = (RecordHead, Vec<f64>, Vec<f64>);

/// Records read and converted per parallel batch.
const BATCH_RECORDS: usize = 96;

const fn record_len(nptot: usize) -> usize {
    HEAD_LEN + nptot * (1 + W_SIG) + nptot * (1 + W_EUMESH)
}

/// Grid dimensions; upstream's are `(NEL, NP, NPTOT)`. Tests use smaller ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Dims {
    pub(crate) nel: usize,
    pub(crate) np: usize,
    pub(crate) nptot: usize,
}

pub(crate) const UPSTREAM_DIMS: Dims = Dims {
    nel: NEL,
    np: NP,
    nptot: NPTOT,
};

/// The loaded master grid (`kap_lib.f90:31-33`), Fortran-ordered (module docs).
#[derive(Debug, Clone, PartialEq)]
pub struct MasterGrid {
    path: PathBuf,
    dims: Dims,
    iz: Vec<i32>,
    ite: Vec<i32>,
    jne: Vec<i32>,
    epatom: Vec<f64>,
    amamu: Vec<f64>,
    sig: Vec<f64>,
    eumesh: Vec<f64>,
}

impl MasterGrid {
    /// The file the grid was read from, as resolved at load time.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// `(nel, np, nptot)`.
    #[must_use]
    pub fn dims(&self) -> (usize, usize, usize) {
        (self.dims.nel, self.dims.np, self.dims.nptot)
    }

    /// `iz(1:nel)`: atomic number of each element.
    #[must_use]
    pub fn iz(&self) -> &[i32] {
        &self.iz
    }

    /// `ite(1:np)`: temperature index of each point (last element's record).
    #[must_use]
    pub fn ite(&self) -> &[i32] {
        &self.ite
    }

    /// `jne(1:np)`: electron-density index of each point (last element's
    /// record).
    #[must_use]
    pub fn jne(&self) -> &[i32] {
        &self.jne
    }

    /// `amamu(1:nel)`: atomic mass of each element (amu).
    #[must_use]
    pub fn amamu(&self) -> &[f64] {
        &self.amamu
    }

    /// `epatom(1:nel, 1:np)`, column-major, length `nel*np`.
    #[must_use]
    pub fn epatom_flat(&self) -> &[f64] {
        &self.epatom
    }

    /// `sig(1:nel, 1:np, 1:nptot)`, column-major, length `nel*np*nptot`.
    #[must_use]
    pub fn sig_flat(&self) -> &[f64] {
        &self.sig
    }

    /// `eumesh(1:nel, 1:np, 1:nptot)`, column-major, length `nel*np*nptot`.
    #[must_use]
    pub fn eumesh_flat(&self) -> &[f64] {
        &self.eumesh
    }

    /// `epatom(ke, n)`, 1-based as upstream.
    #[must_use]
    pub fn epatom(&self, ke: usize, n: usize) -> f64 {
        self.epatom[self.index2(ke, n)]
    }

    /// `sig(ke, n, m)`, 1-based as upstream.
    #[must_use]
    pub fn sig(&self, ke: usize, n: usize, m: usize) -> f64 {
        self.sig[self.index3(ke, n, m)]
    }

    /// `eumesh(ke, n, m)`, 1-based as upstream.
    #[must_use]
    pub fn eumesh(&self, ke: usize, n: usize, m: usize) -> f64 {
        self.eumesh[self.index3(ke, n, m)]
    }

    fn index2(&self, ke: usize, n: usize) -> usize {
        let Dims { nel, np, .. } = self.dims;
        assert!(
            (1..=nel).contains(&ke) && (1..=np).contains(&n),
            "master grid index (ke={ke}, n={n}) outside (1:{nel}, 1:{np})"
        );
        (ke - 1) + nel * (n - 1)
    }

    fn index3(&self, ke: usize, n: usize, m: usize) -> usize {
        let Dims { nel, np, nptot } = self.dims;
        assert!(
            (1..=nel).contains(&ke)
                && (1..=np).contains(&n)
                && (1..=nptot).contains(&m),
            "master grid index (ke={ke}, n={n}, m={m}) outside \
             (1:{nel}, 1:{np}, 1:{nptot})"
        );
        (ke - 1) + nel * ((n - 1) + np * (m - 1))
    }
}

/// Fields of one record other than `sig` and `eumesh`.
struct RecordHead {
    iz: i32,
    ite: i32,
    jne: i32,
    epatom: f64,
    amamu: f64,
}

/// Read the master grid at `path` (`load_op_master`,
/// `kap/private/op_load_master.f90:33-78`), without process-global caching.
///
/// Conversion runs on the rayon pool; the result does not depend on the
/// thread count, since every field converts independently.
pub fn load_master_grid(path: &Path) -> Result<MasterGrid, KapError> {
    load_master_grid_dims(path, UPSTREAM_DIMS)
}

pub(crate) fn load_master_grid_dims(
    path: &Path,
    dims: Dims,
) -> Result<MasterGrid, KapError> {
    let file = File::open(path).map_err(|e| {
        KapError::TableIo(format!(
            "cannot open the OP mono master grid {} ({e}) (load_op_master, \
             kap/private/op_load_master.f90:57)",
            path.display()
        ))
    })?;
    let mut grid =
        read_master_grid(BufReader::with_capacity(1 << 22, file), dims)
            .map_err(|e| match e {
                KapError::TableIo(msg) => {
                    KapError::TableIo(format!("{}: {msg}", path.display()))
                }
                other => other,
            })?;
    grid.path = path.to_path_buf();
    Ok(grid)
}

/// Parse a master grid from `reader` (see the module docs for the format).
pub(crate) fn read_master_grid<R: Read>(
    mut reader: BufReader<R>,
    dims: Dims,
) -> Result<MasterGrid, KapError> {
    let Dims { nel, np, nptot } = dims;
    let rec_len = record_len(nptot);
    let n_records = nel * np;
    let slab = nel * np; // values per m in the 3-D arrays

    let mut iz = vec![0_i32; nel];
    let mut ite = vec![0_i32; np];
    let mut jne = vec![0_i32; np];
    let mut epatom = vec![0.0_f64; nel * np];
    let mut amamu = vec![0.0_f64; nel];
    let mut sig = vec![0.0_f64; slab * nptot];
    let mut eumesh = vec![0.0_f64; slab * nptot];

    let mut lines: Vec<Vec<u8>> = Vec::with_capacity(BATCH_RECORDS);
    let mut first = 0_usize; // 0-based record index of lines[0]
    while first < n_records {
        let count = BATCH_RECORDS.min(n_records - first);
        lines.resize_with(count, Vec::new);
        for (j, line) in lines.iter_mut().enumerate() {
            read_record(&mut reader, line, first + j, n_records, rec_len)?;
        }

        // Convert every record of the batch in parallel: (head, sig, eumesh).
        let parsed: Vec<Parsed> = lines
            .par_iter()
            .enumerate()
            .map(|(j, line)| parse_record(line, first + j, nptot))
            .collect::<Result<_, _>>()?;

        // Heads in upstream's order, so later elements overwrite ite/jne.
        for (j, (head, _, _)) in parsed.iter().enumerate() {
            let rec = first + j;
            let (ke0, n0) = (rec / np, rec % np);
            if n0 == 0 {
                iz[ke0] = head.iz;
                amamu[ke0] = head.amamu;
            }
            ite[n0] = head.ite;
            jne[n0] = head.jne;
            epatom[ke0 + nel * n0] = head.epatom;
        }

        // Scatter into Fortran order, in parallel over m-slabs.
        let scatter = |dst: &mut [f64], pick: fn(&Parsed) -> &Vec<f64>| {
            dst.par_chunks_mut(slab).enumerate().for_each(|(m0, out)| {
                for (j, p) in parsed.iter().enumerate() {
                    let rec = first + j;
                    let (ke0, n0) = (rec / np, rec % np);
                    out[ke0 + nel * n0] = pick(p)[m0];
                }
            });
        };
        scatter(&mut sig, |p| &p.1);
        scatter(&mut eumesh, |p| &p.2);
        first += count;
    }

    // Nothing may follow the last record.
    let mut extra = [0_u8; 1];
    let n_extra = reader.read(&mut extra).map_err(|e| {
        KapError::TableIo(format!("read error after record {n_records}: {e}"))
    })?;
    if n_extra != 0 {
        return Err(KapError::TableIo(format!(
            "data after record {n_records}; the master grid holds exactly \
             nel*np = {nel}*{np} records (op_load_master.f90:61-65)"
        )));
    }

    Ok(MasterGrid {
        path: PathBuf::new(),
        dims,
        iz,
        ite,
        jne,
        epatom,
        amamu,
        sig,
        eumesh,
    })
}

/// Read record `rec` (0-based) into `line`, without its newline, and check
/// its length. The last record may lack a newline.
fn read_record<R: Read>(
    reader: &mut BufReader<R>,
    line: &mut Vec<u8>,
    rec: usize,
    n_records: usize,
    rec_len: usize,
) -> Result<(), KapError> {
    line.clear();
    let n = reader.read_until(b'\n', line).map_err(|e| {
        KapError::TableIo(format!("read error in record {}: {e}", rec + 1))
    })?;
    if n == 0 {
        return Err(KapError::TableIo(format!(
            "end of file after {rec} records; expected {n_records} \
             (op_load_master.f90:61-65)"
        )));
    }
    if line.last() == Some(&b'\n') {
        line.pop();
    }
    if line.len() != rec_len {
        return Err(KapError::TableIo(format!(
            "record {} has {} characters; the format \
             (op_load_master.f90:55) needs exactly {rec_len}",
            rec + 1,
            line.len()
        )));
    }
    Ok(())
}

/// Convert one record (0-based index `rec`) of exactly `record_len(nptot)`
/// bytes.
fn parse_record(
    line: &[u8],
    rec: usize,
    nptot: usize,
) -> Result<Parsed, KapError> {
    let err = |what: &str, col: usize, w: usize, msg: &str| {
        let text = String::from_utf8_lossy(&line[col..col + w]);
        KapError::TableIo(format!(
            "record {}, {what} (columns {}-{}, {text:?}): {msg} \
             (op_load_master.f90:63)",
            rec + 1,
            col + 1,
            col + w
        ))
    };
    let int_at = |what: &str, col: usize, w: usize| {
        read_int(&line[col..col + w]).map_err(|m| err(what, col, w, m))
    };
    let real_at = |what: &str, col: usize, w: usize, d: i64| {
        read_real(&line[col..col + w], d).map_err(|m| err(what, col, w, m))
    };

    let mut col = 0;
    let iz = int_at("iz", col, W_IZ)?;
    col += W_IZ + 1;
    let ite = int_at("ite", col, W_ITE)?;
    col += W_ITE + 1;
    let jne = int_at("jne", col, W_JNE)?;
    col += W_JNE + 1;
    let epatom = real_at("epatom", col, W_EPATOM, D_F14)?;
    col += W_EPATOM + 1;
    let amamu = real_at("amamu", col, W_AMAMU, D_F14)?;
    col += W_AMAMU;
    debug_assert_eq!(col, HEAD_LEN);

    let mut sig = Vec::with_capacity(nptot);
    for _ in 0..nptot {
        col += 1;
        sig.push(real_at("sig", col, W_SIG, D_E)?);
        col += W_SIG;
    }
    let mut eumesh = Vec::with_capacity(nptot);
    for _ in 0..nptot {
        col += 1;
        eumesh.push(real_at("eumesh", col, W_EUMESH, D_E)?);
        col += W_EUMESH;
    }
    Ok((
        RecordHead {
            iz,
            ite,
            jne,
            epatom,
            amamu,
        },
        sig,
        eumesh,
    ))
}

/// Process-global grid, `kap_lib.f90:31-33` plus `loaded_op_master`
/// (`op_load_master.f90:30`).
static LOADED: Mutex<Option<Arc<MasterGrid>>> = Mutex::new(None);

/// `call_load_op_master` (`kap/public/kap_lib.f90:432-440`): load the master
/// grid once per process and return it (module docs, "Process-global state").
///
/// The first call reads the file; it holds a lock while doing so, so
/// concurrent callers wait and then share the result. A failed load leaves
/// nothing cached, so a later call tries again (upstream aborts instead).
pub fn call_load_op_master(path: &Path) -> Result<Arc<MasterGrid>, KapError> {
    load_once(&LOADED, path, load_master_grid)
}

/// The grid loaded by [`call_load_op_master`], if any.
#[must_use]
pub fn loaded_master_grid() -> Option<Arc<MasterGrid>> {
    LOADED
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .clone()
}

/// Load-once guard shared by the OP mono loaders: `loaded_op_master`
/// (`op_load_master.f90:30,50`) here, `have_loaded_op` (`op_load.f:29,82,86`)
/// for the OP4STARS data. The first successful load fills `slot`; a failure
/// leaves it empty.
pub(crate) fn load_once<T, E>(
    slot: &Mutex<Option<Arc<T>>>,
    path: &Path,
    load: impl FnOnce(&Path) -> Result<T, E>,
) -> Result<Arc<T>, E> {
    let mut guard = slot.lock().unwrap_or_else(PoisonError::into_inner);
    // `if (loaded_op_master) return` (op_load_master.f90:50, guard declared
    // at :30), and `if (have_loaded_op) return` (op_load.f:82, re-checked
    // inside the critical section at :86): once data are loaded, every later
    // call gets them back without its path being looked at, so a different
    // path silently keeps the first data, as upstream (deferred enhancement
    // #913).
    if let Some(grid) = guard.as_ref() {
        return Ok(Arc::clone(grid));
    }
    let grid = Arc::new(load(path)?);
    *guard = Some(Arc::clone(&grid));
    Ok(grid)
}

#[cfg(test)]
#[path = "../unit_tests/inline/op_mono_master_grid.rs"]
mod tests;
