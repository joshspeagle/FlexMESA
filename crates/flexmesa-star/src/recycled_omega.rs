// SPDX-License-Identifier: GPL-3.0-or-later
//! The `omega` storage that upstream's remesh recycles (`DECISIONS #83`, deferred
//! issue #796).
//!
//! `remesh` sets `s% nz = nz_new` and then swaps the star's arrays with
//! those held in `other_star_info`: `prv = s` keeps the current pointers and
//! `resize_star_info_arrays(s, c)` hands the star the arrays `prv` held
//! before (`star/private/adjust_mesh.f90:302-319`). The two storages
//! alternate. Each keeps its contents up to its allocated capacity, so after
//! a swap the faces past the current `nz` still hold what an earlier, larger
//! mesh left there. `adjust1_omega` reads `s% omega(k)` in the tidal `i_rot`
//! blend before it sets it (`star/private/mesh_adjust.f90:2101-2103`,
//! `star/private/hydro_rotation.f90:317-336`).
//!
//! Capacity follows `star_info_arrays` (`star/private/alloc.f90:486-497`):
//! a storage is allocated with `max(prev_mesh_nz, nz) + nz_alloc_extra`
//! faces, and on a swap it is kept when that `max` fits in it
//! (`alloc.f90:1448-1456`) and replaced by a fresh allocation otherwise
//! (`:1457-1460`). The first remesh of a star allocates the second storage
//! fresh (`c` is null, `alloc.f90:492-497`). `fill_arrays_with_NaNs` and
//! `zero_when_allocate` are off (`star/defaults/controls.defaults:11574,
//! 11584`), so a fresh allocation holds uninitialised memory. Every write to
//! a storage is a prefix `omega(1:nz)`, so the faces ever written are the
//! prefix up to the largest `nz` it has held.

/// `nz_alloc_extra` (`star_data/public/star_data_def.inc:6`).
pub const NZ_ALLOC_EXTRA: usize = 200;

/// One of the two alternating `omega` storages, as allocated: `capacity`
/// faces, of which the prefix `0..written` has been written at some point.
#[derive(Debug, Clone, PartialEq)]
pub struct OmegaStorage {
    data: Vec<f64>,
    written: usize,
}

impl OmegaStorage {
    /// A fresh allocation of `capacity` faces, none written.
    #[must_use]
    pub fn fresh(capacity: usize) -> Self {
        Self {
            data: vec![f64::NAN; capacity],
            written: 0,
        }
    }

    /// A storage whose faces all hold `values` (capacity `values.len()`).
    #[must_use]
    pub fn from_values(values: Vec<f64>) -> Self {
        let written = values.len();
        Self {
            data: values,
            written,
        }
    }

    /// A storage of `capacity` faces whose prefix holds `values` and whose
    /// tail was never written.
    #[must_use]
    pub fn with_prefix(capacity: usize, values: &[f64]) -> Self {
        let mut st = Self::fresh(capacity.max(values.len()));
        st.write_prefix(values);
        st
    }

    /// Allocated faces (`size(ptr)`).
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.data.len()
    }

    /// Faces `0..written` have been written at some point.
    #[must_use]
    pub fn written(&self) -> usize {
        self.written
    }

    /// The value face `k` holds, or `None` if it has never been written.
    #[must_use]
    pub fn get(&self, k: usize) -> Option<f64> {
        (k < self.written).then(|| self.data[k])
    }

    /// Writes `omega(1:nz)` into the storage. A storage too small for it
    /// (`nz` grown without a swap) is reallocated keeping its contents, as
    /// `do_reallocate` does (`star/private/alloc.f90:1771-1785`).
    fn write_prefix(&mut self, omega: &[f64]) {
        if omega.len() > self.data.len() {
            self.data.resize(omega.len() + NZ_ALLOC_EXTRA, f64::NAN);
        }
        self.data[..omega.len()].copy_from_slice(omega);
        self.written = self.written.max(omega.len());
    }
}

/// How the storage a remesh hands the star was obtained.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IncomingOmegaStorage {
    /// `other_star_info` was not allocated yet: a fresh allocation
    /// (`star/private/alloc.f90:492-497`).
    FirstAllocation,
    /// The recycled storage was too small and was reallocated
    /// (`star/private/alloc.f90:1457-1460`).
    Reallocated,
    /// The recycled storage, with its contents (`alloc.f90:1453-1456`).
    Reused,
}

/// Both `omega` storages of a star.
#[derive(Debug, Clone, Default)]
pub struct RecycledOmegaStorage {
    /// The star's own `s% omega` storage. `None` until the first remesh,
    /// when it is taken to be the one the model load allocated, with
    /// `nz + nz_alloc_extra` faces (`alloc.f90:486-489`).
    active: Option<OmegaStorage>,
    /// The storage `other_star_info` holds, `None` before the first remesh.
    spare: Option<OmegaStorage>,
}

impl RecycledOmegaStorage {
    /// The star's own storage, if modelled yet.
    #[must_use]
    pub fn active(&self) -> Option<&OmegaStorage> {
        self.active.as_ref()
    }

    /// The storage `other_star_info` holds.
    #[must_use]
    pub fn spare(&self) -> Option<&OmegaStorage> {
        self.spare.as_ref()
    }

    /// Sets the storage `other_star_info` holds.
    pub fn set_spare(&mut self, spare: Option<OmegaStorage>) {
        self.spare = spare;
    }

    /// The swap of `remesh` (`star/private/adjust_mesh.f90:302-319`) for a
    /// star whose `omega(1:nz_old)` is `omega_old`, remeshed to `nz_new`
    /// faces. `prev_mesh_nz` is `nz_old` (`star/private/evolve.f90:1869`).
    pub fn swap_for_remesh(
        &mut self,
        omega_old: &[f64],
        nz_new: usize,
    ) -> IncomingOmegaStorage {
        let nz_old = omega_old.len();
        let mut active = self
            .active
            .take()
            .unwrap_or_else(|| OmegaStorage::fresh(nz_old + NZ_ALLOC_EXTRA));
        active.write_prefix(omega_old);
        // `nz = max(s% prev_mesh_nz, s% nz)` (`alloc.f90:488`).
        let need = nz_old.max(nz_new);
        let (incoming, kind) = match self.spare.take() {
            None => (
                OmegaStorage::fresh(need + NZ_ALLOC_EXTRA),
                IncomingOmegaStorage::FirstAllocation,
            ),
            Some(spare) if need <= spare.capacity() => {
                (spare, IncomingOmegaStorage::Reused)
            }
            Some(_) => (
                OmegaStorage::fresh(need + NZ_ALLOC_EXTRA),
                IncomingOmegaStorage::Reallocated,
            ),
        };
        self.spare = Some(active);
        self.active = Some(incoming);
        kind
    }

    /// What `s% omega(k)` holds in the star's storage, `None` if never
    /// written.
    #[must_use]
    pub fn read(&self, k: usize) -> Option<f64> {
        self.active.as_ref().and_then(|a| a.get(k))
    }

    /// Writes the star's current `omega(1:nz)` into its own storage, as the
    /// star has done by the time a split/merge remesh reads it
    /// (`star/private/adjust_mesh_split_merge.f90:165-173`). Growth past the
    /// capacity keeps the contents, as `do_reallocate` does
    /// (`star/private/alloc.f90:1771-1785`).
    pub fn sync_active(&mut self, omega: &[f64]) {
        self.active
            .get_or_insert_with(|| {
                OmegaStorage::fresh(omega.len() + NZ_ALLOC_EXTRA)
            })
            .write_prefix(omega);
    }

    /// `load_zams_model` inside `do_relax_to_star_cut`
    /// (`star/private/remove_shells.f90:1306`) allocates new arrays for
    /// the star (`allocate_star_info_arrays`, `alloc.f90:414-420`) with
    /// `max(prev_mesh_nz, nz) + nz_alloc_extra` faces, holding uninitialised
    /// memory (`prev_mesh_nz` is set to `0` just before, `:1301`), and leaves `other_star_info` alone (it is nullified only when
    /// the star is created, `star/private/init.f90:265`).
    pub fn mark_fresh_load(&mut self, prev_mesh_nz: usize, nz: usize) {
        self.active =
            Some(OmegaStorage::fresh(prev_mesh_nz.max(nz) + NZ_ALLOC_EXTRA));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seq(n: usize, base: f64) -> Vec<f64> {
        (0..n)
            .map(|k| base + f64::from(u32::try_from(k).expect("k")))
            .collect()
    }

    /// Two alternating storages through a shrink and a growth of the mesh:
    /// a face past the last mesh the incoming storage held reads what an
    /// earlier, larger mesh in that same storage left.
    #[test]
    fn test_alternating_storages_keep_stale_tails_across_shrink_then_growth()
    {
        let mut st = RecycledOmegaStorage::default();
        let a = seq(10, 100.0);
        let b = seq(8, 200.0);
        let c = seq(6, 300.0);
        let d = seq(9, 400.0);

        // Remesh 1, 10 -> 8: the load storage S keeps `a`; the star gets a
        // fresh storage F of max(10, 8) + 200 faces.
        assert_eq!(
            st.swap_for_remesh(&a, 8),
            IncomingOmegaStorage::FirstAllocation
        );
        assert_eq!(st.active().map(OmegaStorage::capacity), Some(210));
        assert_eq!(st.read(0), None);
        // Remesh 2, 8 -> 6: F keeps `b`; the star gets S back with `a`.
        assert_eq!(st.swap_for_remesh(&b, 6), IncomingOmegaStorage::Reused);
        assert_eq!(st.read(7), Some(a[7]));
        assert_eq!(st.read(9), Some(a[9]));
        assert_eq!(st.read(10), None);
        // Remesh 3, 6 -> 9: S keeps `c` over `a`; the star gets F with `b`.
        assert_eq!(st.swap_for_remesh(&c, 9), IncomingOmegaStorage::Reused);
        assert_eq!(st.read(7), Some(b[7]));
        assert_eq!(st.read(8), None, "F never held more than 8 faces");
        // Remesh 4, 9 -> 12: F keeps `d`; the star gets S, holding `c` up
        // to face 6 and the stale tail of `a` beyond.
        assert_eq!(st.swap_for_remesh(&d, 12), IncomingOmegaStorage::Reused);
        assert_eq!(st.read(5), Some(c[5]));
        assert_eq!(st.read(6), Some(a[6]));
        assert_eq!(st.read(9), Some(a[9]));
        assert_eq!(st.read(10), None);
        assert_eq!(st.spare().map(OmegaStorage::written), Some(9));
    }

    /// A split/merge remesh reads the star's own storage: past the starting
    /// mesh, faces an earlier, larger mesh wrote keep their values, as
    /// `do_reallocate` keeps the contents (`star/private/alloc.f90:1771-1785`);
    /// faces never written are `None`.
    #[test]
    fn test_split_merge_reads_star_storage_tail_written_by_larger_mesh() {
        let mut st = RecycledOmegaStorage::default();
        let big = seq(10, 10.0);
        st.sync_active(&big);
        let small = seq(6, 20.0);
        st.sync_active(&small);
        assert_eq!(st.read(5), Some(small[5]));
        assert_eq!(st.read(8), Some(big[8]));
        assert_eq!(st.read(10), None);
        // Growth past the capacity keeps the contents.
        let huge = seq(250, 30.0);
        st.sync_active(&huge);
        assert_eq!(st.active().map(OmegaStorage::capacity), Some(450));
        assert_eq!(st.read(249), Some(huge[249]));
        assert_eq!(st.read(250), None);
    }

    /// A remesh to more faces than the recycled storage holds reallocates
    /// it (`star/private/alloc.f90:1457-1460`): nothing in it is written.
    #[test]
    fn test_growth_past_capacity_reallocates_fresh_storage() {
        let mut st = RecycledOmegaStorage::default();
        st.set_spare(Some(OmegaStorage::from_values(seq(5, 1.0))));
        assert_eq!(
            st.swap_for_remesh(&seq(4, 9.0), 6),
            IncomingOmegaStorage::Reallocated
        );
        assert_eq!(st.active().map(OmegaStorage::capacity), Some(206));
        assert_eq!(st.read(0), None);
    }

    /// After the cut's `load_zams_model` the star's storage is fresh and the
    /// recycled one is kept; the storage the load allocated becomes the
    /// recycled one at the next remesh, written only up to the loaded `nz`.
    #[test]
    fn test_fresh_load_marks_star_storage_uninitialised_and_keeps_spare() {
        let mut st = RecycledOmegaStorage::default();
        let pre = seq(12, 50.0);
        st.set_spare(Some(OmegaStorage::from_values(pre.clone())));
        // `prev_mesh_nz = 0` before the load (`remove_shells.f90:1301`).
        st.mark_fresh_load(0, 7);
        assert_eq!(st.active().map(OmegaStorage::written), Some(0));
        assert_eq!(st.active().map(OmegaStorage::capacity), Some(207));
        let loaded = seq(7, 70.0);
        assert_eq!(
            st.swap_for_remesh(&loaded, 8),
            IncomingOmegaStorage::Reused
        );
        assert_eq!(st.read(10), Some(pre[10]));
        let next = seq(8, 80.0);
        assert_eq!(st.swap_for_remesh(&next, 9), IncomingOmegaStorage::Reused);
        assert_eq!(st.read(6), Some(loaded[6]));
        assert_eq!(st.read(7), None, "the load storage's tail is uninitialised");
    }
}
