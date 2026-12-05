// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `mesh/mass_utils.rs`.

use crate::mesh::mass_utils::*;
use spyres_math::Quad;
use spyres_num::AccurateReal;

fn overlap_sum(
    ci: &CompressedIntersect,
    nz: usize,
    col: usize,
    cell: i32,
) -> Quad {
    let mut acc = AccurateReal::ZERO;
    for i in 1..=2 * nz {
        if ci.ranges[i][col] == cell {
            acc = acc + ci.mesh_intersects[i];
        }
    }
    acc.value()
}

/// The overlap recorded for the pair `(j, k)`, or zero.
fn pair(ci: &CompressedIntersect, nz: usize, j: i32, k: i32) -> Quad {
    (1..=2 * nz)
        .filter(|&i| ci.ranges[i] == [j, k])
        .map(|i| ci.mesh_intersects[i])
        .fold(Quad::ZERO, |a, b| a + b)
}

/// The part of old cell `k` recorded as leaving the star (`j == 0`).
fn lost_from(ci: &CompressedIntersect, nz: usize, k: i32) -> Quad {
    pair(ci, nz, 0, k)
}

#[test]
fn test_reconstruct_and_difference_agree() {
    let dm1 = one_based(&[3.0, 2.0, 1.5, 0.5]);
    let dm2 = one_based(&[2.5, 2.5, 1.0, 1.0]);
    let nz = 4;
    assert_eq!(reconstruct_m(&dm1, nz, 1), Quad::from(7.0));
    assert_eq!(reconstruct_m(&dm1, nz, 3), Quad::from(2.0));
    assert_eq!(reconstruct_xm(&dm1, 2), Quad::from(5.0));
    for j in 1..=nz + 1 {
        for k in 1..=nz + 1 {
            let want = reconstruct_m(&dm1, nz, j) - reconstruct_m(&dm2, nz, k);
            assert_eq!(accurate_mass_difference(&dm1, &dm2, j, k, nz), want);
        }
    }
}

#[test]
fn test_identical_meshes_overlap_cell_by_cell() {
    let dm = one_based(&[4.0, 3.0, 2.0, 1.0]);
    let nz = 4;
    let ci = make_compressed_intersect(&dm, &dm, nz);
    for cell in 1..=4_i32 {
        let c = usize::try_from(cell).unwrap();
        assert_eq!(overlap_sum(&ci, nz, 0, cell), dm[c]);
        assert_eq!(overlap_sum(&ci, nz, 1, cell), dm[c]);
    }
    // Cell j of one mesh only overlaps cell j of the other.
    for i in 1..=2 * nz {
        let [j, k] = ci.ranges[i];
        if j > 0 && k > 0 && j != k {
            assert_eq!(ci.mesh_intersects[i], Quad::ZERO);
        }
    }
}

#[test]
fn test_overlaps_for_mass_loss() {
    // The new mesh (1) has lost 1.25 from the old (2), all of it from
    // old cell 1.
    let dm1 = one_based(&[1.0, 1.5, 1.5, 1.0]);
    let dm2 = one_based(&[2.0, 1.75, 1.5, 1.0]);
    let nz = 4;
    let ci = make_compressed_intersect(&dm1, &dm2, nz);
    assert!(ci.ranges[1..].iter().all(|r| r[0] >= 0 && r[1] >= 0));
    for cell in 1..=4_i32 {
        let c = usize::try_from(cell).unwrap();
        // Every new cell is made of old material; every old cell is
        // either in a new cell or lost (j = 0).
        assert_eq!(overlap_sum(&ci, nz, 0, cell), dm1[c]);
        let kept = overlap_sum(&ci, nz, 1, cell);
        let want = if cell == 1 { Quad::from(0.75) } else { dm2[c] };
        assert_eq!(kept - lost_from(&ci, nz, cell), want);
    }
    assert_eq!(overlap_sum(&ci, nz, 0, 0), Quad::from(1.25));
    // New cell 1 holds 0.75 of old cell 1 and 0.25 of old cell 2.
    assert_eq!(pair(&ci, nz, 1, 1), Quad::from(0.75));
    assert_eq!(pair(&ci, nz, 1, 2), Quad::from(0.25));
}

#[test]
fn test_overlaps_for_accretion_spanning_more_than_one_new_cell() {
    // The new mesh (1) has 1.25 more than the old (2): new cell 1 and a
    // quarter of new cell 2 are new material (k = 0).
    let dm1 = one_based(&[1.0, 1.0, 1.5, 1.0]);
    let dm2 = one_based(&[0.25, 0.5, 1.5, 1.0]);
    let nz = 4;
    let ci = make_compressed_intersect(&dm1, &dm2, nz);
    assert!(ci.ranges[1..].iter().all(|r| r[0] >= 0 && r[1] >= 0));
    for cell in 1..=4_i32 {
        let c = usize::try_from(cell).unwrap();
        assert_eq!(overlap_sum(&ci, nz, 0, cell), dm1[c]);
        assert_eq!(overlap_sum(&ci, nz, 1, cell), dm2[c]);
    }
    assert_eq!(pair(&ci, nz, 1, 0), Quad::from(1.0));
    assert_eq!(pair(&ci, nz, 2, 0), Quad::from(0.25));
    assert_eq!(overlap_sum(&ci, nz, 1, 0), Quad::from(1.25));
}

#[test]
fn test_accretion_inside_the_outermost_new_cell_is_not_recorded() {
    // When the walk ends with `j == 1`, upstream writes the `(0, k)`
    // entries (`mass_utils.f90:335-348`), so the 1.25 of new material in
    // new cell 1 gets no `(1, 0)` entry. The pass fractions do not need
    // it; `integrate_conserved`, which upstream never calls, would.
    let dm1 = one_based(&[2.0, 1.75, 1.5, 1.0]);
    let dm2 = one_based(&[1.0, 1.5, 1.5, 1.0]);
    let nz = 4;
    let ci = make_compressed_intersect(&dm1, &dm2, nz);
    assert_eq!(overlap_sum(&ci, nz, 0, 1), Quad::from(0.75));
    assert_eq!(overlap_sum(&ci, nz, 1, 0), Quad::ZERO);
    for cell in 2..=4_i32 {
        let c = usize::try_from(cell).unwrap();
        assert_eq!(overlap_sum(&ci, nz, 0, cell), dm1[c]);
    }
}

#[test]
fn test_integrate_conserved_on_equal_meshes_mass_loss_and_accretion() {
    let nz = 4;
    let vals_old: Vec<Vec<f64>> =
        vec![vec![0.0], vec![8.0], vec![4.0], vec![2.0], vec![1.0]];
    let outside = [16.0];

    let dm = one_based(&[1.0, 1.5, 1.5, 1.0]);
    let same = integrate_conserved(&vals_old, &outside, &dm, &dm, nz, 1);
    for k in 1..=nz {
        assert_eq!(same[k][0].to_bits(), vals_old[k][0].to_bits());
    }

    // Mass loss: new cell 1 is 0.75 of old cell 1 and 0.25 of old cell 2.
    let dm_new = one_based(&[1.0, 1.5, 1.5, 1.0]);
    let dm_old = one_based(&[2.0, 1.75, 1.5, 1.0]);
    let lost =
        integrate_conserved(&vals_old, &outside, &dm_new, &dm_old, nz, 1);
    assert_eq!(lost[1][0], 0.75 * 8.0 + 0.25 * 4.0);
    assert_eq!(lost[2][0], 4.0);
    assert_eq!(lost[4][0], 1.0);

    // Accretion over more than one new cell: new cell 1 is all outside
    // material; new cell 2 is 0.25 outside, 0.25 old cell 1, 0.5 old 2.
    let dm_new = one_based(&[1.0, 1.0, 1.5, 1.0]);
    let dm_old = one_based(&[0.25, 0.5, 1.5, 1.0]);
    let gained =
        integrate_conserved(&vals_old, &outside, &dm_new, &dm_old, nz, 1);
    assert_eq!(gained[1][0], 16.0);
    assert_eq!(gained[2][0], 0.25 * 16.0 + 0.25 * 8.0 + 0.5 * 4.0);
    assert_eq!(gained[3][0], 2.0);
}

#[test]
fn test_pass_fractions_for_mass_loss() {
    let nz = 4;
    let dm_new = one_based(&[1.0, 1.5, 1.5, 1.0]);
    let dm_old = one_based(&[2.0, 1.75, 1.5, 1.0]);
    let ci = make_compressed_intersect(&dm_new, &dm_old, nz);
    // delta_m is negative for mass loss.
    let p = prepare_pass_fraction(
        nz,
        Quad::from(-1.25),
        &dm_new,
        &ci.mesh_intersects,
        &ci.ranges,
    );
    let f = |i: i32, j: usize| compute_pass_fraction(i, j, &p).to_f64();
    // All of the lost mass (j = 0) came through old cell 1 and none
    // through cell 2.
    assert_eq!((f(1, 0), f(2, 0)), (1.0, 0.0));
    // New cell 1: all of it passes through cell 1, and the quarter that
    // came from old cell 2 passes through cell 2.
    assert_eq!((f(1, 1), f(2, 1), f(3, 1)), (1.0, 0.25, 0.0));
    // Deeper cells did not move.
    for j in 2..=nz {
        for i in 1..=4_i32 {
            let want = if usize::try_from(i).unwrap() == j {
                1.0
            } else {
                0.0
            };
            assert_eq!(f(i, j), want, "pf({i},{j})");
        }
    }
    let (j_min, j_max) = find_j_ranges(
        nz,
        &ci.ranges,
        &one_based(&[-1.25, -0.25, 0.0, 0.0, 0.0]),
    );
    // Cell 1 feeds the lost mass (j = 0) and new cell 1; cell 2 feeds
    // new cells 1 and 2.
    assert_eq!((j_min[1], j_max[1]), (0, 1));
    assert_eq!((j_min[2], j_max[2]), (1, 2));
}
