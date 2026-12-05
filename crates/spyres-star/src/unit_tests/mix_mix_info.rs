// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `mix/mix_info.rs`.

use crate::controls::{StarControls, StarJobControls};
use crate::io::report::eval_conv_and_mx_summary;
use crate::mix::mix_info::set_cz_bdy_mass;
use crate::mix::mixing_state::MAX_NUM_MIXING_REGIONS;
use crate::state::model::StarModel;
use spyres_chem::NuclideCatalog;
use spyres_const::{MixingType, M_SUN};

fn make_alternating_conv_model(
    n_regions: usize,
    core_convective: bool,
    top_to_surface: bool,
) -> (StarModel, Vec<(f64, f64)>) {
    // Each convective region uses one convective cell followed by one
    // radiative cell; `set_cz_bdy_mass` walks `k` from `nz - 1` (center)
    // down to `1` (`k = nz-2` down to `1` in `0`-based indexing, matching
    // `do k = nz-1, 2, -1` in `star/private/mix_info.f90:496`).
    let nz = 2 * n_regions + 5;
    let cat = NuclideCatalog::builtin_ref();
    let cid_h1 = cat.get_nuclide_index("h1").expect("h1");
    let cid_he4 = cat.get_nuclide_index("he4").expect("he4");
    let mut model = StarModel::new(
        nz,
        vec![cid_h1, cid_he4],
        StarJobControls::default(),
        StarControls::default(),
    );
    let m_center = 0.25 * M_SUN;
    let xmstar = 2.0 * M_SUN;
    let mstar = m_center + xmstar;
    let dq_val = 1.0 / f64::from(u32::try_from(nz).expect("nz fits u32"));
    model.m_center = m_center;
    model.xmstar = xmstar;
    model.mstar = mstar;
    model.dq = vec![dq_val; nz];
    model.q = (0..nz)
        .map(|k| {
            f64::from(u32::try_from(nz - k).expect("nz - k fits u32")) * dq_val
        })
        .collect();
    model.m = model.q.iter().map(|&q| m_center + q * xmstar).collect();
    model.mixing_type = vec![MixingType::NoMixing; nz];
    model.aux.mixing.cz_bdy_dq = (0..nz)
        .map(|k| {
            0.05 * dq_val
                * f64::from(u32::try_from((k % 3) + 1).expect("fits u32"))
        })
        .collect();

    let mass_at = |m: &StarModel, k: usize| {
        m.m_center + (m.q[k] - m.aux.mixing.cz_bdy_dq[k]) * m.xmstar
    };

    let mut expected = Vec::with_capacity(n_regions);
    let mut k = nz - 1;
    for idx in 0..n_regions {
        if idx == 0 && core_convective {
            model.mixing_type[nz - 1] = MixingType::ConvectiveMixing;
            let k_top = nz - 2;
            model.mixing_type[k_top] = MixingType::NoMixing;
            expected.push((m_center, mass_at(&model, k_top)));
            k = k_top - 1;
        } else {
            if k == nz - 1 {
                k -= 1;
            }
            let k_bot = k;
            model.mixing_type[k_bot] = MixingType::ConvectiveMixing;
            if idx + 1 == n_regions && top_to_surface {
                for mt in &mut model.mixing_type[0..=k_bot] {
                    *mt = MixingType::ConvectiveMixing;
                }
                expected.push((mass_at(&model, k_bot), mstar));
            } else {
                let k_top = k_bot - 1;
                model.mixing_type[k_top] = MixingType::NoMixing;
                expected.push((mass_at(&model, k_bot), mass_at(&model, k_top)));
                k = k_top - 1;
            }
        }
    }
    (model, expected)
}

#[test]
fn test_set_cz_bdy_mass_below_and_at_max_num_mixing_regions() {
    // Source: hand-derived from MESA 26.4.1 `star/private/mix_info.f90:
    // 484-518` and `star_data/public/star_data_def.inc:359`
    // (`max_num_mixing_regions = 100`).
    for &(n_regions, core_conv, to_surf) in &[
        (0_usize, false, false),
        (3, true, true),
        (MAX_NUM_MIXING_REGIONS, false, false),
        (MAX_NUM_MIXING_REGIONS, true, true),
    ] {
        let (mut model, expected) =
            make_alternating_conv_model(n_regions, core_conv, to_surf);
        set_cz_bdy_mass(&mut model);
        assert!(model.aux.mixing.have_new_cz_bdy_info);
        assert_eq!(model.aux.mixing.cz_bot_mass.len(), n_regions);
        assert_eq!(model.aux.mixing.cz_top_mass.len(), n_regions);
        for (i, &(exp_bot, exp_top)) in expected.iter().enumerate() {
            assert_eq!(
                model.aux.mixing.cz_bot_mass[i].to_bits(),
                exp_bot.to_bits(),
                "bot mismatch at region {i} for n_regions={n_regions}"
            );
            assert_eq!(
                model.aux.mixing.cz_top_mass[i].to_bits(),
                exp_top.to_bits(),
                "top mismatch at region {i} for n_regions={n_regions}"
            );
        }
    }
}

#[test]
fn test_set_cz_bdy_mass_caps_at_100_and_overwrites_last_cz_top_mass() {
    // Source: hand-derived from MESA 26.4.1 `star/private/mix_info.f90:
    // 496-516` and `report.f90:463-470`: once `n_conv_regions == 100`,
    // `cz_bot_mass` keeps only the first 100 bottoms, while every later
    // region's top (`:499`) and final `mstar` (`:515`) overwrite entry 99.
    let (mut m_internal, expected_internal) =
        make_alternating_conv_model(102, true, false);
    m_internal.controls.conv_core_gap_dq_limit = 1.0;
    set_cz_bdy_mass(&mut m_internal);
    assert_eq!(m_internal.aux.mixing.cz_bot_mass.len(), 100);
    assert_eq!(m_internal.aux.mixing.cz_top_mass.len(), 100);
    for i in 0..99 {
        assert_eq!(
            m_internal.aux.mixing.cz_bot_mass[i].to_bits(),
            expected_internal[i].0.to_bits()
        );
        assert_eq!(
            m_internal.aux.mixing.cz_top_mass[i].to_bits(),
            expected_internal[i].1.to_bits()
        );
    }
    assert_eq!(
        m_internal.aux.mixing.cz_bot_mass[99].to_bits(),
        expected_internal[99].0.to_bits()
    );
    // Region 102 (index 101) overwrote region 100's and 101's tops.
    assert_ne!(
        m_internal.aux.mixing.cz_top_mass[99].to_bits(),
        expected_internal[99].1.to_bits()
    );
    assert_ne!(
        m_internal.aux.mixing.cz_top_mass[99].to_bits(),
        expected_internal[100].1.to_bits()
    );
    assert_eq!(
        m_internal.aux.mixing.cz_top_mass[99].to_bits(),
        expected_internal[101].1.to_bits()
    );
    let summary = eval_conv_and_mx_summary(&m_internal);
    assert_eq!(
        summary.mass_conv_core.to_bits(),
        (expected_internal[101].1 / M_SUN).to_bits()
    );

    // When region 101 extends to the surface, `:515` sets entry 99 to
    // `model.mstar` while keeping region 100's `cz_bot_mass[99]`.
    let (mut m_surface, expected_surface) =
        make_alternating_conv_model(101, false, true);
    set_cz_bdy_mass(&mut m_surface);
    assert_eq!(m_surface.aux.mixing.cz_bot_mass.len(), 100);
    assert_eq!(m_surface.aux.mixing.cz_top_mass.len(), 100);
    assert_eq!(
        m_surface.aux.mixing.cz_bot_mass[99].to_bits(),
        expected_surface[99].0.to_bits()
    );
    assert_eq!(
        m_surface.aux.mixing.cz_top_mass[99].to_bits(),
        m_surface.mstar.to_bits()
    );
}
