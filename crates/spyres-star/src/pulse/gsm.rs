// SPDX-License-Identifier: GPL-3.0-or-later
//! `GSM` (GYRE Stellar Model, `star/private/pulse_gsm.f90`) exporter.

#![allow(missing_docs)]

use std::fmt::Write as _;

use super::exporters::gyre_err;
use crate::controls::StarError;
use crate::pulse::gyre_data::{
    eval_center, eval_face, get_gyre_data, set_segment_indices, GyreDataInput,
};
use crate::state::model::StarModel;

/// Structured representation of a `GSM` (GYRE Stellar Model, `pulse_gsm.f90`)
/// dataset (`version = 110` or `120`, center-to-surface ordering).
#[derive(Debug, Clone, PartialEq)]
pub struct GsmData {
    /// Number of radial points `n`.
    pub n: usize,
    /// Total stellar mass $M_*$ ($\mathrm{g}$).
    pub m_star: f64,
    /// Photospheric radius $R_*$ ($\mathrm{cm}$).
    pub r_star: f64,
    /// Surface luminosity $L_*$ ($\mathrm{erg\,s^{-1}}$).
    pub l_star: f64,
    /// GYRE schema version (`110` or `120`).
    pub version: usize,
    /// Named 1D column datasets (`18` for v110, `19` for v120), each length `n`.
    pub datasets: Vec<(&'static str, Vec<f64>)>,
}

fn eval_eps_grav_column(
    model: &StarModel,
    gyre_in: &GyreDataInput<'_>,
    add_center_point: bool,
    keep_surface_point: bool,
) -> Result<Vec<f64>, StarError> {
    let nz = model.nz;
    let eps_grav: Vec<f64> =
        model.eps_grav_ad.iter().take(nz).map(|a| a.val).collect();
    if eps_grav.len() < nz {
        return Err(StarError::InvalidInput(String::from(
            "eps_grav_ad shorter than nz for GSM schema 120",
        )));
    }
    let (k_a, k_b) =
        set_segment_indices(gyre_in, add_center_point).map_err(gyre_err)?;
    let n_sg = k_a.len();
    let mut col = Vec::with_capacity(nz + n_sg);
    let mut sg = 0_usize;
    for k in 1..=nz {
        if k == 1 && !keep_surface_point {
            continue;
        }
        let val = eval_face(gyre_in.dq, &eps_grav, k, k_a[sg], k_b[sg])
            .map_err(gyre_err)?;
        col.push(val);
        if k == k_b[sg] + 1 {
            sg += 1;
            let val2 = eval_face(gyre_in.dq, &eps_grav, k, k_a[sg], k_b[sg])
                .map_err(gyre_err)?;
            col.push(val2);
        }
    }
    if add_center_point {
        let val_c =
            eval_center(gyre_in.rmid, &eps_grav, k_a[n_sg - 1], k_b[n_sg - 1])
                .map_err(gyre_err)?;
        col.push(val_c);
    }
    col.reverse();
    Ok(col)
}

/// Builds the [`GsmData`] column structure for `model` matching
/// `pulse.f90:128-129` (`get_gyre_data`) and `pulse_gsm.f90:51-118`
/// (`schema` `110` or `120`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] for schemas other than `110`/`120`,
/// missing Brunt-Vaisala frequencies, short model arrays, or unported
/// `add_atmosphere` / capped double points.
pub fn try_export_gsm_data(
    model: &StarModel,
    add_center_point: bool,
    keep_surface_point: bool,
    add_atmosphere: bool,
    schema: i32,
) -> Result<GsmData, StarError> {
    if schema != 110 && schema != 120 {
        return Err(StarError::InvalidInput(format!(
            "invalid gyre_data_schema {schema} for GSM (expected 110 or 120)"
        )));
    }
    let mut gyre_in = GyreDataInput::from_model(model).map_err(gyre_err)?;
    gyre_in.gyre_data_schema = 110;
    let (global_data, point_data) = get_gyre_data(
        &gyre_in,
        add_center_point,
        keep_surface_point,
        add_atmosphere,
    )
    .map_err(gyre_err)?;
    let n = point_data.len();
    let version = if schema == 110 { 110_usize } else { 120_usize };
    let take_col = |idx: usize| -> Vec<f64> {
        point_data.iter().map(|r| r[idx]).collect()
    };

    let mut datasets: Vec<(&'static str, Vec<f64>)> = vec![
        ("r", take_col(0)),
        ("M_r", take_col(1)),
        ("L_r", take_col(2)),
        ("P", take_col(3)),
        ("T", take_col(4)),
        ("rho", take_col(5)),
        ("nabla", take_col(6)),
        ("N2", take_col(7)),
        ("Gamma_1", take_col(8)),
        ("nabla_ad", take_col(9)),
        ("delta", take_col(10)),
        ("kap", take_col(11)),
        ("kap_kap_T", take_col(12)),
        ("kap_kap_rho", take_col(13)),
        ("eps", take_col(14)),
        ("eps_eps_T", take_col(15)),
        ("eps_eps_rho", take_col(16)),
    ];
    if version == 120 {
        let eps_grav_col = eval_eps_grav_column(
            model,
            &gyre_in,
            add_center_point,
            keep_surface_point,
        )?;
        datasets.push(("eps_grav", eps_grav_col));
    }
    datasets.push(("Omega_rot", take_col(17)));

    Ok(GsmData {
        n,
        m_star: global_data[0],
        r_star: global_data[1],
        l_star: global_data[2],
        version,
        datasets,
    })
}

/// Builds the [`GsmData`] column structure for `model` (`pulse_gsm.f90`)
/// using `keep_surface_point = true`.
#[must_use]
pub fn export_gsm_data(
    model: &StarModel,
    add_center_point: bool,
    schema: usize,
) -> GsmData {
    let schema_i32 = if schema == 110 { 110 } else { 120 };
    try_export_gsm_data(model, add_center_point, true, false, schema_i32)
        .unwrap_or_else(|_| GsmData {
            n: 0,
            m_star: 0.0,
            r_star: 0.0,
            l_star: 0.0,
            version: if schema == 110 { 110 } else { 120 },
            datasets: Vec::new(),
        })
}

/// Serializes `model` in `GSM` (GYRE Stellar Model, `pulse_gsm.f90`) text form.
#[must_use]
pub fn export_gsm(model: &StarModel, add_center_point: bool) -> String {
    let gsm = export_gsm_data(model, add_center_point, 120);
    let mut out = String::with_capacity(256 + gsm.n * 480);
    let _ = writeln!(
        out,
        "# GSM v{} n={} M_star={:.16E} R_star={:.16E} L_star={:.16E}",
        gsm.version, gsm.n, gsm.m_star, gsm.r_star, gsm.l_star
    );
    let _ = write!(out, "# {:>4}", "idx");
    for (name, _) in &gsm.datasets {
        let _ = write!(out, " {name:>26}");
    }
    out.push('\n');
    for i in 0..gsm.n {
        let _ = write!(out, "{:6}", i + 1);
        for (_, col) in &gsm.datasets {
            let _ = write!(out, " {:26.16E}", col[i]);
        }
        out.push('\n');
    }
    out
}
