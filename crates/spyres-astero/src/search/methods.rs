// SPDX-License-Identifier: GPL-3.0-or-later
//! Optimization drivers (`scan_grid`, `simplex`, `newuoa`, `bobyqa`)
//! (`astero/private/astero_run_support.f90:366-982`).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use spyres_num::SimplexOp;
use spyres_star::StarError;

use crate::eval::sample::AsteroSampleResult;
use crate::inlist::controls::{
    AsteroParamSet, AsteroSearchControls, AsteroSearchParam,
};
use crate::search::powell_grid::{try_bobyqa_minimize, try_newuoa_minimize};
use crate::search::simplex::try_simplex_minimize_with_config_and_op;

/// Grid points of `do_scan_grid` in upstream's visiting order
/// (`astero/private/astero_run_support.f90:366-531`).
///
/// `do_param(max_parameters)` recurses down to parameter 1, so the parameter
/// with the lowest `param_name` index varies fastest. A varied parameter
/// starts at `min_param` and steps by repeated addition of `delta_param`
/// while it is not above `max_param + 1d-6`; a fixed or unnamed one stays at
/// `first_param` for a single pass (`set_starting_values`, `do_param`).
pub(crate) fn build_scan_grid_params(
    ctrl: &AsteroSearchControls,
) -> Vec<AsteroParamSet> {
    const EPS: f64 = 1.0e-6; // `astero_run_support.f90:374`
    let n = ctrl.param_names.len();
    let named: Vec<bool> = ctrl
        .param_names
        .iter()
        .map(|s| !s.trim().is_empty())
        .collect();
    let mut param: Vec<f64> = (0..n)
        .map(|i| {
            let ps = ctrl.indexed_params[i];
            if !named[i] {
                0.0
            } else if ps.vary {
                ps.min
            } else {
                ps.first
            }
        })
        .collect();
    let mut out = Vec::new();
    scan_grid_do_param(ctrl, &named, n - 1, &mut param, &mut out, EPS);
    out
}

/// `recursive subroutine do_param(k, ierr)` with a 0-based `k`.
fn scan_grid_do_param(
    ctrl: &AsteroSearchControls,
    named: &[bool],
    k: usize,
    param: &mut [f64],
    out: &mut Vec<AsteroParamSet>,
    eps: f64,
) {
    let ps = ctrl.indexed_params[k];
    loop {
        if ps.vary && named[k] && param[k] > ps.max + eps {
            break;
        }
        if k == 0 {
            // `do1_grid`: evaluate this grid point.
            let mut p = ctrl.first_params();
            for (i, name) in ctrl.param_names.iter().enumerate() {
                if named[i] {
                    set_param_slot(&mut p, name.trim(), param[i]);
                }
            }
            out.push(p);
        } else {
            scan_grid_do_param(ctrl, named, k - 1, param, out, eps);
        }
        if ps.delta <= 0.0 || !ps.vary || !named[k] {
            break;
        }
        param[k] += ps.delta;
    }
    if ps.vary {
        param[k] = ps.min;
    }
}

/// Stores `value` in the [`AsteroParamSet`] slot that `param_name` selects
/// (the names accepted by the `&astero_search_controls` parser).
pub(crate) fn set_param_slot(p: &mut AsteroParamSet, name: &str, value: f64) {
    match name.to_ascii_lowercase().as_str() {
        "initial_mass" | "mass" => p.initial_mass = value,
        "initial_y" | "y" => p.initial_y = value,
        "initial_feh" | "feh" => p.initial_feh = value,
        "alpha" => p.alpha = value,
        "f_ov" => p.f_ov = value,
        "my_param1" | "semiconv" => p.my_param1 = value,
        "my_param2" | "thermohal" => p.my_param2 = value,
        "my_param3" | "diffusion" => p.my_param3 = value,
        // The parser rejects every other name.
        _ => {}
    }
}

pub(crate) fn active_search_params(
    ctrl: &AsteroSearchControls,
) -> Vec<(usize, AsteroSearchParam)> {
    let all = [
        ctrl.mass,
        ctrl.y,
        ctrl.feh_param,
        ctrl.alpha,
        ctrl.f_ov,
        ctrl.my_param[0],
        ctrl.my_param[1],
        ctrl.my_param[2],
    ];
    all.into_iter()
        .enumerate()
        .filter(|(_, p)| p.vary && p.max > p.min)
        .collect()
}

fn apply_varied_slice(
    ctrl: &AsteroSearchControls,
    active: &[(usize, AsteroSearchParam)],
    vals: &[f64],
) -> AsteroParamSet {
    let mut p = ctrl.first_params();
    for (&(idx, _), &v) in active.iter().zip(vals.iter()) {
        match idx {
            0 => p.initial_mass = v,
            1 => p.initial_y = v,
            2 => p.initial_feh = v,
            3 => p.alpha = v,
            4 => p.f_ov = v,
            5 => p.my_param1 = v,
            6 => p.my_param2 = v,
            7 => p.my_param3 = v,
            _ => {}
        }
    }
    p
}

pub(crate) fn extract_simplex_restart(
    ctrl: &AsteroSearchControls,
    samples: &[AsteroSampleResult],
) -> Result<(Vec<AsteroSampleResult>, Vec<Vec<f64>>, Vec<f64>), StarError> {
    let active = active_search_params(ctrl);
    let nvar = active.len();
    if nvar == 0 {
        return Err(StarError::InvalidInput(String::from(
            "restart_simplex_from_file requires at least one varied parameter",
        )));
    }
    if samples.len() < nvar + 1 {
        return Err(StarError::InvalidInput(format!(
            "restart_simplex_from_file requires at least {} samples, found {}",
            nvar + 1,
            samples.len()
        )));
    }
    let mut order: Vec<usize> = (0..samples.len()).collect();
    order.sort_by(|&a, &b| samples[a].chi2.total_cmp(&samples[b].chi2));
    let mut max_sample_num = 0usize;
    let mut vertices = Vec::with_capacity(nvar + 1);
    let mut f_vals = Vec::with_capacity(nvar + 1);
    for &idx in &order[..=nvar] {
        let s = &samples[idx];
        max_sample_num = max_sample_num.max(s.sample_number);
        f_vals.push(s.chi2);
        let row: Vec<f64> = active
            .iter()
            .map(|&(p_idx, _)| match p_idx {
                0 => s.params.initial_mass,
                1 => s.params.initial_y,
                2 => s.params.initial_feh,
                3 => s.params.alpha,
                4 => s.params.f_ov,
                5 => s.params.my_param1,
                6 => s.params.my_param2,
                7 => s.params.my_param3,
                _ => 0.0,
            })
            .collect();
        vertices.push(row);
    }
    let kept: Vec<AsteroSampleResult> = samples
        .iter()
        .filter(|s| s.sample_number <= max_sample_num)
        .cloned()
        .collect();
    Ok((kept, vertices, f_vals))
}

pub(crate) fn run_simplex_driver(
    ctrl: &AsteroSearchControls,
    initial_simplex: Option<(Vec<Vec<f64>>, Vec<f64>)>,
    eval_fn: &mut impl FnMut(
        AsteroParamSet,
        Option<SimplexOp>,
    ) -> Result<f64, StarError>,
) -> Result<(), StarError> {
    let active = active_search_params(ctrl);
    if active.is_empty() {
        let _ = eval_fn(ctrl.first_params(), None)?;
        return Ok(());
    }
    let x_first: Vec<f64> = active.iter().map(|(_, p)| p.first).collect();
    let x_lower: Vec<f64> = active.iter().map(|(_, p)| p.min).collect();
    let x_upper: Vec<f64> = active.iter().map(|(_, p)| p.max).collect();
    let max_iters = ctrl.simplex_itermax.max(1);
    let max_evals = ctrl.simplex_fcn_calls_max.max(1);
    let _ = try_simplex_minimize_with_config_and_op(
        &x_first,
        &x_lower,
        &x_upper,
        max_iters,
        max_evals,
        ctrl.simplex_x_atol,
        ctrl.simplex_x_rtol,
        ctrl.simplex_chi2_tol,
        ctrl.simplex_centroid_weight_power,
        ctrl.simplex_enforce_bounds,
        ctrl.simplex_adaptive_random_search,
        ctrl.simplex_seed,
        ctrl.simplex_alpha,
        ctrl.simplex_beta,
        ctrl.simplex_gamma,
        ctrl.simplex_delta,
        initial_simplex,
        |x, op| eval_fn(apply_varied_slice(ctrl, &active, x), Some(op)),
    )?;
    Ok(())
}

pub(crate) fn run_powell_driver(
    ctrl: &AsteroSearchControls,
    bounded: bool,
    eval_fn: &mut impl FnMut(AsteroParamSet) -> Result<f64, StarError>,
) -> Result<(), StarError> {
    let active = active_search_params(ctrl);
    if active.is_empty() {
        let _ = eval_fn(ctrl.first_params())?;
        return Ok(());
    }
    let x_first: Vec<f64> = active.iter().map(|(_, p)| p.first).collect();
    let x_lower: Vec<f64> = active.iter().map(|(_, p)| p.min).collect();
    let x_upper: Vec<f64> = active.iter().map(|(_, p)| p.max).collect();
    if bounded {
        let max_calls = ctrl.bobyqa_max_fcn_calls.max(1);
        let _ = try_bobyqa_minimize(
            &x_first,
            &x_lower,
            &x_upper,
            max_calls,
            ctrl.bobyqa_rho_beg,
            ctrl.bobyqa_rho_end,
            |x| eval_fn(apply_varied_slice(ctrl, &active, x)),
        )?;
    } else {
        let max_calls = ctrl.newuoa_max_fcn_calls.max(1);
        let _ = try_newuoa_minimize(
            &x_first,
            &x_lower,
            &x_upper,
            max_calls,
            ctrl.newuoa_rho_beg,
            ctrl.newuoa_rho_end,
            |x| eval_fn(apply_varied_slice(ctrl, &active, x)),
        )?;
    }
    Ok(())
}

#[allow(dead_code)]
pub(crate) fn write_sample_file(
    out_dir: &Path,
    s: &AsteroSampleResult,
) -> Result<(), StarError> {
    let fname = out_dir.join(format!("sample_{:04}.data", s.sample_number));
    let mut buf = String::new();
    let _ = writeln!(
        buf,
        "sample_number {}\nchi2 {:26.16e}\nchi2_seismo {:26.16e}\nchi2_spectro {:26.16e}",
        s.sample_number, s.chi2, s.chi2_seismo, s.chi2_spectro
    );
    let _ = writeln!(
        buf,
        "age {:26.16e}\ninitial_mass {:26.16e}\ninitial_Y {:26.16e}\ninitial_FeH {:26.16e}",
        s.age_yr, s.params.initial_mass, s.params.initial_y, s.params.initial_feh
    );
    let _ = writeln!(
        buf,
        "alpha {:26.16e}\ndelta_nu {:26.16e}\nnu_max {:26.16e}",
        s.params.alpha, s.delta_nu_uhz, s.nu_max_uhz
    );
    fs::write(&fname, buf).map_err(|e| {
        StarError::IoError(format!(
            "failed writing sample file '{}': {e}",
            fname.display()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::build_scan_grid_params;
    use crate::inlist::controls::{AsteroSearchControls, AsteroSearchParam};

    fn param(
        vary: bool,
        first: f64,
        min: f64,
        max: f64,
        delta: f64,
    ) -> AsteroSearchParam {
        AsteroSearchParam {
            vary,
            first,
            min,
            max,
            delta,
        }
    }

    /// `astero/test_suite/fast_scan_grid/inlist_astero_search_controls`
    /// at MESA 26.4.1: `initial_mass` (index 1) and `alpha` (index 5) vary.
    #[test]
    fn scan_grid_varies_the_lowest_param_index_fastest() {
        let mut ctrl = AsteroSearchControls::default();
        let set = [
            (0, "initial_mass", param(true, 1.0, 0.99, 1.01, 0.02)),
            (1, "initial_Y", param(false, 0.267, 0.24, 0.30, 0.01)),
            (2, "initial_FeH", param(false, 0.0, 0.0, 0.17, 0.03)),
            (4, "alpha", param(true, 1.8, 1.7, 1.9, 0.2)),
            (7, "f_ov", param(false, 0.015, 0.0, 0.03, 0.0)),
        ];
        for (i, name, p) in set {
            ctrl.param_names[i] = String::from(name);
            ctrl.indexed_params[i] = p;
        }
        let grid = build_scan_grid_params(&ctrl);
        let got: Vec<(f64, f64)> =
            grid.iter().map(|p| (p.initial_mass, p.alpha)).collect();
        // `min + delta` by repeated addition, as upstream does.
        let (m1, a1) = (0.99 + 0.02, 1.7 + 0.2);
        assert_eq!(got, vec![(0.99, 1.7), (m1, 1.7), (0.99, a1), (m1, a1)]);
        assert!(grid.iter().all(|p| p.initial_y == 0.267 && p.f_ov == 0.015));
    }

    /// `do_param` exits before the first evaluation when `min_param`
    /// exceeds `max_param + 1d-6`, so the grid is empty.
    #[test]
    fn scan_grid_with_min_above_max_has_no_points() {
        let mut ctrl = AsteroSearchControls::default();
        ctrl.param_names[0] = String::from("initial_mass");
        ctrl.indexed_params[0] = param(true, 1.0, 1.2, 1.0, 0.1);
        assert!(build_scan_grid_params(&ctrl).is_empty());
    }
}
