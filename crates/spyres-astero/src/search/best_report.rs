// SPDX-License-Identifier: GPL-3.0-or-later
//! Best-fitting sample diagnostics (`show_best`), sample report files,
//! and best-model artifact writers (`astero/public/astero_def.f90:1338-1503`,
//! `astero/private/extras_support.f90:780-858`).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use spyres_star::io::profile::{
    format_star_profile_text_checked, resolve_star_profile_columns,
};
use spyres_star::pulse::fgong::{get_fgong_data, PulseDataInput};
use spyres_star::pulse::gyre_data::star_get_pulse_data_gyre;
use spyres_star::pulse::pulse::default_fgong_header;
use spyres_star::pulse::write::{
    fortran_0pe, fortran_1pe, write_fgong_data, write_gyre_data,
};
use spyres_star::state::star_lib::star_write_model;
use spyres_star::{StarError, StarModel};

use crate::eval::sample::AsteroSampleResult;
use crate::inlist::controls::{AsteroParamSet, AsteroSearchControls};

/// Formats `show_best` diagnostic summary matching `astero/public/astero_def.f90:1338-1503`.
pub(crate) fn format_show_best_report(
    ctrl: &AsteroSearchControls,
    s: &AsteroSampleResult,
) -> Result<String, StarError> {
    format_show_best_report_with_ratios(ctrl, s, s)
}

/// Formats `show_best` (`astero/public/astero_def.f90:1338-1503`), reading
/// frequency/scalar fields from the best sample `s` while reading
/// `show_best_r010_ratios_info` (`:1371-1400`) and `show_best_r02_ratios_info`
/// (`:1403-1420`) from `ratios_source`, which mirrors upstream's un-restored
/// module `model_order` / `model_ratios_*` state (`set_current_from_best` is
/// never called before `show_best` at `astero_run_support.f90:250-253`).
pub(crate) fn format_show_best_report_with_ratios(
    ctrl: &AsteroSearchControls,
    s: &AsteroSampleResult,
    ratios_source: &AsteroSampleResult,
) -> Result<String, StarError> {
    let mut out = String::new();
    if ctrl.weights.chi2_seismo_fraction > 0.0 {
        for l in 0..4 {
            if ctrl.nl[l] > 0 && !s.model_freqs[l].is_empty() {
                let h1 = format!("l={l}");
                let h2 = format!("l{l}_freq");
                let h3 = format!("l{l}_corr");
                let h4 = format!("l{l}_obs");
                let h5 = format!("l{l}_sigma");
                let _ = writeln!(
                    out,
                    "\n{:>6}{:>6}{:>20}{:>20}{:>20}{:>20}{:>20}{:>20}",
                    h1, "n", "chi2term", h2, h3, h4, h5, "log E"
                );
                for i in 0..ctrl.nl[l].min(s.model_freqs[l].len()) {
                    let f_obs =
                        ctrl.freq_target[l].get(i).copied().unwrap_or(-1.0);
                    let f_sig =
                        ctrl.freq_sigma[l].get(i).copied().unwrap_or(1.0);
                    if f_obs < 0.0 || f_sig <= 0.0 {
                        continue;
                    }
                    let f_m = s.model_freqs[l][i];
                    let f_c =
                        s.model_freqs_corr[l].get(i).copied().unwrap_or(f_m);
                    let e =
                        s.model_inertias[l].get(i).copied().unwrap_or(1.0e-30);
                    let ord = s.model_orders[l].get(i).copied().unwrap_or(0);
                    let chi2term = spyres_math::pow2((f_c - f_obs) / f_sig);
                    let log_e = spyres_math::log10(e.max(1.0e-99));
                    let _ = writeln!(
                        out,
                        "      {:6}{}{:20.10}{:20.10}{:20.10}{:20.10}{:20.10}",
                        ord,
                        fortran_0pe(chi2term, 20, 10, None),
                        f_m,
                        f_c,
                        f_obs,
                        f_sig,
                        log_e
                    );
                }
            }
        }
        if ctrl.weights.chi2_seismo_r_010_fraction > 0.0 && s.ratios_n > 0 {
            let _ = writeln!(
                out,
                "\n{:>6}{:>6}{:>20}{:>20}{:>20}{:>20}{:>20}",
                "r01",
                "l=0 n",
                "chi2term",
                "r01",
                "r01_obs",
                "r01_sigma",
                "l0_obs"
            );
            for k in 0..s.ratios_n.min(ratios_source.model_r01.len()) {
                let sig = s.obs_r01_sigmas[k];
                if sig <= 0.0 {
                    continue;
                }
                let mr01 = ratios_source.model_r01[k];
                let chi2term = spyres_math::pow2((mr01 - s.obs_r01[k]) / sig);
                let idx0 = s.ratios_l0_first + 1 + k;
                let ord0 = ratios_source.model_orders[0]
                    .get(idx0)
                    .copied()
                    .unwrap_or(0);
                let f0_obs =
                    ctrl.freq_target[0].get(idx0).copied().unwrap_or(0.0);
                let _ = writeln!(
                    out,
                    "      {:6}{}{:20.10}{:20.10}{:20.10}{:20.10}",
                    ord0,
                    fortran_0pe(chi2term, 20, 10, None),
                    mr01,
                    s.obs_r01[k],
                    sig,
                    f0_obs
                );
            }
            let _ = writeln!(
                out,
                "\n{:>6}{:>6}{:>20}{:>20}{:>20}{:>20}{:>20}",
                "r10",
                "l=1 n",
                "chi2term",
                "r10",
                "r10_obs",
                "r10_sigma",
                "l1_obs"
            );
            for k in 0..s.ratios_n.min(ratios_source.model_r10.len()) {
                let sig = s.obs_r10_sigmas[k];
                if sig <= 0.0 {
                    continue;
                }
                let mr10 = ratios_source.model_r10[k];
                let chi2term = spyres_math::pow2((mr10 - s.obs_r10[k]) / sig);
                let idx1 = s.ratios_l1_first + 1 + k;
                let ord1 = ratios_source.model_orders[1]
                    .get(idx1)
                    .copied()
                    .unwrap_or(0);
                let f1_obs =
                    ctrl.freq_target[1].get(idx1).copied().unwrap_or(0.0);
                let _ = writeln!(
                    out,
                    "      {:6}{}{:20.10}{:20.10}{:20.10}{:20.10}",
                    ord1,
                    fortran_0pe(chi2term, 20, 10, None),
                    mr10,
                    s.obs_r10[k],
                    sig,
                    f1_obs
                );
            }
        }
        if ctrl.weights.chi2_seismo_r_02_fraction > 0.0
            && !s.obs_r02_sigmas.is_empty()
        {
            let _ = writeln!(
                out,
                "\n{:>6}{:>6}{:>20}{:>20}{:>20}{:>20}{:>20}",
                "r02",
                "l=0 n",
                "chi2term",
                "r02",
                "r02_obs",
                "r02_sigma",
                "l0_obs"
            );
            // `show_best_r02_ratios_info` (`astero_def.f90:1410-1418`) loops
            // `do i = 1, nl(0)` without adding `ratios_l0_first` and cycles
            // only on `sigmas_r02(i) == 0d0`.
            let nl0 = ctrl.nl[0];
            if s.obs_r02_sigmas.len() < nl0
                || s.obs_r02.len() < nl0
                || ratios_source.model_r02.len() < nl0
                || ratios_source.model_orders[0].len() < nl0
                || ctrl.freq_target[0].len() < nl0
            {
                return Err(StarError::InvalidInput(format!(
                    "show_best_r02_ratios_info array length mismatch for nl(0)={nl0}: \
                     obs_sigmas={}, obs={}, model_r02={}, model_orders0={}, freq_target0={} \
                     (astero/public/astero_def.f90:1410-1418)",
                    s.obs_r02_sigmas.len(),
                    s.obs_r02.len(),
                    ratios_source.model_r02.len(),
                    ratios_source.model_orders[0].len(),
                    ctrl.freq_target[0].len()
                )));
            }
            for k in 0..nl0 {
                let sig = s.obs_r02_sigmas[k];
                if sig == 0.0 {
                    continue;
                }
                let mr02 = ratios_source.model_r02[k];
                let chi2term = spyres_math::pow2((mr02 - s.obs_r02[k]) / sig);
                let ord0 = ratios_source.model_orders[0][k];
                let f0_obs = ctrl.freq_target[0][k];
                let _ = writeln!(
                    out,
                    "      {:6}{}{:20.10}{:20.10}{:20.10}{:20.10}",
                    ord0,
                    fortran_0pe(chi2term, 20, 10, None),
                    mr02,
                    s.obs_r02[k],
                    sig,
                    f0_obs
                );
            }
        }
    }
    let write1 = |buf: &mut String, label: &str, x: f64| {
        if x.abs() < 1.0e6 {
            let _ = writeln!(buf, "{label:>40}{x:20.10}");
        } else {
            let _ =
                writeln!(buf, "{label:>40}{}", fortran_0pe(x, 20, 10, None));
        }
    };
    if ctrl.age_sigma > 0.0 && ctrl.include_age_in_chi2_spectro {
        let chi2term =
            spyres_math::pow2((s.age_yr - ctrl.age_target) / ctrl.age_sigma);
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "{:>40}{}",
            "age",
            fortran_1pe(s.age_yr, 20, 10, None)
        );
        let _ = writeln!(
            out,
            "{:>40}{}",
            "age_target",
            fortran_1pe(ctrl.age_target, 20, 10, None)
        );
        let _ = writeln!(
            out,
            "{:>40}{}",
            "age_sigma",
            fortran_1pe(ctrl.age_sigma, 20, 10, None)
        );
        let _ = writeln!(
            out,
            "{:>40}{}",
            "age chi2term",
            fortran_0pe(chi2term, 20, 10, None)
        );
    }
    for (i, c) in ctrl.indexed_constraints.iter().enumerate() {
        let name = ctrl.constraint_names[i].trim();
        if name.is_empty() {
            continue;
        }
        let _ = writeln!(out);
        write1(&mut out, name, s.constraint_values[i]);
        if c.sigma > 0.0 && c.include {
            let chi2term = spyres_math::pow2(
                (s.constraint_values[i] - c.target) / c.sigma,
            );
            write1(&mut out, &format!("{name}_obs"), c.target);
            write1(&mut out, &format!("{name}_sigma"), c.sigma);
            write1(&mut out, &format!("{name} chi2term"), chi2term);
        }
    }
    let _ = writeln!(out);
    write1(&mut out, "delta_nu", s.delta_nu_uhz);
    write1(&mut out, "nu_max", s.nu_max_uhz);
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{:>40}{}",
        ctrl.surf_coef1_name.trim(),
        fortran_1pe(s.surf_coef1, 20, 10, None)
    );
    let _ = writeln!(
        out,
        "{:>40}{}",
        ctrl.surf_coef2_name.trim(),
        fortran_1pe(s.surf_coef2, 20, 10, None)
    );
    let _ = writeln!(out);
    for raw in &ctrl.param_names {
        let pname = raw.trim();
        if pname.is_empty() {
            continue;
        }
        let val = param_slot_value(&s.params, pname).unwrap_or(0.0);
        write1(&mut out, pname, val);
    }
    let _ =
        writeln!(out, "{:>40}{}", "age", fortran_1pe(s.age_yr, 20, 10, None));
    let _ = writeln!(out);
    if (ctrl.weights.chi2_seismo_fraction - 1.0).abs() < 1.0e-15 {
        write1(&mut out, "chi^2 seismo", s.chi2_seismo);
    } else if ctrl.weights.chi2_seismo_fraction <= 0.0 {
        write1(&mut out, "chi^2 spectro", s.chi2_spectro);
    } else {
        write1(&mut out, "chi^2 combined", s.chi2);
        write1(
            &mut out,
            "chi2_seismo_fraction",
            ctrl.weights.chi2_seismo_fraction,
        );
        write1(&mut out, "chi^2 seismo", s.chi2_seismo);
        write1(&mut out, "chi^2 spectro", s.chi2_spectro);
    }
    let _ = writeln!(out, "\n{:>40}{:16}\n\n", "model number", s.model_number);
    Ok(out)
}

pub(crate) fn write_best_sample_file(
    out_dir: &Path,
    ctrl: &AsteroSearchControls,
    s: &AsteroSampleResult,
    ratios_source: Option<&AsteroSampleResult>,
) -> Result<(), StarError> {
    fs::create_dir_all(out_dir).map_err(|e| {
        StarError::IoError(format!(
            "failed creating astero_results_directory '{}': {e}",
            out_dir.display()
        ))
    })?;
    let num_str =
        format!("{:0width$}", s.sample_number, width = ctrl.num_digits);
    let fname = out_dir.join(format!(
        "{}{}{}",
        ctrl.sample_results_prefix.trim(),
        num_str,
        ctrl.sample_results_postfix.trim()
    ));
    let body = format_show_best_report_with_ratios(
        ctrl,
        s,
        ratios_source.unwrap_or(s),
    )?;
    fs::write(&fname, body).map_err(|e| {
        StarError::IoError(format!(
            "failed writing sample file '{}': {e}",
            fname.display()
        ))
    })
}

pub(crate) fn write_best_model_artifacts(
    out_dir: &Path,
    ctrl: &AsteroSearchControls,
    model: &StarModel,
    case_dir: &Path,
) -> Result<(), StarError> {
    if !(ctrl.save_model_for_best_model
        || ctrl.write_fgong_for_best_model
        || ctrl.write_gyre_for_best_model
        || ctrl.write_profile_for_best_model)
    {
        return Ok(());
    }
    fs::create_dir_all(out_dir).map_err(|e| {
        StarError::IoError(format!(
            "failed creating astero_results_directory '{}': {e}",
            out_dir.display()
        ))
    })?;
    if ctrl.save_model_for_best_model {
        let p = out_dir.join(ctrl.best_model_save_model_filename.trim());
        star_write_model(model, &p)?;
    }
    if ctrl.write_fgong_for_best_model {
        let pulse_in = PulseDataInput::from_model(model)
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let (gd, pd) = get_fgong_data(
            &pulse_in,
            ctrl.add_center_point,
            ctrl.keep_surface_point,
            ctrl.add_atmosphere,
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let txt = write_fgong_data(
            &gd,
            &pd,
            &default_fgong_header(),
            model.controls.fgong_ivers,
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let p = out_dir.join(ctrl.best_model_fgong_filename.trim());
        fs::write(&p, txt).map_err(|e| {
            StarError::IoError(format!(
                "failed writing best FGONG '{}': {e}",
                p.display()
            ))
        })?;
    }
    if ctrl.write_gyre_for_best_model {
        let (gd, pd) = star_get_pulse_data_gyre(
            model,
            ctrl.add_center_point,
            ctrl.keep_surface_point,
            ctrl.add_atmosphere,
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let txt = write_gyre_data(&gd, &pd, model.controls.gyre_data_schema)
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let p = out_dir.join(ctrl.best_model_gyre_filename.trim());
        fs::write(&p, txt).map_err(|e| {
            StarError::IoError(format!(
                "failed writing best GYRE '{}': {e}",
                p.display()
            ))
        })?;
    }
    if ctrl.write_profile_for_best_model {
        let specs = resolve_star_profile_columns(model, Some(case_dir))?;
        let txt = format_star_profile_text_checked(model, &specs)?;
        let p = out_dir.join(ctrl.best_model_profile_filename.trim());
        fs::write(&p, txt).map_err(|e| {
            StarError::IoError(format!(
                "failed writing best profile '{}': {e}",
                p.display()
            ))
        })?;
    }
    Ok(())
}

pub(crate) fn param_slot_value(p: &AsteroParamSet, name: &str) -> Option<f64> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "initial_mass" | "mass" => p.initial_mass,
        "initial_y" | "y" => p.initial_y,
        "initial_feh" | "feh" => p.initial_feh,
        "alpha" => p.alpha,
        "f_ov" => p.f_ov,
        "my_param1" | "semiconv" => p.my_param1,
        "my_param2" | "thermohal" => p.my_param2,
        "my_param3" | "diffusion" => p.my_param3,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn format_show_best_report_matches_mesa_0pe_and_r02_indexing() {
        use super::format_show_best_report;
        use crate::eval::sample::AsteroSampleResult;
        use crate::inlist::controls::{AsteroSearchControls, MAX_CONSTRAINTS};

        // Inputs verbatim from MESA 26.4.1 v4
        // `astero/test_suite/fast_simplex/outputs/simplex_results.data:7`
        // (`sample=1`, `model_number=290`, 17-digit IEEE binary64 round-trip),
        // paired with expected formatted lines verbatim from
        // `astero/test_suite/fast_simplex/outputs/sample_0001.data:2-3,6-9,33-37,44,46`.
        let mut ctrl = AsteroSearchControls::default();
        ctrl.weights.chi2_seismo_fraction = 0.667;
        ctrl.nl = [1, 0, 0, 0];
        ctrl.freq_target[0] = vec![f64::from_bits(0x40A9_2E33_3333_3333)];
        ctrl.freq_sigma[0] = vec![f64::from_bits(0x3FC9_9999_9999_999A)];
        ctrl.constraint_names[0] = String::from("Teff");
        ctrl.indexed_constraints[0].include = true;
        ctrl.indexed_constraints[0].target = 5650.0;
        ctrl.indexed_constraints[0].sigma = 65.0;

        let mut s = AsteroSampleResult {
            sample_number: 1,
            params: ctrl.first_params(),
            model_number: 290,
            age_yr: f64::from_bits(0x41B6_40F0_178A_B68B),
            teff: f64::from_bits(0x40B5_E902_D45B_FF43),
            logg: 4.5,
            log_l: -0.1,
            log_r: 0.0,
            constraint_values: [0.0; MAX_CONSTRAINTS],
            delta_nu_uhz: f64::from_bits(0x4063_A119_7320_2016),
            nu_max_uhz: f64::from_bits(0x40AC_2281_048F_1D58),
            a_div_r: 0.0,
            correction_r: 0.0,
            chi2: f64::from_bits(0x3FB4_8FA4_C192_3934),
            chi2_seismo: f64::from_bits(0x3FA7_1576_295D_14CC),
            chi2_spectro: f64::from_bits(0x3FC3_5033_903D_AA3B),
            chi2_radial: 0.0,
            chi2_r010: 0.0,
            chi2_r02: 0.0,
            model_freqs: [
                vec![f64::from_bits(0x40A9_2E3B_E9C5_1389)],
                vec![],
                vec![],
                vec![],
            ],
            model_freqs_corr: [
                vec![f64::from_bits(0x40A9_2E3B_E9C5_1389)],
                vec![],
                vec![],
                vec![],
            ],
            model_inertias: [
                vec![f64::from_bits(0x3E44_A61A_CAA6_B5CB)],
                vec![],
                vec![],
                vec![],
            ],
            model_orders: [vec![20], vec![], vec![], vec![]],
            surf_coef1: 0.0,
            surf_coef2: 0.0,
            ratios_n: 0,
            ratios_l0_first: 0,
            ratios_l1_first: 0,
            obs_r01: vec![],
            obs_r01_sigmas: vec![],
            model_r01: vec![],
            obs_r10: vec![],
            obs_r10_sigmas: vec![],
            model_r10: vec![],
            obs_r02: vec![],
            obs_r02_sigmas: vec![],
            model_r02: vec![],
            model_freqs_alt_up: Default::default(),
            model_freqs_corr_alt_up: Default::default(),
            model_inertias_alt_up: Default::default(),
            model_orders_alt_up: Default::default(),
            model_freqs_alt_down: Default::default(),
            model_freqs_corr_alt_down: Default::default(),
            model_inertias_alt_down: Default::default(),
            model_orders_alt_down: Default::default(),
            op_code: None,
            freq_corr_applied: false,
        };
        s.constraint_values[0] = f64::from_bits(0x40B5_E902_D45B_FF43);
        let report = format_show_best_report(&ctrl, &s).expect("show_best");
        // Verbatim lines from `fast_simplex/outputs/sample_0001.data:3,9,33,34,36,44`:
        assert!(report.contains(
            "          20    0.7240220677E-02     3223.1170178973     3223.1170178973     3223.1000000000        0.2000000000       -8.0170340738"
        ), "unexpected l=0 line in:\n{report}");
        assert!(report.contains(
            "                           Teff chi2term        0.3976553346"
        ));
        assert!(report.contains(
            "                                delta_nu      157.0343566539"
        ));
        assert!(report.contains(
            "                                  nu_max     3601.2519879077"
        ));
        assert!(report.contains(
            "                                 a_div_r    0.0000000000E+00"
        ));
        assert!(report.contains(
            "                                     age    3.7335451954E+08"
        ));

        // Verify `show_best_r02_ratios_info` indexes `i = 1..nl(0)` directly
        // (`astero_def.f90:1411-1417`) using full-precision inputs from MESA 26.4.1
        // `fast_from_file/outputs/from_file_results.data:7` (`l0_order_1=20`,
        // `l0_obs_1`, `r02_obs_1`, `r02_obs_sigmas_1`, `r02_1`) and verbatim fields
        // from `fast_from_file/outputs/sample_0001.data:28`.
        ctrl.weights.chi2_seismo_r_02_fraction = 0.5;
        ctrl.nl[0] = 2;
        ctrl.freq_target[0] =
            vec![f64::from_bits(0x40A9_2E04_B5DC_C63F), 3373.5686];
        ctrl.freq_sigma[0] = vec![f64::from_bits(0x3FC9_9999_9999_999A), 0.2];
        s.model_orders[0] = vec![20, 21];
        s.model_freqs[0] = vec![3222.8971524571, 3373.4900906227];
        s.model_freqs_corr[0] = s.model_freqs[0].clone();
        s.model_inertias[0] = vec![1.0e-8, 1.0e-8];
        s.ratios_n = 1;
        s.ratios_l0_first = 1;
        s.obs_r02 = vec![f64::from_bits(0x3FB8_21D7_325E_449F), f64::NAN];
        s.obs_r02_sigmas = vec![f64::from_bits(0x3F5E_D435_2790_0017), 0.0];
        s.model_r02 = vec![f64::from_bits(0x3FB7_C720_2B56_5FEA), f64::NAN];

        let r02_report =
            format_show_best_report(&ctrl, &s).expect("show_best r02");
        let r02_section =
            r02_report.split("r02 l=0 n").nth(1).expect("r02 section");
        assert!(
            r02_section.contains("          20 ")
                && r02_section.contains("        0.0942663668        0.0018816489     3223.0092000000"),
            "expected MESA v4 fast_from_file/outputs/sample_0001.data:28 row in:\n{r02_section}"
        );

        // Negative sigma is not treated as 0 (`astero_def.f90:1412`: `sig == 0d0`).
        let mut neg_sig_sample = s.clone();
        neg_sig_sample.obs_r02_sigmas[1] = -0.5;
        neg_sig_sample.obs_r02[1] = 0.05;
        neg_sig_sample.model_r02[1] = 0.04;
        let neg_sig_report = format_show_best_report(&ctrl, &neg_sig_sample)
            .expect("show_best neg sig");
        assert!(
            neg_sig_report.contains("          21 "),
            "expected negative sigma row to be printed per sig == 0d0:\n{neg_sig_report}"
        );

        // Length mismatch errors instead of silent truncation (`astero_def.f90:1410`).
        let mut short_ratios = s.clone();
        short_ratios.model_r02.pop();
        let err = super::format_show_best_report_with_ratios(
            &ctrl,
            &s,
            &short_ratios,
        )
        .expect_err("r02 length mismatch must error");
        assert!(matches!(err, super::StarError::InvalidInput(_)));

        // Upstream `eval1` calls `show_best` without `set_current_from_best`
        // (`astero_run_support.f90:250-253`, `extras_support.f90:746`), so
        // `r02` in `sample_0001.data:28` prints the last evaluated model ratio
        // while `from_file_results.data:7` stores `best_ratios_r02`.
        let mut ratios_sample = s.clone();
        ratios_sample.model_r02[0] = 0.0928424423;
        let split_report = super::format_show_best_report_with_ratios(
            &ctrl,
            &s,
            &ratios_sample,
        )
        .expect("split show_best");
        let split_r02 = split_report
            .split("r02 l=0 n")
            .nth(1)
            .expect("split r02 section");
        assert!(
            split_r02.contains("        0.0928424423        0.0942663668        0.0018816489     3223.0092000000")
                && !split_r02.contains("0.0928821665"),
            "expected split report to read r02 from module ratios source in:\n{split_r02}"
        );
    }
}
