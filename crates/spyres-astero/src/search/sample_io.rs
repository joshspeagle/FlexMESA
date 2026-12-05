// SPDX-License-Identifier: GPL-3.0-or-later
//! Search sample table formatting and parsing (`show_all_sample_results`,
//! `save_sample_results_to_file`, `read_samples_from_file`,
//! `astero/public/astero_def.f90:1040-1708`).

use std::fs;
use std::path::Path;

use spyres_num::SimplexOp;
use spyres_star::pulse::write::fortran_1pe;
use spyres_star::StarError;

use crate::eval::ratios_chi2::{
    eval_frequency_ratios_with_trimming, eval_r02_obs_with_indices,
    FrequencyRatiosR010,
};
use crate::eval::sample::AsteroSampleResult;
use crate::inlist::controls::{AsteroSearchControls, MAX_CONSTRAINTS};
use crate::search::best_report::param_slot_value;
use crate::search::methods::set_param_slot;

fn parse_width_and_prec(
    fmt: &str,
    default_w: usize,
    default_d: usize,
) -> (char, usize, usize) {
    let inner = fmt
        .trim()
        .trim_start_matches('(')
        .trim_end_matches(')')
        .trim()
        .to_ascii_lowercase();
    let stripped = inner
        .strip_prefix("1p")
        .or_else(|| inner.strip_prefix("0p"))
        .unwrap_or(&inner);
    let (kind, rest) = if let Some(r) = stripped.strip_prefix("es") {
        ('e', r)
    } else if let Some(r) = stripped.strip_prefix("en") {
        ('e', r)
    } else if let Some(first) = stripped.chars().next() {
        (first, &stripped[first.len_utf8()..])
    } else {
        ('e', "")
    };
    let (w, d) = match rest.split_once('.') {
        Some((ws, ds)) => (
            ws.parse::<usize>().unwrap_or(default_w),
            ds.parse::<usize>().unwrap_or(default_d),
        ),
        None => (rest.parse::<usize>().unwrap_or(default_w), default_d),
    };
    (kind, w.max(1), d)
}

fn fmt_int_field(v: usize, fmt: &str) -> String {
    let (_, w, _) = parse_width_and_prec(fmt, 26, 0);
    format!("{v:>w$}")
}

fn fmt_isize_field(v: isize, fmt: &str) -> String {
    let (_, w, _) = parse_width_and_prec(fmt, 26, 0);
    format!("{v:>w$}")
}

fn fmt_txt_field(v: &str, fmt: &str) -> String {
    let (_, w, _) = parse_width_and_prec(fmt, 26, 0);
    format!("{v:>w$}")
}

fn fmt_dbl_field(v: f64, fmt: &str) -> String {
    let (kind, w, d) = parse_width_and_prec(fmt, 26, 16);
    match kind {
        'f' => format!("{v:>w$.d$}"),
        'g' => format!("{v:>w$.d$e}"),
        _ => fortran_1pe(v, w, d, None),
    }
}

/// Writes MESA-format `show_all_sample_results` search table
/// (`astero/public/astero_def.f90:1040-1335`).
fn checked_sample_ratio_slice<'a>(
    values: &'a [f64],
    expected_len: usize,
    field: &str,
    sample_number: usize,
) -> Result<Option<&'a [f64]>, StarError> {
    // Upstream `zero_best_info` (`astero/private/astero_run_support.f90:243,
    // 517, 1036-1038, 1121-1123`) sets `best_ratios_r01/r10/r02 = 0d0` for
    // failed samples before `save_best_for_sample`, leaving empty slices as 0.0.
    if values.is_empty() {
        return Ok(None);
    }
    if values.len() < expected_len {
        return Err(StarError::InvalidInput(format!(
            "sample {sample_number} {field} length {} < expected {expected_len}",
            values.len()
        )));
    }
    Ok(Some(&values[..expected_len]))
}

pub(crate) fn write_search_results_table(
    out_path: &Path,
    ctrl: &AsteroSearchControls,
    samples: &[AsteroSampleResult],
    total_grid_points: Option<usize>,
) -> Result<(), StarError> {
    let mut order: Vec<usize> = (0..samples.len()).collect();
    order.sort_by(|&a, &b| samples[a].chi2.total_cmp(&samples[b].chi2));

    let dfmt = &ctrl.astero_results_dbl_format;
    let ifmt = &ctrl.astero_results_int_format;
    let tfmt = &ctrl.astero_results_txt_format;

    let mut meta: Vec<(&str, String, bool)> = Vec::new();
    meta.push(("samples", fmt_int_field(samples.len(), ifmt), true));
    if let Some(tot) = total_grid_points {
        meta.push(("total", fmt_int_field(tot, ifmt), true));
    }
    meta.push(("version_number", fmt_txt_field("\"spyres\"", tfmt), false));
    meta.push(("compiler", fmt_txt_field("\"rustc\"", tfmt), false));
    meta.push(("build", fmt_txt_field("\"safe-rust\"", tfmt), false));
    meta.push(("MESA_SDK_version", fmt_txt_field("\"none\"", tfmt), false));
    meta.push(("math_backend", fmt_txt_field("\"spyres\"", tfmt), false));
    meta.push(("date", fmt_txt_field("\"26.4.1\"", tfmt), false));
    meta.push((
        "search_type",
        fmt_txt_field(&format!("\"{}\"", ctrl.search_type.trim()), tfmt),
        false,
    ));

    let mut buf = String::new();
    for line_idx in 0..3 {
        for (col_idx, (name, val, _)) in meta.iter().enumerate() {
            match line_idx {
                0 => buf.push_str(&fmt_int_field(col_idx + 1, ifmt)),
                1 => buf.push_str(&fmt_txt_field(name, tfmt)),
                _ => buf.push_str(val),
            }
        }
        buf.push('\n');
    }
    buf.push('\n');

    let mut headers: Vec<String> = Vec::new();
    headers.push(String::from("sample"));
    headers.push(String::from("chi2"));
    for raw in &ctrl.param_names {
        let p = raw.trim();
        if !p.is_empty() {
            headers.push(String::from(p));
        }
    }
    headers.push(String::from("age"));
    headers.push(String::from("model_number"));
    for raw in &ctrl.constraint_names {
        let c = raw.trim();
        if !c.is_empty() {
            headers.push(String::from(c));
        }
    }
    headers.push(String::from("delta_nu"));
    headers.push(String::from("nu_max"));
    headers.push(String::from(ctrl.surf_coef1_name.trim()));
    headers.push(String::from(ctrl.surf_coef2_name.trim()));
    headers.push(String::from("chi2_seismo"));
    headers.push(String::from("chi2_spectro"));
    headers.push(String::from("nl0"));
    headers.push(String::from("nl1"));
    headers.push(String::from("nl2"));
    headers.push(String::from("nl3"));
    headers.push(String::from("ratios_n"));
    headers.push(String::from("ratios_l0_first"));
    headers.push(String::from("ratios_l1_first"));

    let include_seismo_cols = ctrl.weights.chi2_seismo_fraction > 0.0;
    // Upstream `show_sample_header` / `show1_sample_results` (`astero_def.f90:1106-1148,
    // :1205-1237`) use the global observed `ratios_n`, `ratios_l0_first`,
    // `ratios_l1_first`, `ratios_r01`, `sigmas_r01`, `ratios_r10`, `sigmas_r10`,
    // `ratios_r02`, `sigmas_r02` set once in `init_obs_data` (`astero_support.f90:605-622`).
    let obs_r = if ctrl.nl[0] > 0
        && (ctrl.weights.chi2_seismo_r_010_fraction > 0.0
            || ctrl.weights.chi2_seismo_r_02_fraction > 0.0)
    {
        eval_frequency_ratios_with_trimming(
            &ctrl.freq_target[0],
            &ctrl.freq_sigma[0],
            &ctrl.freq_target[1],
            &ctrl.freq_sigma[1],
            ctrl.delta_nu,
            true,
            0,
            0,
            0,
        )?
    } else {
        FrequencyRatiosR010::default()
    };
    let obs_ratios_n = obs_r.n;
    let (obs_l0_first_1b, obs_l1_first_1b) = if obs_ratios_n > 0 {
        (obs_r.l0_first + 1, obs_r.l1_first + 1)
    } else {
        (0, 0)
    };
    let mut obs_r02 = vec![f64::NAN; ctrl.nl[0]];
    let mut obs_r02_sigmas = vec![0.0_f64; ctrl.nl[0]];
    if ctrl.nl[0] > 0 && ctrl.weights.chi2_seismo_r_02_fraction > 0.0 {
        let obs_r2 = eval_r02_obs_with_indices(
            &ctrl.freq_target[0],
            &ctrl.freq_sigma[0],
            &ctrl.freq_target[1],
            &ctrl.freq_sigma[1],
            &ctrl.freq_target[2],
            &ctrl.freq_sigma[2],
            obs_ratios_n,
            obs_r.l0_first,
            obs_r.l1_first,
        );
        for (k, (&r, &s)) in
            obs_r2.ratios_r02.iter().zip(&obs_r2.sigmas_r02).enumerate()
        {
            if k < ctrl.nl[0] {
                obs_r02[k] = r;
                obs_r02_sigmas[k] = s;
            }
        }
    }
    if include_seismo_cols {
        for l in 0..4 {
            for j in 1..=ctrl.nl[l] {
                headers.push(format!("l{l}_order_{j}"));
                headers.push(format!("l{l}_obs_{j}"));
                headers.push(format!("l{l}_obs_sigma_{j}"));
                headers.push(format!("l{l}_freq_{j}"));
                headers.push(format!("l{l}_freq_corr_{j}"));
                headers.push(format!("l{l}_inertia_{j}"));
            }
        }
        for j in 1..=obs_ratios_n {
            headers.push(format!("r01_obs_{j}"));
            headers.push(format!("r01_obs_sigmas_{j}"));
            headers.push(format!("r01_{j}"));
            headers.push(format!("r10_obs_{j}"));
            headers.push(format!("r10_obs_sigmas_{j}"));
            headers.push(format!("r10_{j}"));
        }
        if ctrl.weights.chi2_seismo_r_02_fraction > 0.0 {
            for j in 1..=ctrl.nl[0] {
                headers.push(format!("r02_obs_{j}"));
                headers.push(format!("r02_obs_sigmas_{j}"));
                headers.push(format!("r02_{j}"));
            }
        }
    }
    let is_simplex = ctrl.search_type.trim().eq_ignore_ascii_case("simplex");
    if is_simplex {
        headers.push(String::from("step_type"));
    }

    for i in 1..=headers.len() {
        buf.push_str(&fmt_int_field(i, ifmt));
    }
    buf.push('\n');
    for h in &headers {
        buf.push_str(&fmt_txt_field(h, tfmt));
    }
    buf.push('\n');

    for &idx in &order {
        let s = &samples[idx];
        buf.push_str(&fmt_int_field(s.sample_number, ifmt));
        buf.push_str(&fmt_dbl_field(s.chi2, dfmt));
        for raw in &ctrl.param_names {
            let pname = raw.trim();
            if !pname.is_empty() {
                let v = param_slot_value(&s.params, pname).unwrap_or(0.0);
                buf.push_str(&fmt_dbl_field(v, dfmt));
            }
        }
        buf.push_str(&fmt_dbl_field(s.age_yr, dfmt));
        buf.push_str(&fmt_int_field(s.model_number, ifmt));
        for (c_idx, raw) in ctrl.constraint_names.iter().enumerate() {
            if !raw.trim().is_empty() {
                buf.push_str(&fmt_dbl_field(s.constraint_values[c_idx], dfmt));
            }
        }
        buf.push_str(&fmt_dbl_field(s.delta_nu_uhz, dfmt));
        buf.push_str(&fmt_dbl_field(s.nu_max_uhz, dfmt));
        buf.push_str(&fmt_dbl_field(s.surf_coef1, dfmt));
        buf.push_str(&fmt_dbl_field(s.surf_coef2, dfmt));
        buf.push_str(&fmt_dbl_field(s.chi2_seismo, dfmt));
        buf.push_str(&fmt_dbl_field(s.chi2_spectro, dfmt));
        for &n in &ctrl.nl {
            buf.push_str(&fmt_int_field(n, ifmt));
        }
        buf.push_str(&fmt_int_field(obs_ratios_n, ifmt));
        buf.push_str(&fmt_int_field(obs_l0_first_1b, ifmt));
        buf.push_str(&fmt_int_field(obs_l1_first_1b, ifmt));
        if include_seismo_cols {
            for l in 0..4 {
                for j in 0..ctrl.nl[l] {
                    let ord = s.model_orders[l].get(j).copied().unwrap_or(0);
                    let f_o =
                        ctrl.freq_target[l].get(j).copied().unwrap_or(0.0);
                    let f_s = ctrl.freq_sigma[l].get(j).copied().unwrap_or(0.0);
                    let f_m = s.model_freqs[l].get(j).copied().unwrap_or(0.0);
                    let f_c =
                        s.model_freqs_corr[l].get(j).copied().unwrap_or(0.0);
                    let ine =
                        s.model_inertias[l].get(j).copied().unwrap_or(0.0);
                    buf.push_str(&fmt_isize_field(ord, ifmt));
                    buf.push_str(&fmt_dbl_field(f_o, dfmt));
                    buf.push_str(&fmt_dbl_field(f_s, dfmt));
                    buf.push_str(&fmt_dbl_field(f_m, dfmt));
                    buf.push_str(&fmt_dbl_field(f_c, dfmt));
                    buf.push_str(&fmt_dbl_field(ine, dfmt));
                }
            }
            let mod_r01 = checked_sample_ratio_slice(
                &s.model_r01,
                obs_ratios_n,
                "model_r01",
                s.sample_number,
            )?;
            let mod_r10 = checked_sample_ratio_slice(
                &s.model_r10,
                obs_ratios_n,
                "model_r10",
                s.sample_number,
            )?;
            for j in 0..obs_ratios_n {
                buf.push_str(&fmt_dbl_field(obs_r.ratios_r01[j], dfmt));
                buf.push_str(&fmt_dbl_field(obs_r.sigmas_r01[j], dfmt));
                buf.push_str(&fmt_dbl_field(
                    mod_r01.map_or(0.0, |v| v[j]),
                    dfmt,
                ));
                buf.push_str(&fmt_dbl_field(obs_r.ratios_r10[j], dfmt));
                buf.push_str(&fmt_dbl_field(obs_r.sigmas_r10[j], dfmt));
                buf.push_str(&fmt_dbl_field(
                    mod_r10.map_or(0.0, |v| v[j]),
                    dfmt,
                ));
            }
            if ctrl.weights.chi2_seismo_r_02_fraction > 0.0 {
                let mod_r02 = checked_sample_ratio_slice(
                    &s.model_r02,
                    ctrl.nl[0],
                    "model_r02",
                    s.sample_number,
                )?;
                for j in 0..ctrl.nl[0] {
                    buf.push_str(&fmt_dbl_field(obs_r02[j], dfmt));
                    buf.push_str(&fmt_dbl_field(obs_r02_sigmas[j], dfmt));
                    buf.push_str(&fmt_dbl_field(
                        mod_r02.map_or(0.0, |v| v[j]),
                        dfmt,
                    ));
                }
            }
        }
        if is_simplex {
            let label = s.op_code.map_or("", SimplexOp::info_str);
            buf.push_str(&fmt_txt_field(label, tfmt));
        }
        buf.push('\n');
    }

    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| {
            StarError::IoError(format!(
                "failed creating output directory '{}': {e}",
                parent.display()
            ))
        })?;
    }
    fs::write(out_path, buf).map_err(|e| {
        StarError::IoError(format!(
            "failed writing search results '{}': {e}",
            out_path.display()
        ))
    })
}

/// Reads MESA-format sample results from file for `restart_scan_grid_from_file`
/// and `restart_simplex_from_file` (`astero/public/astero_def.f90:1506-1708`).
pub(crate) fn read_samples_from_file(
    path: &Path,
    ctrl: &AsteroSearchControls,
) -> Result<Vec<AsteroSampleResult>, StarError> {
    let text = fs::read_to_string(path).map_err(|e| {
        StarError::IoError(format!(
            "failed reading samples file '{}': {e}",
            path.display()
        ))
    })?;
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 6 {
        return Err(StarError::InvalidInput(format!(
            "samples file '{}' has fewer than 6 header lines",
            path.display()
        )));
    }
    let num_samples: usize = lines[2]
        .split_whitespace()
        .next()
        .ok_or_else(|| {
            StarError::InvalidInput(format!(
                "missing sample count on line 3 of '{}'",
                path.display()
            ))
        })?
        .parse()
        .map_err(|e| {
            StarError::InvalidInput(format!(
                "invalid sample count on line 3 of '{}': {e}",
                path.display()
            ))
        })?;

    let (_, iw, _) =
        parse_width_and_prec(&ctrl.astero_results_int_format, 26, 0);
    let (_, dw, _) =
        parse_width_and_prec(&ctrl.astero_results_dbl_format, 26, 16);

    let active_param_names: Vec<&str> = ctrl
        .param_names
        .iter()
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    let active_constraint_indices: Vec<usize> = ctrl
        .constraint_names
        .iter()
        .enumerate()
        .filter_map(|(i, s)| (!s.trim().is_empty()).then_some(i))
        .collect();

    let parse_f64_tok = |s: &str, col_name: &str| -> Result<f64, StarError> {
        let norm = s.trim().replace(['D', 'd'], "E");
        norm.parse::<f64>().map_err(|e| {
            StarError::InvalidInput(format!(
                "failed parsing float '{s}' for {col_name} in '{}': {e}",
                path.display()
            ))
        })
    };

    let mut samples = Vec::with_capacity(num_samples);
    for (row_idx, raw_line) in
        lines.iter().skip(6).take(num_samples).enumerate()
    {
        let toks = split_sample_row_tokens(
            raw_line,
            iw,
            dw,
            active_param_names.len(),
            active_constraint_indices.len(),
        )?;
        let mut cursor = 0usize;
        let next_tok = |c: &mut usize| -> Result<&str, StarError> {
            let t = toks.get(*c).ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "truncated sample row {} in '{}'",
                    row_idx + 1,
                    path.display()
                ))
            })?;
            *c += 1;
            Ok(t.as_str())
        };
        let sample_number: usize =
            next_tok(&mut cursor)?.parse().map_err(|e| {
                StarError::InvalidInput(format!(
                    "invalid sample_number in '{}': {e}",
                    path.display()
                ))
            })?;
        let chi2 = parse_f64_tok(next_tok(&mut cursor)?, "chi2")?;
        let mut params = ctrl.first_params();
        for pname in &active_param_names {
            let val = parse_f64_tok(next_tok(&mut cursor)?, pname)?;
            set_param_slot(&mut params, pname, val);
        }
        let age_yr = parse_f64_tok(next_tok(&mut cursor)?, "age")?;
        let model_number: usize =
            next_tok(&mut cursor)?.parse().map_err(|e| {
                StarError::InvalidInput(format!(
                    "invalid model_number in '{}': {e}",
                    path.display()
                ))
            })?;
        let mut constraint_values = [0.0_f64; MAX_CONSTRAINTS];
        for &ci in &active_constraint_indices {
            constraint_values[ci] =
                parse_f64_tok(next_tok(&mut cursor)?, "constraint")?;
        }
        let delta_nu_uhz = parse_f64_tok(next_tok(&mut cursor)?, "delta_nu")?;
        let nu_max_uhz = parse_f64_tok(next_tok(&mut cursor)?, "nu_max")?;
        let surf_coef1 = parse_f64_tok(next_tok(&mut cursor)?, "surf_coef1")?;
        let surf_coef2 = parse_f64_tok(next_tok(&mut cursor)?, "surf_coef2")?;
        let chi2_seismo = parse_f64_tok(next_tok(&mut cursor)?, "chi2_seismo")?;
        let chi2_spectro =
            parse_f64_tok(next_tok(&mut cursor)?, "chi2_spectro")?;
        let mut nl_row = [0usize; 4];
        for slot in &mut nl_row {
            *slot = next_tok(&mut cursor)?.parse().unwrap_or(0);
        }
        let ratios_n: usize = next_tok(&mut cursor)?.parse().unwrap_or(0);
        let ratios_l0_first_raw: usize =
            next_tok(&mut cursor)?.parse().unwrap_or(0);
        let ratios_l1_first_raw: usize =
            next_tok(&mut cursor)?.parse().unwrap_or(0);
        let (ratios_l0_first, ratios_l1_first) = if ratios_n > 0 {
            (
                ratios_l0_first_raw.saturating_sub(1),
                ratios_l1_first_raw.saturating_sub(1),
            )
        } else {
            (ratios_l0_first_raw, ratios_l1_first_raw)
        };

        let mut model_freqs: [Vec<f64>; 4] = Default::default();
        let mut model_freqs_corr: [Vec<f64>; 4] = Default::default();
        let mut model_inertias: [Vec<f64>; 4] = Default::default();
        let mut model_orders: [Vec<isize>; 4] = Default::default();
        let mut obs_r01 = Vec::new();
        let mut obs_r01_sigmas = Vec::new();
        let mut model_r01 = Vec::new();
        let mut obs_r10 = Vec::new();
        let mut obs_r10_sigmas = Vec::new();
        let mut model_r10 = Vec::new();
        let mut obs_r02 = Vec::new();
        let mut obs_r02_sigmas = Vec::new();
        let mut model_r02 = Vec::new();
        if ctrl.weights.chi2_seismo_fraction > 0.0
            && cursor + 6 * nl_row.iter().sum::<usize>() <= toks.len()
        {
            for l in 0..4 {
                for _ in 0..nl_row[l] {
                    let ord: isize =
                        next_tok(&mut cursor)?.parse().unwrap_or(0);
                    let _f_obs = parse_f64_tok(next_tok(&mut cursor)?, "obs")?;
                    let _f_sig = parse_f64_tok(next_tok(&mut cursor)?, "sig")?;
                    let f_m = parse_f64_tok(next_tok(&mut cursor)?, "freq")?;
                    let f_c =
                        parse_f64_tok(next_tok(&mut cursor)?, "freq_corr")?;
                    let ine = parse_f64_tok(next_tok(&mut cursor)?, "inertia")?;
                    model_orders[l].push(ord);
                    model_freqs[l].push(f_m);
                    model_freqs_corr[l].push(f_c);
                    model_inertias[l].push(ine);
                }
            }
            if cursor + 6 * ratios_n <= toks.len() {
                for _ in 0..ratios_n {
                    obs_r01.push(parse_f64_tok(
                        next_tok(&mut cursor)?,
                        "r01_obs",
                    )?);
                    obs_r01_sigmas.push(parse_f64_tok(
                        next_tok(&mut cursor)?,
                        "r01_obs_sigmas",
                    )?);
                    model_r01
                        .push(parse_f64_tok(next_tok(&mut cursor)?, "r01")?);
                    obs_r10.push(parse_f64_tok(
                        next_tok(&mut cursor)?,
                        "r10_obs",
                    )?);
                    obs_r10_sigmas.push(parse_f64_tok(
                        next_tok(&mut cursor)?,
                        "r10_obs_sigmas",
                    )?);
                    model_r10
                        .push(parse_f64_tok(next_tok(&mut cursor)?, "r10")?);
                }
            }
            if ctrl.weights.chi2_seismo_r_02_fraction > 0.0
                && cursor + 3 * nl_row[0] <= toks.len()
            {
                for _ in 0..nl_row[0] {
                    obs_r02.push(parse_f64_tok(
                        next_tok(&mut cursor)?,
                        "r02_obs",
                    )?);
                    obs_r02_sigmas.push(parse_f64_tok(
                        next_tok(&mut cursor)?,
                        "r02_obs_sigmas",
                    )?);
                    model_r02
                        .push(parse_f64_tok(next_tok(&mut cursor)?, "r02")?);
                }
            }
        }
        let op_code = if ctrl.search_type.trim().eq_ignore_ascii_case("simplex")
        {
            next_tok(&mut cursor)
                .ok()
                .and_then(SimplexOp::from_info_str)
        } else {
            None
        };
        samples.push(AsteroSampleResult {
            sample_number,
            params,
            model_number,
            age_yr,
            teff: 0.0,
            logg: 0.0,
            log_l: 0.0,
            log_r: 0.0,
            constraint_values,
            delta_nu_uhz,
            nu_max_uhz,
            a_div_r: if ctrl.correction_scheme.eq_ignore_ascii_case("kjeldsen")
            {
                surf_coef1
            } else {
                -1.0
            },
            correction_r: if ctrl
                .correction_scheme
                .eq_ignore_ascii_case("kjeldsen")
            {
                surf_coef2
            } else {
                -1.0
            },
            chi2,
            chi2_seismo,
            chi2_spectro,
            chi2_radial: 0.0,
            chi2_r010: 0.0,
            chi2_r02: 0.0,
            model_freqs,
            model_freqs_corr,
            model_inertias,
            model_orders,
            surf_coef1,
            surf_coef2,
            ratios_n,
            ratios_l0_first,
            ratios_l1_first,
            obs_r01,
            obs_r01_sigmas,
            model_r01,
            obs_r10,
            obs_r10_sigmas,
            model_r10,
            obs_r02,
            obs_r02_sigmas,
            model_r02,
            model_freqs_alt_up: Default::default(),
            model_freqs_corr_alt_up: Default::default(),
            model_inertias_alt_up: Default::default(),
            model_orders_alt_up: Default::default(),
            model_freqs_alt_down: Default::default(),
            model_freqs_corr_alt_down: Default::default(),
            model_inertias_alt_down: Default::default(),
            model_orders_alt_down: Default::default(),
            op_code,
            freq_corr_applied: false,
        });
    }
    if samples.len() != num_samples {
        return Err(StarError::InvalidInput(format!(
            "expected {num_samples} samples in '{}', parsed {}",
            path.display(),
            samples.len()
        )));
    }
    Ok(samples)
}

fn split_sample_row_tokens(
    line: &str,
    iw: usize,
    dw: usize,
    n_params: usize,
    n_constraints: usize,
) -> Result<Vec<String>, StarError> {
    let ws: Vec<String> = line.split_whitespace().map(str::to_string).collect();
    let min_cols = 17 + n_params + n_constraints;
    if ws.len() >= min_cols {
        return Ok(ws);
    }
    let bytes = line.as_bytes();
    let mut out = Vec::new();
    let mut pos = 0usize;
    let take = |pos: &mut usize, w: usize, out: &mut Vec<String>| -> bool {
        if *pos + w > bytes.len() {
            return false;
        }
        let s = String::from_utf8_lossy(&bytes[*pos..*pos + w])
            .trim()
            .to_string();
        *pos += w;
        out.push(s);
        true
    };
    if !(take(&mut pos, iw, &mut out) && take(&mut pos, dw, &mut out)) {
        return Err(StarError::InvalidInput(String::from(
            "unable to parse sample results row",
        )));
    }
    for _ in 0..n_params {
        let _ = take(&mut pos, dw, &mut out);
    }
    let _ = take(&mut pos, dw, &mut out);
    let _ = take(&mut pos, iw, &mut out);
    for _ in 0..n_constraints {
        let _ = take(&mut pos, dw, &mut out);
    }
    for _ in 0..6 {
        let _ = take(&mut pos, dw, &mut out);
    }
    for _ in 0..7 {
        let _ = take(&mut pos, iw, &mut out);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    #[test]
    fn write_and_read_search_results_table_preserves_step_type_and_ratios() {
        use super::{read_samples_from_file, write_search_results_table};
        use crate::eval::sample::AsteroSampleResult;
        use crate::inlist::controls::{
            AsteroParamSet, AsteroSearchControls, MAX_CONSTRAINTS,
        };
        use spyres_num::SimplexOp;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static SEQ: AtomicUsize = AtomicUsize::new(1);
        let dir = std::env::temp_dir().join(format!(
            "spyres_astero_860_tbl_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("simplex_results.data");

        let mut ctrl = AsteroSearchControls {
            search_type: String::from("simplex"),
            delta_nu: 157.0,
            nl: [6, 7, 6, 0],
            ..AsteroSearchControls::default()
        };
        ctrl.param_names[0] = String::from("initial_mass");
        ctrl.indexed_params[0].vary = true;
        ctrl.weights.chi2_seismo_fraction = 0.667;
        ctrl.weights.chi2_seismo_r_02_fraction = 0.5;
        ctrl.freq_target[0] = vec![
            3223.0092, 3373.5686, 3524.4001, 3675.2321, 3826.1363, 3977.6098,
        ];
        ctrl.freq_sigma[0] = vec![0.2; 6];
        ctrl.freq_target[1] = vec![
            3142.8886, 3293.3513, 3444.3341, 3595.1199, 3746.1932, 3897.3967,
            4049.0662,
        ];
        ctrl.freq_sigma[1] = vec![0.2; 7];
        ctrl.freq_target[2] =
            vec![3210.0, 3360.0, 3510.0, 3660.0, 3810.0, 3960.0];
        ctrl.freq_sigma[2] = vec![0.2; 6];

        // Sample 1 intentionally leaves per-sample ratio metadata empty/zero
        // (as when a track fails before ratio evaluation) to verify the results
        // table uses global observed `ratios_n`, `ratios_l0_first`,
        // `ratios_l1_first`, `r01_obs_*`, and `r02_obs_*` (`astero_def.f90:1192-1236`).
        let s1 = AsteroSampleResult {
            sample_number: 1,
            params: AsteroParamSet {
                initial_mass: 1.0,
                initial_y: 0.27,
                initial_feh: 0.0,
                alpha: 1.8,
                f_ov: 0.0,
                my_param1: 0.0,
                my_param2: 0.0,
                my_param3: 0.0,
            },
            model_number: 100,
            age_yr: 1.0e8,
            teff: 5700.0,
            logg: 4.4,
            log_l: 0.0,
            log_r: 0.0,
            constraint_values: [0.0; MAX_CONSTRAINTS],
            delta_nu_uhz: 150.0,
            nu_max_uhz: 3500.0,
            a_div_r: -1.0,
            correction_r: -1.0,
            chi2: 2.0,
            chi2_seismo: 2.0,
            chi2_spectro: 0.0,
            chi2_radial: 2.0,
            chi2_r010: 0.0,
            chi2_r02: 0.0,
            model_freqs: [
                vec![3223.1; 6],
                vec![3142.9; 7],
                vec![3210.1; 6],
                vec![],
            ],
            model_freqs_corr: [
                vec![3223.1; 6],
                vec![3142.9; 7],
                vec![3210.1; 6],
                vec![],
            ],
            model_inertias: [
                vec![1.0e-8; 6],
                vec![1.0e-8; 7],
                vec![1.0e-8; 6],
                vec![],
            ],
            model_orders: [vec![20; 6], vec![19; 7], vec![19; 6], vec![]],
            surf_coef1: 0.0,
            surf_coef2: 0.0,
            ratios_n: 0,
            ratios_l0_first: 0,
            ratios_l1_first: 0,
            obs_r01: Vec::new(),
            obs_r01_sigmas: Vec::new(),
            model_r01: Vec::new(),
            obs_r10: Vec::new(),
            obs_r10_sigmas: Vec::new(),
            model_r10: Vec::new(),
            obs_r02: Vec::new(),
            obs_r02_sigmas: Vec::new(),
            model_r02: Vec::new(),
            model_freqs_alt_up: Default::default(),
            model_freqs_corr_alt_up: Default::default(),
            model_inertias_alt_up: Default::default(),
            model_orders_alt_up: Default::default(),
            model_freqs_alt_down: Default::default(),
            model_freqs_corr_alt_down: Default::default(),
            model_inertias_alt_down: Default::default(),
            model_orders_alt_down: Default::default(),
            op_code: Some(SimplexOp::Initial),
            freq_corr_applied: false,
        };
        let mut s2 = s1.clone();
        s2.sample_number = 2;
        s2.chi2 = 1.0;
        s2.ratios_n = 4;
        s2.ratios_l0_first = 0;
        s2.ratios_l1_first = 1;
        s2.model_r01 = vec![f64::NAN; 4];
        s2.model_r10 = vec![f64::NAN; 4];
        s2.model_r02 = vec![0.092; 6];
        s2.op_code = Some(SimplexOp::Reflect);

        write_search_results_table(
            &path,
            &ctrl,
            &[s1.clone(), s2.clone()],
            None,
        )
        .expect("write table");
        let txt = std::fs::read_to_string(&path).expect("read table");
        assert!(txt.contains("reflect"));
        assert!(txt.contains("initial"));
        let hdr_line = txt.lines().nth(5).expect("header row");
        let row1: Vec<&str> = txt
            .lines()
            .nth(6)
            .expect("row 1 (s2)")
            .split_whitespace()
            .collect();
        let row2: Vec<&str> = txt
            .lines()
            .nth(7)
            .expect("row 2 (failed s1)")
            .split_whitespace()
            .collect();
        let hdrs: Vec<&str> = hdr_line.split_whitespace().collect();
        let i_rn = hdrs.iter().position(|&h| h == "ratios_n").expect("rn");
        let i_l0 = hdrs
            .iter()
            .position(|&h| h == "ratios_l0_first")
            .expect("l0");
        let i_l1 = hdrs
            .iter()
            .position(|&h| h == "ratios_l1_first")
            .expect("l1");
        let i_r01_obs = hdrs
            .iter()
            .position(|&h| h == "r01_obs_1")
            .expect("r01_obs_1");
        let i_r01 = hdrs.iter().position(|&h| h == "r01_1").expect("r01_1");
        for row in [&row1, &row2] {
            assert_eq!(row[i_rn], "4");
            assert_eq!(row[i_l0], "1");
            assert_eq!(row[i_l1], "2");
            assert!(row[i_r01_obs].starts_with("3.15261904"));
        }
        assert_eq!(row1[i_r01], "NaN");
        // Failed sample `s1` (`model_r01` empty) prints `0.0`, matching
        // `zero_best_info` (`astero/private/astero_run_support.f90:243,517,
        // 1036-1038,1121-1123`) before `save_best_for_sample`.
        assert_eq!(row2[i_r01], "0.0000000000000000E+00");

        let parsed = read_samples_from_file(&path, &ctrl).expect("roundtrip");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].ratios_n, 4);
        assert_eq!(parsed[0].ratios_l0_first, 0);
        assert_eq!(parsed[0].ratios_l1_first, 1);
        assert_eq!(parsed[1].ratios_n, 4);
        assert_eq!(parsed[0].op_code, Some(SimplexOp::Reflect));
        assert_eq!(parsed[1].op_code, Some(SimplexOp::Initial));

        // Partial non-empty `model_r01` length < `obs_ratios_n` errors explicitly.
        let mut bad = s2.clone();
        bad.model_r01 = vec![0.03; 2];
        assert!(write_search_results_table(&path, &ctrl, &[bad], None).is_err());

        // `nl(1) == 0` with `chi2_seismo_r_02_fraction > 0` matches `init_obs_data`
        // (`astero_support.f90:605-622`), emitting `ratios_n = 0` and `NaN` r02_obs.
        let mut ctrl_nol1 = ctrl.clone();
        ctrl_nol1.nl[1] = 0;
        ctrl_nol1.freq_target[1].clear();
        ctrl_nol1.freq_sigma[1].clear();
        let nol1_path = dir.join("nol1_results.data");
        write_search_results_table(&nol1_path, &ctrl_nol1, &[s1], None)
            .expect("nl1 == 0 table");
        let nol1_txt = std::fs::read_to_string(&nol1_path).expect("read nol1");
        assert!(nol1_txt.contains("NaN"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
