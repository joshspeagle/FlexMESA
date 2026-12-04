// SPDX-License-Identifier: GPL-3.0-or-later
//! Asteroseismic surface-effect frequency correction routines.
//!
//! Implements all five upstream Fortran MESA surface correction schemes:
//! 1. `"kjeldsen"`: Kjeldsen, Bedding & Christensen-Dalsgaard (2008).
//! 2. `"cubic"` / `"bg14_1"`: Ball & Gizon (2014) 1-term $a_3 \nu^3 / \mathcal{I}$.
//! 3. `"combined"` / `"bg14_2"`: Ball & Gizon (2014) 2-term.
//! 4. `"power_law"`: Ball & Gizon (2017) free power-law $a(\nu/\nu_{\max})^b / Q_{nl}$.
//! 5. `"sonoi"`: Sonoi et al. (2015) modified Lorentzian.
//!
//! Corresponds to `astero/private/astero_support.f90:702-1341`.

use spyres_autodiff::DualOrder1;
use spyres_math::{pow, pow3, powm1};
use spyres_star::controls::controls::StarError;

use crate::scaling::{DELTA_NU_SUN, NU_MAX_SUN};

/// Linearly interpolates radial ($l=0$) mode inertia $\mathcal{I}_0(\nu)$ at
/// arbitrary frequency `freq` ($\mu\mathrm{Hz}$), clamping to endpoint values
/// outside $[\nu_{0,1}, \nu_{0,N_0}]$ and returning `0.0` when $N_0 = 0$.
///
/// Corresponds to `interpolate_l0_inertia` in `astero_support.f90:702-724`.
#[must_use]
pub fn interpolate_l0_inertia(
    freq: f64,
    l0_freqs: &[f64],
    l0_inertias: &[f64],
) -> f64 {
    let n = l0_freqs.len().min(l0_inertias.len());
    if n == 0 {
        // `astero_support.f90:706-707`: `inertia = 0; if (nl(0) == 0) return`.
        return 0.0;
    }
    if n == 1 || freq <= l0_freqs[0] {
        return l0_inertias[0];
    }
    if freq >= l0_freqs[n - 1] {
        return l0_inertias[n - 1];
    }
    for i in 0..(n - 1) {
        if freq >= l0_freqs[i] && freq <= l0_freqs[i + 1] {
            let df = (l0_freqs[i + 1] - l0_freqs[i]).max(1.0e-30);
            let frac = (freq - l0_freqs[i]) / df;
            return (1.0 - frac) * l0_inertias[i] + frac * l0_inertias[i + 1];
        }
    }
    l0_inertias[n - 1]
}

/// Estimates radial orders `l0_n_obs` using upstream MESA `init_obs_data`
/// (`astero_support.f90:655-664`), falling back to `floor(nu_0 / delta_nu)` when
/// `nu_max <= 0`.
#[must_use]
pub fn estimate_l0_n_obs_with_numax(
    l0_obs_freqs: &[f64],
    delta_nu: f64,
    nu_max: f64,
    delta_nu_sun: f64,
    nu_max_sun: f64,
) -> Vec<f64> {
    if l0_obs_freqs.is_empty() || delta_nu <= 0.0 {
        return Vec::new();
    }
    if nu_max > 0.0 && delta_nu_sun > 0.0 && nu_max_sun > 0.0 {
        let range = l0_obs_freqs[l0_obs_freqs.len() - 1] - l0_obs_freqs[0];
        let norders =
            ((range / delta_nu + 0.5).trunc() as isize + 1).max(1) as usize;
        let nmax =
            (nu_max / delta_nu) * (delta_nu_sun / nu_max_sun) * 22.6 - 1.6;
        let n1 = (nmax - (((norders - 1) / 2) as f64)).trunc() as isize;
        return l0_obs_freqs
            .iter()
            .take(norders.min(l0_obs_freqs.len()))
            .enumerate()
            .map(|(i, &f)| {
                if i == 0 {
                    n1 as f64
                } else {
                    let offset = ((f - l0_obs_freqs[0]) / delta_nu + 0.5)
                        .trunc() as isize;
                    (n1 + offset) as f64
                }
            })
            .collect();
    }
    let n_first = (l0_obs_freqs[0] / delta_nu).trunc();
    (0..l0_obs_freqs.len())
        .map(|j| n_first + (j as f64))
        .collect()
}

/// Estimates radial orders `l0_n_obs(j)` when omitted (`astero_support.f90:655-664`).
#[must_use]
pub fn estimate_l0_n_obs(l0_obs_freqs: &[f64], delta_nu: f64) -> Vec<f64> {
    estimate_l0_n_obs_with_numax(
        l0_obs_freqs,
        delta_nu,
        -1.0,
        DELTA_NU_SUN,
        NU_MAX_SUN,
    )
}

/// Maps internal fitted surface-correction coefficients to upstream exported
/// `(surf_coef1, surf_coef2)` (`astero/private/astero_support.f90:1280-1334`).
#[must_use]
pub fn eval_surf_coefs(
    scheme: &str,
    primary: f64,
    secondary: f64,
    model_nu_max: f64,
    nu_max_sun: f64,
) -> (f64, f64) {
    match scheme.trim().to_ascii_lowercase().as_str() {
        "kjeldsen" | "power_law" | "sonoi" => (primary, secondary),
        "cubic" => {
            let ratio = if nu_max_sun > 0.0 && model_nu_max > 0.0 {
                5000.0 * model_nu_max / nu_max_sun
            } else {
                5000.0
            };
            (primary * spyres_math::pow3(ratio), 0.0)
        }
        "combined" => {
            let ratio = if nu_max_sun > 0.0 && model_nu_max > 0.0 {
                5000.0 * model_nu_max / nu_max_sun
            } else {
                5000.0
            };
            (primary * spyres_math::pow3(ratio), secondary / ratio)
        }
        _ => (0.0, 0.0),
    }
}

/// Computes Kjeldsen surface-correction metadata `(dnu_mod, a_div_r, correction_r)`
/// matching `get_one_el_info(0)` (`astero_support.f90:182-215`) and the `-1`
/// initial sentinels in `do_astero_extras_check_model` (`extras_support.f90:78-79`).
///
/// # Errors
///
/// Returns `StarError::InvalidInput` when `norders < nl(0)` leaves
/// `l0_n_obs(norders+1..nl(0))` unset in `astero_support.f90:660-663`
/// (`DECISIONS #43`, `#169`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_kjeldsen_params_with_solar(
    l0_obs_freqs: &[f64],
    l0_model_freqs: &[f64],
    l0_orders: &[f64],
    delta_nu_obs: f64,
    nu_max: f64,
    b_power: f64,
    correction_factor: f64,
    delta_nu_sun: f64,
    nu_max_sun: f64,
) -> Result<(Option<f64>, f64, f64), StarError> {
    let n0 = l0_obs_freqs.len().min(l0_model_freqs.len());
    if n0 == 0
        || correction_factor <= 0.0
        || delta_nu_obs <= 0.0
        || nu_max <= 0.0
    {
        return Ok((None, -1.0, -1.0));
    }
    let est_orders;
    let orders_slice = if l0_orders.len() >= n0 && l0_orders[0] > 0.0 {
        &l0_orders[..n0]
    } else {
        est_orders = estimate_l0_n_obs_with_numax(
            &l0_obs_freqs[..n0],
            delta_nu_obs,
            nu_max,
            delta_nu_sun,
            nu_max_sun,
        );
        &est_orders
    };
    if orders_slice.len() < n0 {
        return Err(StarError::InvalidInput(format!(
            "kjeldsen radial order estimation yielded {} orders for nl(0)={n0} \
             (norders < nl(0) leaves l0_n_obs(norders+1..nl(0)) unset in \
             astero/private/astero_support.f90:660-663; DECISIONS #43, #169)",
            orders_slice.len()
        )));
    }
    let (mut cnt, mut sum_obs, mut sum_mod, mut sum_n) =
        (0usize, 0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n0 {
        if l0_obs_freqs[i] < 0.0 {
            continue;
        }
        cnt += 1;
        sum_obs += l0_obs_freqs[i];
        sum_mod += l0_model_freqs[i];
        sum_n += orders_slice[i];
    }
    if cnt == 0 {
        return Ok((None, -1.0, -1.0));
    }
    let avg_obs = sum_obs / (cnt as f64);
    if avg_obs <= 0.0 || avg_obs.is_nan() {
        return Ok((None, -1.0, -1.0));
    }
    let avg_mod = sum_mod / (cnt as f64);
    let avg_n = sum_n / (cnt as f64);
    let (mut sum_1, mut sum_2, mut sum_nu_b) = (0.0_f64, 0.0_f64, 0.0_f64);
    for i in 0..n0 {
        if l0_obs_freqs[i] < 0.0 {
            continue;
        }
        let dn = orders_slice[i] - avg_n;
        sum_1 += (l0_model_freqs[i] - avg_mod) * dn;
        sum_2 += dn * dn;
        sum_nu_b += pow(l0_obs_freqs[i] / nu_max, b_power);
    }
    if sum_2 == 0.0 || sum_nu_b == 0.0 {
        return Ok((None, -1.0, -1.0));
    }
    let dnu_mod = sum_1 / sum_2;
    let denom_r = b_power * avg_mod / avg_obs - dnu_mod / delta_nu_obs;
    let r_scale = (b_power - 1.0) / denom_r;
    if r_scale <= 0.0 {
        return Ok((Some(dnu_mod), -1.0, r_scale));
    }
    let a_val = (avg_obs - r_scale * avg_mod).min(0.0) * (n0 as f64) / sum_nu_b;
    let a_div_r = a_val / r_scale;
    Ok((Some(dnu_mod), a_div_r, r_scale))
}

/// Evaluates the Kjeldsen (2008) parameters `(dnu_mod, a_div_r, correction_r)`
/// and shifted frequencies (`astero_support.f90:182-215, 727-777`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_kjeldsen_corr_with_solar(
    l0_obs_freqs: &[f64],
    l0_model_freqs: &[f64],
    l0_inertias: &[f64],
    l0_orders: &[f64],
    delta_nu_obs: f64,
    all_model_freqs: &[f64],
    all_inertias: &[f64],
    nu_max: f64,
    b_power: f64,
    correction_factor: f64,
    delta_nu_sun: f64,
    nu_max_sun: f64,
) -> Result<(Vec<f64>, Option<f64>, f64, f64), StarError> {
    let n0 = l0_obs_freqs.len().min(l0_model_freqs.len());
    let (dnu_mod, a_div_r, r_scale) = eval_kjeldsen_params_with_solar(
        l0_obs_freqs,
        l0_model_freqs,
        l0_orders,
        delta_nu_obs,
        nu_max,
        b_power,
        correction_factor,
        delta_nu_sun,
        nu_max_sun,
    )?;
    let corr = all_model_freqs
        .iter()
        .enumerate()
        .map(|(idx, &f_mod)| {
            // `get_kjeldsen_radial_freq_corr` / `get_kjeldsen_nonradial_freq_corr`
            // (`astero_support.f90:739-747, 764-775`) test only
            // `b > 0 .and. correction_factor > 0 .and. freq > 0` (plus
            // `l0_obs(i) < 0` when `check_obs`, and `nl(0) > 0` for non-radial).
            if correction_factor <= 0.0
                || b_power <= 0.0
                || f_mod <= 0.0
                || (idx < l0_obs_freqs.len() && l0_obs_freqs[idx] < 0.0)
            {
                return f_mod;
            }
            let is_l0 =
                idx < n0 && (f_mod - l0_model_freqs[idx]).abs() <= 1e-12;
            if !is_l0 && n0 == 0 {
                return f_mod;
            }
            let q_nl = if is_l0 {
                1.0
            } else if idx < all_inertias.len() && !l0_model_freqs.is_empty() {
                let e0 =
                    interpolate_l0_inertia(f_mod, l0_model_freqs, l0_inertias);
                (all_inertias[idx] / e0.max(1.0e-30)).max(1.0e-30)
            } else {
                1.0
            };
            f_mod
                + correction_factor
                    * (a_div_r / q_nl)
                    * pow(f_mod / nu_max, b_power)
        })
        .collect();
    Ok((corr, dnu_mod, a_div_r, r_scale))
}

/// Evaluates the Kjeldsen, Bedding & Christensen-Dalsgaard (2008) radial
/// surface-effect parameters `(a_div_r, r_scale)` and corrected frequencies
/// (`astero_support.f90:182-215, 727-777`).
#[allow(clippy::too_many_arguments)]
pub fn try_eval_kjeldsen_corr(
    l0_obs_freqs: &[f64],
    l0_model_freqs: &[f64],
    l0_inertias: &[f64],
    l0_orders: &[f64],
    delta_nu_obs: f64,
    all_model_freqs: &[f64],
    all_inertias: &[f64],
    nu_max: f64,
    b_power: f64,
    correction_factor: f64,
) -> Result<(Vec<f64>, f64, f64), StarError> {
    let (corr, _, a_div_r, r_scale) = eval_kjeldsen_corr_with_solar(
        l0_obs_freqs,
        l0_model_freqs,
        l0_inertias,
        l0_orders,
        delta_nu_obs,
        all_model_freqs,
        all_inertias,
        nu_max,
        b_power,
        correction_factor,
        DELTA_NU_SUN,
        NU_MAX_SUN,
    )?;
    Ok((corr, a_div_r, r_scale))
}

/// Evaluates the Kjeldsen, Bedding & Christensen-Dalsgaard (2008) radial
/// surface-effect parameters `(a_div_r, r_scale)` and corrected frequencies
/// (`astero_support.f90:182-215, 727-777`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_kjeldsen_corr(
    l0_obs_freqs: &[f64],
    l0_model_freqs: &[f64],
    l0_inertias: &[f64],
    l0_orders: &[f64],
    delta_nu_obs: f64,
    all_model_freqs: &[f64],
    all_inertias: &[f64],
    nu_max: f64,
    b_power: f64,
    correction_factor: f64,
) -> (Vec<f64>, f64, f64) {
    try_eval_kjeldsen_corr(
        l0_obs_freqs,
        l0_model_freqs,
        l0_inertias,
        l0_orders,
        delta_nu_obs,
        all_model_freqs,
        all_inertias,
        nu_max,
        b_power,
        correction_factor,
    )
    .expect("eval_kjeldsen_corr: valid radial order inputs")
}

/// Evaluates the Ball & Gizon (2014) 1-term cubic surface correction (`astero_support.f90:865-927`).
#[must_use]
pub fn eval_cubic_corr(
    obs_freqs: &[f64],
    obs_sigmas: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    correction_factor: f64,
) -> (Vec<f64>, f64) {
    let n = obs_freqs
        .len()
        .min(obs_sigmas.len())
        .min(model_freqs.len())
        .min(model_inertias.len());
    let (mut xtx, mut xty) = (0.0_f64, 0.0_f64);
    for i in 0..n {
        let f_m = model_freqs[i];
        let sig = obs_sigmas[i].max(1.0e-30);
        let ine = model_inertias[i].max(1.0e-30);
        let x_i = (f_m * f_m * f_m) / (ine * sig);
        let y_i = (obs_freqs[i] - f_m) / sig;
        xtx += x_i * x_i;
        xty += x_i * y_i;
    }
    let a3 = if xtx > 0.0 { xty / xtx } else { 0.0 };
    let corr = (0..n)
        .map(|i| {
            let f_m = model_freqs[i];
            f_m + correction_factor * a3 * (f_m * f_m * f_m)
                / model_inertias[i].max(1.0e-30)
        })
        .collect();
    (corr, a3)
}

/// Evaluates the Ball & Gizon (2014) 2-term inverse + cubic surface correction (`astero_support.f90:929-1007`).
/// Fits the two-term combined Ball & Gizon (2014) surface correction
/// ($a_{-1} \nu^{-1} + a_3 \nu^3$) matching `get_combined_all_freq_corr` in
/// `astero/private/astero_support.f90:929-986`.
#[must_use]
pub fn eval_combined_corr(
    obs_freqs: &[f64],
    obs_sigmas: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    correction_factor: f64,
) -> (Vec<f64>, f64, f64) {
    let n = obs_freqs
        .len()
        .min(obs_sigmas.len())
        .min(model_freqs.len())
        .min(model_inertias.len());
    let (mut xtx_11, mut xtx_12, mut xtx_22) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut xty_1, mut xty_2) = (0.0_f64, 0.0_f64);
    for i in 0..n {
        let f_m = model_freqs[i];
        let ine = model_inertias[i];
        let sig = obs_sigmas[i];
        let x1 = powm1(f_m) / ine / sig;
        let x2 = pow3(f_m) / ine / sig;
        let y = (obs_freqs[i] - f_m) / sig;
        xtx_11 += x1 * x1;
        xtx_12 += x1 * x2;
        xtx_22 += x2 * x2;
        xty_1 += x1 * y;
        xty_2 += x2 * y;
    }
    let xtx_21 = xtx_12;
    let det_xtx = xtx_11 * xtx_22 - xtx_12 * xtx_21;
    let xtxi_11 = xtx_22 / det_xtx;
    let xtxi_22 = xtx_11 / det_xtx;
    let xtxi_12 = -xtx_12 / det_xtx;
    let xtxi_21 = -xtx_21 / det_xtx;
    let a1 = xtxi_11 * xty_1 + xtxi_12 * xty_2;
    let a3 = xtxi_21 * xty_1 + xtxi_22 * xty_2;
    let corr = (0..n)
        .map(|i| {
            let f_m = model_freqs[i];
            f_m + correction_factor * (a1 * powm1(f_m) + a3 * pow3(f_m))
                / model_inertias[i]
        })
        .collect();
    (corr, a3, a1)
}

#[allow(clippy::too_many_arguments)]
fn fit_two_param_surface_corr<F>(
    obs_freqs: &[f64],
    obs_sigmas: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
    a_init: f64,
    b_init: f64,
    zero_a_when_b_neg: bool,
    eval_term: F,
) -> (Vec<f64>, f64, f64)
where
    F: Fn(DualOrder1<2>, DualOrder1<2>, f64, f64) -> DualOrder1<2>,
{
    let n = obs_freqs
        .len()
        .min(obs_sigmas.len())
        .min(model_freqs.len())
        .min(model_inertias.len());
    let (mut a, mut b) = (a_init, b_init);
    let q_arr: Vec<f64> = (0..n)
        .map(|i| {
            let e0 =
                interpolate_l0_inertia(model_freqs[i], l0_freqs, l0_inertias);
            model_inertias[i] / e0.max(1.0e-30)
        })
        .collect();

    for _iter in 0..1000 {
        let a_ad = DualOrder1::<2>::independent(a, 0);
        let b_ad = DualOrder1::<2>::independent(b, 1);
        let (mut s11, mut s12, mut s22, mut r1, mut r2) =
            (0.0, 0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let f_ad = eval_term(a_ad, b_ad, model_freqs[i], nu_max);
            let sig = obs_sigmas[i].max(1.0e-30);
            let (x1, x2) = (-f_ad.d1[0] / sig, -f_ad.d1[1] / sig);
            let y =
                ((obs_freqs[i] - model_freqs[i]) * q_arr[i] - f_ad.val) / sig;
            s11 += x1 * x1;
            s12 += x1 * x2;
            s22 += x2 * x2;
            r1 += x1 * y;
            r2 += x2 * y;
        }
        let det = s11 * s22 - s12 * s12;
        if !det.is_finite() || det.abs() <= 1.0e-60 {
            break;
        }
        let da = (s22 * r1 - s12 * r2) / det;
        let db = (s11 * r2 - s12 * r1) / det;
        if !da.is_finite() || !db.is_finite() {
            break;
        }
        a -= da;
        b -= db;
        if da.abs() < 1.0e-8 && db.abs() < 1.0e-6 {
            break;
        }
    }
    if zero_a_when_b_neg && b < 0.0 {
        a = 0.0;
    }
    let corr = apply_two_param_surface_corr(
        model_freqs,
        model_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
        a,
        b,
        eval_term,
    );
    (corr, a, b)
}

#[inline]
fn power_law_term(
    a_ad: DualOrder1<2>,
    b_ad: DualOrder1<2>,
    freq: f64,
    numax: f64,
) -> DualOrder1<2> {
    let ratio = DualOrder1::<2>::constant(freq / numax);
    a_ad * ratio.pow(b_ad)
}

#[inline]
fn sonoi_term(
    a_ad: DualOrder1<2>,
    b_ad: DualOrder1<2>,
    freq: f64,
    numax: f64,
) -> DualOrder1<2> {
    let ratio = DualOrder1::<2>::constant(freq / numax);
    let one = DualOrder1::<2>::constant(1.0);
    a_ad * numax * (one - one / (one + ratio.pow(b_ad)))
}

#[allow(clippy::too_many_arguments)]
fn apply_two_param_surface_corr<F>(
    model_freqs: &[f64],
    model_inertias: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
    a: f64,
    b: f64,
    eval_term: F,
) -> Vec<f64>
where
    F: Fn(DualOrder1<2>, DualOrder1<2>, f64, f64) -> DualOrder1<2>,
{
    let n = model_freqs.len().min(model_inertias.len());
    let a_c = DualOrder1::<2>::constant(a);
    let b_c = DualOrder1::<2>::constant(b);
    let mut corr = Vec::with_capacity(n);
    for i in 0..n {
        let e0 = interpolate_l0_inertia(model_freqs[i], l0_freqs, l0_inertias);
        let q = (model_inertias[i] / e0.max(1.0e-30)).max(1.0e-30);
        let df = eval_term(a_c, b_c, model_freqs[i], nu_max).val / q;
        corr.push(model_freqs[i] + correction_factor * df);
    }
    corr
}

/// Evaluates the Ball & Gizon (2017) free power-law surface correction (`astero_support.f90:1010-1138`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_power_law_corr(
    obs_freqs: &[f64],
    obs_sigmas: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
) -> (Vec<f64>, f64, f64) {
    fit_two_param_surface_corr(
        obs_freqs,
        obs_sigmas,
        model_freqs,
        model_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
        -5.25,
        5.37,
        false,
        power_law_term,
    )
}

/// Evaluates the radial-only ($l=0$) Ball & Gizon (2017) power-law surface correction (`astero_support.f90:1010-1089`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_power_law_corr_radial_only(
    l0_obs_freqs: &[f64],
    l0_obs_sigmas: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
) -> (Vec<f64>, f64, f64) {
    let (_, a, b) = eval_power_law_corr(
        l0_obs_freqs,
        l0_obs_sigmas,
        l0_freqs,
        l0_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
    );
    let corr = apply_two_param_surface_corr(
        model_freqs,
        model_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
        a,
        b,
        power_law_term,
    );
    (corr, a, b)
}

/// Evaluates the Sonoi et al. (2015) modified Lorentzian surface correction (`astero_support.f90:1140-1269`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_sonoi_corr(
    obs_freqs: &[f64],
    obs_sigmas: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
) -> (Vec<f64>, f64, f64) {
    fit_two_param_surface_corr(
        obs_freqs,
        obs_sigmas,
        model_freqs,
        model_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
        -3.59e-3,
        11.26,
        true,
        sonoi_term,
    )
}

/// Evaluates the radial-only ($l=0$) Sonoi et al. (2015) modified Lorentzian surface correction (`astero_support.f90:1140-1219`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_sonoi_corr_radial_only(
    l0_obs_freqs: &[f64],
    l0_obs_sigmas: &[f64],
    l0_freqs: &[f64],
    l0_inertias: &[f64],
    model_freqs: &[f64],
    model_inertias: &[f64],
    nu_max: f64,
    correction_factor: f64,
) -> (Vec<f64>, f64, f64) {
    let (_, a, b) = eval_sonoi_corr(
        l0_obs_freqs,
        l0_obs_sigmas,
        l0_freqs,
        l0_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
    );
    let corr = apply_two_param_surface_corr(
        model_freqs,
        model_inertias,
        l0_freqs,
        l0_inertias,
        nu_max,
        correction_factor,
        a,
        b,
        sonoi_term,
    );
    (corr, a, b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_combined_corr_matches_mesa_oracle_bit_exact() {
        // 4 radial modes with `correction_factor = 1.0`.
        let obs4 = [1998.5, 2132.1, 2264.8, 2396.2];
        let sig4 = [0.15, 0.20, 0.18, 0.25];
        let mod4 = [2000.0, 2135.0, 2270.0, 2405.0];
        let ine4 = [1.0e-7, 8.0e-8, 6.0e-8, 5.0e-8];
        let (corr4, a3_4, a1_4) =
            eval_combined_corr(&obs4, &sig4, &mod4, &ine4, 1.0);
        assert_eq!(a3_4.to_bits(), 0xBC88_AD09_2FB9_7D10);
        assert_eq!(a1_4.to_bits(), 0x3F3A_2A2B_4A86_4020);
        let expected_corr4: [u64; 4] = [
            0x409F_3A49_75AB_6799,
            0x40A0_A842_AF9D_5F25,
            0x40A1_B12C_2561_5F0D,
            0x40A2_B8D2_6ECE_08A8,
        ];
        for (got, want) in corr4.iter().zip(expected_corr4) {
            assert_eq!(got.to_bits(), want);
        }

        // 5 mixed-degree modes with `correction_factor = 0.75`.
        let obs5 = [1911.10, 2045.80, 2179.95, 1976.55, 2111.73];
        let sig5 = [0.17, 0.21, 0.19, 0.23, 0.26];
        let mod5 = [1912.34, 2048.19, 2183.77, 1978.41, 2114.62];
        let ine5 = [1.13e-7, 8.72e-8, 6.45e-8, 9.91e-8, 7.34e-8];
        let (corr5, a3_5, a1_5) =
            eval_combined_corr(&obs5, &sig5, &mod5, &ine5, 0.75);
        assert_eq!(a3_5.to_bits(), 0xBC7E_E11A_9D24_5260);
        assert_eq!(a1_5.to_bits(), 0x3F12_2337_7915_4380);
        let expected_corr5: [u64; 5] = [
            0x409D_DD59_01E8_240D,
            0x409F_FA01_385A_E5D8,
            0x40A1_09CA_492F_2448,
            0x409E_E46B_89C9_BDED,
            0x40A0_80BB_A9F5_54D5,
        ];
        for (got, want) in corr5.iter().zip(expected_corr5) {
            assert_eq!(got.to_bits(), want);
        }
    }

    #[test]
    fn eval_combined_corr_preserves_unclamped_singular_ieee() {
        // Empty input gives `0.0 / 0.0 -> NaN`.
        let (empty_corr, empty_a3, empty_a1) =
            eval_combined_corr(&[], &[], &[], &[], 1.0);
        assert_eq!(empty_corr, [] as [f64; 0]);
        assert!(empty_a3.is_nan() && empty_a1.is_nan());

        // Single mode or identical columns yield exact zero determinant -> non-finite.
        let (sing_corr, sing_a3, sing_a1) =
            eval_combined_corr(&[1024.25], &[0.5], &[1024.0], &[0.5], 1.0);
        assert!(!sing_a3.is_finite() && !sing_a1.is_finite());
        assert!(!sing_corr[0].is_finite());

        // Zero sigma / zero inertia is not clamped to 1e-30.
        let (z_corr, z_a3, z_a1) = eval_combined_corr(
            &[1999.0, 2134.0],
            &[0.0, 0.2],
            &[2000.0, 2135.0],
            &[1.0e-7, 8.0e-8],
            1.0,
        );
        assert!(!z_a3.is_finite() || !z_a1.is_finite());
        assert!(z_corr.iter().any(|v| !v.is_finite()));
    }

    #[test]
    fn eval_kjeldsen_corr_matches_mesa_oracle_and_left_assoc_order() {
        // Observed l=0 targets from `example_astero/inlist_astero_search_controls:72-86`
        // and `correction_b = 4.25` (`:326`), with uniform -1.75 uHz shift so both
        // `correction_r` and negative `a_div_r` are exercised and `(b * avg_mod) / avg_obs`
        // differs from `b * (avg_mod / avg_obs)` by 1 ULP (`astero/private/astero_support.f90:209`).
        // Expected hex bits are pinned from `benchmarks/fortran_mesa/astero_surface_ratios_oracle/expected.txt`.
        const ORACLE_DNU_MOD: u64 = 0x404C_23BB_BBBB_BBBA;
        const ORACLE_KJELDSEN_R: u64 = 0x3FF0_0929_C5B7_6712;
        const ORACLE_KJELDSEN_A_DIV_R: u64 = 0xBFDC_5824_E586_E9D8;
        let l0_obs = [
            799.70, 855.30, 909.92, 965.16, 1021.81, 1078.97, 1135.32, 1192.12,
            1250.12,
        ];
        let l0_mod: Vec<f64> = l0_obs.iter().map(|&f| f - 1.75).collect();
        let l0_in = [1.0e-7; 9];
        let b = 4.25;
        let delta_nu = 56.28;
        let nu_max = 1010.0;
        let (_, a_div_r, r_scale) = eval_kjeldsen_corr(
            &l0_obs,
            &l0_mod,
            &l0_in,
            &[],
            delta_nu,
            &l0_mod,
            &l0_in,
            nu_max,
            b,
            1.0,
        );
        assert_eq!(r_scale.to_bits(), ORACLE_KJELDSEN_R);
        assert_eq!(a_div_r.to_bits(), ORACLE_KJELDSEN_A_DIV_R);

        // Verify alternative parenthesization `b * (avg_mod / avg_obs)` differs from upstream.
        let avg_obs = l0_obs.iter().fold(0.0, |acc, &x| acc + x) / 9.0;
        let avg_mod = l0_mod.iter().fold(0.0, |acc, &x| acc + x) / 9.0;
        let dnu_mod = f64::from_bits(ORACLE_DNU_MOD);
        let alt_r_grouped =
            (b - 1.0) / (b * (avg_mod / avg_obs) - dnu_mod / delta_nu);
        assert_ne!(r_scale.to_bits(), alt_r_grouped.to_bits());
    }

    #[test]
    fn kjeldsen_minus_one_sentinels_and_nonpos_r_regression_snapshot() {
        // Self-derived regression snapshot (`DECISIONS #17`): verifies upstream
        // `-1.0` sentinel returns (`extras_support.f90:78-79`,
        // `astero_support.f90:182-183,193,206`), preserved `r <= 0` (`:210`),
        // unclamped `nu_max <= 0` shift (`:744`), and explicit error when
        // `norders < nl(0)` (`:660-663`, `DECISIONS #43`, `#169`).
        let obs = [1000.0, 1100.0];
        let mod_f = [1001.0, 1102.0];
        let ine = [1.0e-7, 1.0e-7];
        let ord = [10.0, 11.0];

        for (o, m, dnu, nmax, cf) in [
            (&[][..], &[][..], 100.0, 1050.0, 1.0),
            (&obs[..], &mod_f[..], 100.0, 1050.0, 0.0),
            (&obs[..], &mod_f[..], 0.0, 1050.0, 1.0),
            (&obs[..], &mod_f[..], 100.0, 0.0, 1.0),
            (&[-1.0, -2.0][..], &mod_f[..], 100.0, 1050.0, 1.0),
            (&obs[..1], &mod_f[..1], 100.0, 1050.0, 1.0),
        ] {
            let (corr, adr, cr) = eval_kjeldsen_corr(
                o,
                m,
                &ine[..m.len()],
                &ord[..m.len()],
                dnu,
                m,
                &ine[..m.len()],
                nmax,
                4.25,
                cf,
            );
            assert_eq!(adr, -1.0);
            assert_eq!(cr, -1.0);
            if nmax == 0.0 && cf > 0.0 && !m.is_empty() {
                // `astero_support.f90:744` does not guard `nu_max <= 0`.
                assert_eq!(corr[0], f64::NEG_INFINITY);
            }
        }

        // Tightly clustered `obs` yields `norders < nl(0)` -> explicit error.
        let err_short = eval_kjeldsen_params_with_solar(
            &[1000.0, 1010.0, 1020.0],
            &[1001.0, 1011.0, 1021.0],
            &[],
            100.0,
            1050.0,
            4.25,
            1.0,
            DELTA_NU_SUN,
            NU_MAX_SUN,
        )
        .expect_err("norders < nl(0) must error");
        assert!(
            matches!(err_short, StarError::InvalidInput(ref m) if m.contains("#169"))
        );

        let neg_r_mod = [100.0, 700.0];
        let (corr_neg, adr_neg, cr_neg) = eval_kjeldsen_corr(
            &obs, &neg_r_mod, &ine, &ord, 100.0, &neg_r_mod, &ine, 1050.0,
            4.25, 1.0,
        );
        let dnu_m = 600.0_f64;
        let avg_obs = 1050.0_f64;
        let avg_mod = 400.0_f64;
        let want_r = (4.25 - 1.0) / (4.25 * avg_mod / avg_obs - dnu_m / 100.0);
        assert!(want_r < 0.0);
        assert_eq!(adr_neg, -1.0);
        assert_eq!(cr_neg.to_bits(), want_r.to_bits());
        assert_eq!(
            corr_neg[0].to_bits(),
            (100.0 - pow(100.0 / 1050.0, 4.25)).to_bits()
        );
        let (dnu_opt, _, _) = eval_kjeldsen_params_with_solar(
            &obs,
            &neg_r_mod,
            &ord,
            100.0,
            1050.0,
            4.25,
            1.0,
            DELTA_NU_SUN,
            NU_MAX_SUN,
        )
        .expect("neg r params");
        assert_eq!(dnu_opt, Some(dnu_m));
    }
}
