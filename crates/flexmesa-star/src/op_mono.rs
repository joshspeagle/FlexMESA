// SPDX-License-Identifier: GPL-3.0-or-later
//! Call structure for OP monochromatic opacities and radiative accelerations
//! (`#286`).
//!
//! The physics is not ported. Each function here sits where MESA `26.4.1`
//! first uses OP mono data on a path, applies upstream's condition for that
//! use, checks the data the use would read, and then returns
//! [`StarError::InvalidInput`] containing [`OP_MONO_NOT_PORTED`]. A run whose
//! controls leave OP mono inactive never reaches these errors.
//!
//! Upstream reads the data at:
//!
//! - `star/private/micro.f90:104-149`, once per `set_micro_vars` before the
//!   opacities: `prepare_kap` for `'hu'` and the master-grid load and kappa
//!   grid for `'mombarg'`;
//! - `star/private/kap_support.f90:309-444`, per cell in `get_kap` when the
//!   blend fraction is positive;
//! - `star/private/diffusion.f90:192-201` and
//!   `star/private/diffusion_procs.f90:1141-1163`, for radiative
//!   accelerations in element diffusion.

use std::path::Path;

use flexmesa_const::LN10;

use crate::controls::StarError;
use crate::controls_op_mono::{
    OpMonoControls, OpMonoMethod, ENV_OP_MONO_DATA_CACHE_FILENAME,
    ENV_OP_MONO_DATA_PATH, ENV_OP_MONO_MASTER_GRID,
};
use crate::model::StarModel;

/// Marker carried by every "not ported" error of this module.
pub const OP_MONO_NOT_PORTED: &str = "OP mono opacity not ported yet (#286)";

/// Data bundle with the OP4STARS 1.3 `mono` directory (`'hu'`).
pub const OP4STARS_BUNDLE: &str = "op_mono_op4stars";
/// Data bundle with the Mombarg master grid (`'mombarg'`).
pub const MASTER_GRID_BUNDLE: &str = "op_mono_master_grid";

/// Value of the OP mono blend fraction $\beta$ at $\log_{10} T$
/// (`frac_op_mono`, `star/private/kap_support.f90:138-201`).
///
/// $\beta = 1$ where OP mono is fully on and $0$ where it is fully off, with a
/// quintic blend of the linear ramp between the `full_on` and `full_off`
/// limits. Only the value is computed; the derivatives upstream carries in
/// its `auto_diff` type are not needed until the blend itself is ported.
///
/// # Errors
/// [`StarError::InvalidInput`] when the four `*_logT_op_mono_full_*`
/// controls are out of order, where upstream calls `mesa_error`
/// (`star/private/kap_support.f90:157-165`).
pub fn frac_op_mono(c: &OpMonoControls, log_t: f64) -> Result<f64, StarError> {
    let high_full_off = c.high_logt_op_mono_full_off;
    let high_full_on = c.high_logt_op_mono_full_on;
    let low_full_off = c.low_logt_op_mono_full_off;
    let low_full_on = c.low_logt_op_mono_full_on;

    if high_full_off < high_full_on
        || high_full_on < low_full_on
        || low_full_on < low_full_off
    {
        return Err(StarError::InvalidInput(format!(
            "OP mono controls must satisfy high_logT_op_mono_full_off >= \
             high_logT_op_mono_full_on >= low_logT_op_mono_full_on >= \
             low_logT_op_mono_full_off; got {high_full_off}, {high_full_on}, \
             {low_full_on}, {low_full_off} (fraction_of_op_mono, \
             star/private/kap_support.f90:157-165)"
        )));
    }

    // `star/private/kap_support.f90:167-170`: OP mono is ignored if either high limit is
    // not positive.
    if high_full_off <= 0.0 || high_full_on <= 0.0 {
        return Ok(0.0);
    }

    // `alfa` is the fraction of standard opacity
    // (`star/private/kap_support.f90:176-194`). `log10_T` is an auto_diff
    // value upstream, so each division is `x * powm1(y)` = `x * (1/y)`
    // (`auto_diff_real_2var_order1_module.f90:1225-1234`).
    let alfa = if log_t >= high_full_off || log_t <= low_full_off {
        1.0
    } else if log_t <= high_full_on && log_t >= low_full_on {
        0.0
    } else if log_t > high_full_on {
        if high_full_off - high_full_on > 1.0e-10 {
            (log_t - high_full_on) * (1.0 / (high_full_off - high_full_on))
        } else {
            1.0
        }
    } else if low_full_on - low_full_off > 1.0e-10 {
        (log_t - low_full_on) * (1.0 / (low_full_off - low_full_on))
    } else {
        1.0
    };

    // `star/private/kap_support.f90:196-199`: smooth quintic of the linear blend.
    let alfa = -(alfa * alfa * alfa * (-10.0 + alfa * (15.0 - 6.0 * alfa)));
    Ok(1.0 - alfa)
}

/// Blend fraction `get_kap` uses for cell `k` (1-based, `0` for the
/// atmosphere) at $\log_{10} T$ (`star/private/kap_support.f90:309-313`):
/// `'mombarg'` is never used for `k < 2`.
///
/// # Errors
/// As [`frac_op_mono`].
pub fn op_mono_beta_for_cell(
    c: &OpMonoControls,
    k: usize,
    log_t: f64,
) -> Result<f64, StarError> {
    if c.op_mono_method == OpMonoMethod::Mombarg && k < 2 {
        return Ok(0.0);
    }
    frac_op_mono(c, log_t)
}

/// The OP mono branch of `get_kap` for cell `k` (1-based, `0` for the
/// atmosphere) (`star/private/kap_support.f90:309-444`).
///
/// Returns `Ok(())` when the blend fraction is zero, so the standard opacity
/// applies alone.
///
/// # Errors
/// [`StarError::InvalidInput`] when the fraction is positive (the OP mono
/// opacity is not ported) or the controls are out of order.
pub fn check_get_kap_op_mono(
    c: &OpMonoControls,
    k: usize,
    log_t: f64,
) -> Result<(), StarError> {
    let beta = op_mono_beta_for_cell(c, k, log_t)?;
    if beta > 0.0 {
        let call = match c.op_mono_method {
            OpMonoMethod::Hu => "kap_get_op_mono (star/private/kap_support.f90:319-411)",
            OpMonoMethod::Mombarg => {
                "call_compute_kappa_mombarg (star/private/kap_support.f90:413-441)"
            }
        };
        return Err(not_ported(&format!(
            "get_kap at cell {k}, logT = {log_t}: op_mono_method = '{}' \
             blends OP mono with fraction {beta} through {call}",
            c.op_mono_method.as_str()
        )));
    }
    Ok(())
}

/// OP mono setup of `set_micro_vars` before the opacities
/// (`star/private/micro.f90:104-149`).
///
/// - `'hu'`: `prepare_kap` → `setup_for_op_mono(check_if_need = .true.)`
///   (`star/private/kap_support.f90:37-117`) loads the OP4STARS data when the
///   controls enable OP mono and some cell has a positive blend fraction.
/// - `'mombarg'`: when `high_logT_op_mono_full_on - low_logT_op_mono_full_on
///   > 0`, the first call loads the master grid and computes the kappa grid
///   for the centre composition (`micro.f90:110-149`).
///
/// # Errors
/// [`StarError::InvalidInput`] when upstream would load OP mono data here:
/// naming the missing control, environment variable and bundle when the data
/// is absent, and [`OP_MONO_NOT_PORTED`] otherwise.
pub fn prepare_op_mono(model: &StarModel) -> Result<(), StarError> {
    let c = &model.controls.op_mono;
    match c.op_mono_method {
        OpMonoMethod::Hu => {
            // `star/private/kap_support.f90:68-80`.
            if c.high_logt_op_mono_full_off < 0.0
                || c.low_logt_op_mono_full_off > 99.0
            {
                return Ok(());
            }
            let mut need_op = false;
            for k in 0..model.nz {
                // `fraction_of_op_mono(s, k)` with
                // `frac_op_mono(s, s% lnd(k)/ln10, s% lnT(k)/ln10)`
                // (`star/private/kap_support.f90:120-135`).
                if frac_op_mono(c, model.ln_t[k] / LN10)? > 0.0 {
                    need_op = true;
                    break;
                }
            }
            if !need_op {
                return Ok(());
            }
            load_op_mono_data(c, "prepare_kap (star/private/micro.f90:106-109)")
        }
        OpMonoMethod::Mombarg => {
            if c.high_logt_op_mono_full_on - c.low_logt_op_mono_full_on > 0.0 {
                load_op_master(
                    c,
                    "the kappa grid setup (star/private/micro.f90:110-149)",
                )
            } else {
                Ok(())
            }
        }
    }
}

/// The OP4STARS load of element diffusion
/// (`star/private/diffusion.f90:192-201`): `'hu'` loads the data when the
/// surface cell is at or below `diffusion_max_T_for_radaccel`.
///
/// # Errors
/// [`StarError::InvalidInput`] when the condition holds: naming the missing
/// control, environment variable and bundle when the data is absent, and
/// [`OP_MONO_NOT_PORTED`] otherwise.
pub fn check_diffusion_op_mono_load(
    c: &OpMonoControls,
    t_surface: f64,
    max_t_for_radaccel: f64,
) -> Result<(), StarError> {
    if t_surface <= max_t_for_radaccel && c.op_mono_method == OpMonoMethod::Hu {
        return load_op_mono_data(
            c,
            "do_solve_diffusion (star/private/diffusion.f90:192-201)",
        );
    }
    Ok(())
}

/// The radiative-acceleration dispatch of `setup_struct_info`
/// (`star/private/diffusion_procs.f90:1141-1163`), reached with
/// `kmax_rad_accel` cells below `diffusion_max_T_for_radaccel`.
///
/// # Errors
/// Always [`StarError::InvalidInput`] with [`OP_MONO_NOT_PORTED`]: neither
/// `calc_g_rad_mombarg` nor `calc_g_rad_hu` is ported.
pub fn calc_g_rad_not_ported(
    c: &OpMonoControls,
    kmax_rad_accel: usize,
) -> StarError {
    let routine = match c.op_mono_method {
        OpMonoMethod::Mombarg => "calc_g_rad_mombarg",
        OpMonoMethod::Hu => "calc_g_rad_hu",
    };
    not_ported(&format!(
        "radiative accelerations for diffusion through {routine} \
         (star/private/diffusion_procs.f90:1141-1163, kmax_rad_accel = \
         {kmax_rad_accel}); set diffusion_max_T_for_radaccel = 0 to disable \
         radiative levitation"
    ))
}

/// `load_op_mono_data` → `op_dload` (`kap/public/kap_lib.f90:420-430`,
/// `kap/private/op_load.f:33-394`).
///
/// Upstream reads the cache file when it opens, and otherwise opens
/// `<op_mono_data_path>/m01.index` first, failing with `ierr = -1` when it
/// cannot (`kap/private/op_load.f:94-141`).
fn load_op_mono_data(c: &OpMonoControls, site: &str) -> Result<(), StarError> {
    let cache = c.op_mono_data_cache_filename.trim_end();
    let cache_readable =
        !cache.is_empty() && std::fs::File::open(cache).is_ok();
    if !cache_readable {
        let path = c.op_mono_data_path.trim_end();
        let index = format!("{path}/m01.index");
        if path.is_empty() || std::fs::File::open(&index).is_err() {
            let what = if path.is_empty() {
                format!(
                    "op_mono_data_path is blank and ${ENV_OP_MONO_DATA_PATH} \
                     is unset"
                )
            } else {
                format!("cannot open '{index}'")
            };
            return Err(StarError::InvalidInput(format!(
                "{site}: OP mono data for op_mono_method = 'hu' is missing: \
                 {what} (op_dload, kap/private/op_load.f:136-141; \
                 the cache file op_mono_data_cache_filename = '{cache}' is not \
                 readable either). Set &controls::op_mono_data_path, or leave \
                 it blank and set ${ENV_OP_MONO_DATA_PATH} (and optionally \
                 ${ENV_OP_MONO_DATA_CACHE_FILENAME}), to the OP4STARS_1.3/mono \
                 directory of the '{OP4STARS_BUNDLE}' data bundle \
                 (flexmesa data fetch --bundle {OP4STARS_BUNDLE})"
            )));
        }
    }
    Err(not_ported(&format!(
        "{site}: loading the OP4STARS data (load_op_mono_data, \
         kap/public/kap_lib.f90:420-430)"
    )))
}

/// `call_load_op_master` → `load_op_master`
/// (`kap/public/kap_lib.f90:432-440`,
/// `kap/private/op_load_master.f90:33-78`), which opens
/// `emesh_data_for_op_mono_path` for reading.
fn load_op_master(c: &OpMonoControls, site: &str) -> Result<(), StarError> {
    let grid = c.emesh_data_for_op_mono_path.trim_end();
    if grid.is_empty() || !is_readable_file(Path::new(grid)) {
        let what = if grid.is_empty() {
            format!(
                "emesh_data_for_op_mono_path is blank and \
                 ${ENV_OP_MONO_MASTER_GRID} is unset"
            )
        } else {
            format!("cannot open '{grid}'")
        };
        return Err(StarError::InvalidInput(format!(
            "{site}: OP mono master grid for op_mono_method = 'mombarg' is \
             missing: {what} (load_op_master, \
             kap/private/op_load_master.f90:58). Set \
             &controls::emesh_data_for_op_mono_path, or leave it blank and set \
             ${ENV_OP_MONO_MASTER_GRID}, to OP_mono_master_grid_MESA_emesh.txt \
             from the '{MASTER_GRID_BUNDLE}' data bundle \
             (flexmesa data fetch --bundle {MASTER_GRID_BUNDLE})"
        )));
    }
    Err(not_ported(&format!(
        "{site}: loading the Mombarg master grid (call_load_op_master, \
         kap/public/kap_lib.f90:432-440)"
    )))
}

fn is_readable_file(path: &Path) -> bool {
    path.is_file() && std::fs::File::open(path).is_ok()
}

fn not_ported(detail: &str) -> StarError {
    StarError::InvalidInput(format!("{OP_MONO_NOT_PORTED}: {detail}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn controls(off: f64, on: f64) -> OpMonoControls {
        OpMonoControls {
            high_logt_op_mono_full_off: off,
            high_logt_op_mono_full_on: on,
            ..OpMonoControls::default()
        }
    }

    #[test]
    fn default_controls_leave_op_mono_off_everywhere() {
        let c = OpMonoControls::default();
        for log_t in [-1.0, 3.5, 5.0, 6.0, 9.0] {
            assert_eq!(frac_op_mono(&c, log_t).unwrap(), 0.0);
            check_get_kap_op_mono(&c, 5, log_t).unwrap();
        }
    }

    #[test]
    fn blend_is_one_inside_and_zero_above_full_off() {
        let c = controls(6.3, 5.8);
        assert_eq!(frac_op_mono(&c, 5.0).unwrap(), 1.0);
        assert_eq!(frac_op_mono(&c, 5.8).unwrap(), 1.0);
        assert_eq!(frac_op_mono(&c, 6.3).unwrap(), 0.0);
        assert_eq!(frac_op_mono(&c, 7.0).unwrap(), 0.0);
        // Low limits at their `-99` defaults: `log_t <= low_full_off` turns
        // OP mono off.
        assert_eq!(frac_op_mono(&c, -99.0).unwrap(), 0.0);
    }

    #[test]
    fn blend_midpoint_and_quarter_point_follow_the_quintic() {
        // Exact binary inputs: off - on = 0.5, so alfa = (logT - 5.5) / 0.5.
        let c = controls(6.0, 5.5);
        // alfa = 0.5: quintic 0.5^3 (10 - 15/2 + 6/4) = 0.5 exactly.
        assert_eq!(frac_op_mono(&c, 5.75).unwrap(), 0.5);
        // alfa = 0.25: 1 - 0.25^3 (10 - 3.75 + 0.375) = 1 - 0.103515625.
        assert_eq!(frac_op_mono(&c, 5.625).unwrap(), 0.896_484_375);
        // Low ramp: alfa = (logT - low_on) / (low_off - low_on).
        let c = OpMonoControls {
            low_logt_op_mono_full_on: 4.0,
            low_logt_op_mono_full_off: 3.5,
            ..controls(6.0, 5.5)
        };
        assert_eq!(frac_op_mono(&c, 3.75).unwrap(), 0.5);
        assert_eq!(frac_op_mono(&c, 3.5).unwrap(), 0.0);
    }

    #[test]
    fn negative_high_limit_disables_op_mono() {
        let c = OpMonoControls {
            high_logt_op_mono_full_off: 6.0,
            high_logt_op_mono_full_on: -1.0,
            ..OpMonoControls::default()
        };
        assert_eq!(frac_op_mono(&c, 5.0).unwrap(), 0.0);
    }

    #[test]
    fn out_of_order_controls_are_an_explicit_error() {
        let c = controls(5.8, 6.3);
        let msg = frac_op_mono(&c, 5.0).unwrap_err().to_string();
        assert!(
            msg.contains("star/private/kap_support.f90:157-165"),
            "{msg}"
        );
    }

    #[test]
    fn get_kap_errors_only_where_the_blend_is_positive() {
        let c = controls(6.3, 5.8);
        check_get_kap_op_mono(&c, 10, 6.5).unwrap();
        let msg = check_get_kap_op_mono(&c, 10, 5.0).unwrap_err().to_string();
        assert!(msg.contains(OP_MONO_NOT_PORTED), "{msg}");
        // `'mombarg'` skips the atmosphere and the surface cell.
        let m = OpMonoControls {
            op_mono_method: OpMonoMethod::Mombarg,
            ..controls(6.3, 5.8)
        };
        check_get_kap_op_mono(&m, 0, 5.0).unwrap();
        check_get_kap_op_mono(&m, 1, 5.0).unwrap();
        assert!(check_get_kap_op_mono(&m, 2, 5.0).is_err());
    }

    #[test]
    fn diffusion_load_applies_only_to_hu_below_max_t() {
        let hu = OpMonoControls::default();
        // `diffusion_max_T_for_radaccel = 0` default: never loads.
        check_diffusion_op_mono_load(&hu, 1.0e4, 0.0).unwrap();
        let msg = check_diffusion_op_mono_load(&hu, 1.0e4, 1.0e7)
            .unwrap_err()
            .to_string();
        assert!(msg.contains(ENV_OP_MONO_DATA_PATH), "{msg}");
        assert!(msg.contains(OP4STARS_BUNDLE), "{msg}");
        let m = OpMonoControls {
            op_mono_method: OpMonoMethod::Mombarg,
            ..OpMonoControls::default()
        };
        check_diffusion_op_mono_load(&m, 1.0e4, 1.0e7).unwrap();
    }

    #[test]
    fn missing_data_names_control_environment_and_bundle() {
        let c = OpMonoControls {
            op_mono_data_path: String::from("/nonexistent/op_mono"),
            ..OpMonoControls::default()
        };
        let msg = load_op_mono_data(&c, "site").unwrap_err().to_string();
        assert!(msg.contains("op_mono_data_path"), "{msg}");
        assert!(msg.contains("/nonexistent/op_mono/m01.index"), "{msg}");
        assert!(!msg.contains(OP_MONO_NOT_PORTED), "{msg}");
        let m = OpMonoControls {
            op_mono_method: OpMonoMethod::Mombarg,
            ..OpMonoControls::default()
        };
        let msg = load_op_master(&m, "site").unwrap_err().to_string();
        assert!(msg.contains("emesh_data_for_op_mono_path"), "{msg}");
        assert!(msg.contains(ENV_OP_MONO_MASTER_GRID), "{msg}");
        assert!(msg.contains(MASTER_GRID_BUNDLE), "{msg}");
    }

    #[test]
    fn present_data_reaches_the_not_ported_error() {
        let dir = std::env::temp_dir()
            .join(format!("flexmesa_op_mono_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("m01.index"), b"1 1.0\n").unwrap();
        let grid = dir.join("grid.txt");
        std::fs::write(&grid, b"").unwrap();
        let c = OpMonoControls {
            op_mono_data_path: dir.to_string_lossy().into_owned(),
            emesh_data_for_op_mono_path: grid.to_string_lossy().into_owned(),
            ..OpMonoControls::default()
        };
        let hu = load_op_mono_data(&c, "site").unwrap_err().to_string();
        let mb = load_op_master(&c, "site").unwrap_err().to_string();
        std::fs::remove_file(dir.join("m01.index")).unwrap();
        std::fs::remove_file(&grid).unwrap();
        std::fs::remove_dir(&dir).unwrap();
        assert!(hu.contains(OP_MONO_NOT_PORTED), "{hu}");
        assert!(mb.contains(OP_MONO_NOT_PORTED), "{mb}");
    }
}
