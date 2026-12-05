// SPDX-License-Identifier: GPL-3.0-or-later
//! Thin wrappers over the `hydro_rotation` and `rotation_mix` ports: shell
//! `j_rot`-preserving distortion refresh, rotational mixing
//! augmentation of `d_mix`, and the post-Henyey `omega` transport sync.

use crate::controls::StarError;
use crate::state::model::StarModel;

/// Recomputes `(w_div_wc, i_rot, omega, fp_rot, ft_rot)` preserving shell
/// `j_rot` (`set_rotation_info` in `star/private/hydro_rotation.f90:537-586`).
pub fn conserve_shell_j_rot_and_distortion(model: &mut StarModel) {
    if !model.controls.rotation_flag || model.nz == 0 {
        return;
    }
    crate::hydro::rotation::set_rotation_info(model, false);
}

/// Augments `model.d_mix` with Heger et al. (2000) and Spruit (2002) diffusivities.
///
/// # Errors
/// Propagates `update_rotation_mixing_info` errors.
pub fn augment_d_mix_with_rotation(
    model: &mut StarModel,
) -> Result<(), StarError> {
    crate::rotation::mix::augment_d_mix_with_rotation(model)
}

/// Updates post-Henyey $\Omega_k = j_{\mathrm{rot},k} / i_{\mathrm{rot},k}$ and $\Omega$ transport.
///
/// # Errors
/// Propagates `update_rotation_mixing_info` and `solve_omega_mix` failures,
/// including a requested retry or termination.
pub fn sync_post_henyey_rotation(
    model: &mut StarModel,
    dt: f64,
) -> Result<(), StarError> {
    crate::rotation::mix::sync_post_henyey_rotation(model, dt)
}
