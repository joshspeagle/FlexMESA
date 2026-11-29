// SPDX-License-Identifier: GPL-3.0-or-later
//! Microphysics `other_*` hooks a case installs in `extras_controls`:
//! `other_screening` (`use_other_screening`, `star/private/net.f90:79-82`)
//! and `other_kap_get` (`use_other_kap`,
//! `star/private/kap_support.f90:481-487`).
//!
//! Both are procedure pointers on the star upstream
//! (`star/other/other_screening.f90`, `star/other/other_kap.f90`). Here they
//! are handles on `model.aux`, installed by the case's extras and carried
//! onto the loaded model with the other hooks.

use std::sync::Arc;

use flexmesa_kap::KapConfig;
use flexmesa_rates::{OtherScreening, Screening};

use crate::controls::StarError;
use crate::model::StarModel;

/// Cloneable handle on an installed `other_screening` routine
/// (`s% other_screening`, `star/private/net.f90:81`).
#[derive(Clone)]
pub struct OtherScreeningHandle(pub Arc<dyn OtherScreening>);

impl OtherScreeningHandle {
    /// Wraps an [`OtherScreening`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherScreening + 'static) -> Self {
        Self(Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherScreeningHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherScreeningHandle(..)")
    }
}

/// The `other_screening` routine a network evaluation of `model` uses
/// (`star/private/net.f90:79-82`): the installed hook when
/// `use_other_screening` is set, otherwise none. Pass the result to
/// [`screening`] to build the [`Screening`] for the net.
///
/// Upstream fixes the mode for a step at `prepare_for_new_try`
/// (`star/private/evolve.f90:2024`) from whether `rates_other_screening` is
/// associated (`screening_option`, `rates/public/rates_lib.f90:632-633`),
/// which the latest `do_net` set from the same flag; a net evaluation during
/// model load precedes the first step, so the choice follows the flag.
///
/// # Errors
/// [`StarError::InvalidInput`] if `use_other_screening` is set without an
/// installed hook: upstream would call a disassociated procedure pointer
/// (`DECISIONS #43`).
pub fn other_screening_for(
    model: &StarModel,
) -> Result<Option<OtherScreeningHandle>, StarError> {
    if !model.controls.use_other_screening {
        return Ok(None);
    }
    model.aux.other_screening.clone().map(Some).ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "use_other_screening = .true. requires an other_screening hook \
             (star/private/net.f90:79-82)",
        ))
    })
}

/// The [`Screening`] for `screening_mode` and the routine from
/// [`other_screening_for`].
#[must_use]
pub fn screening(
    mode: flexmesa_rates::ScreeningMode,
    other: Option<&OtherScreeningHandle>,
) -> Screening<'_> {
    Screening::new(mode, other.map(|h| h.0.as_ref()))
}

/// Inputs of one `other_kap_get` call
/// (`other_kap_get_interface`, `star/private/kap_support.f90:481-487`).
///
/// `k` is upstream's 1-based cell number (`0` when not for a cell);
/// `chem_id` and `xa` hold the `species` entries of the cell; densities in
/// $\log_{10}(\rho/\mathrm{g\,cm^{-3}})$ and temperatures in
/// $\log_{10}(T/\mathrm{K})$.
#[derive(Debug, Clone, Copy)]
#[allow(missing_docs)]
pub struct OtherKapGetArgs<'a> {
    pub model: &'a StarModel,
    pub k: usize,
    /// The opacity handle (`s% kap_handle`): the settings `kap_get` uses.
    pub kap_config: &'a KapConfig,
    pub chem_id: &'a [usize],
    pub xa: &'a [f64],
    pub log10_rho: f64,
    pub log10_t: f64,
    pub lnfree_e: f64,
    pub d_lnfree_e_dlnrho: f64,
    pub d_lnfree_e_dlnt: f64,
    pub eta: f64,
    pub d_eta_dlnrho: f64,
    pub d_eta_dlnt: f64,
}

impl OtherKapGetArgs<'_> {
    /// `kap_get` with these arguments (`kap/public/kap_lib.f90:161-235`),
    /// the call a hook makes to obtain the standard opacity.
    ///
    /// # Errors
    /// [`StarError::MicrophysicsError`] if `kap_get` fails.
    pub fn kap_get(&self) -> Result<OtherKapGetResult, StarError> {
        let out = flexmesa_kap::kap_get(
            self.kap_config,
            self.chem_id,
            self.xa,
            self.log10_rho,
            self.log10_t,
            self.lnfree_e,
            self.d_lnfree_e_dlnrho,
            self.d_lnfree_e_dlnt,
            self.eta,
            self.d_eta_dlnrho,
            self.d_eta_dlnt,
        )
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "kap_get failed at cell {}: {e}",
                self.k
            ))
        })?;
        Ok(OtherKapGetResult {
            kap_fracs: out.kap_fracs,
            kap: out.kap,
            dlnkap_dlnrho: out.dlnkap_dln_rho,
            dlnkap_dlnt: out.dlnkap_dln_t,
            // `kap_lib.f90:232-233`: composition derivatives not implemented.
            dlnkap_dxa: vec![0.0; self.xa.len()],
        })
    }
}

/// Outputs of `other_kap_get`: blend fractions
/// `[frac_lowT, frac_highT, frac_Type2, frac_Compton]`, opacity in
/// $\mathrm{cm^2\,g^{-1}}$ and its logarithmic partials.
#[derive(Debug, Clone, PartialEq)]
#[allow(missing_docs)]
pub struct OtherKapGetResult {
    pub kap_fracs: [f64; flexmesa_kap::NUM_KAP_FRACS],
    pub kap: f64,
    pub dlnkap_dlnrho: f64,
    pub dlnkap_dlnt: f64,
    pub dlnkap_dxa: Vec<f64>,
}

/// User-defined opacity routine replacing `kap_get` when `use_other_kap` is
/// set (`star/private/kap_support.f90:481-487`).
pub trait OtherKapGetHook: Send + Sync {
    /// Returns the opacity for one cell.
    ///
    /// # Errors
    /// A non-zero upstream `ierr`, reported as [`StarError`].
    fn other_kap_get(
        &self,
        args: &OtherKapGetArgs<'_>,
    ) -> Result<OtherKapGetResult, StarError>;

    /// Whether the hook may be called concurrently from the parallel cell
    /// loop. A hook returning `false` is called cell by cell from the
    /// evaluating thread; cells are independent, so results are unchanged.
    fn parallel_safe(&self) -> bool {
        true
    }
}

/// Cloneable handle on an installed `other_kap_get` routine
/// (`s% other_kap_get`).
#[derive(Clone)]
pub struct OtherKapGetHandle(pub Arc<dyn OtherKapGetHook>);

impl OtherKapGetHandle {
    /// Wraps an [`OtherKapGetHook`] implementation in a handle.
    #[must_use]
    pub fn new(hook: impl OtherKapGetHook + 'static) -> Self {
        Self(Arc::new(hook))
    }
}

impl std::fmt::Debug for OtherKapGetHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherKapGetHandle(..)")
    }
}
