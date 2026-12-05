// SPDX-License-Identifier: GPL-3.0-or-later
//! Cached standard reaction $Q$ and $Q_\nu$ values used by
//! `approx21_eps_info` (`net/private/net_approx21.f90`).

use std::sync::OnceLock;

use spyres_chem::NuclideCatalog;

use crate::reaction_synth::synthesize_reaction_info;
use crate::types::NetGeneralInfo;

/// Cached standard reaction $Q$ and $Q_\nu$ values used by `approx21_eps_info`.
#[derive(Debug, Clone, Copy)]
pub struct Approx21ReactionQs {
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rpp_to_he3` ($\mathrm{MeV}$).
    pub qtotal_rpp: f64,
    /// Neutrino energy loss $Q_\nu$ for `rpp_to_he3` ($\mathrm{MeV}$).
    pub qneu_rpp: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_he3_he3_to_h1_h1_he4` ($\mathrm{MeV}$).
    pub qr33: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r34_pp2` ($\mathrm{MeV}$).
    pub qtotal_rpp2: f64,
    /// Neutrino energy loss $Q_\nu$ for `r34_pp2` ($\mathrm{MeV}$).
    pub qneu_rpp2: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r34_pp3` ($\mathrm{MeV}$).
    pub qtotal_rpp3: f64,
    /// Neutrino energy loss $Q_\nu$ for `r34_pp3` ($\mathrm{MeV}$).
    pub qneu_rpp3: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rc12_to_n14` ($\mathrm{MeV}$).
    pub qtotal_rcpg: f64,
    /// Neutrino energy loss $Q_\nu$ for `rc12_to_n14` ($\mathrm{MeV}$).
    pub qneu_rcpg: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rn14_to_c12` ($\mathrm{MeV}$).
    pub qtotal_rnpg: f64,
    /// Neutrino energy loss $Q_\nu$ for `rn14_to_c12` ($\mathrm{MeV}$).
    pub qneu_rnpg: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `ro16_to_n14` ($\mathrm{MeV}$).
    pub qtotal_ropg: f64,
    /// Neutrino energy loss $Q_\nu$ for `ro16_to_n14` ($\mathrm{MeV}$).
    pub qneu_ropg: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rn14_to_o16` ($\mathrm{MeV}$).
    pub qrn14_to_o16: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rprot_to_neut` ($\mathrm{MeV}$).
    pub qtotal_rpen: f64,
    /// Neutrino energy loss $Q_\nu$ for `rprot_to_neut` ($\mathrm{MeV}$).
    pub qneu_rpen: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rneut_to_prot` ($\mathrm{MeV}$).
    pub qtotal_rnep: f64,
    /// Neutrino energy loss $Q_\nu$ for `rneut_to_prot` ($\mathrm{MeV}$).
    pub qneu_rnep: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rni56ec_to_co56` ($\mathrm{MeV}$).
    pub qtotal_rni56ec: f64,
    /// Neutrino energy loss $Q_\nu$ for `rni56ec_to_co56` ($\mathrm{MeV}$).
    pub qneu_rni56ec: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rco56ec_to_fe56` ($\mathrm{MeV}$).
    pub qtotal_rco56ec: f64,
    /// Neutrino energy loss $Q_\nu$ for `rco56ec_to_fe56` ($\mathrm{MeV}$).
    pub qneu_rco56ec: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rn14ag_lite` ($\mathrm{MeV}$).
    pub qrn14ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_he4_he4_he4_to_c12` ($\mathrm{MeV}$).
    pub qr3alf: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_c12_ag_o16` ($\mathrm{MeV}$).
    pub qrc12ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_o16_ag_ne20` ($\mathrm{MeV}$).
    pub qro16ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r1212` ($\mathrm{MeV}$).
    pub qr1212: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r1216_to_mg24` ($\mathrm{MeV}$).
    pub qr1216_to_mg24: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r1216_to_si28` ($\mathrm{MeV}$).
    pub qr1216_to_si28: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r1616a` ($\mathrm{MeV}$).
    pub qr1616a: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r1616g` ($\mathrm{MeV}$).
    pub qr1616g: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_ne20_ag_mg24` ($\mathrm{MeV}$).
    pub qrne20ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_mg24_ag_si28` ($\mathrm{MeV}$).
    pub qrmg24ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_si28_ag_s32` ($\mathrm{MeV}$).
    pub qrsi28ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_s32_ag_ar36` ($\mathrm{MeV}$).
    pub qrs32ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_ar36_ag_ca40` ($\mathrm{MeV}$).
    pub qrar36ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_ca40_ag_ti44` ($\mathrm{MeV}$).
    pub qrca40ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_ti44_ag_cr48` ($\mathrm{MeV}$).
    pub qrti44ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_cr48_ag_fe52` ($\mathrm{MeV}$).
    pub qrcr48ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_fe52_ag_ni56` ($\mathrm{MeV}$).
    pub qrfe52ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rfe52neut_to_fe54` ($\mathrm{MeV}$).
    pub qrfe52neut_to_fe54: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rfe52aprot_to_fe54` ($\mathrm{MeV}$).
    pub qrfe52aprot_to_fe54: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rfe54ng_to_fe56` ($\mathrm{MeV}$).
    pub qrfe54ng_to_fe56: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rfe54aprot_to_fe56` ($\mathrm{MeV}$).
    pub qrfe54aprot_to_fe56: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rfe52aprot_to_ni56` ($\mathrm{MeV}$).
    pub qrfe52aprot_to_ni56: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rfe54prot_to_ni56` ($\mathrm{MeV}$).
    pub qrfe54prot_to_ni56: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rhe4_breakup` ($\mathrm{MeV}$).
    pub qrhe4_breakup: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rhe4_rebuild` ($\mathrm{MeV}$).
    pub qrhe4_rebuild: f64,
}

static APPROX21_QS: OnceLock<Approx21ReactionQs> = OnceLock::new();

impl Approx21ReactionQs {
    /// Returns a copy with all standard reaction neutrino $Q_\nu$ entries
    /// scaled by `factor` (`star/private/net.f90:202-210`).
    #[must_use]
    pub fn with_neuqs_factor(mut self, factor: f64) -> Self {
        if factor != 1.0 {
            self.qneu_rpp *= factor;
            self.qneu_rpp2 *= factor;
            self.qneu_rpp3 *= factor;
            self.qneu_rcpg *= factor;
            self.qneu_rnpg *= factor;
            self.qneu_ropg *= factor;
            self.qneu_rpen *= factor;
            self.qneu_rnep *= factor;
            self.qneu_rni56ec *= factor;
            self.qneu_rco56ec *= factor;
        }
        self
    }
}

fn q_pair(name: &str) -> (f64, f64) {
    synthesize_reaction_info(name, 0)
        .map_or((0.0, 0.0), |r| (r.std_q, r.std_qneu))
}

/// Returns the cached [`Approx21ReactionQs`] table.
#[must_use]
pub fn global_approx21_qs() -> &'static Approx21ReactionQs {
    APPROX21_QS.get_or_init(|| {
        let (qtotal_rpp, qneu_rpp) = q_pair("rpp_to_he3");
        let (qr33, _) = q_pair("r_he3_he3_to_h1_h1_he4");
        let (qtotal_rpp2, qneu_rpp2) = q_pair("r34_pp2");
        let (qtotal_rpp3, qneu_rpp3) = q_pair("r34_pp3");
        let (qtotal_rcpg, qneu_rcpg) = q_pair("rc12_to_n14");
        let (qtotal_rnpg, qneu_rnpg) = q_pair("rn14_to_c12");
        let (qtotal_ropg, qneu_ropg) = q_pair("ro16_to_n14");
        let (qrn14_to_o16, _) = q_pair("rn14_to_o16");
        let (qtotal_rpen, qneu_rpen) = q_pair("rprot_to_neut");
        let (qtotal_rnep, qneu_rnep) = q_pair("rneut_to_prot");
        let (qtotal_rni56ec, qneu_rni56ec) = q_pair("rni56ec_to_co56");
        let (qtotal_rco56ec, qneu_rco56ec) = q_pair("rco56ec_to_fe56");
        let (qrn14ag, _) = q_pair("rn14ag_lite");
        let (qr3alf, _) = q_pair("r_he4_he4_he4_to_c12");
        let (qrc12ag, _) = q_pair("r_c12_ag_o16");
        let (qro16ag, _) = q_pair("r_o16_ag_ne20");
        let (qr1212, _) = q_pair("r1212");
        let (qr1216_to_mg24, _) = q_pair("r1216_to_mg24");
        let (qr1216_to_si28, _) = q_pair("r1216_to_si28");
        let (qr1616a, _) = q_pair("r1616a");
        let (qr1616g, _) = q_pair("r1616g");
        let (qrne20ag, _) = q_pair("r_ne20_ag_mg24");
        let (qrmg24ag, _) = q_pair("r_mg24_ag_si28");
        let (qrsi28ag, _) = q_pair("r_si28_ag_s32");
        let (qrs32ag, _) = q_pair("r_s32_ag_ar36");
        let (qrar36ag, _) = q_pair("r_ar36_ag_ca40");
        let (qrca40ag, _) = q_pair("r_ca40_ag_ti44");
        let (qrti44ag, _) = q_pair("r_ti44_ag_cr48");
        let (qrcr48ag, _) = q_pair("r_cr48_ag_fe52");
        let (qrfe52ag, _) = q_pair("r_fe52_ag_ni56");
        let (qrfe52neut_to_fe54, _) = q_pair("rfe52neut_to_fe54");
        let (qrfe52aprot_to_fe54, _) = q_pair("rfe52aprot_to_fe54");
        let (qrfe54ng_to_fe56, _) = q_pair("rfe54ng_to_fe56");
        let (qrfe54aprot_to_fe56, _) = q_pair("rfe54aprot_to_fe56");
        let (qrfe52aprot_to_ni56, _) = q_pair("rfe52aprot_to_ni56");
        let (qrfe54prot_to_ni56, _) = q_pair("rfe54prot_to_ni56");
        let (qrhe4_breakup, _) = q_pair("rhe4_breakup");
        let (qrhe4_rebuild, _) = q_pair("rhe4_rebuild");
        Approx21ReactionQs {
            qtotal_rpp,
            qneu_rpp,
            qr33,
            qtotal_rpp2,
            qneu_rpp2,
            qtotal_rpp3,
            qneu_rpp3,
            qtotal_rcpg,
            qneu_rcpg,
            qtotal_rnpg,
            qneu_rnpg,
            qtotal_ropg,
            qneu_ropg,
            qrn14_to_o16,
            qtotal_rpen,
            qneu_rpen,
            qtotal_rnep,
            qneu_rnep,
            qtotal_rni56ec,
            qneu_rni56ec,
            qtotal_rco56ec,
            qneu_rco56ec,
            qrn14ag,
            qr3alf,
            qrc12ag,
            qro16ag,
            qr1212,
            qr1216_to_mg24,
            qr1216_to_si28,
            qr1616a,
            qr1616g,
            qrne20ag,
            qrmg24ag,
            qrsi28ag,
            qrs32ag,
            qrar36ag,
            qrca40ag,
            qrti44ag,
            qrcr48ag,
            qrfe52ag,
            qrfe52neut_to_fe54,
            qrfe52aprot_to_fe54,
            qrfe54ng_to_fe56,
            qrfe54aprot_to_fe56,
            qrfe52aprot_to_ni56,
            qrfe54prot_to_ni56,
            qrhe4_breakup,
            qrhe4_rebuild,
        }
    })
}

pub(crate) fn get_qs_rfe56ec(g: &NetGeneralInfo) -> (f64, f64) {
    let nuclides = NuclideCatalog::builtin_ref();
    let iso_name = nuclides
        .get_by_id(g.approx21_ye_iso)
        .map_or("fe56", |e| e.name.as_str());
    let rxn_name = match iso_name {
        "mn56" => "rfe56ec_fake_to_mn56",
        "mn57" => "rfe56ec_fake_to_mn57",
        "cr56" => "rfe56ec_fake_to_cr56",
        "cr57" => "rfe56ec_fake_to_cr57",
        "cr58" => "rfe56ec_fake_to_cr58",
        "cr59" => "rfe56ec_fake_to_cr59",
        "cr60" => "rfe56ec_fake_to_cr60",
        "cr61" => "rfe56ec_fake_to_cr61",
        "cr62" => "rfe56ec_fake_to_cr62",
        "cr63" => "rfe56ec_fake_to_cr63",
        "cr64" => "rfe56ec_fake_to_cr64",
        "cr65" => "rfe56ec_fake_to_cr65",
        "cr66" => "rfe56ec_fake_to_cr66",
        _ => "rco56ec_to_fe56",
    };
    let (q, qneu) = if let Some(idx1) = g.reaction_index_by_name(rxn_name) {
        let r = &g.reactions[idx1 - 1];
        (r.std_q, r.std_qneu)
    } else {
        q_pair(rxn_name)
    };
    (q, qneu * g.reaction_neuqs_factor)
}
