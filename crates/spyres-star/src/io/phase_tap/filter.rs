// SPDX-License-Identifier: GPL-3.0-or-later
//! Environment variable filter parsing for `SPYRES_PHASE_TAP`.

use std::collections::BTreeSet;
use std::env;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ZoneSpec {
    None,
    Default,
    All,
}

#[derive(Debug, Clone)]
pub(super) struct TapFilter {
    pub(super) emit_relax: bool,
    pub(super) emit_remesh: bool,
    pub(super) emit_amr: bool,
    pub(super) stage: Option<usize>,
    pub(super) first_model: Option<usize>,
    pub(super) last_model: Option<usize>,
    pub(super) zone_mode: ZoneSpec,
    pub(super) explicit_zones: Vec<isize>,
}

impl Default for TapFilter {
    fn default() -> Self {
        Self {
            emit_relax: true,
            emit_remesh: true,
            emit_amr: true,
            stage: None,
            first_model: None,
            last_model: None,
            zone_mode: ZoneSpec::Default,
            explicit_zones: Vec::new(),
        }
    }
}

impl TapFilter {
    pub(super) fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Ok(raw) = env::var("SPYRES_PHASE_TAP_PHASES") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                let mut relax = false;
                let mut remesh = false;
                let mut amr = false;
                for tok in trimmed.split(',') {
                    match tok.trim().to_ascii_lowercase().as_str() {
                        "relax" => relax = true,
                        "remesh" => remesh = true,
                        "amr" => amr = true,
                        "all" => {
                            relax = true;
                            remesh = true;
                            amr = true;
                        }
                        _ => {}
                    }
                }
                cfg.emit_relax = relax;
                cfg.emit_remesh = remesh;
                cfg.emit_amr = amr;
            }
        }
        cfg.stage = env::var("SPYRES_PHASE_TAP_STAGE")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0);
        cfg.first_model = env::var("SPYRES_PHASE_TAP_FIRST")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        cfg.last_model = env::var("SPYRES_PHASE_TAP_LAST")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
        if let Ok(raw) = env::var("SPYRES_PHASE_TAP_ZONES") {
            cfg.apply_zone_spec(&raw);
        }
        cfg
    }

    pub(super) fn apply_zone_spec(&mut self, raw: &str) {
        let trimmed = raw.trim().to_ascii_lowercase();
        if trimmed.is_empty() || trimmed == "default" {
            self.zone_mode = ZoneSpec::Default;
            self.explicit_zones.clear();
            return;
        }
        if trimmed == "none" {
            self.zone_mode = ZoneSpec::None;
            self.explicit_zones.clear();
            return;
        }
        if trimmed == "all" {
            self.zone_mode = ZoneSpec::All;
            self.explicit_zones.clear();
            return;
        }
        self.zone_mode = ZoneSpec::None;
        self.explicit_zones.clear();
        for tok in trimmed.split(',') {
            let t = tok.trim();
            if t == "nz" || t == "center" {
                self.explicit_zones.push(-1);
            } else if t == "mid" {
                self.explicit_zones.push(-2);
            } else if t == "surface" {
                self.explicit_zones.push(1);
            } else if let Some(k) = t.parse::<isize>().ok().filter(|&v| v >= 1)
            {
                self.explicit_zones.push(k);
            }
        }
    }

    pub(super) fn stage_matches(&self, stage: usize) -> bool {
        self.stage.is_none_or(|target| stage == target)
    }

    pub(super) fn model_matches(&self, model_number: usize) -> bool {
        if self.first_model.is_some_and(|first| model_number < first) {
            return false;
        }
        if self.last_model.is_some_and(|last| model_number > last) {
            return false;
        }
        true
    }

    pub(super) fn selected_zones(&self, nz: usize) -> Vec<usize> {
        if nz == 0 {
            return Vec::new();
        }
        if self.explicit_zones.is_empty() {
            return match self.zone_mode {
                ZoneSpec::None => Vec::new(),
                ZoneSpec::Default => {
                    if nz == 1 {
                        vec![1]
                    } else {
                        vec![1, nz]
                    }
                }
                ZoneSpec::All => (1..=nz).collect(),
            };
        }
        let mut set = BTreeSet::new();
        for &code in &self.explicit_zones {
            let k = match code {
                -1 => nz,
                -2 => nz.div_ceil(2),
                pos if pos > 0 => usize::try_from(pos).unwrap_or(0),
                _ => continue,
            };
            if k >= 1 && k <= nz {
                set.insert(k);
            }
        }
        set.into_iter().collect()
    }
}
