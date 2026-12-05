// SPDX-License-Identifier: GPL-3.0-or-later
//! Embedded `.net` file bundle and upstream special-case multi-body reaction
//! patterns (`net/private/net_initialize.f90:2155-2295`).

use std::collections::HashMap;
use std::sync::OnceLock;

const RAW_NETS_BUNDLE: &[u8] = include_bytes!("../data/nets.bin");

static NET_FILES: OnceLock<HashMap<String, String>> = OnceLock::new();

/// Returns the embedded map of all 83 MESA `.net` and `add_*` files.
#[must_use]
pub fn builtin_net_files() -> &'static HashMap<String, String> {
    NET_FILES.get_or_init(|| {
        let mut pos = 8_usize; // skip b"FNET0001"
        let read_u32 = |p: &mut usize| -> usize {
            let v = u32::from_le_bytes(
                RAW_NETS_BUNDLE[*p..*p + 4].try_into().unwrap_or([0; 4]),
            ) as usize;
            *p += 4;
            v
        };
        let count = read_u32(&mut pos);
        let mut map = HashMap::with_capacity(count);
        for _ in 0..count {
            let nlen = read_u32(&mut pos);
            let name =
                String::from_utf8_lossy(&RAW_NETS_BUNDLE[pos..pos + nlen])
                    .into_owned();
            pos += nlen;
            let clen = read_u32(&mut pos);
            let content =
                String::from_utf8_lossy(&RAW_NETS_BUNDLE[pos..pos + clen])
                    .into_owned();
            pos += clen;
            map.insert(name, content);
        }
        map
    })
}

pub(crate) struct SpecialCaseReaction {
    pub(crate) reactants: &'static [&'static str],
    pub(crate) r1: &'static str,
    pub(crate) r2: &'static str,
}

const fn special(
    reactants: &'static [&'static str],
    r1: &'static str,
    r2: &'static str,
) -> SpecialCaseReaction {
    SpecialCaseReaction { reactants, r1, r2 }
}

/// Upstream `net/private/net_initialize.f90:2155-2295`
/// (`init_special_case_reaction_info`, all 51 multi-body / non-pattern rows).
pub(crate) const SPECIAL_CASE_REACTIONS: &[SpecialCaseReaction] = &[
    special(&["h1", "h2"], "r_h1_h1_wk_h2", "r_h1_h1_ec_h2"),
    special(
        &["neut", "h1", "h2"],
        "r_neut_h1_h1_to_h1_h2",
        "r_h1_h2_to_neut_h1_h1",
    ),
    special(&["h1", "h2", "h3"], "r_h2_h2_to_h1_h3", "r_h1_h3_to_h2_h2"),
    special(&["h3", "he3"], "r_he3_ec_h3", ""),
    special(
        &["neut", "h2", "he3"],
        "r_h2_h2_to_neut_he3",
        "r_neut_he3_to_h2_h2",
    ),
    special(&["h1", "he3", "he4"], "r_h1_he3_wk_he4", ""),
    special(&["h2", "he4"], "r_h2_h2_to_he4", "r_he4_to_h2_h2"),
    special(
        &["neut", "h2", "h3", "he4"],
        "r_h2_h3_to_neut_he4",
        "r_neut_he4_to_h2_h3",
    ),
    special(
        &["h1", "h2", "he3", "he4"],
        "r_h2_he3_to_h1_he4",
        "r_h1_he4_to_h2_he3",
    ),
    special(
        &["h2", "h3", "he3", "he4"],
        "r_h3_he3_to_h2_he4",
        "r_h2_he4_to_h3_he3",
    ),
    special(
        &["neut", "h3", "he4"],
        "r_h3_h3_to_neut_neut_he4",
        "r_neut_neut_he4_to_h3_h3",
    ),
    special(
        &["h1", "he3", "he4"],
        "r_he3_he3_to_h1_h1_he4",
        "r_h1_h1_he4_to_he3_he3",
    ),
    special(
        &["neut", "h1", "he4", "li6"],
        "r_li6_to_neut_h1_he4",
        "r_neut_h1_he4_to_li6",
    ),
    special(
        &["neut", "h2", "he4", "li7"],
        "r_h2_li7_to_neut_he4_he4",
        "r_neut_he4_he4_to_h2_li7",
    ),
    special(
        &["neut", "h3", "he4", "li7"],
        "r_h3_li7_to_neut_neut_he4_he4",
        "r_neut_neut_he4_he4_to_h3_li7",
    ),
    special(
        &["h1", "h2", "li6", "li7"],
        "r_h1_li7_to_h2_li6",
        "r_h2_li6_to_h1_li7",
    ),
    special(&["be7", "li7"], "r_be7_wk_li7", ""),
    special(
        &["h1", "h2", "he4", "be7"],
        "r_h2_be7_to_h1_he4_he4",
        "r_h1_he4_he4_to_h2_be7",
    ),
    special(
        &["neut", "he4", "be7"],
        "r_neut_be7_to_he4_he4",
        "r_he4_he4_to_neut_be7",
    ),
    special(
        &["h1", "he3", "he4", "be7"],
        "r_he3_be7_to_h1_h1_he4_he4",
        "r_h1_h1_he4_he4_to_he3_be7",
    ),
    special(
        &["neut", "h2", "li6", "be7"],
        "r_neut_be7_to_h2_li6",
        "r_h2_li6_to_neut_be7",
    ),
    special(
        &["neut", "h3", "li7", "be9"],
        "r_neut_be9_to_h3_li7",
        "r_h3_li7_to_neut_be9",
    ),
    special(
        &["neut", "he4", "be9"],
        "r_be9_to_neut_he4_he4",
        "r_neut_he4_he4_to_be9",
    ),
    special(
        &["h1", "h2", "he4", "be9"],
        "r_h1_be9_to_h2_he4_he4",
        "r_h2_he4_he4_to_h1_be9",
    ),
    special(
        &["neut", "h1", "he4", "b8"],
        "r_neut_b8_to_h1_he4_he4",
        "r_h1_he4_he4_to_neut_b8",
    ),
    special(
        &["h1", "he4", "b11"],
        "r_h1_b11_to_he4_he4_he4",
        "r_he4_he4_he4_to_h1_b11",
    ),
    special(
        &["neut", "h3", "be9", "b11"],
        "r_neut_b11_to_h3_be9",
        "r_h3_be9_to_neut_b11",
    ),
    special(&["h1", "he4", "c9"], "r_c9_wk_h1_he4_he4", ""),
    special(
        &["neut", "he4", "c11"],
        "r_neut_c11_to_he4_he4_he4",
        "r_he4_he4_he4_to_neut_c11",
    ),
    special(
        &["he4", "c12"],
        "r_he4_he4_he4_to_c12",
        "r_c12_to_he4_he4_he4",
    ),
    special(
        &["neut", "h2", "c13", "n14"],
        "r_neut_n14_to_h2_c13",
        "r_h2_c13_to_neut_n14",
    ),
    special(
        &["neut", "h2", "c14", "n15"],
        "r_neut_n15_to_h2_c14",
        "r_h2_c14_to_neut_n15",
    ),
    special(
        &["h1", "he4", "o13", "o15"],
        "r_he4_o13_to_h1_h1_o15",
        "r_h1_h1_o15_to_he4_o13",
    ),
    special(
        &["he4", "c12", "ne20"],
        "r_c12_c12_to_he4_ne20",
        "r_he4_ne20_to_c12_c12",
    ),
    special(
        &["h1", "c12", "na23"],
        "r_c12_c12_to_h1_na23",
        "r_h1_na23_to_c12_c12",
    ),
    special(
        &["neut", "c12", "mg23"],
        "r_neut_mg23_to_c12_c12",
        "r_c12_c12_to_neut_mg23",
    ),
    special(
        &["he4", "c12", "o16", "mg24"],
        "r_c12_o16_to_he4_mg24",
        "r_he4_mg24_to_c12_o16",
    ),
    special(
        &["h1", "c12", "o16", "al27"],
        "r_c12_o16_to_h1_al27",
        "r_h1_al27_to_c12_o16",
    ),
    special(
        &["neut", "c12", "o16", "si27"],
        "r_neut_si27_to_c12_o16",
        "r_c12_o16_to_neut_si27",
    ),
    special(
        &["he4", "o16", "si28"],
        "r_o16_o16_to_he4_si28",
        "r_he4_si28_to_o16_o16",
    ),
    special(
        &["he4", "c12", "ne20", "si28"],
        "r_c12_ne20_to_he4_si28",
        "r_he4_si28_to_c12_ne20",
    ),
    special(
        &["h1", "o16", "p31"],
        "r_o16_o16_to_h1_p31",
        "r_h1_p31_to_o16_o16",
    ),
    special(
        &["h1", "c12", "ne20", "p31"],
        "r_c12_ne20_to_h1_p31",
        "r_h1_p31_to_c12_ne20",
    ),
    special(&["h1", "al25", "s27"], "r_s27_wk_h1_h1_al25", ""),
    special(
        &["neut", "o16", "s31"],
        "r_o16_o16_to_neut_s31",
        "r_neut_s31_to_o16_o16",
    ),
    special(
        &["neut", "c12", "ne20", "s31"],
        "r_c12_ne20_to_neut_s31",
        "r_neut_s31_to_c12_ne20",
    ),
    special(&["h1", "p29", "ar31"], "r_ar31_wk_h1_h1_p29", ""),
    special(
        &["h1", "he4", "ca36", "ca38"],
        "r_he4_ca36_to_h1_h1_ca38",
        "r_h1_h1_ca38_to_he4_ca36",
    ),
    special(
        &["neut", "h1", "h3", "he3", "he4"],
        "r_h3_he3_to_neut_h1_he4",
        "",
    ),
    special(
        &["neut", "h1", "he3", "he4", "li7"],
        "r_he3_li7_to_neut_h1_he4_he4",
        "",
    ),
    special(
        &["neut", "h1", "h3", "he4", "be7"],
        "r_h3_be7_to_neut_h1_he4_he4",
        "",
    ),
];
