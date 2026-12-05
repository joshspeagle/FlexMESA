// SPDX-License-Identifier: GPL-3.0-or-later
//! Private unit tests for `quad.rs` (`#[cfg(test)] #[path]`).

use super::{div_sig, FRAC_BITS, WORK_TOP};

/// The restoring long division that `div_sig` replaces.
fn div_sig_bitserial(a: u128, b: u128) -> u128 {
    let mut rem = a;
    let mut quo = 0_u128;
    for _ in 0..=WORK_TOP {
        quo <<= 1;
        if rem >= b {
            rem -= b;
            quo |= 1;
        }
        rem <<= 1;
    }
    quo | u128::from(rem != 0)
}

/// `SplitMix64` step, for a dependency-free deterministic sequence.
fn next(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn sig(s: &mut u64, mode: u64) -> u128 {
    let frac_mask = (1_u128 << FRAC_BITS) - 1;
    let r = (u128::from(next(s)) << 64) | u128::from(next(s));
    let f = match mode % 4 {
        0 => r & frac_mask,
        1 => frac_mask - (r & 0xff), // just below 2^113
        2 => r & 0xff,               // just above 2^112
        _ => (r & frac_mask) & !0xffff_ffff, // many trailing zeros
    };
    (1_u128 << FRAC_BITS) | f
}

#[test]
fn test_div_sig_matches_bit_serial_division_on_random_and_edge_inputs() {
    let mut s = 0x1234_5678_9abc_def0_u64;
    for i in 0..2_000_000_u64 {
        let ma = next(&mut s) % 4;
        let a = sig(&mut s, ma);
        let mb = next(&mut s) % 4;
        let b = sig(&mut s, mb);
        assert_eq!(div_sig(a, b), div_sig_bitserial(a, b), "iter {i}");
    }
    let one = 1_u128 << FRAC_BITS;
    for (a, b) in [(one, one), (one, 2 * one - 1), (2 * one - 1, one)] {
        assert_eq!(div_sig(a, b), div_sig_bitserial(a, b));
    }
}
