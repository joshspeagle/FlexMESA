// SPDX-License-Identifier: GPL-3.0-or-later
//! `DGEEV` on the real RSP linear-analysis matrices (`#814`, `#815`).
//!
//! The reference calls in `benchmarks/fortran_mesa/lina_dgeev_oracle/data/`
//! were recorded from MESA 26.4.1 runs of `star/rsp_Type_II_Cepheid`
//! (`N = 800`) and `star/rsp_Cepheid` (`N = 600`) by a linker wrapper around
//! the SDK `liblapack` `dgeev_`, with MESA's own arguments
//! (`star/private/rsp_lina.f90:935-936`: `JOBVL = 'n'`, `JOBVR = 'v'`,
//! `LDA = LDVR = 6004`, `LWORK = 4*N`). Every recorded output must be
//! bit-identical: `INFO`, `WORK(1)`, all `WR` and `WI`, the XOR of the bit
//! patterns of every `VR` column, and the full `VR` columns of the 8
//! lowest-frequency complex pairs.

use std::collections::BTreeMap;
use std::path::PathBuf;

use flexmesa_mtx::lapack::eig::dgeev;

struct Call {
    jobvl: u8,
    jobvr: u8,
    n: usize,
    lda: usize,
    ldvl: usize,
    ldvr: usize,
    lwork: usize,
    a: Vec<(usize, usize, u64)>,
    out: BTreeMap<String, u64>,
}

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s, 16).expect("hex bit pattern")
}

fn load(case: &str) -> Call {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/lina_dgeev_oracle/data")
        .join(format!("{case}.dgeev_call_0001.txt"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let mut call = Call {
        jobvl: b' ',
        jobvr: b' ',
        n: 0,
        lda: 0,
        ldvl: 0,
        ldvr: 0,
        lwork: 0,
        a: Vec::new(),
        out: BTreeMap::new(),
    };
    let mut outputs = false;
    for line in text.lines() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split_whitespace().collect();
        let num = |i: usize| f[i].parse::<usize>().expect("integer field");
        match f[0] {
            "jobvl" => call.jobvl = f[1].as_bytes()[0],
            "jobvr" => call.jobvr = f[1].as_bytes()[0],
            "n" => call.n = num(1),
            "lda" => call.lda = num(1),
            "ldvl" => call.ldvl = num(1),
            "ldvr" => call.ldvr = num(1),
            "lwork" => call.lwork = num(1),
            "A" => call.a.push((num(1), num(2), hex(f[3]))),
            "info" => {
                outputs = true;
                call.out.insert("info".into(), u64::from(f[1] == "0"));
            }
            key if outputs => {
                let k = format!("{key} {}", f[1..f.len() - 1].join(" "));
                call.out.insert(k, hex(f[f.len() - 1]));
            }
            other => panic!("unexpected record {other}"),
        }
    }
    call
}

fn check(case: &str, expected_records: usize) {
    let c = load(case);
    let mut a = vec![0.0_f64; c.lda * c.n];
    for &(i, j, bits) in &c.a {
        a[(i - 1) + (j - 1) * c.lda] = f64::from_bits(bits);
    }
    let mut vl = vec![0.0_f64; c.ldvl.max(1)];
    let mut vr = vec![0.0_f64; c.ldvr * c.n];
    let res = dgeev(
        c.jobvl, c.jobvr, c.n, &mut a, c.lda, &mut vl, c.ldvl, &mut vr, c.ldvr,
        c.lwork,
    )
    .expect("dgeev");
    let mut got: BTreeMap<String, u64> = BTreeMap::new();
    got.insert("info".into(), u64::from(res.info == 0));
    got.insert("work1 ".into(), res.work1.to_bits());
    for k in 0..c.n {
        got.insert(format!("WR {}", k + 1), res.wr[k].to_bits());
        got.insert(format!("WI {}", k + 1), res.wi[k].to_bits());
        let mut x = 0_u64;
        for i in 0..c.n {
            x ^= vr[i + k * c.ldvr].to_bits();
        }
        got.insert(format!("VRX {}", k + 1), x);
    }
    let mut same = 0_usize;
    let mut first_bad = Vec::new();
    for (key, want) in &c.out {
        let have = if let Some(rest) = key.strip_prefix("VR ") {
            let ij: Vec<usize> = rest
                .split_whitespace()
                .map(|s| s.parse().expect("index"))
                .collect();
            Some(vr[(ij[0] - 1) + (ij[1] - 1) * c.ldvr].to_bits())
        } else {
            got.get(key).copied()
        };
        if have == Some(*want) {
            same += 1;
        } else if first_bad.len() < 5 {
            first_bad.push(format!("{key}: want {want:016X} got {have:016X?}"));
        }
    }
    assert_eq!(c.out.len(), expected_records, "{case}: record count");
    assert_eq!(
        same,
        c.out.len(),
        "{case}: {same} of {} recorded DGEEV outputs bit-identical; first \
         differences: {first_bad:?}",
        c.out.len()
    );
}

#[test]
fn dgeev_matches_mesa_sdk_bit_for_bit_on_rsp_type_ii_cepheid_lina_matrix() {
    check("rsp_Type_II_Cepheid", 15202);
}

#[test]
fn dgeev_matches_mesa_sdk_bit_for_bit_on_rsp_cepheid_lina_matrix() {
    check("rsp_Cepheid", 11402);
}
