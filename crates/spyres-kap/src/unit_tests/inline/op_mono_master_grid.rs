use super::*;
use std::fmt::Write as _;
use std::io::Write as _;

const SMALL: Dims = Dims {
    nel: 2,
    np: 3,
    nptot: 4,
};

/// One record in upstream's column layout.
fn record(
    iz: i32,
    ite: i32,
    jne: i32,
    epa: &str,
    amu: &str,
    sig: &[&str],
    eu: &[&str],
) -> String {
    let mut s = format!("{iz:02} {ite:03} {jne:03} {epa:>14} {amu:>14}");
    for v in sig {
        write!(s, " {v:>12}").unwrap();
    }
    for v in eu {
        write!(s, " {v:>13}").unwrap();
    }
    s
}

/// A small grid whose values encode (ke, n, m): sig = ke.n m e-0X.
fn small_text(last_newline: bool) -> String {
    let mut out = String::new();
    for ke in 1..=SMALL.nel {
        for n in 1..=SMALL.np {
            let sig: Vec<String> = (1..=SMALL.nptot)
                .map(|m| format!("{ke}.{n}{m}0000e-0{m}"))
                .collect();
            let eu: Vec<String> = (1..=SMALL.nptot)
                .map(|m| format!("-{ke}.{n}{m}0000e+0{m}"))
                .collect();
            let sig_ref: Vec<&str> = sig.iter().map(String::as_str).collect();
            let eu_ref: Vec<&str> = eu.iter().map(String::as_str).collect();
            let epa = if ke == 1 && n == 2 {
                "-00.0000000000".to_string()
            } else {
                format!("{ke:03}.{n:010}")
            };
            // ite/jne differ by element so that "last element wins" shows.
            out.push_str(&record(
                i32::try_from(ke).unwrap() * 10,
                i32::try_from(100 + n + ke).unwrap(),
                i32::try_from(n + 10 * ke).unwrap(),
                &epa,
                &format!("{ke:03}.{n:010}"),
                &sig_ref,
                &eu_ref,
            ));
            if last_newline || !(ke == SMALL.nel && n == SMALL.np) {
                out.push('\n');
            }
        }
    }
    out
}

fn parse(text: &str) -> Result<MasterGrid, KapError> {
    read_master_grid(BufReader::new(text.as_bytes()), SMALL)
}

#[test]
fn record_length_matches_the_upstream_format() {
    assert_eq!(RECORD_LEN, 270_040);
    assert_eq!(
        record(1, 2, 3, "0", "0", &["0"; 4], &["0"; 4]).len(),
        record_len(4)
    );
}

#[test]
fn layout_is_fortran_order_with_one_based_accessors() {
    let g = parse(&small_text(true)).unwrap();
    for ke in 1..=2 {
        for n in 1..=3 {
            for m in 1..=4 {
                let want: f64 =
                    format!("{ke}.{n}{m}0000e-0{m}").parse().unwrap();
                assert_eq!(g.sig(ke, n, m).to_bits(), want.to_bits());
                let flat = (ke - 1) + 2 * ((n - 1) + 3 * (m - 1));
                assert_eq!(g.sig_flat()[flat].to_bits(), want.to_bits());
                let want_eu: f64 =
                    format!("-{ke}.{n}{m}0000e+0{m}").parse().unwrap();
                assert_eq!(g.eumesh(ke, n, m).to_bits(), want_eu.to_bits());
            }
        }
    }
    assert_eq!(g.epatom(1, 2).to_bits(), 0x8000_0000_0000_0000);
    assert_eq!(g.epatom(2, 3), 2.000_000_000_3);
}

#[test]
fn ite_and_jne_come_from_the_last_element_and_iz_amamu_from_record_one() {
    let g = parse(&small_text(true)).unwrap();
    assert_eq!(g.ite(), &[103, 104, 105]);
    assert_eq!(g.jne(), &[21, 22, 23]);
    assert_eq!(g.iz(), &[10, 20]);
    assert_eq!(g.amamu(), &[1.000_000_000_1, 2.000_000_000_1]);
}

#[test]
fn last_record_without_newline_is_accepted() {
    let a = parse(&small_text(true)).unwrap();
    let b = parse(&small_text(false)).unwrap();
    assert_eq!(a, b);
}

#[test]
fn short_and_long_records_are_errors() {
    let text = small_text(true);
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    lines[3].pop();
    let msg = parse(&(lines.join("\n") + "\n")).unwrap_err().to_string();
    assert!(msg.contains("record 4 has"), "{msg}");
    lines[3].push_str("00");
    let msg = parse(&(lines.join("\n") + "\n")).unwrap_err().to_string();
    assert!(msg.contains("record 4 has"), "{msg}");
}

#[test]
fn wrong_record_counts_are_errors() {
    let text = small_text(true);
    let lines: Vec<&str> = text.lines().collect();
    let msg = parse(&(lines[..5].join("\n") + "\n"))
        .unwrap_err()
        .to_string();
    assert!(msg.contains("end of file after 5 records"), "{msg}");
    let msg = parse(&(text.clone() + "\n")).unwrap_err().to_string();
    assert!(msg.contains("data after record 6"), "{msg}");
}

#[test]
fn unparsable_fields_are_errors() {
    let text = small_text(true);
    let bad = text.replacen("-1.140000e+04", "-1.1400x0e+04", 1);
    assert_ne!(bad, text);
    let msg = parse(&bad).unwrap_err().to_string();
    assert!(msg.contains("record 1, eumesh"), "{msg}");
}

#[test]
fn missing_file_is_an_error() {
    let msg = load_master_grid(Path::new("/nonexistent/op_mono_grid.txt"))
        .unwrap_err()
        .to_string();
    assert!(msg.contains("cannot open the OP mono master grid"), "{msg}");
}

#[test]
fn first_load_is_kept_even_when_a_later_call_names_another_file() {
    let dir = std::env::temp_dir()
        .join(format!("spyres-op-master-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let a = dir.join("a.txt");
    let b = dir.join("b.txt");
    let text_a = small_text(true);
    // A second grid that differs from the first in sig(1,1,1).
    let text_b = text_a.replacen("1.110000e-01", "9.990000e-01", 1);
    assert_ne!(text_a, text_b);
    File::create(&a)
        .unwrap()
        .write_all(text_a.as_bytes())
        .unwrap();
    File::create(&b)
        .unwrap()
        .write_all(text_b.as_bytes())
        .unwrap();
    let slot = Mutex::new(None);
    let load = |p: &Path| load_master_grid_dims(p, SMALL);
    // A failed load caches nothing.
    assert!(load_once(&slot, &dir.join("missing.txt"), load).is_err());
    let g1 = load_once(&slot, &a, load).unwrap();
    assert_eq!(g1.sig(1, 1, 1), 0.111);
    // Every later call returns the first grid without reading anything,
    // whatever path it names (op_load_master.f90:50).
    let never = |_: &Path| -> Result<MasterGrid, KapError> { unreachable!() };
    let g2 = load_once(&slot, &a, never).unwrap();
    let g3 = load_once(&slot, &b, never).unwrap();
    let g4 = load_once(&slot, &dir.join("missing.txt"), never).unwrap();
    for g in [&g2, &g3, &g4] {
        assert!(Arc::ptr_eq(&g1, g));
    }
    assert_eq!(g3.sig(1, 1, 1), 0.111);
    assert_eq!(g3.path(), a.as_path());
    for p in [&a, &b] {
        std::fs::remove_file(p).unwrap();
    }
    std::fs::remove_dir(&dir).unwrap();
}
