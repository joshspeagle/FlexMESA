use super::*;

fn bits(field: &str, d: i64) -> u64 {
    read_real(field.as_bytes(), d).unwrap().to_bits()
}

#[test]
fn grid_forms_convert_to_the_correctly_rounded_double() {
    assert_eq!(bits("9.477800e-12", 6), 9.4778e-12_f64.to_bits());
    assert_eq!(bits("-1.000000e+99", 6), (-1.0e99_f64).to_bits());
    assert_eq!(bits("+1.000000e+99", 6), 1.0e99_f64.to_bits());
    assert_eq!(bits("001.0080000162", 10), 1.008_000_016_2_f64.to_bits());
}

#[test]
fn minus_zero_keeps_its_sign_and_blank_fields_read_as_plus_zero() {
    assert_eq!(bits("-00.0000000000", 10), 0x8000_0000_0000_0000);
    assert_eq!(bits("            ", 6), 0);
    assert_eq!(bits("-           ", 6), 0);
}

#[test]
fn missing_decimal_point_scales_by_ten_to_the_minus_d() {
    assert_eq!(bits("     1234567", 6), 1.234_567_f64.to_bits());
    assert_eq!(bits("1234567e-3  ", 6), 1.234_567e-3_f64.to_bits());
    assert_eq!(bits("  123456789012", 10), 12.345_678_901_2_f64.to_bits());
}

#[test]
fn blanks_inside_a_field_are_ignored() {
    assert_eq!(bits("1 2 3.4e-1  ", 6), 12.34_f64.to_bits());
    assert_eq!(bits("  2.5e - 3  ", 6), 2.5e-3_f64.to_bits());
}

#[test]
fn exponent_letters_and_sign_only_exponents_are_accepted() {
    assert_eq!(bits("1.000000-100", 6), 1.0e-100_f64.to_bits());
    assert_eq!(bits("1.0d+05     ", 6), 1.0e5_f64.to_bits());
    assert_eq!(bits("1.0q5       ", 6), 1.0e5_f64.to_bits());
}

#[test]
fn malformed_real_fields_are_errors() {
    assert!(read_real(b"1.0.0       ", 6).is_err());
    assert!(read_real(b"1.0x5       ", 6).is_err());
    assert!(read_real(b"e+05        ", 6).is_err());
    assert!(read_real(b"1.0e        ", 6).is_err());
    assert!(read_real(b"NaN         ", 6).is_err());
}

/// Every field of `synthetic_fields.txt` converts exactly as MESA's
/// gfortran read it (`gen_master_grid_oracle.f90`, `synth_*` rows of the
/// committed reference). Needs no data bundle.
#[test]
fn synthetic_fields_match_the_gfortran_reference_bit_for_bit() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/op_mono_master_grid");
    let fields =
        std::fs::read_to_string(dir.join("synthetic_fields.txt")).unwrap();
    let reference = std::fs::read_to_string(
        dir.join("mesa_26_4_1_master_grid_reference.tsv"),
    )
    .unwrap();
    let fields: Vec<&str> = fields.lines().collect();
    let mut checked = 0;
    for row in reference.lines().filter(|l| l.starts_with("synth_")) {
        let cols: Vec<&str> = row.split('\t').collect();
        let (kind, code, line) =
            (cols[0], cols[1], cols[2].parse::<usize>().unwrap());
        let rec = fields[line - 1];
        assert_eq!(&rec[..3], code, "line {line}");
        let (w, d) = match code {
            "E12" => (12, 6),
            "E13" => (13, 6),
            "F14" => (14, 10),
            "I02" => (2, 0),
            "I03" => (3, 0),
            other => panic!("unknown code {other}"),
        };
        // Pad as gfortran pads a short record (PAD='YES').
        let field = format!("{:<w$}", &rec[3..]);
        let field = &field.as_bytes()[..w];
        match kind {
            "synth_real" => {
                let want = u64::from_str_radix(cols[4], 16).unwrap();
                let got = read_real(field, d).unwrap().to_bits();
                assert_eq!(
                    got, want,
                    "line {line} {rec:?}: {got:016X} != {want:016X}"
                );
            }
            "synth_int" => {
                assert_eq!(
                    read_int(field),
                    Ok(cols[4].parse::<i32>().unwrap()),
                    "line {line}"
                );
            }
            "synth_err" => {
                let failed = if code.starts_with('I') {
                    read_int(field).is_err()
                } else {
                    read_real(field, d).is_err()
                };
                assert!(failed, "line {line} {rec:?}: gfortran rejected it");
            }
            other => panic!("unknown kind {other}"),
        }
        checked += 1;
    }
    assert_eq!(checked, fields.len());
}

#[test]
fn integer_fields_follow_read_decimal() {
    assert_eq!(read_int(b"01"), Ok(1));
    assert_eq!(read_int(b" 7"), Ok(7));
    assert_eq!(read_int(b"-1"), Ok(-1));
    assert_eq!(read_int(b"  "), Ok(0));
    assert_eq!(read_int(b"1 2"), Ok(12));
    assert!(read_int(b" -").is_err());
    assert!(read_int(b"1x").is_err());
}

#[test]
fn list_directed_reads_take_values_across_records_and_skip_the_rest() {
    let text = b"         1    1.0080  : IZ, AMAMU\n\
                 140  320\n    2  : ITE1, ITE2, ITE3\n\
                 7.32E-02,2.00E+01 , 9 9\n\
                 1\t10000\r\n";
    let mut l = ListDirected::new(text);
    let t = l.read_items(2).unwrap();
    assert_eq!(list_int(t[0]), Ok(1));
    assert_eq!(
        list_real_f32(t[1]).map(f32::to_bits),
        Ok(1.008_f32.to_bits())
    );
    // Three values over two records.
    let t = l.read_items(3).unwrap();
    assert_eq!(t, [&b"140"[..], b"320", b"2"]);
    let t = l.read_items(2).unwrap();
    assert_eq!(
        list_real_f32(t[0]).map(f32::to_bits),
        Ok(7.32e-2_f32.to_bits())
    );
    assert_eq!(list_real_f32(t[1]), Ok(20.0));
    let t = l.read_items(2).unwrap();
    assert_eq!((list_int(t[0]), list_int(t[1])), (Ok(1), Ok(10000)));
    assert!(l.read_items(1).is_err());
}

#[test]
fn list_directed_reals_round_once_to_f32() {
    // Halfway between 1 and the next f32, plus a little: rounds up only
    // when converted directly (through f64 it would round to even).
    let t = b"1.00000005960464477539062500001";
    assert_eq!(list_real_f32(t), Ok(1.000_000_1_f32));
    assert_eq!(list_real_f32(b"1.0d-3"), Ok(1.0e-3_f32));
    assert_eq!(list_real_f32(b"2.5+1"), Ok(25.0));
    assert_eq!(list_real_f32(b"-0.0").map(f32::to_bits), Ok(0x8000_0000));
    assert_eq!(list_real_f32(b"7"), Ok(7.0));
}

#[test]
fn unsupported_or_malformed_list_directed_input_is_an_error() {
    assert!(ListDirected::new(b",1 2\n").read_items(2).is_err());
    assert!(ListDirected::new(b"1,,2\n").read_items(2).is_err());
    assert!(ListDirected::new(b"2*5\n").read_items(2).is_err());
    assert!(ListDirected::new(b"1 /\n").read_items(2).is_err());
    assert!(ListDirected::new(b"1\n").read_items(2).is_err());
    assert!(list_int(b"1.0").is_err());
    assert!(list_int(b"+").is_err());
    assert!(list_real_f32(b"+").is_err());
    assert!(list_real_f32(b"7.32X-02").is_err());
    assert!(list_real_f32(b":").is_err());
}

/// Every value of `op_mono_op4stars/synthetic_list.txt` reads exactly as
/// MESA's gfortran read it list-directed (`gen_op4stars_oracle.f90`,
/// `synth_*` rows of the committed reference). Needs no data bundle.
#[test]
fn synthetic_list_values_match_the_gfortran_reference_bit_for_bit() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/op_mono_op4stars");
    let lines =
        std::fs::read_to_string(dir.join("synthetic_list.txt")).unwrap();
    let reference =
        std::fs::read_to_string(dir.join("mesa_26_4_1_op4stars_reference.tsv"))
            .unwrap();
    let lines: Vec<&str> = lines.lines().collect();
    let mut checked = 0;
    for row in reference.lines().filter(|l| l.starts_with("synth_")) {
        let cols: Vec<&str> = row.split('\t').collect();
        let line = cols[1].parse::<usize>().unwrap();
        let rec = lines[line - 1];
        let (code, text) = (&rec[..1], &rec[2..]);
        let got_real = || {
            let mut l = ListDirected::new(text.as_bytes());
            l.read_items(1).and_then(|t| list_real_f32(t[0]))
        };
        let got_int = || {
            let mut l = ListDirected::new(text.as_bytes());
            l.read_items(1).and_then(|t| list_int(t[0]))
        };
        match cols[0] {
            "synth_real" => {
                let want = u32::from_str_radix(cols[5], 16).unwrap();
                let got = got_real().unwrap().to_bits();
                assert_eq!(got, want, "line {line} {rec:?}: {got:08X}");
            }
            "synth_int" => {
                let want = cols[5].parse::<i32>().unwrap();
                assert_eq!(got_int(), Ok(want), "line {line} {rec:?}");
            }
            "synth_err" => {
                let failed = if code == "I" {
                    got_int().is_err()
                } else {
                    got_real().is_err()
                };
                assert!(failed, "line {line} {rec:?}: gfortran rejected it");
            }
            other => panic!("unknown kind {other}"),
        }
        checked += 1;
    }
    assert_eq!(checked, lines.len());
}
