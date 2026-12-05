use super::*;

/// Lines written by the SDK gfortran for
/// `write(*,*) "x", v, " to ", v` (`x` is a character item, so the record
/// is `" x"` followed by the items).
#[test]
fn matches_measured_gfortran_output() {
    let cases: [(f32, &str); 12] = [
        (5.486_055_85, "   5.48605585    "),
        (-0.205_206_335, " -0.205206335    "),
        (-13.342_160_2, "  -13.3421602    "),
        (0.05, "   5.00000007E-02"),
        (1.0e10, "   1.00000000E+10"),
        (0.0, "   0.00000000    "),
        (123_456_789.0, "   123456792.    "),
        (-9.751_594_54, "  -9.75159454    "),
        (0.1, "  0.100000001    "),
        (0.099_999_994, "   9.99999940E-02"),
        (999_999_999.0, "   1.00000000E+09"),
        (1.0e-5, "   9.99999975E-06"),
    ];
    for (x, want) in cases {
        assert_eq!(real4(x), want, "{x}");
    }
    assert_eq!(int(-1), "          -1");
    // `write(*,2)` lines measured with the same compiler.
    assert_eq!(
        format!(
            "{}{:>12}{}{}",
            a55("op_mono_get_radacc bad logT logRho"),
            17,
            d26_16(4.8),
            d26_16(-1.234_567_890_123_456_7)
        ),
        "                     op_mono_get_radacc bad logT logRho          \
         17    4.7999999999999998D+00   -1.2345678901234567D+00"
    );
    assert_eq!(d26_16(-0.0), "    0.0000000000000000D+00");
    assert_eq!(d26_16(1.5e-120), "    1.5000000000000001-120");
    assert_eq!(d26_16(1.0e100), "    1.0000000000000000+100");
    assert_eq!(d26_16(123_456.789), "    1.2345678900000000D+05");
    assert_eq!(int(101), "         101");
}
