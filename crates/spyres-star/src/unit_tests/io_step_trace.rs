// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `io/step_trace.rs`.

use crate::io::step_trace::JsonLine;

#[test]
fn test_json_line_escapes_strings_and_handles_nonfinite_floats() {
    let mut line = JsonLine::new("test_event");
    line.field_usize("model", 12);
    line.field_bool("converged", false);
    line.field_f64("dt", 1.5e3);
    line.field_f64("bad", f64::NAN);
    line.field_str("msg", "quote\"slash\\nl\nend");
    let s = line.finish();
    assert!(!s.contains('\n'));
    assert!(s.starts_with("{\"event\":\"test_event\","));
    assert!(s.ends_with('}'));
    assert!(s.contains("\"bad\":null"));
    assert!(s.contains("\"msg\":\"quote\\\"slash\\\\nl\\nend\""));
}
