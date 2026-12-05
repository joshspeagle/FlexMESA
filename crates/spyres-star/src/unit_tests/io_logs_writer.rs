// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `io/logs_writer.rs`.

use crate::io::logs_writer::*;

#[test]
fn test_star_logs_writer_record_step_clears_history_names_after_write_and_retains_rows(
) {
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    let dir = std::env::temp_dir()
        .join(format!("spyres_star_hist_mut_{}", std::process::id()));
    let _cleanup = Cleanup(dir.clone());
    std::fs::create_dir_all(&dir).expect("create temp dir");

    let mut model = crate::load_zams_model(
        crate::StarControls {
            initial_mass: 1.0,
            initial_z: 0.02,
            zbase: 0.02,
            output: crate::OutputControls {
                history_interval: 10,
                write_profiles_flag: false,
                ..crate::OutputControls::default()
            },
            ..crate::StarControls::default()
        },
        crate::StarJobControls::default(),
    )
    .expect("1 Msun ZAMS");
    model.controls.output.need_to_set_history_names_etc = true;

    let mut slw =
        StarLogsWriter::for_stage(&model, &dir, &dir, None, Some(false))
            .expect("for_stage");
    let hist_path = dir.join("LOGS/history.data");

    model.model_number = 10;
    slw.record_step(&mut model, false, false).expect("row 10");
    assert!(
        !model.controls.output.need_to_set_history_names_etc,
        "need_to_set_history_names_etc must clear after the history write"
    );
    model.model_number = 20;
    slw.record_step(&mut model, false, false).expect("row 20");

    let tbl =
        crate::read_mesa_log_file(&hist_path).expect("read retained rows");
    assert_eq!(tbl.column("model_number"), Some(&[10.0, 20.0][..]));

    // `sync_history_target` does not clear `need_to_set_history_names_etc`
    // before the write (`history.f90:499`); `record_step` replaces and clears.
    model.controls.output.need_to_set_history_names_etc = true;
    slw.sync_history_target(&model);
    assert!(model.controls.output.need_to_set_history_names_etc);
    assert!(slw.needs_history_header_for(&model, false));
    model.model_number = 30;
    slw.record_step(&mut model, false, false).expect("row 30");
    assert!(!model.controls.output.need_to_set_history_names_etc);

    let tbl_reset =
        crate::read_mesa_log_file(&hist_path).expect("read reset history");
    assert_eq!(tbl_reset.column("model_number"), Some(&[30.0][..]));
}
