// SPDX-License-Identifier: GPL-3.0-or-later
//! Step-dump records (`FLEXMESA_STEPDUMP`, `#372`) of a binary's startup
//! relax phases carry the star id of the star being relaxed, as MESA's
//! `s% id` does: `do_initial_orbit_sync_1` relaxes `b% s1% id` and
//! `do_initial_orbit_sync_2` relaxes `b% s2% id`
//! (`binary/private/run_binary_support.f90:319-340`), and the two stars are
//! allocated in order, star 1 then star 2 (`run_binary_support.f90:222-250`).
//!
//! This file holds a single test: the dump's settings are read from the
//! environment once per process.

#![forbid(unsafe_code)]

use flexmesa_binary::{BinaryInlistControls, BinarySystem};
use flexmesa_const::SECYER;
use flexmesa_star::{load_zams_model, StarControls, StarJobControls};

fn rotating_zams(mass_msun: f64) -> flexmesa_star::StarModel {
    let ctrl = StarControls {
        initial_mass: mass_msun,
        zbase: 0.02,
        use_gold2_tolerances: true,
        ..StarControls::default()
    };
    let mut s =
        load_zams_model(ctrl, StarJobControls::default()).expect("ZAMS model");
    // Rotation already on, so the initial orbit sync is a relax
    // (`star_relax_uniform_omega`) that calls the solver.
    s.controls.rotation_flag = true;
    s.dt = 2.0 * SECYER;
    s.dt_next = 2.0 * SECYER;
    flexmesa_star::report_utils::set_phot_info(&mut s);
    s
}

#[test]
fn initial_orbit_sync_relax_of_star_2_writes_records_with_star_id_2() {
    let dump = std::env::temp_dir().join(format!(
        "flexmesa-star2-stepdump-id-{}.txt",
        std::process::id()
    ));
    let _ = std::fs::remove_file(&dump);
    std::env::set_var("FLEXMESA_STEPDUMP", &dump);
    std::env::set_var("FLEXMESA_STEPDUMP_STEPS", "1");

    let s1 = rotating_zams(5.0);
    let s2 = rotating_zams(4.0);
    let bctrl = BinaryInlistControls {
        evolve_both_stars: true,
        m1_msun: 5.0,
        m2_msun: 4.0,
        initial_period_in_days: 1.2,
        do_initial_orbit_sync_1: true,
        do_initial_orbit_sync_2: true,
        do_jdot_mb: false,
        ..BinaryInlistControls::default()
    };
    let _sys = BinarySystem::from_controls_two_stars(s1, s2, bctrl)
        .expect("two-star binary with initial orbit sync");

    let text = std::fs::read_to_string(&dump).expect("step dump written");
    let _ = std::fs::remove_file(&dump);

    // `NAMES id ...` is written once per star id. Star 1's relax runs
    // first, so a star 2 relax that ran as id 1 would add no second line.
    let names: Vec<&str> = text
        .lines()
        .filter(|l| l.starts_with("NAMES "))
        .filter_map(|l| l.split_whitespace().nth(1))
        .collect();
    assert_eq!(
        names,
        ["1", "2"],
        "star 1's relax dumps as id 1 and star 2's as id 2"
    );
    for id in ["1", "2"] {
        let calls = text
            .lines()
            .filter(|l| {
                let p: Vec<&str> = l.split_whitespace().collect();
                p.first() == Some(&"CALL") && p.get(1) == Some(&id)
            })
            .count();
        assert!(calls > 0, "no CALL records for star id {id}");
    }
}
