use super::*;
use crate::unit_tests::op_mono_helpers::{encode, words, Item};

#[test]
fn items_are_read_in_order_and_the_rest_of_the_record_is_skipped() {
    let recs = vec![
        words(&[Item::I(7), Item::R(1.5), Item::I(-3)]),
        words(&[Item::R(-0.0)]),
    ];
    let mut f = SeqUnformatted::new(encode(&recs, 1 << 20));
    let mut r = f.next_record().unwrap();
    assert_eq!(r.i32(), Ok(7));
    assert_eq!(r.f32().map(f32::to_bits), Ok(1.5_f32.to_bits()));
    // -3 is left unread, as by a READ with a shorter list.
    let mut r = f.next_record().unwrap();
    assert_eq!(r.f32().map(f32::to_bits), Ok(0x8000_0000));
    assert!(f.next_record().is_err());
}

#[test]
fn reading_past_the_end_of_a_record_is_a_short_record_error() {
    let recs = vec![words(&[Item::I(1)])];
    let mut f = SeqUnformatted::new(encode(&recs, 1 << 20));
    let mut r = f.next_record().unwrap();
    assert_eq!(r.i32(), Ok(1));
    assert!(r.i32().unwrap_err().starts_with("short record"));
}

#[test]
fn subrecords_are_joined_into_one_record() {
    let items: Vec<Item> = (0..10).map(Item::I).collect();
    let recs = vec![words(&items), words(&[Item::I(99)])];
    // 40 bytes in subrecords of 12, 12, 12 and 4.
    let mut f = SeqUnformatted::new(encode(&recs, 12));
    let mut r = f.next_record().unwrap();
    for k in 0..10 {
        assert_eq!(r.i32(), Ok(k));
    }
    assert!(r.i32().is_err());
    assert_eq!(f.next_record().unwrap().i32(), Ok(99));
}

#[test]
fn truncated_files_and_inconsistent_markers_are_errors() {
    let good = encode(&[words(&[Item::I(1), Item::I(2)])], 1 << 20);
    // Cut inside the data, inside the trailing marker, inside the lead.
    for cut in [6, 13, 2] {
        let mut f = SeqUnformatted::new(good[..cut].to_vec());
        assert!(f.next_record().is_err(), "cut {cut}");
    }
    let mut bad = good.clone();
    bad[12] = 9; // trailing marker 9 != 8
    assert_eq!(
        SeqUnformatted::new(bad).next_record().err(),
        Some("record markers disagree")
    );
}
