// SPDX-License-Identifier: GPL-3.0-or-later
//! Sequential unformatted input as gfortran performs it, for the OP4STARS
//! `.mesh` and per-temperature files (`kap/private/op_load.f:169,250,257`,
//! opened with `FORM='UNFORMATTED'`).
//!
//! # Record layout
//! gfortran writes each record as a 4-byte signed length marker, the data,
//! and the same marker again. A record longer than the largest subrecord
//! (2**31 - 9 bytes) is split into subrecords; a negative leading marker
//! means another subrecord of the same record follows, and the absolute
//! value is the subrecord's length. The OP4STARS files and MESA's OP cache
//! are little endian, which is gfortran's native order on the `x86_64` and
//! `aarch64` hosts MESA runs on, so markers and items are read little endian.
//!
//! # READ semantics
//! One READ statement consumes one record ([`SeqUnformatted::next_record`]).
//! Items are taken from its start in list order ([`Record::i32`],
//! [`Record::f32`]); the rest of the record is skipped, so a READ with an
//! empty list skips a whole record. Asking for more bytes than the record
//! holds is gfortran's "short record" error, which upstream, reading without
//! `iostat`, turns into a stop; here it is an error.

use std::borrow::Cow;

/// A whole sequential unformatted file held in memory, read record by
/// record.
pub(crate) struct SeqUnformatted {
    bytes: Vec<u8>,
    pos: usize,
}

impl SeqUnformatted {
    pub(crate) fn new(bytes: Vec<u8>) -> Self {
        Self { bytes, pos: 0 }
    }

    fn marker(&mut self) -> Result<i32, &'static str> {
        let end = self.pos + 4;
        let raw = self
            .bytes
            .get(self.pos..end)
            .ok_or("end of file inside a record marker")?;
        self.pos = end;
        Ok(i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]))
    }

    /// The next record, its subrecords joined; an error at the end of the
    /// file or on a malformed marker.
    pub(crate) fn next_record(&mut self) -> Result<Record<'_>, &'static str> {
        if self.pos == self.bytes.len() {
            return Err("end of file");
        }
        let mut pieces: Vec<(usize, usize)> = Vec::with_capacity(1);
        loop {
            let lead = self.marker()?;
            if lead == i32::MIN {
                return Err("invalid record marker");
            }
            let len = usize::try_from(lead.unsigned_abs())
                .map_err(|_| "invalid record marker")?;
            let start = self.pos;
            let end = start + len;
            if end > self.bytes.len() {
                return Err("end of file inside a record");
            }
            self.pos = end;
            let trail = self.marker()?;
            if trail.unsigned_abs() != lead.unsigned_abs() {
                return Err("record markers disagree");
            }
            pieces.push((start, end));
            if lead >= 0 {
                break;
            }
        }
        let data = if let [(start, end)] = pieces[..] {
            Cow::Borrowed(&self.bytes[start..end])
        } else {
            Cow::Owned(
                pieces
                    .iter()
                    .flat_map(|&(s, e)| self.bytes[s..e].iter().copied())
                    .collect(),
            )
        };
        Ok(Record { data, pos: 0 })
    }
}

/// One record being read item by item.
pub(crate) struct Record<'a> {
    data: Cow<'a, [u8]>,
    pos: usize,
}

impl Record<'_> {
    fn word(&mut self) -> Result<[u8; 4], &'static str> {
        let end = self.pos + 4;
        let raw = self
            .data
            .get(self.pos..end)
            .ok_or("short record: the READ list is longer than the record")?;
        self.pos = end;
        Ok([raw[0], raw[1], raw[2], raw[3]])
    }

    /// A default-kind `INTEGER` item.
    pub(crate) fn i32(&mut self) -> Result<i32, &'static str> {
        self.word().map(i32::from_le_bytes)
    }

    /// A default-kind `REAL` item, bit pattern kept.
    pub(crate) fn f32(&mut self) -> Result<f32, &'static str> {
        self.word().map(f32::from_le_bytes)
    }

    /// Bytes of the record, for tests.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.data.len()
    }
}

/// Encode records as gfortran writes them, splitting any record longer than
/// `max_sub` bytes into subrecords. For tests.
#[cfg(test)]
pub(crate) fn encode(records: &[Vec<u8>], max_sub: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for rec in records {
        let chunks: Vec<&[u8]> = if rec.is_empty() {
            vec![&rec[..]]
        } else {
            rec.chunks(max_sub).collect()
        };
        let last = chunks.len() - 1;
        for (i, c) in chunks.iter().enumerate() {
            let len = i32::try_from(c.len()).unwrap();
            let lead = if i < last { -len } else { len };
            let trail = if i > 0 { -len } else { len };
            out.extend_from_slice(&lead.to_le_bytes());
            out.extend_from_slice(c);
            out.extend_from_slice(&trail.to_le_bytes());
        }
    }
    out
}

/// Little-endian bytes of `i32`/`f32` items, for tests.
#[cfg(test)]
pub(crate) fn words(items: &[Item]) -> Vec<u8> {
    items
        .iter()
        .flat_map(|it| match *it {
            Item::I(v) => v.to_le_bytes(),
            Item::R(v) => v.to_le_bytes(),
        })
        .collect()
}

/// One item of a test record.
#[cfg(test)]
#[derive(Clone, Copy)]
pub(crate) enum Item {
    I(i32),
    R(f32),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn items_are_read_in_order_and_the_rest_of_the_record_is_skipped() {
        let recs = vec![
            words(&[Item::I(7), Item::R(1.5), Item::I(-3)]),
            words(&[Item::R(-0.0)]),
        ];
        let mut f = SeqUnformatted::new(encode(&recs, 1 << 20));
        let mut r = f.next_record().unwrap();
        assert_eq!(r.len(), 12);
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
        assert_eq!(r.len(), 40);
        for k in 0..10 {
            assert_eq!(r.i32(), Ok(k));
        }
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
}
