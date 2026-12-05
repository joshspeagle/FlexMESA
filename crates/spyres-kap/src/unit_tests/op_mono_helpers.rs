/// Encode records as gfortran writes them, splitting any record longer than
/// `max_sub` bytes into subrecords. For tests.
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
#[derive(Clone, Copy)]
pub(crate) enum Item {
    I(i32),
    R(f32),
}
