// SPDX-License-Identifier: GPL-3.0-or-later
//! HDF5 datatype, filter-pipeline, chunk scatter, and integer readers for
//! [`super::Hdf5File`].

use crate::deflate::zlib_decompress;
use crate::types::KapError;

pub(crate) fn io_err(msg: impl Into<String>) -> KapError {
    KapError::TableIo(msg.into())
}

#[derive(Debug, Clone)]
pub(super) struct FilterSpec {
    pub(super) id: u16,
    pub(super) flags: u16,
    pub(super) client_data: Vec<u32>,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct FloatType {
    pub(super) elem_size: usize,
    pub(super) big_endian: bool,
}

pub(super) fn parse_float_datatype(body: &[u8]) -> Result<FloatType, KapError> {
    if body.len() < 8 {
        return Err(io_err("truncated HDF5 datatype message"));
    }
    let class = body[0] & 0x0f;
    if class != 1 {
        return Err(io_err(format!(
            "expected IEEE floating-point HDF5 datatype (class 1), got class {class}"
        )));
    }
    let big_endian = (body[1] & 0x01) != 0;
    let elem_size =
        u32::from_le_bytes([body[4], body[5], body[6], body[7]]) as usize;
    if !matches!(elem_size, 4 | 8) {
        return Err(io_err(format!(
            "unsupported HDF5 float byte size {elem_size}"
        )));
    }
    Ok(FloatType {
        elem_size,
        big_endian,
    })
}

pub(super) fn parse_filter_pipeline(
    body: &[u8],
) -> Result<Vec<FilterSpec>, KapError> {
    if body.len() < 2 {
        return Err(io_err("truncated HDF5 filter pipeline message"));
    }
    let ver = body[0];
    let n_filters = usize::from(body[1]);
    let mut pos = match ver {
        1 => 8_usize,
        2 => 2_usize,
        other => {
            return Err(io_err(format!(
                "unsupported HDF5 filter pipeline version {other}"
            )));
        }
    };
    let mut filters = Vec::with_capacity(n_filters);
    for _ in 0..n_filters {
        let id = read_u16_le(body, &mut pos)?;
        let name_len = if ver == 1 || id >= 256 {
            usize::from(read_u16_le(body, &mut pos)?)
        } else {
            0
        };
        let flags = read_u16_le(body, &mut pos)?;
        let n_cd = usize::from(read_u16_le(body, &mut pos)?);
        let padded_name = if ver == 1 {
            (name_len + 7) & !7
        } else {
            name_len
        };
        if pos + padded_name > body.len() {
            return Err(io_err("truncated HDF5 filter name"));
        }
        pos += padded_name;
        let mut client_data = Vec::with_capacity(n_cd);
        for _ in 0..n_cd {
            client_data.push(read_u32_le(body, &mut pos)?);
        }
        if ver == 1 && (n_cd & 1) == 1 {
            pos = pos.saturating_add(4);
        }
        filters.push(FilterSpec {
            id,
            flags,
            client_data,
        });
    }
    Ok(filters)
}

pub(super) fn apply_filters_reverse(
    chunk: &[u8],
    filters: &[FilterSpec],
    filter_mask: u32,
    expected_bytes: usize,
) -> Result<Vec<u8>, KapError> {
    let mut buf = chunk.to_vec();
    for (idx, filt) in filters.iter().enumerate().rev() {
        if idx < 32 && (filter_mask & (1_u32 << idx)) != 0 {
            continue;
        }
        match filt.id {
            1 => {
                buf = zlib_decompress(&buf, expected_bytes)?;
            }
            2 => {
                let elem_sz =
                    filt.client_data.first().copied().unwrap_or(1) as usize;
                if elem_sz > 1 && buf.len().is_multiple_of(elem_sz) {
                    let n = buf.len() / elem_sz;
                    let mut unshuffled = vec![0_u8; buf.len()];
                    for b in 0..elem_sz {
                        for i in 0..n {
                            unshuffled[i * elem_sz + b] = buf[b * n + i];
                        }
                    }
                    buf = unshuffled;
                }
            }
            3 => {
                if buf.len() < 4 {
                    return Err(io_err("truncated fletcher32 chunk"));
                }
                buf.truncate(buf.len() - 4);
            }
            other => {
                if (filt.flags & 0x01) == 0 {
                    return Err(io_err(format!(
                        "unsupported mandatory HDF5 filter id {other}"
                    )));
                }
            }
        }
    }
    Ok(buf)
}

pub(super) fn scatter_chunk(
    chunk: &[u8],
    chunk_dims: &[usize],
    origin: &[usize],
    ds_dims: &[usize],
    elem_size: usize,
    out: &mut [u8],
) -> Result<(), KapError> {
    let rank = ds_dims.len();
    if rank == 0 {
        if chunk.len() < elem_size || out.len() < elem_size {
            return Err(io_err("scalar HDF5 chunk size mismatch"));
        }
        out[..elem_size].copy_from_slice(&chunk[..elem_size]);
        return Ok(());
    }
    let expected_chunk_bytes =
        chunk_dims.iter().copied().product::<usize>() * elem_size;
    if chunk.len() < expected_chunk_bytes {
        return Err(io_err(format!(
            "decoded HDF5 chunk size {} < expected {}",
            chunk.len(),
            expected_chunk_bytes
        )));
    }
    let mut ds_strides = vec![1_usize; rank];
    let mut ch_strides = vec![1_usize; rank];
    for d in (0..rank - 1).rev() {
        ds_strides[d] = ds_strides[d + 1] * ds_dims[d + 1];
        ch_strides[d] = ch_strides[d + 1] * chunk_dims[d + 1];
    }
    let copy_lens: Vec<usize> = (0..rank)
        .map(|d| ds_dims[d].saturating_sub(origin[d]).min(chunk_dims[d]))
        .collect();
    if copy_lens.contains(&0) {
        return Ok(());
    }
    let inner_bytes = copy_lens[rank - 1] * elem_size;
    let outer_dims = &copy_lens[..rank - 1];
    let mut idx = vec![0_usize; rank - 1];
    loop {
        let mut src_elem = 0_usize;
        let mut dst_elem = origin[rank - 1];
        for d in 0..(rank - 1) {
            src_elem += idx[d] * ch_strides[d];
            dst_elem += (origin[d] + idx[d]) * ds_strides[d];
        }
        let sb = src_elem * elem_size;
        let db = dst_elem * elem_size;
        out[db..db + inner_bytes].copy_from_slice(&chunk[sb..sb + inner_bytes]);

        let mut carry = true;
        for d in (0..(rank - 1)).rev() {
            idx[d] += 1;
            if idx[d] < outer_dims[d] {
                carry = false;
                break;
            }
            idx[d] = 0;
        }
        if carry {
            break;
        }
    }
    Ok(())
}

pub(super) fn read_u16_le(
    bytes: &[u8],
    pos: &mut usize,
) -> Result<u16, KapError> {
    if *pos + 2 > bytes.len() {
        return Err(io_err("unexpected EOF reading HDF5 u16"));
    }
    let v = u16::from_le_bytes([bytes[*pos], bytes[*pos + 1]]);
    *pos += 2;
    Ok(v)
}

pub(super) fn read_u32_le(
    bytes: &[u8],
    pos: &mut usize,
) -> Result<u32, KapError> {
    if *pos + 4 > bytes.len() {
        return Err(io_err("unexpected EOF reading HDF5 u32"));
    }
    let v = u32::from_le_bytes([
        bytes[*pos],
        bytes[*pos + 1],
        bytes[*pos + 2],
        bytes[*pos + 3],
    ]);
    *pos += 4;
    Ok(v)
}

pub(super) fn read_u64_le(
    bytes: &[u8],
    pos: &mut usize,
) -> Result<u64, KapError> {
    if *pos + 8 > bytes.len() {
        return Err(io_err("unexpected EOF reading HDF5 u64"));
    }
    let v =
        u64::from_le_bytes(bytes[*pos..*pos + 8].try_into().unwrap_or([0; 8]));
    *pos += 8;
    Ok(v)
}

pub(super) fn read_uint(
    bytes: &[u8],
    pos: &mut usize,
    width: usize,
) -> Result<u64, KapError> {
    if *pos + width > bytes.len() {
        return Err(io_err("unexpected EOF reading HDF5 integer"));
    }
    let v = match width {
        1 => u64::from(bytes[*pos]),
        2 => u64::from(u16::from_le_bytes([bytes[*pos], bytes[*pos + 1]])),
        4 => u64::from(u32::from_le_bytes([
            bytes[*pos],
            bytes[*pos + 1],
            bytes[*pos + 2],
            bytes[*pos + 3],
        ])),
        8 => u64::from_le_bytes(
            bytes[*pos..*pos + 8].try_into().unwrap_or([0; 8]),
        ),
        other => {
            return Err(io_err(format!(
                "unsupported HDF5 integer width {other}"
            )));
        }
    };
    *pos += width;
    Ok(v)
}
