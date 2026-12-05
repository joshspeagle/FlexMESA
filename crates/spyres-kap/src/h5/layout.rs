// SPDX-License-Identifier: GPL-3.0-or-later
//! HDF5 dataspace, data-layout, chunk B-tree, and `f32`/`f64` dataset readers
//! for [`Hdf5File`].

use crate::types::KapError;

use super::file::Hdf5File;
use super::filters::{
    apply_filters_reverse, io_err, parse_filter_pipeline, parse_float_datatype,
    read_u32_le, read_u64_le, read_uint, scatter_chunk, FilterSpec, FloatType,
};

#[derive(Debug, Clone)]
enum DataLayout {
    Compact(Vec<u8>),
    Contiguous {
        addr: u64,
        size: u64,
    },
    ChunkedV1Btree {
        ndims: usize,
        btree_addr: u64,
        chunk_dims: Vec<u32>,
    },
    ChunkedV4Single {
        chunk_dims: Vec<u32>,
        chunk_addr: u64,
        filtered_size: Option<u64>,
        filter_mask: u32,
    },
}

pub(crate) struct DatasetF64 {
    pub(crate) dims: Vec<usize>,
    pub(crate) vals: Vec<f64>,
}

pub(crate) struct DatasetF32 {
    pub(crate) dims: Vec<usize>,
    pub(crate) vals: Vec<f32>,
}

impl Hdf5File<'_> {
    fn read_dataset_raw(
        &self,
        oh_addr: u64,
    ) -> Result<(Vec<usize>, FloatType, Vec<u8>), KapError> {
        let msgs = self.read_object_messages(oh_addr)?;
        let mut dims: Option<Vec<usize>> = None;
        let mut dtype: Option<FloatType> = None;
        let mut layout: Option<DataLayout> = None;
        let mut filters: Vec<FilterSpec> = Vec::new();

        for (mtype, body) in msgs {
            match mtype {
                0x0001 => dims = Some(self.parse_dataspace(body)?),
                0x0003 => dtype = Some(parse_float_datatype(body)?),
                0x0008 => layout = Some(self.parse_data_layout(body)?),
                0x000b => filters = parse_filter_pipeline(body)?,
                _ => {}
            }
        }
        let dims = dims.ok_or_else(|| {
            io_err(format!("missing dataspace message at {oh_addr:#x}"))
        })?;
        let dtype = dtype.ok_or_else(|| {
            io_err(format!("missing datatype message at {oh_addr:#x}"))
        })?;
        let layout = layout.ok_or_else(|| {
            io_err(format!("missing data layout message at {oh_addr:#x}"))
        })?;

        let total_elems: usize =
            dims.iter().copied().try_fold(1_usize, |a, b| {
                a.checked_mul(b).ok_or_else(|| {
                    io_err("HDF5 dataset element count overflow")
                })
            })?;
        let total_bytes = total_elems
            .checked_mul(dtype.elem_size)
            .ok_or_else(|| io_err("HDF5 dataset byte size overflow"))?;

        let raw = match layout {
            DataLayout::Compact(buf) => {
                if buf.len() < total_bytes {
                    return Err(io_err("HDF5 compact dataset truncated"));
                }
                buf[..total_bytes].to_vec()
            }
            DataLayout::Contiguous { addr, size } => {
                if addr == self.undef_addr {
                    vec![0_u8; total_bytes]
                } else {
                    let off = self.resolve_addr(addr)?;
                    let sz = usize::try_from(size)
                        .map_err(|_| io_err("HDF5 contiguous size overflow"))?;
                    if sz < total_bytes || off + total_bytes > self.bytes.len()
                    {
                        return Err(io_err(
                            "HDF5 contiguous dataset out of bounds",
                        ));
                    }
                    self.bytes[off..off + total_bytes].to_vec()
                }
            }
            DataLayout::ChunkedV1Btree {
                ndims,
                btree_addr,
                chunk_dims,
            } => {
                let mut out = vec![0_u8; total_bytes];
                if btree_addr != self.undef_addr {
                    let rank = dims.len();
                    if ndims != rank + 1 {
                        return Err(io_err(format!(
                            "HDF5 chunk ndims {ndims} != rank+1 ({})",
                            rank + 1
                        )));
                    }
                    let cdims: Vec<usize> = chunk_dims[..rank]
                        .iter()
                        .map(|&d| d as usize)
                        .collect();
                    self.walk_chunk_btree(
                        btree_addr,
                        ndims,
                        &dims,
                        &cdims,
                        dtype.elem_size,
                        &filters,
                        &mut out,
                        0,
                    )?;
                }
                out
            }
            DataLayout::ChunkedV4Single {
                chunk_dims,
                chunk_addr,
                filtered_size,
                filter_mask,
            } => {
                let mut out = vec![0_u8; total_bytes];
                if chunk_addr != self.undef_addr {
                    let cdims: Vec<usize> =
                        chunk_dims.iter().map(|&d| d as usize).collect();
                    let expected_chunk_bytes =
                        cdims.iter().copied().product::<usize>()
                            * dtype.elem_size;
                    let on_disk_sz = filtered_size
                        .map_or(expected_chunk_bytes, |v| v as usize);
                    let off = self.resolve_addr(chunk_addr)?;
                    if off + on_disk_sz > self.bytes.len() {
                        return Err(io_err(
                            "HDF5 v4 single chunk out of bounds",
                        ));
                    }
                    let decoded = apply_filters_reverse(
                        &self.bytes[off..off + on_disk_sz],
                        &filters,
                        filter_mask,
                        expected_chunk_bytes,
                    )?;
                    let origin = vec![0_usize; dims.len()];
                    scatter_chunk(
                        &decoded,
                        &cdims,
                        &origin,
                        &dims,
                        dtype.elem_size,
                        &mut out,
                    )?;
                }
                out
            }
        };

        Ok((dims, dtype, raw))
    }

    fn parse_dataspace(&self, body: &[u8]) -> Result<Vec<usize>, KapError> {
        if body.len() < 4 {
            return Err(io_err("truncated HDF5 dataspace message"));
        }
        let ver = body[0];
        let rank = usize::from(body[1]);
        let mut pos = match ver {
            1 => 8_usize,
            2 => 4_usize,
            other => {
                return Err(io_err(format!(
                    "unsupported HDF5 dataspace version {other}"
                )));
            }
        };
        let mut dims = Vec::with_capacity(rank);
        for _ in 0..rank {
            let d = read_uint(body, &mut pos, self.len_size)?;
            dims.push(
                usize::try_from(d)
                    .map_err(|_| io_err("HDF5 dimension exceeds usize"))?,
            );
        }
        Ok(dims)
    }

    fn parse_data_layout(&self, body: &[u8]) -> Result<DataLayout, KapError> {
        if body.len() < 2 {
            return Err(io_err("truncated HDF5 data layout message"));
        }
        let ver = body[0];
        let cls = body[1];
        match (ver, cls) {
            (3 | 4, 0) => {
                if body.len() < 4 {
                    return Err(io_err("truncated HDF5 compact layout"));
                }
                let sz = u16::from_le_bytes([body[2], body[3]]) as usize;
                if 4 + sz > body.len() {
                    return Err(io_err("truncated HDF5 compact payload"));
                }
                Ok(DataLayout::Compact(body[4..4 + sz].to_vec()))
            }
            (3 | 4, 1) => {
                let mut pos = 2_usize;
                let addr = read_uint(body, &mut pos, self.off_size)?;
                let size = read_uint(body, &mut pos, self.len_size)?;
                Ok(DataLayout::Contiguous { addr, size })
            }
            (3, 2) => {
                if body.len() < 3 {
                    return Err(io_err("truncated HDF5 v3 chunked layout"));
                }
                let ndims = usize::from(body[2]);
                let mut pos = 3_usize;
                let btree_addr = read_uint(body, &mut pos, self.off_size)?;
                let mut chunk_dims = Vec::with_capacity(ndims);
                for _ in 0..ndims {
                    chunk_dims.push(read_u32_le(body, &mut pos)?);
                }
                Ok(DataLayout::ChunkedV1Btree {
                    ndims,
                    btree_addr,
                    chunk_dims,
                })
            }
            (4, 2) => {
                if body.len() < 5 {
                    return Err(io_err("truncated HDF5 v4 chunked layout"));
                }
                let flags = body[2];
                let rank = usize::from(body[3]);
                let dim_sz_enc = usize::from(body[4]);
                let mut pos = 5_usize;
                let mut chunk_dims = Vec::with_capacity(rank);
                for _ in 0..rank {
                    chunk_dims
                        .push(read_uint(body, &mut pos, dim_sz_enc)? as u32);
                }
                if pos >= body.len() {
                    return Err(io_err("missing HDF5 v4 chunk indexing type"));
                }
                let idx_type = body[pos];
                pos += 1;
                if idx_type == 1 {
                    let (filtered_size, filter_mask) = if (flags & 0x02) != 0 {
                        let fsz = read_uint(body, &mut pos, self.len_size)?;
                        let fmask = read_u32_le(body, &mut pos)?;
                        (Some(fsz), fmask)
                    } else {
                        (None, 0)
                    };
                    let chunk_addr = read_uint(body, &mut pos, self.off_size)?;
                    Ok(DataLayout::ChunkedV4Single {
                        chunk_dims,
                        chunk_addr,
                        filtered_size,
                        filter_mask,
                    })
                } else {
                    Err(io_err(format!(
                        "unsupported HDF5 v4 chunk indexing type {idx_type}"
                    )))
                }
            }
            _ => Err(io_err(format!(
                "unsupported HDF5 data layout version={ver} class={cls}"
            ))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn walk_chunk_btree(
        &self,
        bt_addr: u64,
        ndims: usize,
        ds_dims: &[usize],
        chunk_dims: &[usize],
        elem_size: usize,
        filters: &[FilterSpec],
        out: &mut [u8],
        depth: usize,
    ) -> Result<(), KapError> {
        if depth > 32 {
            return Err(io_err("HDF5 chunk B-tree depth exceeded"));
        }
        let off = self.resolve_addr(bt_addr)?;
        if off + 8 + 2 * self.off_size > self.bytes.len()
            || &self.bytes[off..off + 4] != b"TREE"
        {
            return Err(io_err(format!(
                "invalid HDF5 chunk B-tree signature at {bt_addr:#x}"
            )));
        }
        let node_type = self.bytes[off + 4];
        let node_level = self.bytes[off + 5];
        let used =
            u16::from_le_bytes([self.bytes[off + 6], self.bytes[off + 7]])
                as usize;
        if node_type != 1 {
            return Err(io_err(format!(
                "expected HDF5 chunk B-tree type 1, got {node_type}"
            )));
        }
        let rank = ds_dims.len();
        let expected_chunk_bytes =
            chunk_dims.iter().copied().try_fold(elem_size, |a, b| {
                a.checked_mul(b)
                    .ok_or_else(|| io_err("chunk size overflow"))
            })?;

        let mut pos = off + 8 + 2 * self.off_size;
        let mut origin = vec![0_usize; rank];
        for _ in 0..used {
            let chunk_size = read_u32_le(self.bytes, &mut pos)? as usize;
            let filter_mask = read_u32_le(self.bytes, &mut pos)?;
            for slot in &mut origin {
                let coord = read_u64_le(self.bytes, &mut pos)?;
                *slot = usize::try_from(coord)
                    .map_err(|_| io_err("chunk coordinate exceeds usize"))?;
            }
            for _ in rank..ndims {
                let _ = read_u64_le(self.bytes, &mut pos)?;
            }
            let child = self.read_offset(&mut pos)?;
            if node_level == 0 {
                let coff = self.resolve_addr(child)?;
                if coff + chunk_size > self.bytes.len() {
                    return Err(io_err("HDF5 chunk bytes exceed EOF"));
                }
                let decoded = apply_filters_reverse(
                    &self.bytes[coff..coff + chunk_size],
                    filters,
                    filter_mask,
                    expected_chunk_bytes,
                )?;
                scatter_chunk(
                    &decoded, chunk_dims, &origin, ds_dims, elem_size, out,
                )?;
            } else {
                self.walk_chunk_btree(
                    child,
                    ndims,
                    ds_dims,
                    chunk_dims,
                    elem_size,
                    filters,
                    out,
                    depth + 1,
                )?;
            }
        }
        Ok(())
    }

    pub(crate) fn read_dataset_f64(
        &self,
        oh_addr: u64,
    ) -> Result<DatasetF64, KapError> {
        let (dims, dtype, raw) = self.read_dataset_raw(oh_addr)?;
        let n = raw.len() / dtype.elem_size;
        let mut vals = Vec::with_capacity(n);
        match (dtype.elem_size, dtype.big_endian) {
            (4, false) => {
                for &c in raw.as_chunks::<4>().0 {
                    vals.push(f64::from(f32::from_le_bytes(c)));
                }
            }
            (4, true) => {
                for &c in raw.as_chunks::<4>().0 {
                    vals.push(f64::from(f32::from_be_bytes(c)));
                }
            }
            (8, false) => {
                for &c in raw.as_chunks::<8>().0 {
                    vals.push(f64::from_le_bytes(c));
                }
            }
            (8, true) => {
                for &c in raw.as_chunks::<8>().0 {
                    vals.push(f64::from_be_bytes(c));
                }
            }
            _ => {
                return Err(io_err(format!(
                    "unsupported float element size {}",
                    dtype.elem_size
                )));
            }
        }
        Ok(DatasetF64 { dims, vals })
    }

    pub(crate) fn read_dataset_f32(
        &self,
        oh_addr: u64,
    ) -> Result<DatasetF32, KapError> {
        let (dims, dtype, raw) = self.read_dataset_raw(oh_addr)?;
        let n = raw.len() / dtype.elem_size;
        let mut vals = Vec::with_capacity(n);
        match (dtype.elem_size, dtype.big_endian) {
            (4, false) => {
                for &c in raw.as_chunks::<4>().0 {
                    vals.push(f32::from_le_bytes(c));
                }
            }
            (4, true) => {
                for &c in raw.as_chunks::<4>().0 {
                    vals.push(f32::from_be_bytes(c));
                }
            }
            (8, false) => {
                for &c in raw.as_chunks::<8>().0 {
                    vals.push(f64::from_le_bytes(c) as f32);
                }
            }
            (8, true) => {
                for &c in raw.as_chunks::<8>().0 {
                    vals.push(f64::from_be_bytes(c) as f32);
                }
            }
            _ => {
                return Err(io_err(format!(
                    "unsupported float element size {}",
                    dtype.elem_size
                )));
            }
        }
        Ok(DatasetF32 { dims, vals })
    }
}
