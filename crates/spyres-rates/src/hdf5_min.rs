// SPDX-License-Identifier: GPL-3.0-or-later
//! Minimal read-only HDF5 reader for the user weak-rate tables
//! (`rates/private/load_weak.f90:585-622`, `read_hd5_file`).
//!
//! Upstream reads these files through the HDF5 library (`forum_m`
//! `hdf5io_t`). SPYRES reads exactly the subset of the HDF5 file format
//! (HDF5 File Format Specification, version 2/3 documents, sections II-IV)
//! that the tables shipped with MESA `26.4.1` use, and rejects everything
//! else with an error naming the unsupported feature:
//!
//! - superblock version 0 at file offset 0, with 8-byte offsets and lengths;
//! - a root group stored as a symbol table (version-1 group B-tree nodes,
//!   symbol table nodes and a local heap holding the link names);
//! - version-1 object headers (continuation blocks are followed);
//! - version-1 dataspace messages for simple dataspaces of any rank;
//! - datatype messages for little-endian IEEE-754 binary64 floating point;
//! - version-3 data layout messages with contiguous storage.
//!
//! Chunked or compact layouts, filter pipelines (compression), external
//! storage, other datatypes and other superblock or message versions are
//! rejected. Datasets are returned in their stored (C, row-major) element
//! order together with their dimensions as stored in the file; callers that
//! mirror a Fortran read must transpose (the HDF5 Fortran interface reverses
//! the dimension order).

use crate::types::RatesError;

const SIGNATURE: [u8; 8] = [0x89, b'H', b'D', b'F', b'\r', b'\n', 0x1a, b'\n'];
const UNDEFINED_ADDR: u64 = u64::MAX;

fn err(msg: impl Into<String>) -> RatesError {
    RatesError::InvalidTableData(msg.into())
}

/// A parsed HDF5 file held in memory.
pub(crate) struct H5File {
    bytes: Vec<u8>,
    base: u64,
    path: String,
}

/// One message of a version-1 object header.
struct Message<'a> {
    kind: u16,
    data: &'a [u8],
}

impl H5File {
    /// Reads and validates the superblock of the HDF5 file at `path`.
    pub(crate) fn open(path: &std::path::Path) -> Result<Self, RatesError> {
        let bytes = std::fs::read(path).map_err(|e| {
            err(format!("cannot open HDF5 file '{}': {e}", path.display()))
        })?;
        let mut f = Self {
            bytes,
            base: 0,
            path: path.display().to_string(),
        };
        f.check_superblock()?;
        Ok(f)
    }

    fn fail(&self, what: &str) -> RatesError {
        err(format!("HDF5 file '{}': {what}", self.path))
    }

    fn slice(&self, pos: u64, len: u64) -> Result<&[u8], RatesError> {
        let start = usize::try_from(pos)
            .map_err(|_| self.fail("address out of range"))?;
        let n = usize::try_from(len)
            .map_err(|_| self.fail("length out of range"))?;
        let end = start
            .checked_add(n)
            .ok_or_else(|| self.fail("address overflow"))?;
        self.bytes
            .get(start..end)
            .ok_or_else(|| self.fail("truncated file (read past end)"))
    }

    fn u8_at(&self, pos: u64) -> Result<u8, RatesError> {
        Ok(self.slice(pos, 1)?[0])
    }

    fn u16_at(&self, pos: u64) -> Result<u16, RatesError> {
        let b = self.slice(pos, 2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32_at(&self, pos: u64) -> Result<u32, RatesError> {
        let b = self.slice(pos, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64_at(&self, pos: u64) -> Result<u64, RatesError> {
        let b = self.slice(pos, 8)?;
        let mut a = [0_u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_le_bytes(a))
    }

    /// Converts a relative file address to an absolute byte offset.
    fn addr(&self, rel: u64) -> Result<u64, RatesError> {
        if rel == UNDEFINED_ADDR {
            return Err(self.fail("undefined address"));
        }
        self.base
            .checked_add(rel)
            .ok_or_else(|| self.fail("address overflow"))
    }

    fn check_superblock(&mut self) -> Result<(), RatesError> {
        if self.slice(0, 8)? != SIGNATURE {
            return Err(self.fail(
                "no HDF5 signature at offset 0 (user blocks / offset superblocks are not supported)",
            ));
        }
        let version = self.u8_at(8)?;
        if version != 0 {
            return Err(self.fail(&format!(
                "unsupported superblock version {version} (only version 0)"
            )));
        }
        if self.u8_at(9)? != 0 || self.u8_at(10)? != 0 || self.u8_at(12)? != 0 {
            return Err(self.fail(
                "unsupported free-space, root symbol table entry or shared header message version",
            ));
        }
        let size_offsets = self.u8_at(13)?;
        let size_lengths = self.u8_at(14)?;
        if size_offsets != 8 || size_lengths != 8 {
            return Err(self.fail(&format!(
                "unsupported size of offsets/lengths ({size_offsets}/{size_lengths}; only 8/8)"
            )));
        }
        // Bytes 16-19 hold the group leaf/internal node K values and bytes
        // 20-23 the file consistency flags; version 0 then has the base
        // address at byte 24.
        self.base = self.u64_at(24)?;
        Ok(())
    }

    /// Object header address of the root group, from the root group symbol
    /// table entry that ends the version-0 superblock (byte 56).
    fn root_object_header(&self) -> Result<u64, RatesError> {
        // Superblock v0: 24 bytes of fixed fields, four 8-byte addresses,
        // then the symbol table entry (link name offset, object header address).
        self.addr(self.u64_at(56 + 8)?)
    }

    /// Reads all messages of the version-1 object header at absolute `pos`.
    fn messages(&self, pos: u64) -> Result<Vec<Message<'_>>, RatesError> {
        let version = self.u8_at(pos)?;
        if version != 1 {
            return Err(self.fail(&format!(
                "unsupported object header version {version} (only version 1)"
            )));
        }
        let total = usize::from(self.u16_at(pos + 2)?);
        let size = u64::from(self.u32_at(pos + 8)?);
        // The 12-byte prefix is padded to 16 bytes in version 1.
        let mut blocks = vec![(pos + 16, size)];
        let mut out = Vec::with_capacity(total);
        let mut bi = 0;
        while bi < blocks.len() && out.len() < total {
            let (start, len) = blocks[bi];
            bi += 1;
            let mut p = start;
            let end = start + len;
            while p + 8 <= end && out.len() < total {
                let kind = self.u16_at(p)?;
                let msize = u64::from(self.u16_at(p + 2)?);
                // Message flags bit 1: the message is shared (stored in
                // another object header), which this reader does not follow.
                if self.u8_at(p + 4)? & 0x02 != 0 {
                    return Err(self.fail(&format!(
                        "shared object header message (type {kind:#06x}) \
                         is not supported"
                    )));
                }
                let data = self.slice(p + 8, msize)?;
                p += 8 + msize;
                if kind == 0x0010 {
                    // Object header continuation: (offset, length).
                    let cpos = self.addr(read_u64(data, 0)?)?;
                    let clen = read_u64(data, 8)?;
                    blocks.push((cpos, clen));
                }
                out.push(Message { kind, data });
            }
        }
        if out.len() != total {
            return Err(self.fail("object header message count mismatch"));
        }
        Ok(out)
    }

    /// Returns the object header address of the root-group member `name`.
    fn find_in_root(&self, name: &str) -> Result<u64, RatesError> {
        let root = self.root_object_header()?;
        let msgs = self.messages(root)?;
        let stab = msgs
            .iter()
            .find(|m| m.kind == 0x0011)
            .ok_or_else(|| {
                self.fail(
                    "root group has no symbol table message (new-style compact/dense link storage is not supported)",
                )
            })?;
        let btree = self.addr(read_u64(stab.data, 0)?)?;
        let heap = self.addr(read_u64(stab.data, 8)?)?;
        let heap_data = self.local_heap_data(heap)?;
        self.search_group_btree(btree, heap_data, name)?
            .ok_or_else(|| self.fail(&format!("no dataset named '{name}'")))
    }

    /// Absolute address of the data segment of the local heap at `pos`.
    fn local_heap_data(&self, pos: u64) -> Result<u64, RatesError> {
        if self.slice(pos, 4)? != b"HEAP" {
            return Err(self.fail("bad local heap signature"));
        }
        if self.u8_at(pos + 4)? != 0 {
            return Err(self.fail("unsupported local heap version"));
        }
        // signature(4) version(1) reserved(3) data size(8) free list(8) data addr(8)
        self.addr(self.u64_at(pos + 24)?)
    }

    fn heap_name(
        &self,
        heap_data: u64,
        offset: u64,
    ) -> Result<&[u8], RatesError> {
        let start = heap_data
            .checked_add(offset)
            .ok_or_else(|| self.fail("heap offset overflow"))?;
        let s = usize::try_from(start)
            .map_err(|_| self.fail("heap offset out of range"))?;
        let rest = self
            .bytes
            .get(s..)
            .ok_or_else(|| self.fail("heap name past end of file"))?;
        let n = rest
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| self.fail("unterminated link name"))?;
        Ok(&rest[..n])
    }

    /// Walks a version-1 group B-tree (node type 0) rooted at `pos`.
    fn search_group_btree(
        &self,
        pos: u64,
        heap_data: u64,
        name: &str,
    ) -> Result<Option<u64>, RatesError> {
        if self.slice(pos, 4)? != b"TREE" {
            return Err(self.fail("bad v1 B-tree node signature"));
        }
        let node_type = self.u8_at(pos + 4)?;
        if node_type != 0 {
            return Err(self.fail(&format!(
                "unsupported v1 B-tree node type {node_type} (only group nodes)"
            )));
        }
        let level = self.u8_at(pos + 5)?;
        let used = u64::from(self.u16_at(pos + 6)?);
        // signature(4) type(1) level(1) entries(2) left(8) right(8), then
        // key0 child0 key1 child1 ... keyN (keys and children are 8 bytes).
        let first_child = pos + 24 + 8;
        for i in 0..used {
            let child = self.addr(self.u64_at(first_child + 16 * i)?)?;
            let found = if level > 0 {
                self.search_group_btree(child, heap_data, name)?
            } else {
                self.search_symbol_node(child, heap_data, name)?
            };
            if found.is_some() {
                return Ok(found);
            }
        }
        Ok(None)
    }

    fn search_symbol_node(
        &self,
        pos: u64,
        heap_data: u64,
        name: &str,
    ) -> Result<Option<u64>, RatesError> {
        if self.slice(pos, 4)? != b"SNOD" {
            return Err(self.fail("bad symbol table node signature"));
        }
        if self.u8_at(pos + 4)? != 1 {
            return Err(self.fail("unsupported symbol table node version"));
        }
        let n = u64::from(self.u16_at(pos + 6)?);
        for i in 0..n {
            // Symbol table entry: name offset(8) header(8) cache(4)
            // reserved(4) scratch(16) = 40 bytes.
            let e = pos + 8 + 40 * i;
            let name_off = self.u64_at(e)?;
            if self.heap_name(heap_data, name_off)? == name.as_bytes() {
                return Ok(Some(self.addr(self.u64_at(e + 8)?)?));
            }
        }
        Ok(None)
    }

    /// Reads the root-group dataset `name` as `(dims, values)`, with `dims`
    /// in the file's (row-major) order and `values` in stored element order.
    pub(crate) fn read_f64_dataset(
        &self,
        name: &str,
    ) -> Result<(Vec<usize>, Vec<f64>), RatesError> {
        let header = self.find_in_root(name)?;
        let ctx = |what: &str| self.fail(&format!("dataset '{name}': {what}"));
        let mut dims: Option<Vec<usize>> = None;
        let mut is_f64 = false;
        let mut storage: Option<(u64, u64)> = None;
        for m in self.messages(header)? {
            match m.kind {
                // NIL, fill values (old and new), attributes, comment,
                // modification times and continuations (followed above):
                // none affects allocated contiguous raw data.
                0x0000 | 0x0004 | 0x0005 | 0x000C | 0x000D | 0x000E
                | 0x0010 | 0x0012 => {}
                0x0001 => {
                    dims = Some(parse_dataspace(m.data).map_err(|w| ctx(&w))?);
                }
                0x0003 => {
                    check_f64_le_datatype(m.data).map_err(|w| ctx(&w))?;
                    is_f64 = true;
                }
                0x0008 => {
                    storage = Some(
                        parse_contiguous_layout(m.data).map_err(|w| ctx(&w))?,
                    );
                }
                0x0007 => {
                    return Err(ctx("external data storage is not supported"))
                }
                0x000B => {
                    return Err(ctx(
                        "filter pipelines (compression) are not supported",
                    ))
                }
                other => {
                    return Err(ctx(&format!(
                        "unsupported object header message type 0x{other:04x}"
                    )))
                }
            }
        }
        let dims = dims.ok_or_else(|| ctx("missing dataspace message"))?;
        if !is_f64 {
            return Err(ctx("missing datatype message"));
        }
        let (addr, size) =
            storage.ok_or_else(|| ctx("missing data layout message"))?;
        let count = dims
            .iter()
            .try_fold(1_usize, |acc, &d| acc.checked_mul(d))
            .ok_or_else(|| ctx("dataspace size overflows"))?;
        let bytes = u64::try_from(count)
            .ok()
            .and_then(|c| c.checked_mul(8))
            .ok_or_else(|| ctx("dataspace size overflows"))?;
        if size != bytes {
            return Err(ctx(
                "contiguous storage size does not match dataspace",
            ));
        }
        if addr == UNDEFINED_ADDR {
            return Err(ctx("raw data storage is not allocated"));
        }
        let raw = self.slice(self.addr(addr)?, size)?;
        let values = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        Ok((dims, values))
    }
}

fn read_u64(data: &[u8], at: usize) -> Result<u64, RatesError> {
    let b = data
        .get(at..at + 8)
        .ok_or_else(|| err("HDF5 message too short"))?;
    let mut a = [0_u8; 8];
    a.copy_from_slice(b);
    Ok(u64::from_le_bytes(a))
}

/// Dataspace message version 1: version, rank, flags, reserved(5), then
/// `rank` 8-byte current dimensions (maximum dimensions follow if flagged).
fn parse_dataspace(d: &[u8]) -> Result<Vec<usize>, String> {
    let version = *d.first().ok_or("empty dataspace message")?;
    if version != 1 {
        return Err(format!(
            "unsupported dataspace message version {version} (only version 1)"
        ));
    }
    let rank = usize::from(*d.get(1).ok_or("short dataspace message")?);
    if rank == 0 {
        return Err(String::from("scalar dataspaces are not supported"));
    }
    let mut dims = Vec::with_capacity(rank);
    for i in 0..rank {
        let v = read_u64(d, 8 + 8 * i).map_err(|e| e.to_string())?;
        dims.push(usize::try_from(v).map_err(|_| "dimension too large")?);
    }
    Ok(dims)
}

/// Datatype message: requires class 1 (floating point), size 8, little
/// endian, IEEE binary64 field layout.
fn check_f64_le_datatype(d: &[u8]) -> Result<(), String> {
    if d.len() < 20 {
        return Err(String::from("short datatype message"));
    }
    let class = d[0] & 0x0f;
    let version = d[0] >> 4;
    if version != 1 {
        return Err(format!(
            "unsupported datatype message version {version} (only version 1)"
        ));
    }
    if class != 1 {
        return Err(format!(
            "unsupported datatype class {class} (only floating point, class 1)"
        ));
    }
    let bits0 = d[1];
    let sign_loc = d[2];
    let size = u32::from_le_bytes([d[4], d[5], d[6], d[7]]);
    let bit_offset = u16::from_le_bytes([d[8], d[9]]);
    let precision = u16::from_le_bytes([d[10], d[11]]);
    let (exp_loc, exp_size, man_loc, man_size) = (d[12], d[13], d[14], d[15]);
    let bias = u32::from_le_bytes([d[16], d[17], d[18], d[19]]);
    // Bit 0 (and bit 6, VAX order) select byte order; bits 4-5 the mantissa
    // normalization (2 = implied leading one).
    let little_endian = bits0 & 0x41 == 0;
    let norm = (bits0 >> 4) & 0x03;
    if !little_endian {
        return Err(String::from(
            "unsupported floating-point byte order (only little endian)",
        ));
    }
    if size != 8
        || bit_offset != 0
        || precision != 64
        || exp_loc != 52
        || exp_size != 11
        || man_loc != 0
        || man_size != 52
        || bias != 1023
        || sign_loc != 63
        || norm != 2
    {
        return Err(String::from(
            "unsupported floating-point format (only IEEE-754 binary64)",
        ));
    }
    Ok(())
}

/// Data layout message version 3 with contiguous storage: returns the
/// relative `(address, size)` of the raw data.
fn parse_contiguous_layout(d: &[u8]) -> Result<(u64, u64), String> {
    let version = *d.first().ok_or("empty data layout message")?;
    if version != 3 {
        return Err(format!(
            "unsupported data layout message version {version} (only version 3)"
        ));
    }
    match d.get(1).copied() {
        Some(1) => {}
        Some(0) => {
            return Err(String::from("compact storage is not supported"))
        }
        Some(2) => {
            return Err(String::from("chunked storage is not supported"))
        }
        Some(c) => return Err(format!("unsupported layout class {c}")),
        None => return Err(String::from("short data layout message")),
    }
    let addr = read_u64(d, 2).map_err(|e| e.to_string())?;
    let size = read_u64(d, 10).map_err(|e| e.to_string())?;
    Ok((addr, size))
}

#[cfg(test)]
#[path = "unit_tests/inline/hdf5_min.rs"]
pub(crate) mod tests;
