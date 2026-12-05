// SPDX-License-Identifier: GPL-3.0-or-later
//! HDF5 superblock, object-header, and v1/v2 group traversal for [`Hdf5File`].

use std::collections::HashMap;

use crate::types::KapError;

use super::filters::{io_err, read_u32_le, read_uint};

const HDF5_MAGIC: &[u8; 8] = b"\x89HDF\r\n\x1a\n";

#[derive(Debug, Clone, Copy)]
pub(crate) struct GroupChild {
    pub(crate) oh_addr: u64,
    pub(crate) symtab: Option<(u64, u64)>,
}

pub(crate) struct Hdf5File<'a> {
    pub(super) bytes: &'a [u8],
    pub(super) off_size: usize,
    pub(super) len_size: usize,
    base_addr: u64,
    pub(super) undef_addr: u64,
    pub(crate) root_oh_addr: u64,
    pub(crate) root_symtab: Option<(u64, u64)>,
}

impl<'a> Hdf5File<'a> {
    pub(crate) fn parse(bytes: &'a [u8]) -> Result<Self, KapError> {
        if bytes.len() < 48 || &bytes[0..8] != HDF5_MAGIC {
            return Err(io_err("not an HDF5 file (invalid magic signature)"));
        }
        let sb_ver = bytes[8];
        match sb_ver {
            0 | 1 => {
                let off_size = usize::from(bytes[13]);
                let len_size = usize::from(bytes[14]);
                if !matches!(off_size, 4 | 8) || !matches!(len_size, 4 | 8) {
                    return Err(io_err(format!(
                        "unsupported HDF5 offset/length sizes ({off_size}, {len_size})"
                    )));
                }
                let undef_addr = if off_size == 4 {
                    u64::from(u32::MAX)
                } else {
                    u64::MAX
                };
                let mut pos = if sb_ver == 0 { 24_usize } else { 28_usize };
                let base_addr = read_uint(bytes, &mut pos, off_size)?;
                let _free_addr = read_uint(bytes, &mut pos, off_size)?;
                let _eof_addr = read_uint(bytes, &mut pos, off_size)?;
                let _driver_addr = read_uint(bytes, &mut pos, off_size)?;
                // Root group symbol table entry
                let _link_off = read_uint(bytes, &mut pos, off_size)?;
                let root_oh_addr = read_uint(bytes, &mut pos, off_size)?;
                let cache_type = read_u32_le(bytes, &mut pos)?;
                let _reserved = read_u32_le(bytes, &mut pos)?;
                let root_symtab = if cache_type == 1 {
                    let bt = read_uint(bytes, &mut pos, off_size)?;
                    let hp = read_uint(bytes, &mut pos, off_size)?;
                    Some((bt, hp))
                } else {
                    None
                };
                Ok(Self {
                    bytes,
                    off_size,
                    len_size,
                    base_addr,
                    undef_addr,
                    root_oh_addr,
                    root_symtab,
                })
            }
            2 | 3 => {
                let off_size = usize::from(bytes[9]);
                let len_size = usize::from(bytes[10]);
                if !matches!(off_size, 4 | 8) || !matches!(len_size, 4 | 8) {
                    return Err(io_err(format!(
                        "unsupported HDF5 v{sb_ver} offset/length sizes ({off_size}, {len_size})"
                    )));
                }
                let undef_addr = if off_size == 4 {
                    u64::from(u32::MAX)
                } else {
                    u64::MAX
                };
                let mut pos = 12_usize;
                let base_addr = read_uint(bytes, &mut pos, off_size)?;
                let _ext_addr = read_uint(bytes, &mut pos, off_size)?;
                let _eof_addr = read_uint(bytes, &mut pos, off_size)?;
                let root_oh_addr = read_uint(bytes, &mut pos, off_size)?;
                Ok(Self {
                    bytes,
                    off_size,
                    len_size,
                    base_addr,
                    undef_addr,
                    root_oh_addr,
                    root_symtab: None,
                })
            }
            other => Err(io_err(format!(
                "unsupported HDF5 superblock version {other}"
            ))),
        }
    }

    pub(super) fn resolve_addr(&self, addr: u64) -> Result<usize, KapError> {
        let abs = addr.checked_add(self.base_addr).ok_or_else(|| {
            io_err("HDF5 address overflow adding base address")
        })?;
        let off = usize::try_from(abs)
            .map_err(|_| io_err("HDF5 address exceeds usize"))?;
        if off >= self.bytes.len() {
            return Err(io_err(format!(
                "HDF5 address {off:#x} beyond EOF ({:#x})",
                self.bytes.len()
            )));
        }
        Ok(off)
    }

    pub(super) fn read_offset(&self, pos: &mut usize) -> Result<u64, KapError> {
        read_uint(self.bytes, pos, self.off_size)
    }

    fn read_length(&self, pos: &mut usize) -> Result<u64, KapError> {
        read_uint(self.bytes, pos, self.len_size)
    }

    pub(super) fn read_object_messages(
        &self,
        oh_addr: u64,
    ) -> Result<Vec<(u16, &'a [u8])>, KapError> {
        let off = self.resolve_addr(oh_addr)?;
        let mut out = Vec::new();
        if off + 4 <= self.bytes.len() && &self.bytes[off..off + 4] == b"OHDR" {
            self.read_oh_v2_chunk(off, true, &mut out, 0)?;
        } else if self.bytes[off] == 1 {
            if off + 16 > self.bytes.len() {
                return Err(io_err("truncated HDF5 v1 object header"));
            }
            let hdr_size = u32::from_le_bytes(
                self.bytes[off + 8..off + 12].try_into().unwrap_or([0; 4]),
            ) as usize;
            let start = off + 16;
            let end = start
                .checked_add(hdr_size)
                .ok_or_else(|| io_err("HDF5 v1 object header size overflow"))?;
            if end > self.bytes.len() {
                return Err(io_err("HDF5 v1 object header exceeds EOF"));
            }
            self.parse_oh_v1_messages(start, end, &mut out, 0)?;
        } else {
            return Err(io_err(format!(
                "unsupported HDF5 object header version {} at {oh_addr:#x}",
                self.bytes[off]
            )));
        }
        Ok(out)
    }

    fn parse_oh_v1_messages(
        &self,
        start: usize,
        end: usize,
        out: &mut Vec<(u16, &'a [u8])>,
        depth: usize,
    ) -> Result<(), KapError> {
        if depth > 16 {
            return Err(io_err(
                "HDF5 object header continuation depth exceeded",
            ));
        }
        let mut pos = start;
        while pos + 8 <= end {
            let msg_type =
                u16::from_le_bytes([self.bytes[pos], self.bytes[pos + 1]]);
            let msg_size =
                u16::from_le_bytes([self.bytes[pos + 2], self.bytes[pos + 3]])
                    as usize;
            let body_start = pos + 8;
            let body_end = body_start + msg_size;
            if body_end > end {
                return Err(io_err("truncated HDF5 v1 header message"));
            }
            let body = &self.bytes[body_start..body_end];
            if msg_type == 0x0010 {
                let mut cpos = body_start;
                let cont_addr = self.read_offset(&mut cpos)?;
                let cont_len = self.read_length(&mut cpos)? as usize;
                let cont_off = self.resolve_addr(cont_addr)?;
                let cont_end = cont_off
                    .checked_add(cont_len)
                    .ok_or_else(|| io_err("HDF5 continuation overflow"))?;
                if cont_end > self.bytes.len() {
                    return Err(io_err("HDF5 v1 continuation exceeds EOF"));
                }
                self.parse_oh_v1_messages(cont_off, cont_end, out, depth + 1)?;
            } else if msg_type != 0 {
                out.push((msg_type, body));
            }
            let padded = (msg_size + 7) & !7;
            pos = body_start + padded;
        }
        Ok(())
    }

    fn read_oh_v2_chunk(
        &self,
        off: usize,
        is_root: bool,
        out: &mut Vec<(u16, &'a [u8])>,
        depth: usize,
    ) -> Result<(), KapError> {
        if depth > 16 {
            return Err(io_err("HDF5 v2 continuation depth exceeded"));
        }
        let (msg_start, msg_end, has_creation_order) = if is_root {
            if off + 7 > self.bytes.len() {
                return Err(io_err("truncated HDF5 v2 OHDR"));
            }
            let ver = self.bytes[off + 4];
            if ver != 2 {
                return Err(io_err(format!("unexpected OHDR version {ver}")));
            }
            let flags = self.bytes[off + 5];
            let mut pos = off + 6;
            if (flags & 0x20) != 0 {
                pos += 16; // access, mod, change, birth timestamps
            }
            if (flags & 0x10) != 0 {
                pos += 4; // max compact / min dense phase change
            }
            let chunk0_sz_bytes = 1_usize << usize::from(flags & 0x03);
            let chunk0_sz =
                read_uint(self.bytes, &mut pos, chunk0_sz_bytes)? as usize;
            let end = pos + chunk0_sz;
            if end > self.bytes.len() {
                return Err(io_err("HDF5 v2 OHDR chunk exceeds EOF"));
            }
            (pos, end.saturating_sub(4), (flags & 0x04) != 0)
        } else {
            return Err(io_err("internal OHDR chunk dispatch error"));
        };
        self.parse_oh_v2_messages(
            msg_start,
            msg_end,
            has_creation_order,
            out,
            depth,
        )
    }

    fn parse_oh_v2_messages(
        &self,
        start: usize,
        end: usize,
        has_creation_order: bool,
        out: &mut Vec<(u16, &'a [u8])>,
        depth: usize,
    ) -> Result<(), KapError> {
        if depth > 16 {
            return Err(io_err("HDF5 v2 continuation depth exceeded"));
        }
        let mut pos = start;
        let hdr_len = if has_creation_order { 6 } else { 4 };
        while pos + hdr_len <= end {
            let msg_type = u16::from(self.bytes[pos]);
            let msg_size =
                u16::from_le_bytes([self.bytes[pos + 1], self.bytes[pos + 2]])
                    as usize;
            let body_start = pos + hdr_len;
            let body_end = body_start + msg_size;
            if body_end > end {
                break;
            }
            let body = &self.bytes[body_start..body_end];
            if msg_type == 0x0010 {
                let mut cpos = body_start;
                let cont_addr = self.read_offset(&mut cpos)?;
                let cont_len = self.read_length(&mut cpos)? as usize;
                let cont_off = self.resolve_addr(cont_addr)?;
                let cont_end = cont_off + cont_len;
                if cont_len < 8
                    || cont_end > self.bytes.len()
                    || &self.bytes[cont_off..cont_off + 4] != b"OCHK"
                {
                    return Err(io_err("invalid HDF5 v2 OCHK continuation"));
                }
                self.parse_oh_v2_messages(
                    cont_off + 4,
                    cont_end - 4,
                    has_creation_order,
                    out,
                    depth + 1,
                )?;
            } else if msg_type != 0 {
                out.push((msg_type, body));
            }
            pos = body_end;
        }
        Ok(())
    }

    pub(crate) fn list_group_children(
        &self,
        oh_addr: u64,
        cached_symtab: Option<(u64, u64)>,
    ) -> Result<HashMap<String, GroupChild>, KapError> {
        let mut children = HashMap::new();
        if let Some((bt, hp)) = cached_symtab {
            self.collect_v1_symtab_children(bt, hp, &mut children)?;
            return Ok(children);
        }
        let msgs = self.read_object_messages(oh_addr)?;
        for (mtype, body) in &msgs {
            if *mtype == 0x0011 {
                let mut pos = 0_usize;
                let bt = read_uint(body, &mut pos, self.off_size)?;
                let hp = read_uint(body, &mut pos, self.off_size)?;
                self.collect_v1_symtab_children(bt, hp, &mut children)?;
                return Ok(children);
            }
        }
        let mut found_link = false;
        for (mtype, body) in &msgs {
            if *mtype == 0x0006 {
                if let Some((name, target_oh)) = self.parse_v2_link(body)? {
                    children.insert(
                        name,
                        GroupChild {
                            oh_addr: target_oh,
                            symtab: None,
                        },
                    );
                    found_link = true;
                }
            }
        }
        if !found_link {
            return Err(io_err(format!(
                "HDF5 group at {oh_addr:#x} uses neither v1 symbol table nor compact v2 links"
            )));
        }
        Ok(children)
    }

    fn parse_v2_link(
        &self,
        body: &[u8],
    ) -> Result<Option<(String, u64)>, KapError> {
        if body.len() < 2 || body[0] != 1 {
            return Err(io_err("unsupported HDF5 v2 link message version"));
        }
        let flags = body[1];
        let mut pos = 2_usize;
        let link_type = if (flags & 0x08) != 0 {
            let t = body[pos];
            pos += 1;
            t
        } else {
            0 // hard link
        };
        if (flags & 0x04) != 0 {
            pos += 8; // creation order
        }
        if (flags & 0x10) != 0 {
            pos += 1; // charset
        }
        let name_len_sz = 1_usize << usize::from(flags & 0x03);
        let name_len = read_uint(body, &mut pos, name_len_sz)? as usize;
        if pos + name_len > body.len() {
            return Err(io_err("truncated HDF5 v2 link name"));
        }
        let name = String::from_utf8(body[pos..pos + name_len].to_vec())
            .map_err(|_| io_err("non-UTF8 HDF5 link name"))?;
        pos += name_len;
        if link_type != 0 {
            return Ok(None);
        }
        let target_oh = read_uint(body, &mut pos, self.off_size)?;
        Ok(Some((name, target_oh)))
    }

    fn collect_v1_symtab_children(
        &self,
        btree_addr: u64,
        heap_addr: u64,
        out: &mut HashMap<String, GroupChild>,
    ) -> Result<(), KapError> {
        let heap_off = self.resolve_addr(heap_addr)?;
        if heap_off + 8 > self.bytes.len()
            || &self.bytes[heap_off..heap_off + 4] != b"HEAP"
        {
            return Err(io_err(format!(
                "invalid HDF5 local heap signature at {heap_addr:#x}"
            )));
        }
        let mut hpos = heap_off + 8;
        let _data_seg_sz = self.read_length(&mut hpos)?;
        let _free_list_off = self.read_length(&mut hpos)?;
        let data_seg_addr = self.read_offset(&mut hpos)?;
        let data_seg_off = self.resolve_addr(data_seg_addr)?;
        self.walk_group_btree(btree_addr, data_seg_off, out, 0)
    }

    fn walk_group_btree(
        &self,
        bt_addr: u64,
        heap_seg_off: usize,
        out: &mut HashMap<String, GroupChild>,
        depth: usize,
    ) -> Result<(), KapError> {
        if depth > 32 {
            return Err(io_err("HDF5 group B-tree depth exceeded"));
        }
        let off = self.resolve_addr(bt_addr)?;
        if off + 8 + 2 * self.off_size > self.bytes.len()
            || &self.bytes[off..off + 4] != b"TREE"
        {
            return Err(io_err(format!(
                "invalid HDF5 group B-tree signature at {bt_addr:#x}"
            )));
        }
        let node_type = self.bytes[off + 4];
        let node_level = self.bytes[off + 5];
        let used =
            u16::from_le_bytes([self.bytes[off + 6], self.bytes[off + 7]])
                as usize;
        if node_type != 0 {
            return Err(io_err(format!(
                "expected HDF5 group B-tree type 0, got {node_type}"
            )));
        }
        let mut pos = off + 8 + 2 * self.off_size;
        for _ in 0..used {
            let _key = self.read_length(&mut pos)?;
            let child = self.read_offset(&mut pos)?;
            if node_level == 0 {
                self.read_snod(child, heap_seg_off, out)?;
            } else {
                self.walk_group_btree(child, heap_seg_off, out, depth + 1)?;
            }
        }
        Ok(())
    }

    fn read_snod(
        &self,
        snod_addr: u64,
        heap_seg_off: usize,
        out: &mut HashMap<String, GroupChild>,
    ) -> Result<(), KapError> {
        let off = self.resolve_addr(snod_addr)?;
        if off + 8 > self.bytes.len() || &self.bytes[off..off + 4] != b"SNOD" {
            return Err(io_err(format!(
                "invalid HDF5 SNOD signature at {snod_addr:#x}"
            )));
        }
        let nsyms =
            u16::from_le_bytes([self.bytes[off + 6], self.bytes[off + 7]])
                as usize;
        let mut pos = off + 8;
        for _ in 0..nsyms {
            let link_off = self.read_offset(&mut pos)? as usize;
            let obj_oh = self.read_offset(&mut pos)?;
            let cache_type = read_u32_le(self.bytes, &mut pos)?;
            let _reserved = read_u32_le(self.bytes, &mut pos)?;
            let scratch_start = pos;
            let symtab = if cache_type == 1 {
                let mut spos = scratch_start;
                let bt = self.read_offset(&mut spos)?;
                let hp = self.read_offset(&mut spos)?;
                Some((bt, hp))
            } else {
                None
            };
            pos = scratch_start + 16;

            let name_start = heap_seg_off
                .checked_add(link_off)
                .ok_or_else(|| io_err("HDF5 heap string offset overflow"))?;
            let tail = self.bytes.get(name_start..).ok_or_else(|| {
                io_err("HDF5 heap string offset out of bounds")
            })?;
            let nul = tail
                .iter()
                .position(|&b| b == 0)
                .ok_or_else(|| io_err("unterminated HDF5 local heap string"))?;
            let name = String::from_utf8(tail[..nul].to_vec())
                .map_err(|_| io_err("non-UTF8 HDF5 symbol name"))?;
            out.insert(
                name,
                GroupChild {
                    oh_addr: obj_oh,
                    symtab,
                },
            );
        }
        Ok(())
    }
}
