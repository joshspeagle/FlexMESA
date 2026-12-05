// SPDX-License-Identifier: GPL-3.0-or-later
//! Fortran `.net` source record splitter and token lexer
//! (`net/private/net_initialize.f90`).

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum NetToken {
    Name(String),
    Quoted(String),
    LParen,
    RParen,
    Comma,
}

/// `character (len=256) :: buffer, string` in `do_read_net_file`
/// (`net/private/net_initialize.f90:276`).
pub(crate) const NET_TOKEN_LEN: usize = 256;

/// Formatted records of a `.net` file as `read(iounit,fmt='(a)')` returns
/// them under the MESA SDK's gfortran 15.2.0 runtime: a record ends at `\n`,
/// at `\r\n` or at a lone `\r`, and the terminator is not part of the record
/// (compiler runtime behaviour, not MESA source). A terminator at the very
/// end does not start an empty record.
pub(crate) fn gfortran_records(src: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = src;
    while !rest.is_empty() {
        let bytes = rest.as_bytes();
        let Some(end) = bytes.iter().position(|&c| c == b'\n' || c == b'\r')
        else {
            out.push(rest);
            break;
        };
        out.push(&rest[..end]);
        let skip = if bytes[end] == b'\r' && bytes.get(end + 1) == Some(&b'\n')
        {
            2
        } else {
            1
        };
        rest = &rest[end + skip..];
    }
    out
}

/// The `.net` token stream as upstream `token` produces it
/// (`utils/public/utils_lib.f90:567-667`), transcribed on bytes (#666).
///
/// Each record is read into a 256-byte buffer (a longer record is cut) and
/// `n = len_trim(buffer)` drops trailing blanks only. Records end where the
/// gfortran runtime ends a formatted record ([`gfortran_records`]). At a
/// token start,
/// tabs, blanks and `&` are skipped and `!` ends the line; `(`, `)` and `,`
/// are single tokens; a quote starts a string that runs to the matching
/// quote or the end of the line; anything else starts a name that ends only
/// before a blank, `(`, `)` or `,`, so a tab, `!`, `&` or quote after
/// its first byte stays in it. Names and strings are cut to 256 bytes and
/// returned without the Fortran blank padding.
pub(crate) fn tokenize_net(src: &str) -> Vec<NetToken> {
    let mut tokens = Vec::new();
    for raw_line in gfortran_records(src) {
        let bytes = raw_line.as_bytes();
        let buffer = &bytes[..bytes.len().min(NET_TOKEN_LEN)];
        let n = buffer.iter().rposition(|&c| c != b' ').map_or(0, |p| p + 1);
        // `i` is the 1-based index of the last byte read (`:589-665`).
        let mut i = 0_usize;
        while i < n {
            i += 1;
            let c = buffer[i - 1];
            match c {
                b'\t' | b' ' | b'&' => {}
                b'!' => i = n,
                b'(' => tokens.push(NetToken::LParen),
                b')' => tokens.push(NetToken::RParen),
                b',' => tokens.push(NetToken::Comma),
                b'"' | b'\'' => {
                    let mut out = Vec::new();
                    loop {
                        i += 1;
                        if i > n
                            || buffer[i - 1] == c
                            || out.len() >= NET_TOKEN_LEN
                        {
                            break;
                        }
                        out.push(buffer[i - 1]);
                    }
                    let text = String::from_utf8_lossy(&out);
                    tokens.push(NetToken::Quoted(
                        text.trim_end_matches(' ').to_owned(),
                    ));
                }
                _ => {
                    let j1 = i;
                    let mut j2 = i;
                    while i < n
                        && !matches!(buffer[i], b' ' | b'(' | b')' | b',')
                    {
                        i += 1;
                        j2 = i;
                    }
                    let l = (j2 - j1 + 1).min(NET_TOKEN_LEN);
                    let name = &buffer[j1 - 1..j1 - 1 + l];
                    tokens.push(NetToken::Name(
                        String::from_utf8_lossy(name).into_owned(),
                    ));
                }
            }
        }
    }
    tokens
}

/// `read(string,fmt=*,iostat=ierr) A` for one integer
/// (`net/private/net_initialize.f90:509, 521, 532`): a list-directed read
/// takes the first field, which ends at a blank, tab, comma or slash, so
/// `"2\t"` (a name with a tab kept in it) reads as 2.
pub(crate) fn list_directed_usize(s: &str) -> Option<usize> {
    let t = s.trim_start_matches([' ', '\t']);
    let end = t.find([' ', '\t', ',', '/']).unwrap_or(t.len());
    t[..end].parse().ok()
}
