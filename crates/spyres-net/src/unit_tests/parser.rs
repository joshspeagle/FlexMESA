// SPDX-License-Identifier: GPL-3.0-or-later
//! Unit tests comparing `tokenize_net` against pre-#666 behavior.

use crate::net_tokens::{
    gfortran_records, list_directed_usize, tokenize_net, NetToken,
    NET_TOKEN_LEN,
};
use crate::parser::{builtin_net_files, ParsedNetDef};

/// The `.net` tokenizer before #666, kept only to check that the
/// bundled nets tokenize the same way under `token`'s rules.
fn tokenize_net_before_666(src: &str) -> Vec<NetToken> {
    let mut tokens = Vec::new();
    for raw_line in src.lines() {
        let line = raw_line.split('!').next().unwrap_or("");
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let b = bytes[i];
            if b.is_ascii_whitespace() {
                i += 1;
            } else if b == b'(' {
                tokens.push(NetToken::LParen);
                i += 1;
            } else if b == b')' {
                tokens.push(NetToken::RParen);
                i += 1;
            } else if b == b',' {
                tokens.push(NetToken::Comma);
                i += 1;
            } else if b == b'\'' || b == b'"' {
                let quote = b;
                i += 1;
                let start = i;
                while i < bytes.len() && bytes[i] != quote {
                    i += 1;
                }
                let s = String::from_utf8_lossy(&bytes[start..i]).into_owned();
                tokens.push(NetToken::Quoted(s));
                if i < bytes.len() {
                    i += 1;
                }
            } else {
                let start = i;
                while i < bytes.len()
                    && !bytes[i].is_ascii_whitespace()
                    && !matches!(bytes[i], b'(' | b')' | b',' | b'\'' | b'"')
                {
                    i += 1;
                }
                let s = String::from_utf8_lossy(&bytes[start..i]).into_owned();
                tokens.push(NetToken::Name(s));
            }
        }
    }
    tokens
}

/// Every bundled `.net` file gives the same token stream as before,
/// except `mesa_206.net`, whose `2<TAB>` names now keep the tab as
/// upstream `token` does; the list-directed read still gives 2 (#666).
#[test]
fn bundled_nets_tokenize_as_before_except_mesa_206_tabs() {
    let mut differing = Vec::new();
    for (name, src) in builtin_net_files() {
        // The bundle also carries the nets directory's README.rst,
        // which is documentation, not a net.
        if name == "README.rst" {
            continue;
        }
        if tokenize_net(src) != tokenize_net_before_666(src) {
            differing.push(name.clone());
        }
    }
    assert_eq!(differing, vec![String::from("mesa_206.net")]);
    assert_eq!(list_directed_usize("2\t"), Some(2));
    assert!(ParsedNetDef::parse_from_name("mesa_206.net").is_ok());
}

/// `token` keeps `!`, `&`, quotes and tabs after a name's first byte,
/// skips `&` and tabs at a token start, and starts a comment with `!`
/// only at a token start (`utils/public/utils_lib.f90:589-665`).
#[test]
fn net_tokens_follow_upstream_token() {
    assert_eq!(
        tokenize_net("add_isos(h1!x, &c12, he4'q 'a!b' ) o16\r! end\n"),
        vec![
            NetToken::Name(String::from("add_isos")),
            NetToken::LParen,
            NetToken::Name(String::from("h1!x")),
            NetToken::Comma,
            NetToken::Name(String::from("c12")),
            NetToken::Comma,
            NetToken::Name(String::from("he4'q")),
            NetToken::Quoted(String::from("a!b")),
            NetToken::RParen,
            // A lone CR ends the record, so `! end` starts a new one.
            NetToken::Name(String::from("o16")),
        ]
    );
    // MESA SDK gfortran 15.2.0 reads `ab\r\n`, `cd \r\n`, `xy\rzz\n` as
    // the records `ab`, `cd`, `xy`, `zz`.
    assert_eq!(
        gfortran_records("ab\r\ncd \r\nxy\rzz\n"),
        vec!["ab", "cd ", "xy", "zz"]
    );
    let long = "x".repeat(300);
    assert_eq!(
        tokenize_net(&long),
        vec![NetToken::Name("x".repeat(NET_TOKEN_LEN))]
    );
}
