//! The pin gates' shared recompute (`inkling_pins.rs`, `qwen_names.rs`, `qwen4_moe_pins.rs`):
//! a vendored file is held to its length and to FNV-1a 64 RECOMPUTED over its live bytes, never
//! to a hash somebody typed. One owner, so the message that tells a reader what to do about a
//! red is written once. Also the header-only safetensors read the live cells share.

use rivoli_artifact::census::Tsv;
use std::path::Path;

/// One file's pin: its length, and FNV-1a 64 over `bytes` against the 16-hex-digit pin. Length
/// is checked too: a truncation changes both, and reporting only the hash makes a truncated
/// fixture read as an edited one.
pub fn assert_pin(name: &str, bytes: &[u8], want_len: usize, want_fnv: &str) {
    assert_eq!(bytes.len(), want_len, "{name}: length");
    assert_eq!(
        format!("{:016x}", rivoli_core::hash::fnv1a(bytes)),
        want_fnv,
        "{name}: FNV-1a over the live bytes does not match the pin. Recompute it — do NOT \
         retype a hash out of a report"
    );
}

/// [`assert_pin`] for a file whose pin lives in a census TSV's header, on the one line that
/// starts `# <anchor>`, as `bytes <n>` and `fnv1a64 <16 hex>`. A moved header phrase panics with
/// the reader's own refusal rather than defaulting.
pub fn assert_header_pin(tsv: &Tsv, anchor: &str, bytes: &[u8]) {
    let token = |keyword| {
        tsv.header_token(anchor, keyword)
            .unwrap_or_else(|e| panic!("{e:#}"))
    };
    let want_len = token("bytes ").parse().expect("declared bytes");
    assert_pin(anchor, bytes, want_len, token("fnv1a64 "));
}

/// A safetensors file's header JSON, as bytes: the file's first 8 bytes are the header's length
/// as a little-endian u64, and the header is the bytes after them.
///
/// Reads ONLY those bytes, never the payload: Inkling 2 Mini's one shard is 19.5 GB under a
/// 513 KB header, and Qwen4-35B-A3B's 33 shards are 1,611,445,048 to 3,983,573,400 B each.
/// Bytes rather than a parsed value because one caller hashes them and the other needs their
/// count for the file-size identity; each parses what it needs.
///
/// The declared length is held to the file's own size BEFORE it is allocated: the path comes
/// from an environment variable, and a file that is not a safetensors shard would otherwise ask
/// for whatever its first 8 bytes spell and abort the process instead of naming itself.
pub fn safetensors_header(path: &Path) -> Vec<u8> {
    use std::io::Read;
    let at = path.display();
    let mut f = std::fs::File::open(path).unwrap_or_else(|e| panic!("{at}: {e}"));
    let file_len = f.metadata().unwrap_or_else(|e| panic!("{at}: {e}")).len();
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)
        .unwrap_or_else(|e| panic!("{at}: 8-byte header length: {e}"));
    let len = u64::from_le_bytes(len_buf);
    assert!(
        len.saturating_add(8) <= file_len,
        "{at}: header length {len} exceeds the file ({file_len} B)"
    );
    let mut header = vec![0u8; len as usize];
    f.read_exact(&mut header)
        .unwrap_or_else(|e| panic!("{at}: header JSON: {e}"));
    header
}
