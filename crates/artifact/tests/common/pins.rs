//! The pin gates' shared recompute (`inkling_pins.rs`, `qwen_names.rs`, `qwen4_moe_pins.rs`):
//! a vendored file is held to its length and to FNV-1a 64 RECOMPUTED over its live bytes, never
//! to a hash somebody typed. One owner, so the message that tells a reader what to do about a
//! red is written once. Also the header-only safetensors read the live cells share.

use rivoli_artifact::census::Tsv;
use std::path::Path;

/// (stored name, bytes, FNV-1a 64 as 16 hex digits).
pub type Pin = (&'static str, usize, &'static str);

/// A vendored file of `dir`, read at run time.
pub fn vendored(dir: &str, name: &str) -> Vec<u8> {
    let path = Path::new(dir).join(name);
    std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Both ends: `dir`'s names, less `exempt`, against the table's, then every pinned file's bytes.
/// The directory is walked at RUN time: a file added or removed after the test binary was built
/// is exactly what the walk exists to see.
pub fn assert_directory(dir: &str, pins: &[Pin], exempt: &[&str]) {
    let mut on_disk: Vec<String> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{dir}: {e}"))
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| !exempt.contains(&name.as_str()))
        .collect();
    on_disk.sort();
    // The walk's count, not the table's: with the equality below it is what makes an emptied
    // table a failure rather than a loop that runs zero times.
    assert!(!on_disk.is_empty(), "the walk found no file");
    let pinned: Vec<&str> = pins.iter().map(|&(name, ..)| name).collect();
    // Sorted name lists, compared whole: an unpinned file, a pin with no file and a row written
    // twice all land here, and both lists are printed so the odd name is in the message.
    assert_eq!(
        on_disk, pinned,
        "the vendored directory's names (left) against PINS (right), one row per file, in name \
         order — pin what is unpinned, or it does not belong there"
    );
    for &(name, len, fnv) in pins {
        assert_pin(name, &vendored(dir, name), len, fnv);
    }
    println!(
        "  pins: {} files on disk, {} rows, each hashes as pinned",
        on_disk.len(),
        pins.len()
    );
}

/// Every vendored upstream file (stored names, `.upstream` suffix stripped) byte-for-byte
/// against the source file of its upstream name. Returns how many were compared.
pub fn upstream_files_equal(
    src: &Path,
    dir: &str,
    upstream: impl Iterator<Item = &'static str>,
) -> usize {
    upstream
        .map(|stored| {
            let path = src.join(stored.strip_suffix(".upstream").unwrap_or(stored));
            let live = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            // `assert!`, not `assert_eq!`: a mismatch must not print megabytes of vocabulary.
            assert!(
                live == vendored(dir, stored),
                "{stored}: the vendored bytes differ from the source's {} ({} B there)",
                path.display(),
                live.len()
            );
        })
        .count()
}

/// Every digest line against that shard's header in the source — its length and FNV-1a 64
/// through the shared pin assertion, then its tensor count — after the two POPULATIONS are held
/// equal by name: a count would let a line written twice stand in for a shard no line names.
/// Columns: file, header-bytes, sha256, fnv1a64, tensors, then `cols - 5` more the caller owns.
/// Returns how many headers were compared.
pub fn shard_headers_equal(src: &Path, digest: &Tsv, cols: usize) -> usize {
    let rows = digest.rows(cols).expect("the header digest parses");
    let mut in_source: Vec<String> = std::fs::read_dir(src)
        .unwrap_or_else(|e| panic!("{}: {e}", src.display()))
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .filter(|name| name.ends_with(".safetensors"))
        .collect();
    in_source.sort();
    let in_digest: Vec<&str> = rows.iter().map(|r| r.str_at(0).unwrap()).collect();
    assert_eq!(
        in_source, in_digest,
        "the source's .safetensors names (left) against the digest's lines (right), in name order"
    );
    for r in &rows {
        let name = r.str_at(0).unwrap();
        let header = safetensors_header(&src.join(name));
        let want_len = r.u64_at(1, "header-bytes").unwrap() as usize;
        assert_pin(name, &header, want_len, r.str_at(3).unwrap());
        assert_eq!(
            header_tensors(&header).len() as u64,
            r.u64_at(4, "tensors").unwrap(),
            "{name}: tensor count"
        );
    }
    rows.len()
}

/// A safetensors header's tensor entries, `__metadata__` removed.
pub fn header_tensors(header: &[u8]) -> serde_json::Map<String, serde_json::Value> {
    let mut json: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(header).expect("header is a JSON object");
    json.remove("__metadata__");
    json
}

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
