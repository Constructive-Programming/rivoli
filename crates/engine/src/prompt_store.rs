//! A prompt's engine state kept outside the process, so a restart (llama-swap evicting the
//! model, an install, a crash) does not cost the next turn of a conversation a full prefill.
//! Measured 2026-12-09: a 7831-token agent prompt sat ~5.5 min in prefill.
//!
//! The engine owns WHAT the state is ([`crate::v41::resume`] writes and reads it) and the
//! store owns WHERE it lives. The two meet at [`PromptStore`] and the self-describing byte
//! layout [`pack`] writes, so the store needs no knowledge of layers or devices, and the
//! engine crate does not depend on a database client.
//!
//! Ungated: the layout is plain bytes, so its round trip and its refusals are tested on the
//! deviceless arm.

use anyhow::{Result, bail, ensure};

/// Where a served prompt's state outlives the process. Neither method can fail a request:
/// a store that cannot answer is a miss, and a store that cannot keep a state drops it, each
/// logged by the implementation. The worst a store outage costs is the prefill it would have
/// saved.
pub trait PromptStore: Send {
    /// The longest stored prefix of `prompt` that is longer than `min` tokens, as its length
    /// and the bytes [`PromptStore::put`] was given for it.
    fn fetch(&mut self, prompt: &[u32], min: usize) -> Option<(usize, Vec<u8>)>;
    /// Keep `state`, the engine's state after exactly the tokens `ids`.
    fn put(&mut self, ids: &[u32], state: Vec<u8>);
}

/// The layout's tag, then its version. Bump the version when the sections a writer emits
/// change meaning: an old state is then refused rather than misread.
const MAGIC: &[u8; 4] = b"RVPS";
pub const VERSION: u32 = 1;

/// What the state was taken at: the prompt position, and the greedy token its last row
/// decoded to (so a restore that consumes the whole prompt runs no row).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Head {
    pub pos: usize,
    pub next: u32,
}

/// Serialize `head` and `sections`, in order. Little-endian; every section carries its own
/// length, so a reader checks the total before it trusts any slice.
pub fn pack(head: Head, sections: &[&[u8]]) -> Vec<u8> {
    let body: usize = sections.iter().map(|s| s.len()).sum();
    let mut out = Vec::with_capacity(24 + 8 * sections.len() + body);
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(head.pos as u64).to_le_bytes());
    out.extend_from_slice(&head.next.to_le_bytes());
    out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
    for s in sections {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    }
    for s in sections {
        out.extend_from_slice(s);
    }
    out
}

/// Read back what [`pack`] wrote: the head and borrowed sections. Refuses a foreign tag, any
/// other version, and a length table that does not account for the bytes exactly.
pub fn unpack(blob: &[u8]) -> Result<(Head, Vec<&[u8]>)> {
    let mut r = Reader(blob);
    ensure!(r.take(4)? == MAGIC, "not a rivoli prompt state");
    let version = r.u32()?;
    ensure!(
        version == VERSION,
        "prompt state version {version}, this build reads {VERSION}"
    );
    let pos = usize::try_from(r.u64()?)?;
    let next = r.u32()?;
    let count = r.u32()? as usize;
    let lens = (0..count)
        .map(|_| Ok(usize::try_from(r.u64()?)?))
        .collect::<Result<Vec<_>>>()?;
    let sections = lens
        .iter()
        .map(|&n| r.take(n))
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        r.0.is_empty(),
        "{} trailing bytes after the last section",
        r.0.len()
    );
    Ok((Head { pos, next }, sections))
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.0.len() {
            bail!(
                "prompt state truncated: wanted {n} bytes, {} left",
                self.0.len()
            );
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Ok(head)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
}

#[cfg(test)]
mod tests {
    // Tests unwrap their own fixtures: a panic is the failure report.
    #![allow(clippy::unwrap_used)]
    use super::{Head, pack, unpack};

    const HEAD: Head = Head { pos: 7, next: 42 };

    fn blob() -> Vec<u8> {
        pack(HEAD, &[b"ring", b"", b"carry!"])
    }

    #[test]
    fn a_packed_state_reads_back_exactly() {
        let b = blob();
        let (head, s) = unpack(&b).unwrap();
        assert_eq!(head, HEAD);
        assert_eq!(s, [&b"ring"[..], b"", b"carry!"]);
    }

    #[test]
    fn every_truncation_is_refused() {
        let b = blob();
        for n in 0..b.len() {
            assert!(
                unpack(&b[..n]).is_err(),
                "accepted {n} of {} bytes",
                b.len()
            );
        }
    }

    #[test]
    fn trailing_bytes_are_refused() {
        let mut b = blob();
        b.push(0);
        assert!(unpack(&b).is_err());
    }

    #[test]
    fn another_tag_or_version_is_refused() {
        let mut b = blob();
        b[0] = b'X';
        assert!(unpack(&b).is_err());
        let mut b = blob();
        b[4] += 1;
        assert!(unpack(&b).is_err());
    }
}
