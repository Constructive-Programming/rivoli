//! The on-disk golden format, and the comparison S2/S3 gate on.
//!
//! Deliberately trivial: a magic, a metadata block, then length-prefixed named tensors.
//! There is no version negotiation and no schema — a golden file is produced and consumed
//! by the same commit, and anything cleverer is a place for the gate to fail open.

use crate::v4oracle::forward::Capture;
use anyhow::{Context, Result, bail};
use rivoli_core::legality::Arch;
use std::io::{Read, Write};

// Model-bound AND user-visible: goldens are DeepSeek-V4 per-layer activations (from the frozen
// `v4oracle` transliteration, which outlived the V4-0731 arm: it scores shared kernels), and
// `docs/measurement/probes/v4_attn_amplification.py` asserts these eight bytes before
// reading a file. Kept through the 2026-08-09 rename pass — changing the magic forks the
// format to fix a name, the same argument `eval.rs` records for `b"V4LT"`.
const MAGIC: &[u8; 8] = b"RIVV4GLD";

// The same container, written by Kimi-K3's S1b anchor (`tests/k3_anchor_driver.py`).
//
// **The layout below is model-agnostic; only the magic is not.** K3's goldens come out of the
// reference's own PyTorch stack rather than out of a transliteration, so there is no K3
// counterpart to `v4oracle::forward` to hang this on, and duplicating 60 lines of length-prefixed
// reader into `tests/` to avoid an eight-byte constant would be the worse trade — it is also
// exactly what `build.rs`'s jscpd gate rejects.
//
// Private, like `MAGIC`: [`GoldenSet::read_anchor`] is the only thing that needs it, and a `pub`
// const is API surface no dead-code lint can ever question.
const MAGIC_K3: &[u8; 8] = b"RIVK3GLD";

// Muse Glimmer's S1b anchor (`tests/glimmer_anchor_driver.py`), same container again.
//
// This is the third model, and the note that used to sit above said to MOVE THE FILE rather than
// grow a third magic under a `v4oracle::` path. That move happened first (2026-08-11) — see the
// module's doc in `lib.rs`. The magic itself is not the thing that was wrong: two anchor files
// with the same bytes and different meanings are exactly what it exists to tell apart, and the
// usual mistake is a gate reaching for the wrong model's fixture.
const MAGIC_GLIMMER: &[u8; 8] = b"RIVGLGLD";

// GLM-5.2's anchor (`tests/glm_anchor_driver.py`) — the fourth model, first to be
// anchored in the rewrite tree rather than ported from the old one.
const MAGIC_GLM: &[u8; 8] = b"RIVGMGLD";

// Qwen3.8-Flash-Next's anchor — the fifth, and the only one that landed BEFORE the driver
// that writes it (`docs/investigations/qwen-flash-next-port.md`: S1 reddens, S2 anchors).
//
// Why now rather than with the goldens: this file is shared by every model's gate, and the
// eight bytes plus their reader are the whole of what an anchor track needs from it. Landing
// them at S1 means track B adds fixtures and a suite, not an edit to a file four other models
// read — the collision that a shared file plus parallel tracks otherwise guarantees. The
// spelling is fixed by the port plan's identity table, so it is not track B's to choose later.
const MAGIC_QWEN: &[u8; 8] = b"RIVQWGLD";

// Qwen4-35B-A3B's own bytes, distinct from its sibling's on MAGIC_INKLING's argument: two
// members of one arm share shapes, so a gate reaching for the other member's fixture would
// load it and score the wrong weights.
const MAGIC_QWEN4_MOE: &[u8; 8] = b"RIVQ4GLD";

// Inkling 2's anchors — the sixth and seventh magics, two members of ONE port. Mini (the looped
// member) and Small (the streaming case) get distinct bytes because a gate reaching for the
// wrong member's fixture is the mistake these eight bytes exist to catch, even within one port.
// Landed at S1 before the drivers, on MAGIC_QWEN's argument: the anchor track adds fixtures, not
// an edit to a file six other models read. The spellings are fixed by the port plan's identity
// table (docs/investigations/inkling2-port.md).
const MAGIC_INKLING_LOOP: &[u8; 8] = b"RIVILGLD";
const MAGIC_INKLING: &[u8; 8] = b"RIVISGLD";

// V4.1's own bytes, distinct from the frozen V4 oracle's `MAGIC`: the two do not share a
// config schema ([32,32] blocks, Engram, layered KV sources), so a gate reading one fixture
// with the other's reader is exactly the mistake this map exists to catch. No anchor driver
// writes this magic: `magic_of` is total over `Arch`, so the identity exists before the first
// V4.1 anchor does rather than landing in the commit that emits it.
const MAGIC_V41: &[u8; 8] = b"RIV4VGLD";

// GLM-5.3-Flash's own bytes; it shares nothing with GLM-5.2's fixtures but the vendor.
const MAGIC_GLM5_NEXT: &[u8; 8] = b"RIVG5GLD";

/// The metadata key `v4-oracle emit` records its `--defect` under -- one constant, because
/// the writer (the bin) and the readers below must agree on the spelling or the check
/// silently degrades to "every file is legacy".
pub const DEFECT_KEY: &str = "defect";

pub struct GoldenSet {
    /// Free-form provenance: the config, the prompt, the commit. Written into the file so a
    /// golden can never be separated from what produced it.
    pub meta: Vec<(String, String)>,
    pub floats: Vec<(String, Vec<usize>, Vec<f32>)>,
    pub ints: Vec<(String, Vec<usize>, Vec<i64>)>,
}

impl GoldenSet {
    pub fn from_capture(meta: Vec<(String, String)>, cap: Capture) -> Self {
        Self {
            meta,
            floats: cap.floats,
            ints: cap.ints,
        }
    }

    pub fn write(&self, w: &mut impl Write) -> Result<()> {
        w.write_all(MAGIC)?;
        put_u64(w, self.meta.len() as u64)?;
        for (k, v) in &self.meta {
            put_str(w, k)?;
            put_str(w, v)?;
        }
        put_tensors(w, &self.floats, |x: &f32| x.to_le_bytes())?;
        put_tensors(w, &self.ints, |x: &i64| x.to_le_bytes())
    }

    pub fn read(r: &mut impl Read) -> Result<Self> {
        Self::read_magic(r, MAGIC)
    }

    /// **The eight bytes that identify one architecture's anchor container.**
    ///
    /// > **INDEXED BY `Arch` 2026-08-31 (S1 review).** The port plan predicted golden.rs would
    /// > redden on a fifth architecture and it did NOT — the magics were five loose consts
    /// > behind five one-line `read_*` wrappers, so a new architecture added a wrapper and
    /// > broke nothing. The prediction is now true: this match is exhaustive over [`Arch`], so
    /// > a sixth variant is a compile error in this file, which is what the plan was counting
    /// > on. It also collapsed four near-identical wrapper bodies that jscpd only tolerated by
    /// > token luck.
    ///
    /// V4's magic is NOT here: no [`Arch`] names it. The frozen `v4oracle` transliteration writes
    /// `MAGIC` (it scores the kernels V4.1 shares). [`GoldenSet::write`] and [`GoldenSet::read`]
    /// name `MAGIC` directly — `read` WITHOUT the `defect`-key precondition, a dated concession to
    /// files emitted before 2026-08-07 that [`GoldenSet::defect`] argues in full.
    fn magic_of(arch: Arch) -> &'static [u8; 8] {
        match arch {
            Arch::KimiK3 => MAGIC_K3,
            Arch::MuseGlimmer => MAGIC_GLIMMER,
            Arch::GlmMoeDsa => MAGIC_GLM,
            Arch::QwenFlashNext => MAGIC_QWEN,
            Arch::Qwen4Moe => MAGIC_QWEN4_MOE,
            Arch::Inkling2Loop => MAGIC_INKLING_LOOP,
            Arch::Inkling2 => MAGIC_INKLING,
            Arch::V41 => MAGIC_V41,
            Arch::Glm5Next => MAGIC_GLM5_NEXT,
        }
    }

    /// One architecture's anchor golden, by architecture rather than by method name.
    ///
    /// The single entry point every anchor gate now calls. `arch` is passed rather than
    /// inferred from the file: a gate that read whichever magic it found could not tell "the
    /// right golden" from "some golden", and the usual mistake is a suite reaching for another
    /// model's fixture — which is the one thing these eight bytes exist to catch.
    pub fn read_anchor_for(arch: Arch, r: &mut impl Read) -> Result<Self> {
        Self::read_anchor(r, Self::magic_of(arch))
    }

    /// The KDA gate's lower bound out of a parsed K3 `tiny_config` — the one f64 the
    /// recurrence launch takes.
    ///
    /// Beside the K3 reader rather than in a test harness because TWO harnesses need it
    /// (the kernel suites' and the anchor gate's), each authored blind to the other, and
    /// both spelled this JSON path verbatim — the 2026-08-16 integration's one jscpd
    /// finding. The value ships at fla's own inclusive bound (`-5 <= lb < 0`), which is
    /// why the launcher guard is `>=` (`k3:tests/k3_kernels.rs:2508`).
    pub fn k3_gate_lower_bound(tiny: &serde_json::Value) -> f32 {
        let lb = &tiny["linear_attn_config"]["gate_lower_bound"];
        lb.as_f64()
            .unwrap_or_else(|| panic!("tiny_config carries no linear_attn_config.gate_lower_bound"))
            as f32
    }

    /// A K3 anchor golden's own `tiny_config`, parsed as raw JSON — deliberately NOT
    /// through `K3Config`, whose `validate` rightly refuses the tiny widths.
    ///
    /// Beside [`GoldenSet::k3_gate_lower_bound`] and on its precedent: the kernel harness
    /// and the anchor gate each spelled this parse verbatim, authored blind to each other
    /// (hoisted 2026-08-16, the simplification pass).
    pub fn k3_tiny_config(&self) -> serde_json::Value {
        let raw = self
            .meta_get("tiny_config")
            .unwrap_or_else(|| panic!("this golden carries no tiny_config metadata"));
        serde_json::from_str(raw).unwrap_or_else(|e| panic!("tiny_config is not JSON: {e}"))
    }

    /// A python-produced S1b anchor golden, of whichever model `want` names.
    ///
    /// Requires [`DEFECT_KEY`], where [`GoldenSet::read`] tolerates its absence. That tolerance is
    /// a V4-only concession to files emitted before 2026-08-07 by a binary that could only run
    /// `Defect::None` — [`GoldenSet::defect`] spells the argument out. **No such anchor file
    /// exists**: both drivers have written the key unconditionally since their first run, so
    /// absence here is a truncated or hand-edited file, and reading it as `"None"` would let a
    /// perturbed golden pass [`GoldenSet::expect_defect`] — the one thing that contract exists to
    /// stop. Review found the fail-open 2026-08-11, on the K3 half, before there was a second one.
    fn read_anchor(r: &mut impl Read, want: &[u8; 8]) -> Result<Self> {
        let set = Self::read_magic(r, want)?;
        if set.meta_get(DEFECT_KEY).is_none() {
            let who = String::from_utf8_lossy(want);
            bail!(
                "this {who} anchor golden carries no `{DEFECT_KEY}` metadata; every emit writes \
                 it, so absence means the file was truncated or edited — refusing to assume `None`"
            );
        }
        Ok(set)
    }

    fn read_magic(r: &mut impl Read, want: &[u8; 8]) -> Result<Self> {
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).context("reading golden magic")?;
        if &magic != want {
            // Names both, because the two files are otherwise indistinguishable and the usual
            // cause is a consumer reaching for the wrong model's golden.
            bail!(
                "not a {} golden file: magic is {:?}",
                String::from_utf8_lossy(want),
                String::from_utf8_lossy(&magic)
            );
        }
        let mut meta = Vec::new();
        for _ in 0..get_u64(r)? {
            meta.push((get_str(r)?, get_str(r)?));
        }
        let floats = get_tensors(r, f32::from_le_bytes)?;
        let ints = get_tensors(r, i64::from_le_bytes)?;
        Ok(Self { meta, floats, ints })
    }

    /// One metadata value by key. The single lookup every consumer goes through --
    /// [`GoldenSet::defect`], `tests/f4_loop.rs::meta`, `cmp`'s provenance check -- because
    /// three hand-rolled `.iter().find(...)` chains over the same field are a jscpd clone
    /// waiting to be typed (review, 2026-08-07).
    pub fn meta_get(&self, key: &str) -> Option<&str> {
        self.meta
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }

    /// The `Defect` name this set was emitted under.
    ///
    /// A file with no [`DEFECT_KEY`] predates the `--defect` flag (2026-08-07) and was
    /// therefore produced by a binary that could only run `Defect::None` -- absence IS
    /// `"None"`, not an unknown. Every emit since writes the key unconditionally,
    /// `"None"` included, so treating absence as `None` is not a fail-open going forward.
    pub fn defect(&self) -> &str {
        self.meta_get(DEFECT_KEY).unwrap_or("None")
    }

    /// Refuse a set emitted under any defect other than `expected`.
    ///
    /// The loader-side half of the `--defect` contract
    /// (`docs/investigations/real-weights-defect-goldens.md`): a perturbed golden that can
    /// be mistaken for a `Defect::None` one is worse than no perturbation feature at all.
    /// A gate that calls this before comparing fails AT LOAD on a mismatched file, instead
    /// of going numerically red in a way that reads as an engine defect.
    pub fn expect_defect(&self, expected: &str) -> Result<()> {
        let got = self.defect();
        if got == expected {
            Ok(())
        } else {
            bail!(
                "this golden set was emitted under --defect {got}, but the comparison \
                 expects {expected} -- refusing to score against a perturbed reference"
            )
        }
    }
}

/// Named, shaped tensors of one element type. Generic over the element width so the f32 and
/// i64 sections are one piece of code: two copies of a serializer is two chances to write a
/// length and read a different one.
type Tensors<T> = Vec<(String, Vec<usize>, Vec<T>)>;

fn put_tensors<const N: usize, T>(
    w: &mut impl Write,
    items: &Tensors<T>,
    enc: fn(&T) -> [u8; N],
) -> Result<()> {
    put_u64(w, items.len() as u64)?;
    for (n, shape, v) in items {
        put_str(w, n)?;
        put_u64(w, shape.len() as u64)?;
        for d in shape {
            put_u64(w, *d as u64)?;
        }
        put_u64(w, v.len() as u64)?;
        for x in v {
            w.write_all(&enc(x))?;
        }
    }
    Ok(())
}

fn get_tensors<const N: usize, T>(r: &mut impl Read, dec: fn([u8; N]) -> T) -> Result<Tensors<T>> {
    let mut out = Vec::new();
    for _ in 0..get_u64(r)? {
        let n = get_str(r)?;
        let shape: Vec<usize> = (0..get_u64(r)?)
            .map(|_| get_u64(r).map(|v| v as usize))
            .collect::<Result<_>>()?;
        let len = get_u64(r)? as usize;
        let mut v = Vec::with_capacity(len);
        let mut b = [0u8; N];
        for _ in 0..len {
            r.read_exact(&mut b)?;
            v.push(dec(b));
        }
        out.push((n, shape, v));
    }
    Ok(out)
}

/// How two captures differ, per tensor.
pub struct Diff {
    pub name: String,
    /// `max |a - b| / (max |b| + tiny)` over the tensor. Relative to the tensor's own scale
    /// because the activations here span several orders of magnitude between layers.
    pub rel: f32,
    /// Elements that are not bit-identical.
    pub changed: usize,
    pub total: usize,
}

/// The union of `a`'s and `b`'s tensor names, in `a`'s order then `b`'s extras.
fn union_names<T>(a: &Tensors<T>, b: &Tensors<T>) -> Vec<String> {
    let mut names: Vec<String> = a.iter().map(|(n, _, _)| n.clone()).collect();
    for (n, _, _) in b {
        if !names.contains(n) {
            names.push(n.clone());
        }
    }
    names
}

/// One tensor of `v` by name, with its declared shape.
fn find<'t, T>(v: &'t Tensors<T>, n: &str) -> Option<(&'t [usize], &'t [T])> {
    v.iter()
        .find(|(m, _, _)| m == n)
        .map(|(_, s, x)| (s.as_slice(), x.as_slice()))
}

/// Compare one section (all floats, or all ints), given how to score a matched pair.
///
/// A tensor present on one side only, or of a different shape, scores an INFINITE
/// difference rather than being skipped. A comparison that silently ignores what it cannot
/// line up fails OPEN, and a defect that deletes a golden would then read as agreement —
/// which is the failure this whole oracle exists to not have.
fn diff_section<T>(
    a: &Tensors<T>,
    b: &Tensors<T>,
    score: fn(&[T], &[T]) -> (f32, usize),
) -> Vec<Diff> {
    union_names(a, b)
        .into_iter()
        // SHAPE is compared, not just flat length: a golden reshaped from [s, h, d] to
        // [s, h*d] carries the same numbers and a different meaning, and letting that read
        // as agreement is the same fail-open as ignoring a missing tensor.
        .map(|n| match (find(a, &n), find(b, &n)) {
            (Some((sa, x)), Some((sb, y))) if sa == sb && x.len() == y.len() => {
                let (rel, changed) = score(x, y);
                Diff {
                    name: n,
                    rel,
                    changed,
                    total: x.len(),
                }
            }
            _ => Diff {
                name: n,
                rel: f32::INFINITY,
                changed: usize::MAX,
                total: 0,
            },
        })
        .collect()
}

/// Words where `a` and `b` differ in any bit, NaN payloads and the sign of zero included: the
/// measure of a bitwise comparison (an in-place run against its copy, a rule against a golden
/// tap). The two must be the same length.
pub fn bits_differ(a: &[f32], b: &[f32]) -> usize {
    assert_eq!(a.len(), b.len(), "compared lengths");
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

/// Compare two captures tensor by tensor.
pub fn diff(a: &Capture, b: &Capture) -> Vec<Diff> {
    let mut out = diff_section(&a.floats, &b.floats, |x, y| {
        // Relative to the tensor's own scale: activations span several orders of magnitude
        // between layers, so one absolute epsilon would be both too tight and too loose.
        let scale = y.iter().fold(0.0f32, |m, v| m.max(v.abs())).max(1e-30);
        let changed = bits_differ(x, y);
        // Non-finite pairs are skipped rather than folded: the indexer's masked scores are
        // `-inf` on both sides and `(-inf) - (-inf)` is NaN, which `f32::max` would silently
        // swallow. `changed` still counts them bit-for-bit, so nothing is lost.
        let rel = x
            .iter()
            .zip(y)
            .filter(|(p, q)| p.is_finite() && q.is_finite())
            .fold(0.0f32, |m, (p, q)| m.max((p - q).abs() / scale));
        (rel, changed)
    });
    // Selection goldens are exact-or-not; there is no "close" index.
    out.extend(diff_section(&a.ints, &b.ints, |x, y| {
        let changed = x.iter().zip(y).filter(|(p, q)| p != q).count();
        (if changed > 0 { f32::INFINITY } else { 0.0 }, changed)
    }));
    out
}

/// True iff every tensor is bit-identical AND the two captures name exactly the same
/// tensors with the same lengths.
///
/// A tensor missing on one side, or of a different length, arrives here as
/// `changed == usize::MAX` from [`diff`], so this single condition covers all three
/// failure modes. It deliberately does NOT also require a non-empty tensor: an empty
/// `.compress_idxs` is the correct golden for a layer whose compressor has not yet
/// produced a block, and rejecting it would make legitimate cases look like disagreement.
pub fn identical(a: &Capture, b: &Capture) -> bool {
    diff(a, b).iter().all(|d| d.changed == 0)
}

fn put_u64(w: &mut impl Write, v: u64) -> Result<()> {
    w.write_all(&v.to_le_bytes())?;
    Ok(())
}
fn get_u64(r: &mut impl Read) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn put_str(w: &mut impl Write, s: &str) -> Result<()> {
    put_u64(w, s.len() as u64)?;
    w.write_all(s.as_bytes())?;
    Ok(())
}
fn get_str(r: &mut impl Read) -> Result<String> {
    let n = get_u64(r)? as usize;
    let mut b = vec![0u8; n];
    r.read_exact(&mut b)?;
    Ok(String::from_utf8(b)?)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom
mod tests {
    use super::*;

    /// A minimal set, pushed through the SAME write/read the gate uses -- an in-memory
    /// struct would not prove the header survives the file format.
    fn roundtrip(meta: Vec<(String, String)>) -> GoldenSet {
        let g = GoldenSet {
            meta,
            floats: vec![("t".into(), vec![2], vec![1.0, 2.0])],
            ints: vec![],
        };
        let mut buf = Vec::new();
        g.write(&mut buf).expect("write");
        GoldenSet::read(&mut buf.as_slice()).expect("read")
    }

    #[test]
    fn a_perturbed_golden_cannot_pass_as_none() {
        let g = roundtrip(vec![(DEFECT_KEY.into(), "RopeHalfSplit".into())]);
        assert_eq!(g.defect(), "RopeHalfSplit");
        let err = g
            .expect_defect("None")
            .expect_err("the mismatch must refuse");
        // Both names must appear: the message is the whole diagnosis of a stale env var
        // OR a stale file, and it cannot say which side is wrong.
        let msg = err.to_string();
        assert!(
            msg.contains("RopeHalfSplit") && msg.contains("None"),
            "{msg}"
        );
        g.expect_defect("RopeHalfSplit")
            .expect("the declared match must pass");
    }

    /// An anchor golden with `magic`, an empty tensor section, and whatever metadata is asked
    /// for.
    ///
    /// Hand-built rather than round-tripped through [`GoldenSet::write`], which can only write the
    /// V4 magic — and the point here is an anchor reader's own precondition.
    ///
    /// Took the magic as a parameter when the fifth one landed (S1, 2026-08-31): the alternative
    /// was a second copy of these nine lines, which is what `build.rs`'s jscpd gate forbids and
    /// what would have made the qwen test a clone of the K3 one.
    fn anchor_file(magic: &[u8; 8], meta: &[(&str, &str)]) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(magic);
        put_u64(&mut buf, meta.len() as u64).expect("write");
        for (k, v) in meta {
            put_str(&mut buf, k).expect("write");
            put_str(&mut buf, v).expect("write");
        }
        // Zero float tensors, zero int tensors.
        put_u64(&mut buf, 0).expect("write");
        put_u64(&mut buf, 0).expect("write");
        buf
    }

    /// [`GoldenSet::read_anchor_for`] refuses a file with no `defect` key, where [`GoldenSet::read`]
    /// tolerates it.
    ///
    /// The V4 fallback is a dated concession to files a pre-2026-08-07 binary produced; no such K3
    /// file exists, so absence there means truncation or hand-editing, and reading it as `"None"`
    /// would let a perturbed golden satisfy [`GoldenSet::expect_defect`] — the exact fail-open that
    /// contract exists to prevent. Review found it 2026-08-11 and this is the proof it is shut.
    #[test]
    fn a_k3_golden_with_no_defect_key_is_refused() {
        let err = GoldenSet::read_anchor_for(
            Arch::KimiK3,
            &mut anchor_file(MAGIC_K3, &[("mode", "decode")]).as_slice(),
        )
        .err()
        .expect("a K3 golden with no defect key must not load");
        assert!(err.to_string().contains(DEFECT_KEY), "{err}");
        let ok = GoldenSet::read_anchor_for(
            Arch::KimiK3,
            &mut anchor_file(MAGIC_K3, &[(DEFECT_KEY, "None")]).as_slice(),
        )
        .expect("with the key it loads");
        ok.expect_defect("None").expect("and scores as None");
    }

    /// Neither reader accepts the other's file, and the message says which was expected.
    ///
    /// The two containers are byte-identical apart from eight bytes, so a consumer reaching for the
    /// wrong model's golden gets a diagnosis rather than a parse error somewhere downstream.
    #[test]
    fn the_two_magics_do_not_cross() {
        let k3 = anchor_file(MAGIC_K3, &[(DEFECT_KEY, "None")]);
        let err = GoldenSet::read(&mut k3.as_slice())
            .err()
            .expect("V4 must refuse a K3 file");
        assert!(err.to_string().contains("RIVV4GLD"), "{err}");
        let mut v4 = Vec::new();
        GoldenSet {
            meta: vec![],
            floats: vec![],
            ints: vec![],
        }
        .write(&mut v4)
        .expect("write");
        let err = GoldenSet::read_anchor_for(Arch::KimiK3, &mut v4.as_slice())
            .err()
            .expect("K3 must refuse a V4 file");
        assert!(err.to_string().contains("RIVK3GLD"), "{err}");
    }

    /// Every architecture's magic is its own, so no reader accepts another model's fixture.
    #[test]
    fn no_two_architectures_share_a_magic() {
        let magics: std::collections::HashSet<_> =
            Arch::ALL.into_iter().map(GoldenSet::magic_of).collect();
        assert_eq!(
            magics.len(),
            Arch::ALL.len(),
            "two architectures share a magic"
        );
    }

    /// The two Qwen members share one fixture format and tensor naming, so the magic is the only thing that keeps one
    /// member's gate from scoring the other's fixture.
    #[test]
    fn the_qwen_members_do_not_read_each_others_goldens() {
        for (arch, theirs) in [
            (Arch::Qwen4Moe, MAGIC_QWEN),
            (Arch::QwenFlashNext, MAGIC_QWEN4_MOE),
        ] {
            let file = anchor_file(theirs, &[(DEFECT_KEY, "None")]);
            let err = GoldenSet::read_anchor_for(arch, &mut file.as_slice())
                .err()
                .expect("a member read the other member's golden");
            assert!(err.to_string().contains("golden file: magic is"), "{err}");
        }
        let own = anchor_file(MAGIC_QWEN4_MOE, &[(DEFECT_KEY, "None")]);
        assert!(GoldenSet::read_anchor_for(Arch::Qwen4Moe, &mut own.as_slice()).is_ok());
    }

    /// The fifth magic does not cross with the other three anchor readers, and its own reader
    /// demands the `defect` key like every one of them.
    ///
    /// Landed with the refusals at S1, before track B's anchor exists, which is the point: the
    /// reader is exercised by the container's own gate rather than waiting on a driver, so
    /// the qwen magic is not a const with no reader, and the first real golden meets a reader
    /// that has already been shown to refuse the four wrong files. It also gives the Glimmer
    /// and GLM magics their first cross-check here —
    /// [`the_two_magics_do_not_cross`] only ever compared V4 against K3.
    #[test]
    fn the_qwen_magic_crosses_with_nothing_and_its_reader_demands_the_defect_key() {
        let qwen = anchor_file(MAGIC_QWEN, &[(DEFECT_KEY, "None")]);
        GoldenSet::read_anchor_for(Arch::QwenFlashNext, &mut qwen.as_slice())
            .expect("its own file must load");
        for (who, refused) in [
            (
                "RIVK3GLD",
                GoldenSet::read_anchor_for(Arch::KimiK3, &mut qwen.as_slice()),
            ),
            (
                "RIVGLGLD",
                GoldenSet::read_anchor_for(Arch::MuseGlimmer, &mut qwen.as_slice()),
            ),
            (
                "RIVGMGLD",
                GoldenSet::read_anchor_for(Arch::GlmMoeDsa, &mut qwen.as_slice()),
            ),
            ("RIVV4GLD", GoldenSet::read(&mut qwen.as_slice())),
        ] {
            let e = refused
                .err()
                .unwrap_or_else(|| panic!("{who}'s reader accepted a RIVQWGLD file"));
            assert!(e.to_string().contains(who), "{e}");
        }
        let e = GoldenSet::read_anchor_for(
            Arch::QwenFlashNext,
            &mut anchor_file(MAGIC_QWEN, &[("mode", "decode")]).as_slice(),
        )
        .err()
        .expect("a qwen golden with no defect key must not load");
        assert!(e.to_string().contains(DEFECT_KEY), "{e}");
    }

    #[test]
    fn a_legacy_file_without_the_key_is_none() {
        // Pre-flag files were emitted by a binary that could only run `Defect::None`,
        // so absence is a safe `None` -- but only for files that really lack the key.
        let g = roundtrip(vec![("model".into(), "/x".into())]);
        assert_eq!(g.defect(), "None");
        g.expect_defect("None")
            .expect("legacy files must stay loadable");
        g.expect_defect("RopeHalfSplit")
            .expect_err("a legacy file must not satisfy a perturbed expectation");
    }
}
