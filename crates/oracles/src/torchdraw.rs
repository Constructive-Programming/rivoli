//! **The anchor fixtures' deterministic parameter draws: torch's CPU generator, transliterated.**
//!
//! The Muse Glimmer anchor kit (`tests/glimmer_anchor_lib.py::init_weights`) fills every
//! parameter from `torch.Generator().manual_seed(seed).uniform_(lo, hi)` with the seed keyed by
//! the parameter's NAME — `sha256(f"{salt}/{name}")[:8]` little-endian, masked to 63 bits. That
//! makes every tensor in the fixture a pure function of its name, which is what lets a Rust
//! consumer REGENERATE the reference's weights instead of vendoring them: the draft goldens ship
//! no weight dump at all (`--dump-weights` is text-mode-only by the driver's own refusal), and
//! this module is how the drafter oracle gets the exact f32 values the reference computed from.
//!
//! Three torch behaviours are load-bearing and each is pinned by a measurement:
//!
//! * `manual_seed` truncates the 64-bit seed to its low 32 bits before the standard MT19937
//!   state expansion. The sha256-derived seeds are 63-bit, so a wrong truncation reads a
//!   different stream — caught by the bit-exactness gate below.
//! * `uniform_` maps each raw draw through its LOW 24 bits: `x = (r & 0xFF_FFFF) / 2^24`,
//!   exact in f32. Verified 2026-08-16 against the pinned venv: MT19937(12345)'s first word is
//!   0xEDFB51E2 and torch's first uniform is `0xFB51E2 / 2^24`.
//! * The affine step is a FUSED `x * (hi - lo) + lo` — a single rounding. Measured 2026-08-16
//!   on seed 5486853808060098981 (`glimmer-anchor-1/draft/encoder.fc.weight`): draws 1 and 3
//!   of the first four disagree with the separately-rounded form and agree with `mul_add`.
//!
//! None of the three is trusted from this comment: the gate in
//! `tests/glimmer_draft_oracle.rs` regenerates every tensor of the vendored
//! `glimmer-anchor-weights-{1,2}.bin` (99 draws + 8 aliases per salt, first-party bytes) and
//! requires bit-identity, so any drift in seeding, stream, masking or rounding fails there
//! before any oracle comparison is believed.
//!
//! Frozen like the rest of this crate: it changes only when the reference's draw changes, and
//! the engine must never call into it on a decode path.

use sha2::{Digest, Sha256};

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

/// sha256 of a byte string as lowercase hex, the form the anchor and tolerance pins record.
pub fn sha256_of(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// The standard MT19937 stream, as `at::mt19937` runs it on the CPU.
///
/// Deliberately NOT a `rand` dependency: the crate ecosystem's `mt19937` wrappers differ in
/// seeding entry points, and the whole value of this type is that its two dozen lines are
/// checkable line-by-line against the reference and against the vendored bytes.
struct Mt19937 {
    state: [u32; N],
    next: usize,
}

impl Mt19937 {
    /// `torch.Generator().manual_seed(seed)`: low 32 bits into word 0, then the standard
    /// Knuth-multiplier expansion.
    fn new(seed: u64) -> Self {
        let mut state = [0u32; N];
        state[0] = (seed & 0xffff_ffff) as u32;
        for j in 1..N {
            let prev = state[j - 1];
            state[j] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(j as u32);
        }
        Self { state, next: N }
    }

    fn refill(&mut self) {
        for i in 0..N {
            let y = (self.state[i] & UPPER_MASK) | (self.state[(i + 1) % N] & LOWER_MASK);
            let mag = if y & 1 == 1 { MATRIX_A } else { 0 };
            self.state[i] = self.state[(i + M) % N] ^ (y >> 1) ^ mag;
        }
        self.next = 0;
    }

    fn next_u32(&mut self) -> u32 {
        if self.next >= N {
            self.refill();
        }
        let mut y = self.state[self.next];
        self.next += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }
}

/// The seed a parameter's name (already joined to its salt, `"{salt}/{name}"`) hashes to:
/// sha256, first 8 bytes little-endian, masked to 63 bits — `_gen` in the fixture kit.
///
/// `sha2` is a dependency here because the HASH IS THE REFERENCE'S CHOICE, not this crate's: a
/// hand-rolled compression function would put a transliteration risk at the single point every
/// regenerated weight flows through, to save one pure-Rust crate. (The artifact side's "FNV,
/// not a sha256 dep" rule chose the hash; this module has no choice to make.)
pub fn seed_for(salted_name: &str) -> u64 {
    let digest = Sha256::digest(salted_name.as_bytes());
    let mut le = [0u8; 8];
    le.copy_from_slice(&digest[..8]);
    u64::from_le_bytes(le) & ((1u64 << 63) - 1)
}

/// The families the fixture kits tell apart by how the owning module APPLIES its weight (the first
/// three are `_draw_into`'s, bounds verbatim; the last three are the tiny gated-delta MoE
/// anchor's `FAMILY_BOUNDS`, `tests/qwen4_moe_anchor_tiny.py`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Family {
    /// Everything that is not a norm: projections, embeddings, heads.
    Projection,
    /// A plain `x * w` norm, filled near one.
    Norm,
    /// A `(1 + w)` norm, filled near zero — the target's centered family; the drafter has none.
    CenteredNorm,
    /// A gated-delta head's `dt_bias`, drawn as itself: `FAMILY_BOUNDS["dt_bias"]` in `tests/qwen4_moe_anchor_tiny.py`. The
    /// 1-99% span measured on the checkpoint 2026-12-15, 960 values: -8.40...2.13.
    DecayBias,
    /// A gated-delta head's `A_log`, drawn as itself, never as `log(uniform)`:
    /// `FAMILY_BOUNDS["a_log"]` in `tests/qwen4_moe_anchor_tiny.py`. The 1-99% span measured on the checkpoint
    /// 2026-12-15, 960 values: -3.08...4.40.
    DecayLogRate,
    /// An expert router's logit matrix, ten times wider than the projections so the top-k
    /// boundary is decided by the weights: `FAMILY_BOUNDS["router"]` in
    /// `tests/qwen4_moe_anchor_tiny.py`, bounds argued in the comment above that row (measured
    /// router-gap probe).
    Router,
}

impl Family {
    fn bounds(self) -> (f32, f32) {
        match self {
            Family::Projection => (-0.08, 0.08),
            Family::Norm => (0.8, 1.2),
            Family::CenteredNorm => (-0.2, 0.2),
            Family::DecayBias => (-8.4, 2.1),
            Family::DecayLogRate => (-3.1, 4.4),
            Family::Router => (-0.8, 0.8),
        }
    }
}

/// `torch.empty(n).uniform_(lo, hi, generator=seeded)`, element for element.
///
/// `x` is exact (a 24-bit integer over a power of two); the affine step is `mul_add` because
/// the reference build fuses it — see the module header's measurement.
pub fn uniform(seed: u64, n: usize, family: Family) -> Vec<f32> {
    let (lo, hi) = family.bounds();
    r24_words(seed)
        .take(n)
        .map(|r24| {
            let x = (r24 as f32) / 16_777_216.0;
            x.mul_add(hi - lo, lo)
        })
        .collect()
}

/// The low 24 bits of each word of the seed's stream: what `uniform_` maps before its float step.
/// Public for the W8A8 operator anchor's `codes_gauss` (`tests/w8a8_anchor/draws.rs`), which sums
/// twelve words per code and must not materialise the stream.
pub fn r24_words(seed: u64) -> impl Iterator<Item = u32> {
    let mut rng = Mt19937::new(seed);
    std::iter::repeat_with(move || rng.next_u32() & 0x00ff_ffff)
}

/// The first `n` words of the stream `uniform` consumes, masked to their low 24 bits and left as
/// integers: the W8A8 operator anchor builds every tensor from these by integer post-processing, so
/// nothing it regenerates passes through a float (port doc §14 O4(a), *Draws.*).
pub fn raw24(seed: u64, n: usize) -> Vec<u32> {
    r24_words(seed).take(n).collect()
}

/// One named draw: `uniform` under the seed `"{salt}/{name}"` hashes to.
pub fn draw(salt: &str, name: &str, n: usize, family: Family) -> Vec<f32> {
    uniform(seed_for(&format!("{salt}/{name}")), n, family)
}

#[cfg(test)]
mod tests {
    //! The two torch behaviours the module header states as MEASUREMENTS, gated rather than
    //! asserted in prose. Both were read off the pinned venv 2026-08-16; a number that lives
    //! only in a comment is this repo's most-repeated failure, and the bit-exactness gate in
    //! `tests/glimmer_draft_oracle.rs` catches drift in all three behaviours TOGETHER without
    //! ever saying which one moved.
    use super::{Family, Mt19937, draw, raw24, seed_for, uniform};

    #[test]
    fn the_generator_and_the_low_24_bit_map_are_torchs() {
        assert_eq!(
            Mt19937::new(12345).next_u32(),
            0xEDFB_51E2,
            "MT19937(12345)'s first word"
        );
        // torch's first uniform on that seed, in the (0, 1) mapping `uniform_` applies before
        // the affine step: exact in f32, so `assert_eq!` and not a tolerance.
        let (lo, hi) = Family::Projection.bounds();
        let want = (0x00FB_51E2 as f32 / 16_777_216.0).mul_add(hi - lo, lo);
        assert_eq!(uniform(12345, 1, Family::Projection), vec![want]);
    }

    /// `manual_seed` truncates to the LOW 32 bits, so a 63-bit seed and its low half are the
    /// same stream. Stated in the header as load-bearing; nothing else in the tree pins it,
    /// because every real seed here is already 63-bit and agrees with itself.
    #[test]
    fn the_seed_is_truncated_to_32_bits() {
        let n = 4;
        let low = uniform(12345, n, Family::Norm);
        assert_eq!(uniform((1u64 << 40) | 12345, n, Family::Norm), low);
        assert_ne!(uniform(12346, n, Family::Norm), low);
    }

    #[test]
    fn raw24_is_the_low_24_bits_of_the_stream() {
        // 0xEDFB_51E2 & 0xFF_FFFF, the word pinned above.
        assert_eq!(raw24(12345, 1), vec![0x00FB_51E2]);
    }

    /// Expected values are the PYTHON twin's (`w8a8_draws.py`, its self-test's `PIN-FROM-RUST`
    /// lines, 2026-12-15, numpy 2.5.5), not read off this module: the pin is the agreement of two
    /// independent implementations of seed keying and stream, so a mismatch here means one of the
    /// two twins is wrong, and the W8A8 anchor's regenerated tensors cannot be trusted until it is
    /// found.
    #[test]
    fn raw24_agrees_with_the_python_twin_on_the_w8a8_streams() {
        let pins: [(&str, u64, [u32; 4]); 3] = [
            (
                "x/t0",
                8_278_538_822_528_721_925,
                [12_200_599, 3_441_887, 7_650_594, 480_724],
            ),
            (
                "up.w.gauss",
                2_512_870_914_915_110_961,
                [4_692_517, 14_692_025, 609_424, 9_104_773],
            ),
            (
                "route.weight/t0",
                7_790_767_967_492_169_876,
                [13_238_755, 730_633, 11_577_140, 14_020_133],
            ),
        ];
        for (name, seed, words) in pins {
            let salted = format!("w8a8-anchor-1/{name}");
            assert_eq!(seed_for(&salted), seed, "seed of {salted}");
            assert_eq!(raw24(seed, 4), words, "r24[0..4] of {salted}");
        }
    }

    /// The tiny gated-delta MoE anchor's three new bounds rows, pinned on one real parameter name
    /// each: first four f32 bit patterns of `qwen4-moe-anchor-1/<name>`, drawn by the PYTHON twin
    /// (`qwen4_moe_anchor_tiny.draw_values(name, family, salt, (4,))`, viewed as int32), so a wrong bound or a wrong fused
    /// step here disagrees with the reference rather than with itself.
    const EXPECTED_DECAY_BIAS: [u32; 4] = [0xC0AB_1C20, 0xC0B8_555B, 0x3F35_DC76, 0xC098_FC14];
    const EXPECTED_DECAY_LOG_RATE: [u32; 4] = [0x3F3C_3AE0, 0xBF6E_34C1, 0xBFBF_A149, 0x4051_2777];
    const EXPECTED_ROUTER: [u32; 4] = [0xBF37_3FAD, 0xBE18_8E73, 0xBE37_600D, 0x3F4A_25BD];

    #[test]
    fn the_gated_delta_moe_rows_agree_with_the_python_twin() {
        let rows: [(&str, Family, [u32; 4]); 3] = [
            (
                "model.layers.0.linear_attn.dt_bias",
                Family::DecayBias,
                EXPECTED_DECAY_BIAS,
            ),
            (
                "model.layers.0.linear_attn.A_log",
                Family::DecayLogRate,
                EXPECTED_DECAY_LOG_RATE,
            ),
            (
                "model.layers.0.mlp.gate.weight",
                Family::Router,
                EXPECTED_ROUTER,
            ),
        ];
        for (name, family, want) in rows {
            let got: Vec<u32> = draw("qwen4-moe-anchor-1", name, 4, family)
                .iter()
                .map(|v| v.to_bits())
                .collect();
            assert_eq!(got, want, "{family:?} first four of {name}");
        }
    }

    /// The standard's own check value (ISO C++ [rand.predef]: the 10000th word of mt19937 at its
    /// default seed 5489), which crosses the 624-word refill fifteen times.
    #[test]
    fn the_10000th_word_of_the_default_seed_is_the_standards() {
        let mut rng = Mt19937::new(5489);
        let word = (0..10_000).map(|_| rng.next_u32()).last();
        assert_eq!(word, Some(4_123_659_995));
    }

    /// Words on both sides of the first refill (623, 624) and far past it (9999), which the four
    /// leading words above cannot see. Computed by the numerics review's independent pure-Python
    /// MT19937 and by numpy, and asserted by the Python twin's self-test as well.
    #[test]
    fn raw24_agrees_with_the_python_twin_across_the_refill() {
        let words = raw24(seed_for("w8a8-anchor-1/up.w.gauss"), 10_000);
        assert_eq!(
            [words[623], words[624], words[9999]],
            [401_194, 12_786_811, 12_019_374]
        );
    }
}
