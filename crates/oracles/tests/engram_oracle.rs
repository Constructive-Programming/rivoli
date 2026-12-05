//! The Engram oracle's gates: the shipped bucket table, the hash arithmetic, the 264-byte row
//! dequant, the gate's closed form, and the defect matrix.
//!
//! Every test is deterministic and deviceless. The defect matrix asserts BOTH halves for each
//! plant — the outputs it must move and the ones it must leave bit-identical — because a
//! breakage that moves everything is evidence of nothing. One row (`SwappedQkGate`) is
//! declared SILENT by construction and the test says why: `q_weight · k_weight` commutes, so
//! the sibling that can fire is `DroppedQkFactor`, and the pair is what makes the silence a
//! statement about the arithmetic rather than about the test.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use rivoli_oracles::engram::{
    CLAMP_VALUE, DEAD, Defect, EngramLayer, EngramWeights, FP8_BLOCK, HashState, Layout, Spec,
    gate, row_bytes,
};
use rivoli_oracles::v4oracle::numerics::{bf16_decode, bf16_encode};

/// Two engram layers, four hash columns, `dim 8`, two hc copies — small enough to hand-check.
fn toy() -> Spec {
    Spec {
        layer_ids: vec![1, 14],
        max_ngram_size: 3,
        n_heads: 2,
        head_dim: 32,
        vocab_size: 1_000,
        multipliers: vec![vec![3, 5, 7], vec![11, 13, 17]],
        dim: 8,
        hc_mult: 2,
        norm_eps: 1e-20,
        fp8_block: FP8_BLOCK,
    }
}

/// One layer, `hc_mult 1`, `dim 4`, one head: the gate's closed form is hand-computable.
fn gate_spec() -> Spec {
    Spec {
        layer_ids: vec![1],
        max_ngram_size: 2,
        n_heads: 1,
        head_dim: 32,
        vocab_size: 100,
        multipliers: vec![vec![3, 5]],
        dim: 4,
        hc_mult: 1,
        ..toy()
    }
}

/// The row count a layer's table must hold: the sum of its 24 primes, which at single rank is
/// exactly `engram_num_embeddings`.
fn layout_rows(layout: &Layout, layer: usize) -> usize {
    layout.primes(layer).iter().flatten().sum::<u64>() as usize
}

/// A toy layer's planes and gate factors, owned so a test can vary one field at a time.
struct ToyWeights {
    embed: Vec<u8>,
    scale: Vec<u8>,
    wkv: Vec<u8>,
    wkv_scale: Vec<u8>,
    q: Vec<f32>,
    k: Vec<f32>,
}

impl ToyWeights {
    /// Every e4m3 code `1.0`, every e8m0 exponent `1.0`, every gate factor `1.0`.
    fn ones(spec: &Spec) -> Self {
        let rows = layout_rows(&Layout::from_spec(spec), 0);
        let (in_dim, out_dim) = (spec.in_dim(), spec.out_dim());
        Self {
            embed: vec![ONE; rows * spec.head_dim],
            scale: vec![E8M0_ONE; rows],
            wkv: vec![ONE; out_dim * in_dim],
            wkv_scale: vec![E8M0_ONE; out_dim.div_ceil(FP8_BLOCK) * (in_dim / FP8_BLOCK)],
            q: vec![1.0; spec.hc_mult * spec.dim],
            k: vec![1.0; spec.hc_mult * spec.dim],
        }
    }

    /// The borrowed view `EngramLayer` takes.
    fn view(&self) -> EngramWeights<'_> {
        EngramWeights {
            embed: &self.embed,
            embed_scale: &self.scale,
            wkv: &self.wkv,
            wkv_scale: &self.wkv_scale,
            q_weight: &self.q,
            k_weight: &self.k,
        }
    }

    /// A layer at slot 0 over these weights.
    fn layer<'a>(&'a self, spec: &'a Spec, defect: Defect) -> EngramLayer<'a> {
        EngramLayer::new(spec, 0, self.view(), defect)
    }
}

/// One bf16 ulp, relative: the reference narrows the Engram output with `.to(x.dtype)`, so no
/// closed form can be held closer than its 8 mantissa bits.
const BF16_ULP: f64 = 1.0 / 256.0;

/// e4m3 codes for `1.0` and for `0.0625` (`2^-4`), and the e8m0 exponents for `1.0`/`0.5`.
const ONE: u8 = 0x38;
const SIXTEENTH: u8 = 0x18;
const E8M0_ONE: u8 = 127;
const E8M0_HALF: u8 = 126;

/// §3.2's 48 primes in draw order, `[layer][(n-gram size, head)]` flattened. The sums ARE the
/// two row counts, so a prime drawn out of order, skipped or reused reddens here.
const SHIPPED_PRIMES: [[u64; 24]; 2] = [
    [
        16_000_057, 16_000_079, 16_000_081, 16_000_097, 16_000_121, 16_000_129, 16_000_133,
        16_000_183, 16_000_189, 16_000_207, 16_000_211, 16_000_253, 16_000_277, 16_000_289,
        16_000_307, 16_000_321, 16_000_339, 16_000_381, 16_000_393, 16_000_399, 16_000_403,
        16_000_409, 16_000_447, 16_000_463,
    ],
    [
        16_000_477, 16_000_487, 16_000_499, 16_000_507, 16_000_511, 16_000_573, 16_000_609,
        16_000_627, 16_000_667, 16_000_669, 16_000_693, 16_000_697, 16_000_711, 16_000_729,
        16_000_759, 16_000_769, 16_000_781, 16_000_799, 16_000_813, 16_000_819, 16_000_841,
        16_000_877, 16_000_879, 16_000_889,
    ],
];

/// The flat cumulative offsets §3.2 derives from those primes, one row per layer.
const SHIPPED_OFFSETS: [[u64; 24]; 2] = [
    [
        0,
        16_000_057,
        32_000_136,
        48_000_217,
        64_000_314,
        80_000_435,
        96_000_564,
        112_000_697,
        128_000_880,
        144_001_069,
        160_001_276,
        176_001_487,
        192_001_740,
        208_002_017,
        224_002_306,
        240_002_613,
        256_002_934,
        272_003_273,
        288_003_654,
        304_004_047,
        320_004_446,
        336_004_849,
        352_005_258,
        368_005_705,
    ],
    [
        0,
        16_000_477,
        32_000_964,
        48_001_463,
        64_001_970,
        80_002_481,
        96_003_054,
        112_003_663,
        128_004_290,
        144_004_957,
        160_005_626,
        176_006_319,
        192_007_016,
        208_007_727,
        224_008_456,
        240_009_215,
        256_009_984,
        272_010_765,
        288_011_564,
        304_012_377,
        320_013_196,
        336_014_037,
        352_014_914,
        368_015_793,
    ],
];

/// The shipped 48 primes and 24 offsets per layer, against §3.2/§2.3. The sums ARE the two
/// row counts, so a prime drawn out of order, skipped or reused reddens here.
#[test]
fn the_shipped_bucket_layout_is_the_reference_table() {
    let layout = Layout::from_spec(&Spec::shipped());
    let mut p0: Vec<u64> = layout.primes(0).iter().flatten().copied().collect();
    let p1: Vec<u64> = layout.primes(1).iter().flatten().copied().collect();
    assert_eq!(p0, SHIPPED_PRIMES[0]);
    assert_eq!(p1, SHIPPED_PRIMES[1]);
    assert_eq!(layout.offsets(0), &SHIPPED_OFFSETS[0]);
    assert_eq!(layout.offsets(1), &SHIPPED_OFFSETS[1]);
    // The two row counts §2.3 derives from the bucket sums.
    assert_eq!(p0.iter().sum::<u64>(), 384_006_168);
    assert_eq!(p1.iter().sum::<u64>(), 384_016_682);
    // "Drawn in order and never reused": one shared `seen` set across both layers.
    p0.extend(p1);
    p0.sort_unstable();
    p0.dedup();
    assert_eq!(p0.len(), 48);
}

/// The rolling XOR, re-derived from the reference's expression at the call site rather than
/// copied from `hash_layer`: the position itself, then one look-back at a time, each n-gram
/// size reduced modulo its own prime and shifted by its offset.
#[test]
fn hash_ids_follow_the_reference_formula() {
    let spec = toy();
    let pad = 7;
    let mut state = HashState::new(&spec, pad, 8, Defect::None);
    let ids = state.hash_ids(&[40_000, 50_000], 0, None);
    let layout = state.layout();
    for (layer, m) in spec.multipliers.iter().enumerate() {
        // Position 1 of a 2-token sequence: its own token, one real look-back, then the pad
        // (a 2-gram cannot reach past the sequence start, so shift 2 is blocked).
        let ngram2 = (50_000u64 * m[0]) ^ (40_000u64 * m[1]);
        let ngram3 = ngram2 ^ (pad as u64 * m[2]);
        for (head, primes) in layout.primes(layer)[0].iter().enumerate() {
            let expected = ngram2 % primes + layout.offsets(layer)[head];
            assert_eq!(ids[1][layer][head], expected, "layer {layer} head {head}");
        }
        for (head, primes) in layout.primes(layer)[1].iter().enumerate() {
            let expected = ngram3 % primes + layout.offsets(layer)[2 + head];
            assert_eq!(
                ids[1][layer][2 + head],
                expected,
                "layer {layer} head {head}"
            );
        }
        // Position 0's look-backs are blocked at the sequence start, so every n-gram size
        // hashes the pad beyond its own token.
        let start2 = (40_000u64 * m[0]) ^ (pad as u64 * m[1]);
        assert_eq!(
            ids[0][layer][0],
            start2 % layout.primes(layer)[0][0] + layout.offsets(layer)[0]
        );
    }
}

/// A DEAD position (an image span) blocks every n-gram that reaches it, and nothing else.
#[test]
fn a_dead_position_blocks_only_the_ngrams_that_span_it() {
    let spec = toy();
    let pad = 7u64;
    let mut state = HashState::new(&spec, pad as i64, 8, Defect::None);
    let live = [true, false, true];
    let ids = state.hash_ids(&[40_000, 50_000, 60_000], 0, Some(&live));
    let m = &spec.multipliers[0];
    let layout = state.layout();
    // Position 1 is dead: all three of its slots take the pad.
    let dead = (pad * m[0]) ^ (pad * m[1]);
    assert_eq!(
        ids[1][0][0],
        dead % layout.primes(0)[0][0] + layout.offsets(0)[0]
    );
    // Position 2's look-back 1 reaches the dead slot, so the 2-gram is blocked but its own
    // token still hashes.
    let blocked = (60_000u64 * m[0]) ^ (pad * m[1]);
    assert_eq!(
        ids[2][0][0],
        blocked % layout.primes(0)[0][0] + layout.offsets(0)[0]
    );
    // Position 0 is untouched by a later dead position.
    let first = (40_000u64 * m[0]) ^ (pad * m[1]);
    assert_eq!(
        ids[0][0][0],
        first % layout.primes(0)[0][0] + layout.offsets(0)[0]
    );
}

/// The cache carries the look-backs across the prefill/decode split: a 2-token prefill then a
/// 1-token decode must equal one 3-token prefill, at both layers.
#[test]
fn a_split_prefill_and_decode_hash_like_one_prefill() {
    let spec = toy();
    let mut whole = HashState::new(&spec, 7, 8, Defect::None);
    let expected = whole.hash_ids(&[40_000, 50_000, 60_000], 0, None);
    let mut split = HashState::new(&spec, 7, 8, Defect::None);
    let mut got = split.hash_ids(&[40_000, 50_000], 0, None);
    got.extend(split.hash_ids(&[60_000], 2, None));
    assert_eq!(got, expected);
}

/// The 264-byte row: 8 blocks of 32 e4m3 values, each with its own e8m0 exponent, dequantized
/// in f32 and narrowed to bf16.
#[test]
fn an_embed_row_dequantizes_through_its_eight_block_scales() {
    assert_eq!(row_bytes(256, FP8_BLOCK), 264);
    let spec = toy();
    let mut weights = ToyWeights::ones(&spec);
    // Row 5's one block carries exponent 126, i.e. 2^-1.
    weights.scale[5] = E8M0_HALF;
    let act = weights.layer(&spec, Defect::None).gather(&[0, 0, 0, 5]);
    assert_eq!(act.len(), spec.in_dim());
    assert!(act[..3 * spec.head_dim].iter().all(|&v| v == 1.0));
    assert!(act[3 * spec.head_dim..].iter().all(|&v| v == 0.5));
}

/// The gate's closed form on a fixture where every intermediate is exact: `h = 1`,
/// `key = 2`, `weight = 1`, `dim = 4` gives `dot = Σ(2) · (1/2) · (1/2) = 2` and
/// `out = h + sigmoid(√2) · value`.
///
/// The expected value is computed in f64 (the reference's `dim ** -0.5` is a Python float).
/// The tolerance is ONE bf16 ulp, not a picked number: the reference narrows the output with
/// `.to(x.dtype)` and bf16 carries 8 mantissa bits, so `2^-8` relative is the narrowest bound
/// any closed form can be held to. The gate's own f32 error is ~2^-21 and is dominated by it.
#[test]
fn the_gate_is_the_signed_sqrt_sigmoid_of_the_normalized_dot() {
    let spec = gate_spec();
    let (h, out, value) = run_gate(&spec, SIXTEENTH, 1.0);
    let gate = 1.0 / (1.0 + (-(2.0f64).sqrt()).exp());
    let expected = h + gate * value;
    assert!(
        (out - expected).abs() <= expected.abs() * BF16_ULP,
        "out {out} vs {expected}"
    );
    // The negative dot: same magnitude, the gate closes instead of opening.
    let (h, out, value) = run_gate(&spec, SIXTEENTH | 0x80, 1.0);
    let gate = 1.0 / (1.0 + (-(-(2.0f64).sqrt())).exp());
    let expected = h + gate * value;
    assert!((out - expected).abs() <= expected.abs() * BF16_ULP);
    // A zero key zeroes the dot, so the clamp (not the sign) decides: gate = sigmoid(1e-3).
    let (h, out, value) = run_gate(&spec, 0x00, 1.0);
    let gate = 1.0 / (1.0 + (-f64::from(CLAMP_VALUE).sqrt()).exp());
    let expected = h + gate * value;
    assert!((out - expected).abs() <= expected.abs() * BF16_ULP);
}

/// `norm_eps` is 1e-20, not V4's 1e-6, and the gate can see the difference: with `h ≈ 1e-10`
/// the mean square sits between the two, so the V4 constant would move the gate from ~0.84 to
/// ~0.50.
#[test]
fn the_gate_uses_v41s_one_minus_twenty_epsilon() {
    let spec = gate_spec();
    let h = bf16_decode(bf16_encode(1e-10));
    let hf = f64::from(h);
    let (_, out, value) = run_gate(&spec, SIXTEENTH, h);
    let expected = |eps: f64| {
        let rstd = 1.0 / (hf * hf + eps).sqrt() * 1.0 / (4.0 + eps).sqrt();
        let dot = 4.0 * hf * 1.0 * 2.0 * rstd * 0.5;
        let g = 1.0 / (1.0 + (-dot.abs().max(1e-6).sqrt().copysign(dot)).exp());
        hf + g * value
    };
    assert!((out - expected(1e-20)).abs() <= out.abs() * BF16_ULP);
    // Negative control: the V4 constant is far outside the tolerance, so the test is not
    // passing on a coincidence.
    assert!((out - expected(1e-6)).abs() > 0.1);
}

/// `run_gate`: `hc_mult 1`, `dim 4`, all activations 1.0, so `kv` is the wkv row's sum. Key
/// rows carry `key_code` — `0x18` is `2^-4`, so the row sums to `32 · 2^-4 = 2.0` — and value
/// rows carry `1.0`, summing to `32.0`.
fn run_gate(spec: &Spec, key_code: u8, h: f32) -> (f64, f64, f64) {
    let mut weights = ToyWeights::ones(spec);
    let in_dim = spec.in_dim();
    for (o, row) in weights.wkv.chunks_exact_mut(in_dim).enumerate() {
        row.fill(if o < spec.dim { key_code } else { ONE });
    }
    let layer = weights.layer(spec, Defect::None);
    let x = vec![h; spec.hc_mult * spec.dim];
    let ids = vec![vec![vec![0u64; spec.hash_cols()]]];
    let out = layer.forward(&x, &ids, None);
    let value = 32.0;
    (f64::from(h), f64::from(out[0]), value)
}

/// The two hash plants. Each changes exactly its own column: a wrong modulus moves one id,
/// an off-by-one offset moves one id by one, and every other column stays bit-identical.
#[test]
fn the_hash_defects_redden_exactly_their_own_column() {
    let spec = toy();
    let tokens = [40_000, 50_000];
    let mut clean = HashState::new(&spec, 7, 8, Defect::None);
    let planted = HashState::new(&spec, 7, 8, Defect::WrongPrime);
    // The plant reuses the NEXT prime, which is head 1's — the "skipped prime" §3.2 names.
    assert_eq!(
        planted.layout().primes(0)[0][0],
        clean.layout().primes(0)[0][1]
    );
    let base = clean.hash_ids(&tokens, 0, None);
    let prime = HashState::new(&spec, 7, 8, Defect::WrongPrime).hash_ids(&tokens, 0, None);
    let offset = HashState::new(&spec, 7, 8, Defect::WrongOffset).hash_ids(&tokens, 0, None);
    for p in 0..tokens.len() {
        assert_ne!(
            prime[p][0][0], base[p][0][0],
            "wrong-prime must move column 0"
        );
        assert_eq!(offset[p][0][0], base[p][0][0] + 1);
        for layer in 0..spec.layer_ids.len() {
            for col in 1..spec.hash_cols() {
                assert_eq!(prime[p][layer][col], base[p][layer][col]);
                assert_eq!(offset[p][layer][col], base[p][layer][col]);
            }
        }
    }
}

/// Ignoring the e8m0 exponent changes only the rows whose exponent is not 1.0.
#[test]
fn ignoring_the_e8m0_scale_reddens_only_the_scaled_rows() {
    let spec = toy();
    let mut weights = ToyWeights::ones(&spec);
    weights.scale[5] = E8M0_HALF;
    let good = weights.layer(&spec, Defect::None).gather(&[0, 0, 0, 5]);
    let bad = weights
        .layer(&spec, Defect::WrongE8m0Scale)
        .gather(&[0, 0, 0, 5]);
    assert_eq!(good[..3 * spec.head_dim], bad[..3 * spec.head_dim]);
    assert!(good[3 * spec.head_dim..].iter().all(|&v| v == 0.5));
    assert!(bad[3 * spec.head_dim..].iter().all(|&v| v == 1.0));
}

/// The gate-weight pair: exchanging the two factors is a no-op (the product commutes), while
/// dropping one of them is not. The first half is the matrix's SILENT row, stated as such.
#[test]
fn swapping_the_gate_factors_is_silent_and_dropping_one_is_not() {
    let spec = gate_spec();
    let mut weights = ToyWeights::ones(&spec);
    weights.wkv.fill(SIXTEENTH);
    // q != k, so a swap would matter if the expression were not a product.
    weights.q.fill(2.0);
    weights.k.fill(3.0);
    let x = vec![1.0f32; spec.hc_mult * spec.dim];
    let ids = vec![vec![vec![0u64; spec.hash_cols()]]];
    let run = |d| weights.layer(&spec, d).forward(&x, &ids, None);
    assert_eq!(run(Defect::None), run(Defect::SwappedQkGate));
    assert_ne!(run(Defect::None), run(Defect::DroppedQkFactor));
}

/// `token_mask` false zeroes the gate, so the residual passes through untouched (bf16-exact
/// input in, the same value out).
#[test]
fn a_dead_token_passes_the_residual_through() {
    let spec = gate_spec();
    let weights = ToyWeights::ones(&spec);
    let layer = weights.layer(&spec, Defect::None);
    let x: Vec<f32> = (0..spec.dim)
        .map(|i| bf16_decode(bf16_encode(i as f32 * 0.25)))
        .collect();
    let ids = vec![vec![vec![0u64; spec.hash_cols()]]];
    assert_eq!(layer.forward(&x, &ids, Some(&[false])), x);
    assert_ne!(layer.forward(&x, &ids, Some(&[true])), x);
}

/// The public gate function itself, against values computed independently: positive dots open
/// it, negative ones close it by the same amount, and the clamp keeps a zero dot off the
/// exactly-0.5 midpoint.
#[test]
fn the_gate_function_is_symmetric_about_the_clamp() {
    // sigmoid(sqrt 2) = 0.8044296825…, computed outside this crate.
    assert!((gate(2.0) - 0.804_429_7).abs() < 1e-6);
    assert!((gate(-2.0) - (1.0 - gate(2.0))).abs() < 1e-7);
    // sigmoid(1e-3) = 0.50024999997…
    assert!((gate(0.0) - 0.500_25).abs() < 1e-6);
    assert_eq!(DEAD, -1);
}
