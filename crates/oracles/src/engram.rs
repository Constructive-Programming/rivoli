//! **DeepSeek-V4.1's Engram layer** — a CPU transliteration of `inference/engram.py`'s
//! `EngramLayout`/`NgramHashState` and `inference/model.py::Engram`, and the anchor the S2
//! Engram goldens are scored against (`docs/investigations/v41-port.md` §3.2).
//!
//! The model name is deliberate, for the reason `v4oracle`'s module doc gives: a reference
//! transliteration is ABOUT one model, and generalising its name would be a lie in the other
//! direction.
//!
//! **What is reproduced exactly.** The bucket draw (one shared `seen` set, the next prime
//! above `engram_vocab_size - 1` per (n-gram size, head)), the cumulative offsets, the
//! rolling-XOR hash, the 264-byte row fetch (256 e4m3 values + 8 e8m0 scales), the dequant to
//! bf16, the fp8-block-32 activation round-trip into `wkv`, the per-hc-copy RMS product, the
//! signed-sqrt sigmoid gate and its `1e-6` clamp, and the bf16 narrowing of `wkv`'s output
//! (the reference's `fp8_gemm` writes bf16 — `torch.set_default_dtype(torch.bfloat16)`).
//!
//! **What is not.** Summation order: `fp8_gemm`'s two-level fp32 accumulator and PyTorch's
//! reduction trees are re-associations of the same sums, and pinning them would pin the
//! oracle to one kernel's tiling. The multipliers are DATA, not computed: they come from
//! `np.random.default_rng(10007·layer_id)` (PCG64 plus NumPy's bounded-integer algorithm),
//! which is vendored in [`Spec::shipped`] and pinned by the tests rather than re-derived.
//!
//! **Not the engine.** Nothing here imports `rivoli_engine` or a kernel: an oracle that shares
//! code with the implementation it judges cannot see a bug they share. The one exception is
//! `rivoli_artifact::engram::next_prime_above`, a primality utility the format reader also
//! uses; the bucket table it feeds is still pinned against §3.2's vendored primes, so a defect
//! in that shared helper reddens the oracle instead of hiding in it.

use crate::v4oracle::numerics::{
    act_quant_inplace, bf16_decode, bf16_encode, e4m3_decode, e8m0_decode,
};
use rivoli_artifact::engram::next_prime_above;

/// `model.py::fp8_block_size`: one e8m0 scale per 32 values, on both weight axes.
pub const FP8_BLOCK: usize = 32;

/// `NgramHashState.DEAD`: a position that takes no part in an n-gram (an image span). It is
/// cached in place of the compressed id, so a look-back that reaches it is blocked.
pub const DEAD: i64 = -1;

/// `Engram.clamp_value`: the floor under the gate's `sqrt`, so a zero dot still moves.
pub const CLAMP_VALUE: f32 = 1e-6;

/// Bytes one embedding row occupies at a fixed stride: `head_dim` e4m3 values then the
/// `head_dim / block` e8m0 scales. 264 at the shipped `(256, 32)` — the figure the census and
/// the row-addressed side file are built on.
pub const fn row_bytes(head_dim: usize, block: usize) -> usize {
    head_dim + head_dim / block
}

/// The reference's `ModelArgs` subset the Engram reads, plus the multipliers the vendor's RNG
/// produced. Every dimension is data so a toy spec runs the same code as the shipped one.
#[derive(Clone, Debug)]
pub struct Spec {
    /// `engram_layer_ids`, in application order.
    pub layer_ids: Vec<usize>,
    /// `engram_max_ngram_size`: positions hash their 2-gram .. this-gram.
    pub max_ngram_size: usize,
    /// `engram_n_heads`: one prime-sized bucket range per (n-gram size, head).
    pub n_heads: usize,
    /// `engram_head_dim`: e4m3 values per embedding row.
    pub head_dim: usize,
    /// `engram_vocab_size`: the first prime is drawn above `vocab_size - 1`.
    pub vocab_size: u64,
    /// One row of odd multipliers per layer, in look-back order (`2v + 1` from the reference's
    /// `np.random.default_rng(10007·layer_id)`).
    pub multipliers: Vec<Vec<u64>>,
    /// `dim`: the residual width each Engram block writes.
    pub dim: usize,
    /// `hc_mult`: residual copies; the gate runs per copy.
    pub hc_mult: usize,
    /// `norm_eps` — `1e-20` on this checkpoint, not V4's `1e-6`.
    pub norm_eps: f32,
    /// `fp8_block_size`.
    pub fp8_block: usize,
}

impl Spec {
    /// The shipped document: two layers, 24 hash columns, `dim 5120`, `hc_mult 4`.
    pub fn shipped() -> Self {
        Self {
            layer_ids: vec![1, 14],
            max_ngram_size: 4,
            n_heads: 8,
            head_dim: 256,
            vocab_size: 16_000_000,
            // §3.2's exact table. Kept here rather than re-derived: NumPy's PCG64 is not
            // available to a Rust oracle, and the reference itself vendors these four
            // constants per layer.
            multipliers: vec![
                vec![
                    474_601_728_837,
                    29_974_562_615,
                    222_707_240_591,
                    458_222_077_713,
                ],
                vec![
                    419_387_138_109,
                    319_019_304_219,
                    191_503_633_563,
                    511_681_524_431,
                ],
            ],
            dim: 5_120,
            hc_mult: 4,
            norm_eps: 1e-20,
            fp8_block: FP8_BLOCK,
        }
    }

    /// `(max_ngram_size - 1) · n_heads`: hash ids per position per layer.
    pub fn hash_cols(&self) -> usize {
        (self.max_ngram_size - 1) * self.n_heads
    }

    /// The width `wkv` reduces over: the concatenated embedding rows.
    pub fn in_dim(&self) -> usize {
        self.hash_cols() * self.head_dim
    }

    /// The width `wkv` produces: one key per hc copy plus one shared value.
    pub fn out_dim(&self) -> usize {
        self.dim * (self.hc_mult + 1)
    }

    /// The slot for a layer id — the reference's `layer_hash_index`.
    pub fn slot(&self, layer_id: usize) -> Option<usize> {
        self.layer_ids.iter().position(|&l| l == layer_id)
    }
}

/// A deliberate breakage of the transliteration. Each is a transcription slip a competent
/// implementer makes, and each is silent: it changes the text and nothing else. The defect
/// matrix in `tests/engram_oracle.rs` asserts, per variant, both halves — what it must
/// perturb and what it must leave bit-identical.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Defect {
    /// The real transliteration.
    None,
    /// The next prime above the drawn one is used as a bucket modulus — the reference's
    /// "primes are drawn in order and never reused" violated by one.
    WrongPrime,
    /// The cumulative offsets are one too large, so every id lands one row late.
    WrongOffset,
    /// The e8m0 exponent is ignored: a row is the raw e4m3 value, unscaled.
    WrongE8m0Scale,
    /// `q_weight` and `k_weight` exchanged in the gate product. **Unobservable** — the
    /// product commutes — and the matrix records that rather than pretending otherwise.
    SwappedQkGate,
    /// One gate factor dropped (`q` alone). The sibling that CAN redden, which is what makes
    /// `SwappedQkGate`'s silence a statement about the arithmetic and not about the test.
    DroppedQkFactor,
}

/// The bucket layout: `[layer][n-gram size][head]` moduli and the flat per-layer offsets.
#[derive(Clone, Debug)]
pub struct Layout {
    primes: Vec<Vec<Vec<u64>>>,
    offsets: Vec<Vec<u64>>,
}

impl Layout {
    /// The reference's `EngramLayout.from_args`: per layer, `max_ngram_size - 1` groups of
    /// `n_heads` primes drawn in order from ONE shared `seen` set, so the ranges never
    /// collide; offsets are the flat cumulative sums.
    pub fn from_spec(spec: &Spec) -> Self {
        let mut seen: Vec<u64> = Vec::new();
        let mut primes = Vec::with_capacity(spec.layer_ids.len());
        let mut offsets = Vec::with_capacity(spec.layer_ids.len());
        for _ in &spec.layer_ids {
            let mut per_ngram = Vec::with_capacity(spec.max_ngram_size - 1);
            let mut current = spec.vocab_size - 1;
            let mut flat = Vec::with_capacity(spec.hash_cols());
            for _ in 0..(spec.max_ngram_size - 1) {
                let mut heads = Vec::with_capacity(spec.n_heads);
                for _ in 0..spec.n_heads {
                    current = next_prime_above(current, &seen);
                    seen.push(current);
                    heads.push(current);
                }
                flat.extend_from_slice(&heads);
                per_ngram.push(heads);
            }
            offsets.push(cumulative(&flat));
            primes.push(per_ngram);
        }
        Self { primes, offsets }
    }

    /// One layer's moduli, `[n-gram size][head]`.
    pub fn primes(&self, layer: usize) -> &[Vec<u64>] {
        &self.primes[layer]
    }

    /// One layer's flat offsets, in `(n-gram size, head)` order.
    pub fn offsets(&self, layer: usize) -> &[u64] {
        &self.offsets[layer]
    }
}

/// One position's hash ids, `[layer][column]`; columns are `(n-gram size, head)` row-major,
/// which is the reference's `cat(hashes, dim=-1)` order.
pub type PositionHashes = Vec<Vec<u64>>;

/// `NgramHashState`: the compressed-id cache plus the hash arithmetic, carrying ids across
/// the prefill/decode split exactly as the reference does.
pub struct HashState {
    layout: Layout,
    multipliers: Vec<Vec<u64>>,
    pad_id: i64,
    cache: Vec<i64>,
    defect: Defect,
}

impl HashState {
    /// `pad_id` is the COMPRESSED id of the pad token (`token_map[engram_pad_token_id]`), not
    /// the raw id — the reference hashes compressed ids and blocked slots take the pad's.
    pub fn new(spec: &Spec, pad_id: i64, max_seq_len: usize, defect: Defect) -> Self {
        assert!(!spec.layer_ids.is_empty(), "no engram layers");
        assert_eq!(spec.multipliers.len(), spec.layer_ids.len());
        assert!(
            spec.multipliers
                .iter()
                .all(|m| m.len() == spec.max_ngram_size)
        );
        let mut layout = Layout::from_spec(spec);
        // The two hash defects are planted in the DATA, so the arithmetic under test is the
        // reference's for every variant; only the table differs.
        match defect {
            Defect::WrongPrime => {
                let p = layout.primes[0][0][0];
                layout.primes[0][0][0] = next_prime_above(p, &[]);
            }
            Defect::WrongOffset => layout.offsets[0][0] += 1,
            _ => {}
        }
        Self {
            layout,
            multipliers: spec.multipliers.clone(),
            pad_id,
            cache: vec![DEAD; max_seq_len],
            defect,
        }
    }

    /// The layout this state hashes with (the defect matrix reads the planted tables).
    pub fn layout(&self) -> &Layout {
        &self.layout
    }

    /// Cache `compressed[start_pos..]` and return one hash row per position. `live` is the
    /// reference's `token_mask`: `false` caches [`DEAD`] so no n-gram spans that position.
    pub fn hash_ids(
        &mut self,
        compressed: &[i64],
        start_pos: usize,
        live: Option<&[bool]>,
    ) -> Vec<PositionHashes> {
        assert!(
            start_pos + compressed.len() <= self.cache.len(),
            "sequence past max_seq_len"
        );
        assert!(live.is_none_or(|m| m.len() == compressed.len()));
        for (i, &id) in compressed.iter().enumerate() {
            let dead = live.is_some_and(|m| !m[i]);
            self.cache[start_pos + i] = if dead { DEAD } else { id };
        }
        (start_pos..start_pos + compressed.len())
            .map(|pos| self.one(pos))
            .collect()
    }

    /// One position: gather the `max_ngram_size` look-backs, blocking at the sequence start
    /// and at any [`DEAD`], then hash every layer.
    fn one(&self, pos: usize) -> PositionHashes {
        let shifts = self.multipliers[0].len();
        let mut tokens = Vec::with_capacity(shifts);
        let mut blocked = false;
        for shift in 0..shifts {
            let source = self.cache[pos.saturating_sub(shift)];
            blocked |= pos < shift || source == DEAD;
            tokens.push(if blocked { self.pad_id } else { source });
        }
        self.multipliers
            .iter()
            .enumerate()
            .map(|(layer, mult)| self.hash_layer(layer, mult, &tokens))
            .collect()
    }

    /// The reference's rolling XOR: the running value after look-back `i` is the hash of the
    /// `(i + 1)`-gram, reduced modulo its own prime and shifted by its offset.
    fn hash_layer(&self, layer: usize, mult: &[u64], tokens: &[i64]) -> Vec<u64> {
        let mut rolling = tokens[0] as u64 * mult[0];
        let mut row = Vec::with_capacity(
            self.layout.primes[layer].len() * self.layout.primes[layer][0].len(),
        );
        for i in 1..tokens.len() {
            rolling ^= tokens[i] as u64 * mult[i];
            let primes = &self.layout.primes[layer][i - 1];
            let base = (i - 1) * primes.len();
            for (head, &p) in primes.iter().enumerate() {
                row.push(rolling % p + self.layout.offsets[layer][base + head]);
            }
        }
        row
    }

    /// The defect this state was built with.
    pub fn defect(&self) -> Defect {
        self.defect
    }
}

/// `ParallelEngramEmbedding`'s two planes and `Engram`'s two gate weights, borrowed.
#[derive(Clone, Copy)]
pub struct EngramWeights<'a> {
    /// `[rows, head_dim]` e4m3, row-major.
    pub embed: &'a [u8],
    /// `[rows, head_dim / block]` e8m0 exponents.
    pub embed_scale: &'a [u8],
    /// `[out_dim, in_dim]` e4m3.
    pub wkv: &'a [u8],
    /// `[ceil(out_dim / block), in_dim / block]` e8m0 exponents.
    pub wkv_scale: &'a [u8],
    /// `[hc_mult, dim]` f32.
    pub q_weight: &'a [f32],
    /// `[hc_mult, dim]` f32.
    pub k_weight: &'a [f32],
}

/// `model.py::Engram`: the row gather, the `wkv` projection and the gated residual write.
pub struct EngramLayer<'a> {
    spec: &'a Spec,
    slot: usize,
    weights: EngramWeights<'a>,
    defect: Defect,
}

impl<'a> EngramLayer<'a> {
    pub fn new(spec: &'a Spec, slot: usize, weights: EngramWeights<'a>, defect: Defect) -> Self {
        assert!(slot < spec.layer_ids.len());
        assert!(spec.head_dim.is_multiple_of(spec.fp8_block));
        assert!(spec.in_dim().is_multiple_of(spec.fp8_block));
        Self {
            spec,
            slot,
            weights,
            defect,
        }
    }

    /// `x` is `[L][hc_mult][dim]`; `ids[p][slot]` is position `p`'s hash row for this layer.
    /// Returns the same shape, bf16-narrowed as the reference's `.to(x.dtype)`.
    pub fn forward(&self, x: &[f32], ids: &[PositionHashes], live: Option<&[bool]>) -> Vec<f32> {
        let stride = self.spec.dim * self.spec.hc_mult;
        assert_eq!(x.len() % stride, 0, "x is not whole hc copies");
        assert_eq!(ids.len(), x.len() / stride);
        let weight = self.gate_weight();
        let (dim, mut out) = (self.spec.dim, Vec::with_capacity(x.len()));
        for (p, h) in x.chunks_exact(stride).enumerate() {
            let act = self.gather(&ids[p][self.slot]);
            let kv = self.project(&act);
            let gates = self.gates(h, &kv, &weight);
            let (value, gated) = (&kv[stride..], live.is_none_or(|m| m[p]));
            for (c, &raw) in gates.iter().enumerate() {
                let gate = if gated { raw } else { 0.0 };
                out.extend(
                    h[c * dim..][..dim]
                        .iter()
                        .zip(value)
                        .map(|(&hv, &v)| bf16_decode(bf16_encode(hv + gate * v))),
                );
            }
        }
        out
    }

    /// `embed(hash_ids).flatten(-2)` — 24 rows of `head_dim`, each dequantized with its own
    /// e8m0 block scales — then the `Linear`'s fp8-block-32 activation round-trip, narrowed
    /// to bf16 exactly as `act_quant(inplace=True)` writes it.
    pub fn gather(&self, ids: &[u64]) -> Vec<f32> {
        let mut row = Vec::with_capacity(self.spec.in_dim());
        for &id in ids {
            row.extend(self.embed_row(id));
        }
        act_quant_inplace(&mut row, self.spec.fp8_block, true);
        for v in &mut row {
            *v = bf16_decode(bf16_encode(*v));
        }
        row
    }

    /// One 264-byte row: 8 blocks of `e4m3(value) · 2^(exponent − 127)`, then bf16.
    pub fn embed_row(&self, id: u64) -> Vec<f32> {
        let (head_dim, block) = (self.spec.head_dim, self.spec.fp8_block);
        let base = id as usize;
        let w = &self.weights.embed[base * head_dim..][..head_dim];
        let s = &self.weights.embed_scale[base * (head_dim / block)..][..head_dim / block];
        w.iter()
            .enumerate()
            .map(|(i, &code)| {
                let scale = if self.defect == Defect::WrongE8m0Scale {
                    1.0
                } else {
                    e8m0_decode(s[i / block])
                };
                bf16_decode(bf16_encode(e4m3_decode(code) * scale))
            })
            .collect()
    }

    /// `wkv(act)`: the fp8 weight dequantized per 32-wide tile on both axes, accumulated per
    /// K block and scaled at the block boundary (the reference's `fp8_gemm` shape), then
    /// bf16 — the dtype `fp8_gemm` writes.
    fn project(&self, act: &[f32]) -> Vec<f32> {
        let (block, in_dim, out_dim) =
            (self.spec.fp8_block, self.spec.in_dim(), self.spec.out_dim());
        let sc_cols = in_dim / block;
        (0..out_dim)
            .map(|o| {
                let w = &self.weights.wkv[o * in_dim..][..in_dim];
                let s = &self.weights.wkv_scale[(o / block) * sc_cols..][..sc_cols];
                let mut acc = 0.0f32;
                for (b, (a_blk, w_blk)) in act
                    .chunks_exact(block)
                    .zip(w.chunks_exact(block))
                    .enumerate()
                {
                    let part: f32 = a_blk
                        .iter()
                        .zip(w_blk)
                        .map(|(&a, &code)| a * e4m3_decode(code))
                        .sum();
                    let scale = if self.defect == Defect::WrongE8m0Scale {
                        1.0
                    } else {
                        e8m0_decode(s[b])
                    };
                    acc += part * scale;
                }
                bf16_decode(bf16_encode(acc))
            })
            .collect()
    }

    /// `q_weight · k_weight` — only ever used as a product, which is why exchanging the two
    /// factors (`SwappedQkGate`) moves nothing.
    fn gate_weight(&self) -> Vec<f32> {
        match self.defect {
            Defect::SwappedQkGate => self
                .weights
                .k_weight
                .iter()
                .zip(self.weights.q_weight)
                .map(|(&k, &q)| k * q)
                .collect(),
            Defect::DroppedQkFactor => self.weights.q_weight.to_vec(),
            _ => self
                .weights
                .q_weight
                .iter()
                .zip(self.weights.k_weight)
                .map(|(&q, &k)| q * k)
                .collect(),
        }
    }

    /// One gate value per hc copy: the normalized dot of that copy's stream against its key,
    /// through the signed sqrt sigmoid. Per (token, hc copy) over `dim`, NOT jointly.
    fn gates(&self, h: &[f32], kv: &[f32], weight: &[f32]) -> Vec<f32> {
        let (dim, hc, eps) = (self.spec.dim, self.spec.hc_mult, self.spec.norm_eps);
        // `dim ** -0.5` is a Python f64 scalar, cast to f32 by the tensor multiply.
        let inv = (1.0f64 / (dim as f64).sqrt()) as f32;
        (0..hc)
            .map(|c| {
                let hc_h = &h[c * dim..][..dim];
                let hc_k = &kv[c * dim..][..dim];
                let hc_w = &weight[c * dim..][..dim];
                let rstd =
                    (1.0 / (mean_sq(hc_h) + eps).sqrt()) * (1.0 / (mean_sq(hc_k) + eps).sqrt());
                let dot = hc_h
                    .iter()
                    .zip(hc_k)
                    .zip(hc_w)
                    .map(|((&h, &k), &w)| h * k * w)
                    .sum::<f32>()
                    * rstd
                    * inv;
                gate(dot)
            })
            .collect()
    }
}

/// The reference's gate: `sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))`. The magnitude is
/// clamped (not the dot), so a zero dot still opens the gate to `sigmoid(1e-3)` and a
/// negative one closes it by the same amount.
pub fn gate(dot: f32) -> f32 {
    let mag = dot.abs().max(CLAMP_VALUE).sqrt();
    1.0 / (1.0 + (-mag.copysign(dot)).exp())
}

/// The per-hc-copy mean of squares the two `rstd` terms divide by.
fn mean_sq(v: &[f32]) -> f32 {
    v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32
}

/// `offsets[k] = Σ sizes[..k]` — the reference's `np.cumsum([0, *sizes[:-1]])`.
fn cumulative(sizes: &[u64]) -> Vec<u64> {
    let mut out = Vec::with_capacity(sizes.len());
    let mut acc = 0;
    for &s in sizes {
        out.push(acc);
        acc += s;
    }
    out
}
