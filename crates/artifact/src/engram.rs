//! DeepSeek-V4.1's Engram n-gram hash tables: the derived layout, in pure Rust.
//!
//! Ported from the vendor's `inference/engram.py`; the census and the exact tables this
//! module reproduces are `docs/investigations/v41-port.md` §3.2. Engram is applied at the
//! START of the block on layers 1 and 14: each position hashes its 2-, 3- and 4-grams into
//! 24 columns per layer, and the columns index rows of a per-layer embedding table that
//! streams from NVMe — 188.98 GiB across the two.
//!
//! **What is computed here and what is vendored.** The bucket layout is a pure function of
//! four config scalars, so it is COMPUTED and only its outputs are pinned: 48 primes drawn in
//! order from one shared `seen` set, and 24 bucket offsets per layer. The two multiplier rows
//! are NOT computed — they come from `np.random.default_rng(10007·layer_id)`, i.e. NumPy's
//! PCG64 plus its bounded-integer algorithm, and reproducing that would mean a new dependency
//! to re-derive four constants. They are vendored from §3.2's exact table and pinned here, the
//! same way the reference asserts the compressed vocab before trusting any hash.
//!
//! The arithmetic is the reference's verbatim: `products = tokens·multipliers`, then a
//! running XOR one look-back at a time, `% prime` per (n-gram, head), `+ offset`. Because the
//! multipliers are odd and bounded, `token · multiplier` cannot overflow int64, and because
//! the primes are disjoint ranges the 24 columns never collide by construction.

/// How many layers carry an Engram block (`engram_layer_ids`).
pub const ENGRAM_LAYERS: usize = 2;

/// The shipped `engram_layer_ids`: the Engram block runs at the start of layers 1 and 14.
pub const LAYER_IDS: [u32; ENGRAM_LAYERS] = [1, 14];

/// `engram_max_ngram_size`: positions hash their 2-, 3- and 4-grams.
pub const MAX_NGRAM_SIZE: usize = 4;

/// `MAX_NGRAM_SIZE - 1` hash rows per position: one per n-gram size.
pub const NGRAM_SIZES: usize = MAX_NGRAM_SIZE - 1;

/// `engram_n_heads`: each (n-gram size, head) pair owns its own prime-sized bucket range.
pub const N_HEADS: usize = 8;

/// Hash ids produced per position per layer: `NGRAM_SIZES · N_HEADS = 24`.
pub const HASH_COLS: usize = NGRAM_SIZES * N_HEADS;

/// `engram_vocab_size`: the first prime is drawn above `ENGRAM_VOCAB_SIZE - 1`.
pub const ENGRAM_VOCAB_SIZE: u64 = 16_000_000;

/// `engram_num_embeddings`: rows per layer, the sum of that layer's 24 primes.
pub const NUM_EMBEDDINGS: [u64; ENGRAM_LAYERS] = [384_006_168, 384_016_682];

/// `engram_compressed_vocab_size`: the token map size every multiplier is derived from.
pub const COMPRESSED_VOCAB_SIZE: usize = 99_092;

/// `engram_head_dim`: width of one embedding row (fp8) before the projection.
pub const HEAD_DIM: usize = 256;

/// e8m0 scales per row: one per [`QUANT_BLOCK`](crate::v41_config::QUANT_BLOCK) values, i.e.
/// `head_dim / block` — 8 at the
/// shipped `(256, 32)`. Derived rather than written as `8`, because the row stride below is
/// the address arithmetic every Engram read is built on and a second, hand-kept copy of the
/// block size is exactly how a 32-block table gets read as 128.
pub const SCALE_BYTES: usize = HEAD_DIM / crate::v41_config::QUANT_BLOCK;

/// Bytes one embedding row occupies at its fixed stride: the [`HEAD_DIM`] e4m3 values then
/// the [`SCALE_BYTES`] e8m0 scales. 264 at the shipped `(256, 32)` — the figure the
/// converter's row-addressed side file and the engine's `pread` are both built on.
pub const ROW_BYTES: usize = HEAD_DIM + SCALE_BYTES;

/// `engram_pad_token_id`: the id blocked slots hash as (a DEAD/image span uses `pad`).
pub const PAD_TOKEN_ID: u32 = 2;

/// The two multiplier rows, copied from §3.2's table, in look-back order (the position
/// itself, then 1..3 tokens back). One per (layer, look-back), kept ODD by construction
/// (`2v + 1`) and bounded so `token_id · multiplier` cannot overflow int64.
pub const MULTIPLIERS: [[u64; MAX_NGRAM_SIZE]; ENGRAM_LAYERS] = [
    [
        474_601_728_837,
        29_974_562_615,
        222_707_240_591,
        458_222_077_713,
    ],
    [
        419_387_138_109,
        319_019_304_219,
        191_503_633_563,
        511_681_524_431,
    ],
];

/// Bucket modulus per layer, n-gram size, head — the reference's `primes` buffer.
pub type Primes = [[[u64; N_HEADS]; NGRAM_SIZES]; ENGRAM_LAYERS];

/// Bucket start per layer and hash column (the flat `Cumsum([0, sizes[:-1]])`).
pub type Offsets = [[u64; HASH_COLS]; ENGRAM_LAYERS];

/// The derived tables the engine reads: primes, per-column offsets, and (via [`MULTIPLIERS`])
/// the hash multipliers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HashLayout {
    pub primes: Primes,
    pub offsets: Offsets,
}

impl HashLayout {
    /// Derive the shipped layout exactly as `EngramLayout.from_args` does: per layer, 3
    /// n-gram sizes × 8 heads, each the next prime above the previous draw that has not been
    /// handed out to ANY earlier (layer, size, head). The two layers share one `seen` set,
    /// which is what makes the 48 bucket ranges disjoint.
    pub fn reference() -> Self {
        let mut seen: Vec<u64> = Vec::with_capacity(ENGRAM_LAYERS * HASH_COLS);
        let mut primes = [[[0u64; N_HEADS]; NGRAM_SIZES]; ENGRAM_LAYERS];
        let mut offsets = [[0u64; HASH_COLS]; ENGRAM_LAYERS];
        for (layer, (layer_primes, layer_offsets)) in
            primes.iter_mut().zip(offsets.iter_mut()).enumerate()
        {
            let mut cursor = ENGRAM_VOCAB_SIZE - 1;
            let mut offset = 0u64;
            for (size, row) in layer_primes.iter_mut().enumerate() {
                for (head, slot) in row.iter_mut().enumerate() {
                    let prime = next_prime_above(cursor, &seen);
                    seen.push(prime);
                    cursor = prime;
                    *slot = prime;
                    layer_offsets[size * N_HEADS + head] = offset;
                    offset += prime;
                }
            }
            debug_assert_eq!(offset, NUM_EMBEDDINGS[layer]);
        }
        Self { primes, offsets }
    }

    /// Total table rows on one layer, i.e. its last bucket's end.
    pub fn row_count(&self, layer: usize) -> u64 {
        self.primes[layer].iter().flatten().sum()
    }

    /// One position's 24 hash ids on one Engram layer.
    ///
    /// `tokens` is the compressed ids at (position, position-1, …, position-3); blocked
    /// slots are already replaced by [`PAD_TOKEN_ID`] by the caller, as in the reference's
    /// `where(blocked, pad_id, source)`.
    pub fn hash_position(&self, layer: usize, tokens: &[u64; MAX_NGRAM_SIZE]) -> [u64; HASH_COLS] {
        let multipliers = &MULTIPLIERS[layer];
        let mut rolling = tokens[0].wrapping_mul(multipliers[0]);
        let mut out = [0u64; HASH_COLS];
        for (lookback, (&token, &multiplier)) in tokens.iter().zip(multipliers).enumerate().skip(1)
        {
            rolling ^= token.wrapping_mul(multiplier);
            let column = (lookback - 1) * N_HEADS;
            let slots = &mut out[column..column + N_HEADS];
            for ((slot, &prime), &offset) in slots
                .iter_mut()
                .zip(&self.primes[layer][lookback - 1])
                .zip(&self.offsets[layer][column..column + N_HEADS])
            {
                *slot = rolling % prime + offset;
            }
        }
        out
    }
}

/// Primality test over the Engram prime domain (`~1.6e7`) using 6k±1 trial division.
pub fn is_prime(n: u64) -> bool {
    if n < 4 {
        return n >= 2;
    }
    if n.is_multiple_of(2) || n.is_multiple_of(3) {
        return false;
    }
    let mut d = 5;
    while d * d <= n {
        if n.is_multiple_of(d) || n.is_multiple_of(d + 2) {
            return false;
        }
        d += 6;
    }
    true
}

/// The smallest prime above `start` that is not already in `seen`.
pub fn next_prime_above(start: u64, seen: &[u64]) -> u64 {
    let mut candidate = start + 1;
    while !is_prime(candidate) || seen.contains(&candidate) {
        candidate += 1;
    }
    candidate
}

/// Build the S5 compressed token lookup map (`[vocab_size] -> compressed_id`) directly from
/// `<dir>/tokenizer.json`, reproducing `inference/engram.py::build_compressed_token_map`.
///
/// Asserts `compressed_vocab_size == COMPRESSED_VOCAB_SIZE` (99,092) — because every hash
/// multiplier in [`MULTIPLIERS`] is derived from that exact size, a mismatch would silently
/// hash into the wrong rows.
pub fn build_compressed_token_map(tokenizer_json: &std::path::Path) -> anyhow::Result<Vec<u32>> {
    use anyhow::{Context, ensure};
    use std::collections::HashMap;
    use tokenizers::normalizers::{
        Lowercase, NFD, NFKC, NormalizerWrapper, Replace, Sequence, Strip, StripAccents,
    };
    use tokenizers::{NormalizedString, Normalizer, Tokenizer};

    let tok = Tokenizer::from_file(tokenizer_json)
        .map_err(|e| anyhow::anyhow!("load {}: {e}", tokenizer_json.display()))?;
    let vocab_size = tok.get_vocab_size(true);
    let sentinel = "\u{e000}";
    let norm = Sequence::new(vec![
        NormalizerWrapper::NFKC(NFKC),
        NormalizerWrapper::NFD(NFD),
        NormalizerWrapper::StripAccents(StripAccents),
        NormalizerWrapper::Lowercase(Lowercase),
        NormalizerWrapper::Replace(
            Replace::new(
                tokenizers::normalizers::replace::ReplacePattern::Regex(r"[ \t\r\n]+".into()),
                " ",
            )
            .map_err(|e| anyhow::anyhow!("regex: {e}"))?,
        ),
        NormalizerWrapper::Replace(
            Replace::new(
                tokenizers::normalizers::replace::ReplacePattern::Regex(r"^ $".into()),
                sentinel,
            )
            .map_err(|e| anyhow::anyhow!("regex: {e}"))?,
        ),
        NormalizerWrapper::StripNormalizer(Strip::new(true, true)),
        NormalizerWrapper::Replace(
            Replace::new(sentinel, " ").map_err(|e| anyhow::anyhow!("replace: {e}"))?,
        ),
    ]);
    let mut key_to_new: HashMap<String, u32> = HashMap::with_capacity(COMPRESSED_VOCAB_SIZE);
    let mut lookup = Vec::with_capacity(vocab_size);
    for id in 0..vocab_size {
        let text = tok
            .decode(&[id as u32], false)
            .map_err(|e| anyhow::anyhow!("decode id {id}: {e}"))?;
        let key = if text.contains('\u{fffd}') {
            tok.id_to_token(id as u32)
                .with_context(|| format!("missing token string for id {id}"))?
        } else {
            let mut ns = NormalizedString::from(text.as_str());
            norm.normalize(&mut ns)
                .map_err(|e| anyhow::anyhow!("normalize id {id}: {e}"))?;
            let s = ns.get();
            if s.is_empty() { text } else { s.to_owned() }
        };
        let next_id = key_to_new.len() as u32;
        let cid = *key_to_new.entry(key).or_insert(next_id);
        lookup.push(cid);
    }
    ensure!(
        key_to_new.len() == COMPRESSED_VOCAB_SIZE,
        "compressed Engram vocab size is {}, expected {COMPRESSED_VOCAB_SIZE}",
        key_to_new.len()
    );
    Ok(lookup)
}

mod rows;
pub use rows::EngramRows;

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

    use super::*;
    use crate::format::fixtures::{tmpdir, write_open};
    use crate::format::{Dtype, SafeWriter, TensorData};

    /// §3.2's table, transcribed independently of [`HashLayout::reference`] — the check that
    /// the generator reproduces the vendor's draws rather than merely summing to the right
    /// totals (many wrong prime sets could sum to the same row count).
    const VENDORED_PRIMES: Primes = [
        [
            [
                16_000_057, 16_000_079, 16_000_081, 16_000_097, 16_000_121, 16_000_129, 16_000_133,
                16_000_183,
            ],
            [
                16_000_189, 16_000_207, 16_000_211, 16_000_253, 16_000_277, 16_000_289, 16_000_307,
                16_000_321,
            ],
            [
                16_000_339, 16_000_381, 16_000_393, 16_000_399, 16_000_403, 16_000_409, 16_000_447,
                16_000_463,
            ],
        ],
        [
            [
                16_000_477, 16_000_487, 16_000_499, 16_000_507, 16_000_511, 16_000_573, 16_000_609,
                16_000_627,
            ],
            [
                16_000_667, 16_000_669, 16_000_693, 16_000_697, 16_000_711, 16_000_729, 16_000_759,
                16_000_769,
            ],
            [
                16_000_781, 16_000_799, 16_000_813, 16_000_819, 16_000_841, 16_000_877, 16_000_879,
                16_000_889,
            ],
        ],
    ];

    /// The claim the whole model's row addressing rests on: the primes are the vendor's, and
    /// their sums ARE the two `engram_num_embeddings`. A generator that drifted by one prime
    /// would still make a self-consistent layout — and read the wrong rows forever.
    #[test]
    fn primes_and_row_counts_match_the_checkpoint() {
        let layout = HashLayout::reference();
        assert_eq!(layout.primes, VENDORED_PRIMES);
        assert_eq!(
            [layout.row_count(0), layout.row_count(1)],
            NUM_EMBEDDINGS,
            "per-layer prime sums must equal engram_num_embeddings exactly"
        );
        // Every drawn value is prime and above the vocabulary, and the 48 are distinct.
        let mut flat: Vec<u64> = layout.primes.iter().flatten().flatten().copied().collect();
        assert_eq!(flat.len(), ENGRAM_LAYERS * HASH_COLS);
        assert!(
            flat.iter()
                .all(|&p| p > ENGRAM_VOCAB_SIZE - 1 && is_prime(p))
        );
        flat.sort_unstable();
        let before = flat.len();
        flat.dedup();
        assert_eq!(flat.len(), before, "the 48 bucket primes must be distinct");
    }

    /// Offsets are the reference's `cumsum([0, sizes[:-1]])`: strictly increasing by the
    /// previous prime, starting at 0, with the last end equal to the row count. Asserted as a
    /// recurrence rather than as 48 literals because THAT is the property the gather uses.
    #[test]
    fn offsets_are_disjoint_bucket_starts() {
        let layout = HashLayout::reference();
        for (layer, (layer_primes, offsets)) in
            layout.primes.iter().zip(layout.offsets.iter()).enumerate()
        {
            let primes: Vec<u64> = layer_primes.iter().flatten().copied().collect();
            assert_eq!(offsets[0], 0);
            for (column, pair) in offsets.windows(2).enumerate() {
                assert_eq!(
                    pair[1],
                    pair[0] + primes[column],
                    "layer {layer} column {column}"
                );
            }
            assert_eq!(
                offsets[HASH_COLS - 1] + primes[HASH_COLS - 1],
                NUM_EMBEDDINGS[layer]
            );
        }
    }

    /// The vendored multiplier rows against §3.2: odd (as `2v+1` must be) and below the bound
    /// that keeps `token · multiplier` inside int64, which is the property the rolling XOR
    /// silently assumes.
    #[test]
    fn multipliers_match_the_reference_table() {
        assert_eq!(
            MULTIPLIERS,
            [
                [
                    474_601_728_837,
                    29_974_562_615,
                    222_707_240_591,
                    458_222_077_713
                ],
                [
                    419_387_138_109,
                    319_019_304_219,
                    191_503_633_563,
                    511_681_524_431
                ]
            ]
        );
        let bound = i64::MAX as u64 / ENGRAM_VOCAB_SIZE;
        for m in MULTIPLIERS.iter().flatten() {
            assert_eq!(m % 2, 1, "{m} must be odd");
            assert!(*m <= bound, "{m} exceeds the int64 overflow bound {bound}");
        }
    }

    /// The rolling XOR, checked against an independent restatement of the reference's
    /// `products`/`rolling` recurrence — including the offset add, which a `%` alone would
    /// silently omit.
    #[test]
    fn hash_position_is_the_reference_rolling_xor() {
        let layout = HashLayout::reference();
        let tokens = [3u64, 5, 7, 11];
        let got = layout.hash_position(0, &tokens);
        let m = &MULTIPLIERS[0];
        let mut rolling = tokens[0].wrapping_mul(m[0]);
        for (lookback, (&token, &multiplier)) in tokens.iter().zip(m).enumerate().skip(1) {
            rolling ^= token.wrapping_mul(multiplier);
            let column = (lookback - 1) * N_HEADS;
            let wants = layout.primes[0][lookback - 1]
                .iter()
                .zip(&layout.offsets[0][column..column + N_HEADS])
                .map(|(&prime, &offset)| rolling % prime + offset);
            for (actual, want) in got[column..column + N_HEADS].iter().zip(wants) {
                assert_eq!(*actual, want, "column {column}");
            }
        }
        // The zero-token row lands on the bucket starts, the layout's own boundary case.
        assert_eq!(
            layout.hash_position(0, &[0; MAX_NGRAM_SIZE]),
            layout.offsets[0]
        );
    }

    /// Three rows, the scales written BEFORE the weights (as the snapshot's shards place them)
    /// and every byte distinct per row: a row read must be that row's values then that row's
    /// scales, and an id past the table is refused rather than read.
    #[test]
    fn a_row_is_its_values_then_its_scales() {
        let dir = tmpdir("engram_rows");
        let rows = 3usize;
        let weight: Vec<u8> = (0..rows * HEAD_DIM).map(|k| (k % 251) as u8).collect();
        let scale: Vec<u8> = (0..rows * SCALE_BYTES).map(|k| 200 + k as u8).collect();
        let mut w = SafeWriter::new();
        w.add(
            "layers.1.engram.embed.scale",
            Dtype::F8E8M0,
            TensorData::new(vec![rows, SCALE_BYTES], scale.clone()),
        );
        w.add(
            "layers.1.engram.embed.weight",
            Dtype::F8E4M3,
            TensorData::new(vec![rows, HEAD_DIM], weight.clone()),
        );
        let st = write_open(&w, &format!("{dir}/m.safetensors"));
        let table = rows::EngramRows::open(&st, 1, rows as u64).unwrap();
        let mut row = [0u8; ROW_BYTES];
        for id in 0..rows {
            table.read_row(id as u64, &mut row).unwrap();
            assert_eq!(
                row[..HEAD_DIM],
                weight[id * HEAD_DIM..][..HEAD_DIM],
                "row {id}"
            );
            assert_eq!(
                row[HEAD_DIM..],
                scale[id * SCALE_BYTES..][..SCALE_BYTES],
                "row {id}"
            );
        }
        assert!(table.read_row(rows as u64, &mut row).is_err());
        assert!(
            rows::EngramRows::open(&st, 1, rows as u64 + 1).is_err(),
            "row count is checked"
        );
    }
}
