//! The k-row speculative verify's ROW DRAWS, shared by the per-row bit-identity suites
//! (`kernel_rows_gemv.rs`, `kernel_rows_moe_f4.rs`): a deterministic stream and the four
//! adversarial token-row kinds ([`RowKind`]), device-free like the rest of `reference`'s draws.

/// The k-row counts every row-suite case runs — the k-row speculative verify's `k`. Read by
/// `kernel_coverage`'s `ROW_SUITES` census, which refuses a row whose `R` is not here or whose
/// suite never loops over it.
pub const NROWS: [usize; 3] = [2, 3, 4];

/// splitmix64: a `u64` per step, so one step fills four bf16 codes.
pub struct Mix(pub u64);

impl Mix {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        // The finalizer has one owner (`core/src/hash.rs` says why).
        rivoli_core::hash::splitmix_finalize(self.0)
    }
    /// Uniform in `[-1, 1)`.
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
}

/// The column offset of an equal-weight pair. 64 keeps both columns of a pair inside one fp8
/// 128-tile when the first sits in the tile's lower half.
pub const PAIR: usize = 64;

/// The first column of every equal-weight pair at `i_dim`: inside the lower half of a 128-tile
/// (so fp8's tile scale is shared), its partner `PAIR` columns on.
///
/// Stepped by 97 — odd, so coprime to 8, 32 and 128: successive pairs land on different
/// in-step lanes, fp4 group offsets and tile offsets instead of repeating one (a stride of 64
/// or 128 would put every spike on the same lane). The filter then keeps a tile's lower half.
pub fn pair_columns(i_dim: usize) -> Vec<usize> {
    (0..i_dim.saturating_sub(PAIR))
        .step_by(97)
        .filter(|c| c % 128 < PAIR)
        .collect()
}

/// Copy column `c` onto `c + PAIR` in every weight row, so [`RowKind::Cancelling`]'s spikes
/// meet equal weights.
pub fn pair_weights<T: Copy>(w: &mut [T], i_dim: usize) {
    let pairs = pair_columns(i_dim);
    for row in w.chunks_exact_mut(i_dim) {
        for &c in &pairs {
            row[c + PAIR] = row[c];
        }
    }
}

/// The four token-row kinds a k-row case draws, one per row, so the rows differ in sign,
/// magnitude, range and order-sensitivity at once.
#[derive(Clone, Copy, Debug)]
pub enum RowKind {
    /// Uniform in `[-1, 1)`.
    Uniform,
    /// All negative, magnitude up to `2^20`.
    NegativeLarge,
    /// `[-1, 1)` times `2^e`, `e` uniform in `-140..=40`: includes f32 subnormals.
    WideRange,
    /// Small `1e-3` noise plus `±2^30` spikes on [`pair_columns`] — on equal weights the huge
    /// products cancel exactly in exact arithmetic, so the computed sum depends on the order the
    /// small terms were absorbed in, the regime where a reordered chain shows.
    Cancelling,
}

impl RowKind {
    const ALL: [RowKind; 4] = [
        RowKind::Uniform,
        RowKind::NegativeLarge,
        RowKind::WideRange,
        RowKind::Cancelling,
    ];

    /// The `i`-th kind, cycling.
    pub fn nth(i: usize) -> Self {
        Self::ALL[i % Self::ALL.len()]
    }
}

/// One token row of `kind`.
pub fn adversarial_row(kind: RowKind, i_dim: usize, m: &mut Mix) -> Vec<f32> {
    let mut x: Vec<f32> = (0..i_dim)
        .map(|_| match kind {
            RowKind::Uniform => m.unit(),
            RowKind::NegativeLarge => -m.unit().abs() * (1u32 << 20) as f32,
            RowKind::WideRange => m.unit() * 2f32.powi((m.next() % 181) as i32 - 140),
            RowKind::Cancelling => m.unit() * 1e-3,
        })
        .collect();
    if let RowKind::Cancelling = kind {
        for c in pair_columns(i_dim) {
            let spike = m.unit() * (1u64 << 30) as f32;
            (x[c], x[c + PAIR]) = (spike, -spike);
        }
    }
    x
}

/// `nrow` (at most four) adversarial rows for one case, row `r` of kind `r + seed`, so every
/// row has its own kind and seeds permute them.
pub fn token_rows(nrow: usize, i_dim: usize, seed: u64) -> Vec<f32> {
    let mut m = Mix(seed);
    (0..nrow)
        .flat_map(|r| adversarial_row(RowKind::nth(r + seed as usize), i_dim, &mut m))
        .collect()
}

/// Every unordered pair of rows (`width` elements each, packed in `rows`) differs in at least
/// one bit — panics naming the first equal pair. A k-row kernel that leaks one row into
/// another passes a fixture whose rows agree, so a suite asserts this of its single-row
/// references before believing a comparison.
pub fn assert_rows_pairwise_distinct(rows: &[f32], width: usize, label: &str) {
    let row = |r: usize| &rows[r * width..(r + 1) * width];
    let n = rows.len() / width;
    for a in 0..n {
        for b in a + 1..n {
            assert!(
                row(a)
                    .iter()
                    .zip(row(b))
                    .any(|(x, y)| x.to_bits() != y.to_bits()),
                "{label}: rows {a} and {b} are bit-identical — the fixture cannot see a row leak"
            );
        }
    }
}
