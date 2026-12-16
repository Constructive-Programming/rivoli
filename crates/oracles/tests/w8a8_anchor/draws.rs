//! **The W8A8 operator anchor's inputs, regenerated: the Rust twin of `w8a8_draws.py`'s integer
//! post-processing** over [`torchdraw::raw24`], the stream twin already pinned against the Python
//! one across the 624-word refill (`torchdraw.rs`, `raw24_agrees_with_the_python_twin_*`).
//!
//! Nothing here passes through a float: every tensor is a bit pattern built by integer arithmetic
//! from 24-bit words, as the Python module's docstring specifies (THE STREAM and the per-kind
//! rules), so equality is by sha256 of the little-endian bytes the Python manifest hashed. The
//! constructed adversarial rows (ties, division hits, exact-rational cancellation) are NOT
//! regenerated: the golden vendors them as records and stamps their sha256, which
//! `fixture.rs`'s `the_constructed_rows_are_the_rows_every_golden_stamps` re-hashes.

use rivoli_oracles::tileq::{AS_WRITTEN, Bf16};
use rivoli_oracles::torchdraw::{r24_words, raw24, seed_for};

pub const HIDDEN: usize = 2048;
pub const INTER: usize = 512;
pub const TOPK: usize = 8;
pub const EXPERTS: usize = 16;
/// The quantiser's tile and the weights' scale block, one width in the source.
pub const BLOCK: usize = AS_WRITTEN.tile.0;
pub const SALTS: [&str; 2] = ["w8a8-anchor-1", "w8a8-anchor-2"];
/// Activation exponents `[2^-8, 2^5)`, the Python `ACT_EXP`.
pub const ACT_EXP: (i32, i32) = (-8, 4);
/// The weight-scale exponent range, MEASURED 2026-12-16 over the checkpoint's 1,966,080
/// routed-expert `weight_scale_inv` values (both projections `[-13, -8]`, no zero scale); the
/// driver's pinned inputs file carries the same pair.
pub const SCALE_EXP: (i32, i32) = (-13, -8);

/// One projection's geometry, `(N, K)` of transformers' `(E, N, K)` layout.
#[derive(Clone, Copy)]
pub struct Proj {
    pub name: &'static str,
    pub n: usize,
    pub k: usize,
}

pub const UP: Proj = Proj {
    name: "up",
    n: 2 * INTER,
    k: HIDDEN,
};
pub const DOWN: Proj = Proj {
    name: "down",
    n: HIDDEN,
    k: INTER,
};

fn r24(salt: &str, name: &str, n: usize) -> Vec<u32> {
    raw24(seed_for(&format!("{salt}/{name}")), n)
}

/// Value of e4m3 magnitude code `m` (0..=126) in units of 2^-9.
pub fn e4m3_units(m: u64) -> u64 {
    if m < 8 {
        m
    } else {
        (8 + (m & 7)) << ((m >> 3) - 1)
    }
}

/// `T[m]`: the smallest `|t|` whose `7|t| / 2^20` rounds (RNE) to magnitude `>= m + 1`.
pub fn gauss_table() -> Vec<u32> {
    (0..126u64)
        .map(|m| {
            let num = (e4m3_units(m) + e4m3_units(m + 1)) * 1024;
            let (q, rem) = (num / 7, num % 7);
            let up = rem != 0 || (m + 1) % 2 == 1;
            u32::try_from(q + u64::from(up)).expect("table entry fits u32")
        })
        .collect()
}

/// Code-uniform weights: `i = (r * 254) >> 24`, both NaN codes skipped.
pub fn codes_uniform(salt: &str, name: &str, n: usize) -> Vec<u8> {
    r24(salt, name, n)
        .into_iter()
        .map(|r| {
            let i = (u64::from(r) * 254) >> 24;
            u8::try_from(i + u64::from(i >= 127)).expect("code fits u8")
        })
        .collect()
}

/// Gaussian-quantised weights: an Irwin-Hall sum of twelve words, mapped through [`gauss_table`].
/// Streams the words through [`r24_words`]: only the `n` codes are held.
pub fn codes_gauss(salt: &str, name: &str, n: usize) -> Vec<u8> {
    let table: Vec<i64> = gauss_table().into_iter().map(i64::from).collect();
    let mut words = r24_words(seed_for(&format!("{salt}/{name}")));
    (0..n)
        .map(|_| {
            let w = words.by_ref().take(12);
            let t: i64 = w.map(i64::from).sum::<i64>() - 6 * (1 << 24);
            let mag = u8::try_from(table.partition_point(|&v| v <= t.abs())).expect("<= 126");
            if t < 0 { mag | 0x80 } else { mag }
        })
        .collect()
}

fn span(exp: (i32, i32)) -> u64 {
    u64::try_from(exp.1 - exp.0 + 1).expect("lo <= hi")
}

fn biased(lo: i32, offset: u64) -> u32 {
    u32::try_from(i64::from(lo) + 127 + i64::try_from(offset).expect("small"))
        .expect("normal exponent")
}

/// fp32 weight scales: exponent from word 0, 23 mantissa bits from word 1, sign 0.
pub fn scales_fp32(salt: &str, name: &str, n: usize, exp: (i32, i32)) -> Vec<u32> {
    r24(salt, name, 2 * n)
        .chunks_exact(2)
        .map(|w| (biased(exp.0, (u64::from(w[0]) * span(exp)) >> 24) << 23) | (w[1] & 0x007f_ffff))
        .collect()
}

/// One bf16 bit pattern from one word: mantissa 7 bits, sign bit 7, exponent from bits 8..24.
pub fn bf16_from_r24(r: u32, exp: (i32, i32)) -> Bf16 {
    let e = biased(exp.0, (u64::from(r >> 8) * span(exp)) >> 16);
    Bf16(u16::try_from((((r >> 7) & 1) << 15) | (e << 7) | (r & 0x7f)).expect("16 bits"))
}

pub fn bf16_row(salt: &str, name: &str, n: usize, exp: (i32, i32)) -> Vec<Bf16> {
    r24(salt, name, n)
        .into_iter()
        .map(|r| bf16_from_r24(r, exp))
        .collect()
}

/// One routed expert, `0..EXPERTS`: what `top_k_index` and the `*.experts` records hold as i64.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertId(pub usize);

impl ExpertId {
    /// The id an i64 index record holds, refusing one outside `0..EXPERTS`.
    pub fn from_record(e: i64) -> Self {
        let id = usize::try_from(e).expect("a non-negative expert index");
        assert!(id < EXPERTS, "expert {id} of {EXPERTS}");
        Self(id)
    }
}

/// `top_k_index` of token `t`: a partial Fisher-Yates over the experts, one word per step.
pub fn route_index(salt: &str, t: usize) -> Vec<ExpertId> {
    let mut perm: Vec<ExpertId> = (0..EXPERTS).map(ExpertId).collect();
    for (j, r) in r24(salt, &format!("route.index/t{t}"), TOPK)
        .into_iter()
        .enumerate()
    {
        let k = j + usize::try_from((u64::from(r) * (EXPERTS - j) as u64) >> 24).expect("small");
        perm.swap(j, k);
    }
    perm.truncate(TOPK);
    perm
}

/// `top_k_weights` of token `t`: seven distinct non-zero cut points, the gaps as `n * 2^-24`.
pub fn route_weight(salt: &str, t: usize) -> Vec<u32> {
    let name = format!("route.weight/t{t}");
    let mut words = 64;
    loop {
        // The first TOPK - 1 distinct non-zero words, in stream order.
        let mut cuts: Vec<u32> = Vec::new();
        for r in r24(salt, &name, words).into_iter().filter(|&r| r != 0) {
            if !cuts.contains(&r) {
                cuts.push(r);
            }
        }
        if cuts.len() >= TOPK - 1 {
            cuts.truncate(TOPK - 1);
            cuts.sort_unstable();
            let edges: Vec<u32> = std::iter::once(0).chain(cuts).chain([1 << 24]).collect();
            // n < 2^24, so n as f32 is exact and the power-of-two scaling is exact.
            return edges
                .windows(2)
                .map(|e| ((e[1] - e[0]) as f32 / 16_777_216.0).to_bits())
                .collect();
        }
        words *= 4;
    }
}

/// The token rows of one case: `x/t{i}` for `i < tokens`, row-major.
pub fn x_rows(salt: &str, tokens: usize) -> Vec<Bf16> {
    (0..tokens)
        .flat_map(|t| bf16_row(salt, &format!("x/t{t}"), HIDDEN, ACT_EXP))
        .collect()
}

/// One projection's fp32 scale bits, `(E, N/128, K/128)`: the `{up,down}.s` stream.
pub fn proj_scales(salt: &str, proj: Proj) -> Vec<u32> {
    let tiles = EXPERTS * (proj.n / BLOCK) * (proj.k / BLOCK);
    scales_fp32(salt, &format!("{}.s", proj.name), tiles, SCALE_EXP)
}

/// One projection's weights and scales, `(E, N, K)` codes and `(E, N/128, K/128)` fp32 bits.
pub struct Weights {
    pub codes: Vec<u8>,
    pub scales: Vec<u32>,
    pub proj: Proj,
}

impl Weights {
    pub fn draw(salt: &str, proj: Proj, draw: &str) -> Self {
        let n = EXPERTS * proj.n * proj.k;
        let name = format!("{}.w.{draw}", proj.name);
        let codes = match draw {
            "uniform" => codes_uniform(salt, &name, n),
            "gauss" => codes_gauss(salt, &name, n),
            other => panic!("no weight draw {other:?}"),
        };
        Self {
            codes,
            scales: proj_scales(salt, proj),
            proj,
        }
    }

    /// Expert `e`'s output row `n`: K codes.
    pub fn row(&self, e: ExpertId, n: usize) -> &[u8] {
        let at = (e.0 * self.proj.n + n) * self.proj.k;
        &self.codes[at..at + self.proj.k]
    }

    /// Expert `e`'s scales as fp32, `(N/128, K/128)` row-major.
    pub fn expert_scales(&self, e: ExpertId) -> Vec<f32> {
        let per = (self.proj.n / BLOCK) * (self.proj.k / BLOCK);
        self.scales[e.0 * per..(e.0 + 1) * per]
            .iter()
            .map(|&b| f32::from_bits(b))
            .collect()
    }
}

pub fn le_bf16(v: &[Bf16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.0.to_le_bytes()).collect()
}

pub fn le_u32(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The i64 little-endian bytes `top_k_index` is hashed as.
pub fn le_experts(v: &[ExpertId]) -> Vec<u8> {
    v.iter()
        .flat_map(|e| i64::try_from(e.0).expect("small").to_le_bytes())
        .collect()
}
