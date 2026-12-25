//! f64 references for GLM-5.3-Flash's indexer keys and its bf16 linears, read from transformers
//! 5.26.0 `modeling_glm5_next.py`: `k_norm` (`:1070`, `nn.LayerNorm` with bias), the softmax-gated
//! pooling of four tokens (`:1079-1081`) and `kv_b_proj` (`:1207`).
//!
//! Each reference is the exact value beside the magnitude its f32 rounding error scales with
//! ([`Exact`]). The floors were measured before any kernel was scored: the same formula in host f32
//! against f64, worst over eight draws (`tests/keypool_floor.rs` re-measures them on every run and
//! holds each constant to its measurement). A gate admits [`HEADROOM`] times the floor.

use crate::tileq::Bf16;
use crate::v4oracle::weights::{NamedRng, fixed_bf16};

/// Unit roundoff of f32, the unit every floor is stated in.
pub const F32_ROUNDOFF: f64 = 1.0 / (1u64 << 24) as f64;
/// The tree's rule: a tolerance is 10x its fp32 floor (`tests/common/tolerance.rs`).
pub const HEADROOM: f64 = 10.0;
/// `Σ x·w` at `k` 256 and 512, one ascending fused fold.
///
/// This floor and the two below were measured fp32 against fp64 on eight draws each, 2026-12-25,
/// before any kernel was scored: worst 1.8302, 1.3971 and 2.0741 units, rounded up.
/// `tests/keypool_floor.rs` measures them again on every run and refuses a cited floor that is
/// below the worst draw or 5% above it.
pub const DOT_FLOOR: f64 = 1.84;
/// [`layer_norm`] at the shipped width 128, its sums folded over a block's lanes.
pub const LAYER_NORM_FLOOR: f64 = 1.40;
/// [`Window::softmax`].
pub const SOFTMAX_FLOOR: f64 = 2.08;
/// `F32_ROUNDOFF · SUBNORMAL` is half the f32 subnormal quantum, the absolute error of a rounding
/// that underflows.
const SUBNORMAL: f64 = f32::MIN_POSITIVE as f64;

/// Tokens pooled into one key.
pub const POOL: usize = 4;
/// The shipped `index_head_dim`.
pub const KEY_WIDTH: usize = 128;
/// The indexer `k_norm`'s eps (`:1024`).
pub const KEY_NORM_EPS: f32 = 1e-6;

/// An exact result and the magnitude its f32 evaluation's error is a multiple of.
#[derive(Clone, Copy, Debug)]
pub struct Exact {
    pub value: f64,
    pub scale: f64,
}

impl Exact {
    /// `|got − value|` in units of `F32_ROUNDOFF · scale`; an exact answer is 0 at any scale.
    pub fn units(self, got: f32) -> f64 {
        let miss = (f64::from(got) - self.value).abs();
        if miss == 0.0 {
            0.0
        } else {
            miss / (F32_ROUNDOFF * self.scale)
        }
    }

    /// The least and greatest bf16 value an evaluation within [`HEADROOM`] of `floor` can store.
    pub fn bf16_range(self, floor: f64) -> [f32; 2] {
        let bar = HEADROOM * floor * F32_ROUNDOFF * self.scale;
        let low = (self.value - bar) as f32;
        let high = (self.value + bar) as f32;
        [
            Bf16::from_f32(low.next_down()).to_f32(),
            Bf16::from_f32(high.next_up()).to_f32(),
        ]
    }
}

/// `Σ x·w`, `w` widened from bf16.
pub fn dot(x: &[f32], w: &[f32]) -> Exact {
    let mut sum = Exact {
        value: 0.0,
        scale: SUBNORMAL,
    };
    for (&x, &w) in x.iter().zip(w) {
        let term = f64::from(x) * f64::from(w);
        sum.value += term;
        sum.scale += term.abs();
    }
    sum
}

/// A LayerNorm's learned weight and bias.
#[derive(Clone, Copy)]
pub struct Affine<'a> {
    pub weight: &'a [f32],
    pub bias: &'a [f32],
}

/// `(x − mean) / sqrt(var + eps) · weight + bias` over one row, the variance over `n`, before the
/// bf16 store. A row whose `Σx²` leaves f32 has an infinite variance, as in an
/// f32 accumulator.
///
/// The scale carries the condition `E[x²] / (var + eps)`, by which `E[x²] − mean²` amplifies its
/// rounding.
pub fn layer_norm(x: &[f32], a: Affine, eps: f32) -> Vec<Exact> {
    let n = x.len() as f64;
    let mean = |f: &dyn Fn(f64) -> f64| x.iter().map(|&v| f(f64::from(v))).sum::<f64>() / n;
    let mu = mean(&|v| v);
    let (abs, square) = (mean(&f64::abs), mean(&|v| v * v));
    let var = if ((square * n) as f32).is_finite() {
        mean(&|v| (v - mu) * (v - mu))
    } else {
        f64::INFINITY
    };
    let spread = var + f64::from(eps);
    let inv = 1.0 / spread.sqrt();
    let one = |((&x, &w), &b): ((&f32, &f32), &f32)| {
        let (x, w, b) = (f64::from(x), f64::from(w), f64::from(b));
        let scaled = (x - mu) * inv * w;
        let centring = (w * inv).abs() * (x.abs() + abs + SUBNORMAL);
        Exact {
            value: scaled + b,
            scale: centring + b.abs() + scaled.abs() * (square / spread),
        }
    };
    x.iter().zip(a.weight).zip(a.bias).map(one).collect()
}

/// One channel of one window: four keys, their gates and the channel's position embeddings.
#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub key: [f32; POOL],
    pub gate: [f32; POOL],
    pub ape: [f32; POOL],
}

impl Window {
    /// The scores, one f32 add each: `gates.float() + ape.float()`.
    pub fn scores(&self) -> [f32; POOL] {
        std::array::from_fn(|j| self.gate[j] + self.ape[j])
    }

    /// `softmax_j(scores)`.
    pub fn softmax(&self) -> [Exact; POOL] {
        let z = self.scores().map(f64::from);
        let top = z.into_iter().fold(f64::NEG_INFINITY, f64::max);
        let depth = z.map(|z| (z - top).abs());
        let e = z.map(|z| (z - top).exp());
        let sum: f64 = e.iter().sum();
        let p = e.map(|e| e / sum);
        // An exponential's relative error is its argument's absolute one.
        let weighted = |p: f64, d: f64| if p == 0.0 { 0.0 } else { p * d };
        let shared: f64 = p.iter().zip(depth).map(|(&p, d)| weighted(p, d)).sum();
        std::array::from_fn(|j| Exact {
            value: p[j],
            scale: p[j] * (1.0 + shared) + weighted(p[j], depth[j]) + SUBNORMAL,
        })
    }

    /// Every bf16 value the three-rounding sum can store when each weight is evaluated within
    /// [`HEADROOM`] of [`SOFTMAX_FLOOR`]. One value unless a weight, or an inexact sum, lies on a
    /// rounding boundary.
    pub fn admissible(&self) -> Vec<f32> {
        let mut sums = vec![[0.0f32; POOL]];
        for (j, p) in self.softmax().into_iter().enumerate() {
            let [low, high] = p.bf16_range(SOFTMAX_FLOOR);
            let mut weights = vec![low];
            if high > low {
                weights.push(high);
            }
            let with = |mut terms: [f32; POOL], weight: f32| {
                let product = f64::from(weight) * f64::from(self.key[j]);
                terms[j] = Bf16::from_f32(product as f32).to_f32();
                terms
            };
            sums = sums
                .into_iter()
                .flat_map(|terms| weights.iter().map(move |&w| with(terms, w)))
                .collect();
        }
        let mut out: Vec<f32> = sums.into_iter().flat_map(rounded_sum).collect();
        out.sort_by(f32::total_cmp);
        out.dedup_by_key(|v| v.to_bits());
        out
    }

    /// Whether `got` is an [`Self::admissible`] value, NaN as a class.
    pub fn admits(&self, got: f32) -> bool {
        let same = |want: f32| want.to_bits() == got.to_bits() || (want.is_nan() && got.is_nan());
        self.admissible().into_iter().any(same)
    }
}

/// The bf16 sum of `terms`: exact ties go to even, and a sum f32 cannot hold exactly may land on
/// either side of its rounding.
fn rounded_sum(terms: [f32; POOL]) -> [f32; 2] {
    let exact = terms.iter().fold(0.0f64, |s, &t| s + f64::from(t));
    let single = terms.iter().fold(0.0f32, |s, &t| s + t);
    if f64::from(single) == exact || !exact.is_finite() {
        return [Bf16::from_f32(exact as f32).to_f32(); 2];
    }
    let scale = terms.iter().map(|&t| f64::from(t).abs()).sum();
    let sum = Exact {
        value: exact,
        scale,
    };
    // Three f32 additions.
    sum.bf16_range(3.0 / HEADROOM)
}

// ── fixtures, shared by the deviceless gate and the device suites ───────────────────────────

/// Rows [`norm_row`] draws one kind each of.
pub const NORM_ROW_KINDS: usize = 11;

/// A bf16 LayerNorm input row of kind `kind % NORM_ROW_KINDS`: ordinary, off-centre, a spread near
/// `sqrt(eps)`, large, subnormal, constant, zeros of both signs, one spike, then the three without
/// an ordinary answer (an infinity, a NaN, a `Σx²` past f32).
pub fn norm_row(kind: usize, n: usize, seed: u64) -> Vec<f32> {
    let unit = fixed_bf16(&format!("keypool norm {kind} {seed}"), n, 1.0);
    let map = |f: &dyn Fn(f32) -> f32| {
        unit.iter()
            .map(|&v| Bf16::from_f32(f(v)).to_f32())
            .collect::<Vec<f32>>()
    };
    let with = |v: f32| {
        let mut row = unit.clone();
        row[seed as usize % n] = v;
        row
    };
    match kind % NORM_ROW_KINDS {
        0 => map(&|v| 3.0 * v),
        1 => map(&|v| v + 1.5),
        2 => map(&|v| v * 1e-3),
        3 => map(&|v| v * 1e4),
        4 => map(&|v| v * 1e-39),
        5 => vec![unit[0]; n],
        6 => map(&|v| 0.0f32.copysign(v)),
        7 => with(300.0),
        8 => with(f32::INFINITY),
        9 => with(f32::NAN),
        _ => map(&|v| v * 1e20),
    }
}

/// A LayerNorm's bf16 weight and bias for `seed`.
pub fn norm_affine(n: usize, seed: u64) -> [Vec<f32>; 2] {
    let draw = |what: &str, scale| fixed_bf16(&format!("keypool {what} {seed}"), n, scale);
    let weight = draw("weight", 0.5)
        .into_iter()
        .map(|v| Bf16::from_f32(v + 1.0).to_f32());
    [weight.collect(), draw("bias", 0.25)]
}

/// Channel kinds [`window`] cycles through.
pub const WINDOW_KINDS: usize = 12;

/// Channel `channel` of a window, of kind `channel % WINDOW_KINDS`: ordinary gates (the first
/// five), gates far enough apart for subnormal and for zero weights, equal scores, subnormal and
/// largest keys, and the ones whose answer is not finite: an infinite key, a gate of `±inf`, a NaN
/// gate.
fn window(channel: usize, r: &mut NamedRng, ape: [f32; POOL]) -> Window {
    let mut draw = |scale: f32| std::array::from_fn(|_| Bf16::from_f32(r.unit() * scale).to_f32());
    let mut w = Window {
        key: draw(3.0),
        gate: draw(2.0),
        ape,
    };
    let at = channel / WINDOW_KINDS % POOL;
    match channel % WINDOW_KINDS {
        0..5 => {}
        5 => w.gate = draw(95.0),
        6 => w.gate = draw(400.0),
        7 => w.gate = ape.map(|a| -a),
        8 => w.key = draw(1e-39),
        9 => {
            w.key = w.key.map(|k| {
                Bf16::from_f32(f32::MAX.next_down() * 0.99)
                    .to_f32()
                    .copysign(k)
            })
        }
        10 => w.key[at] = f32::INFINITY,
        _ => w.gate[at] = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN][channel / 48 % 3],
    }
    w
}

/// `pools` windows of `d` channels, `[pools][d]`, every window over one `[POOL][d]` embedding.
pub fn windows(pools: usize, d: usize, seed: u64) -> Vec<Window> {
    let mut r = NamedRng::new(&format!("keypool windows {seed}"));
    let ape = fixed_bf16(&format!("keypool ape {seed}"), POOL * d, 0.5);
    let one = |i: usize| window(i, &mut r, std::array::from_fn(|j| ape[j * d + i % d]));
    (0..pools * d).map(one).collect()
}
