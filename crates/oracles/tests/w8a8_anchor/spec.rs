//! **The host spec the W8A8 anchor scores the device goldens against, and the defect matrix's
//! plants of it** (port doc §14 O5 rows T0-T5, O6 operator table).
//!
//! Every stage is `tileq` (the reviewed spec oracle) or one correctly rounded bf16 operation; a
//! plant is the same stage with one named rule swapped. The matrix runs each plant against a
//! REFERENCE: before the goldens exist the reference is the clean spec on the regenerated rows
//! (does the plant change the tap at all, and only that tap?); once vendored it is the golden's
//! own tap (does the gate redden where O6 says, and hold upstream?).

use super::draws::BLOCK;
use rivoli_core::num::{e4m3_to_f32, silu};
use rivoli_oracles::tileq::{self, Bf16, GateUp, Projection, RowError, TiledRow, Width};

/// The engine's present rule (port doc §14 E1 row 1): the power-of-two ceiling of
/// `max(amax, 1e-4) · fl(1/448)`.
pub fn pow2_scale(tile: &[f32]) -> f32 {
    let s = tileq::amax_scale_recip(tile).max(1e-4 * (1.0 / 448.0));
    f32::from_bits((s.to_bits() + 0x007f_ffff) & 0xff80_0000)
}

/// A 1e-4 amax floor in place of the 1e-12 divisor guard.
pub fn floored_scale(tile: &[f32]) -> f32 {
    tileq::amax_scale(tile).max(1e-4 / 448.0)
}

/// The two e4m3 magnitude codes bracketing `|x|` (`lo <= |x| <= hi` up to saturation at 448).
fn bracket(a: f32) -> (u8, u8) {
    let lo = (0u8..=0x7e)
        .rev()
        .find(|&c| e4m3_to_f32(c) <= a)
        .unwrap_or(0);
    (lo, (lo + 1).min(0x7e))
}

fn signed(x: f32, mag: u8) -> u8 {
    if x.is_sign_negative() {
        mag | 0x80
    } else {
        mag
    }
}

/// A cast that truncates toward zero (a NaN never reaches a cast: `tileq` codes it first).
pub fn e4m3_truncate(x: f32) -> u8 {
    signed(x, bracket(x.abs()).0)
}

/// A cast that rounds to nearest with ties away from zero.
pub fn e4m3_half_away(x: f32) -> u8 {
    let a = x.abs();
    let (lo, hi) = bracket(a);
    let up = a - e4m3_to_f32(lo) >= e4m3_to_f32(hi) - a;
    signed(x, if up { hi } else { lo })
}

/// The T1 plants of O6 that change the projection, `Clean` the spec.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dot {
    Clean,
    /// The weight scale read at `(k tile, n tile)` of the flat `(N/128, K/128)` block.
    ScaleIndexTransposed,
    /// The scales applied once after the K loop (the last tile's), not per tile.
    ScaleAfterLoop,
    /// The first K tile dropped.
    DropTile,
    /// One code flipped on the largest-magnitude weight term.
    CodeFlip,
}

/// One routed row against one weight row: the activation's codes and per-tile scales, the weight
/// row's codes and its expert's `(N/128, K/128)` scale block, the output index `n`.
pub struct DotInput<'a> {
    pub a_codes: &'a [u8],
    pub a_scales: &'a [f32],
    pub w_codes: &'a [u8],
    pub w_block: &'a [f32],
    pub n: usize,
}

impl DotInput<'_> {
    fn k_tiles(&self) -> usize {
        self.a_scales.len()
    }

    /// The weight row's per-K-tile scales as `plant` indexes the block (every plant but
    /// [`Dot::ScaleIndexTransposed`] reads it as the spec does).
    fn w_scales(&self, plant: Dot) -> Vec<f32> {
        let transposed = plant == Dot::ScaleIndexTransposed;
        let (kt, nt) = (self.k_tiles(), self.n / BLOCK);
        let n_tiles = self.w_block.len() / kt;
        (0..kt)
            .map(|t| {
                self.w_block[if transposed {
                    t * n_tiles + nt
                } else {
                    nt * kt + t
                }]
            })
            .collect()
    }

    /// The clean projection, or the row's NaN code.
    pub fn clean(&self) -> Result<Projection, RowError> {
        self.planted_scales(Dot::Clean)
    }

    /// The weight codes against the scales as `plant` indexes them.
    fn planted_scales(&self, plant: Dot) -> Result<Projection, RowError> {
        let scales = self.w_scales(plant);
        self.against(TiledRow {
            codes: self.w_codes,
            scales: &scales,
        })
    }

    /// The activation row against weight row `w`.
    fn against(&self, w: TiledRow) -> Result<Projection, RowError> {
        tileq::project_exact(self.a(), w, Width(BLOCK))
    }

    fn a(&self) -> TiledRow<'_> {
        TiledRow {
            codes: self.a_codes,
            scales: self.a_scales,
        }
    }

    /// The planted exact value of `Dot` (the clean bound is what scores it) on a NaN-free row.
    pub fn value(&self, plant: Dot) -> f64 {
        let ones = vec![1.0f32; self.k_tiles()];
        let exact = |p: Result<Projection, RowError>| p.expect("a NaN-free row").value;
        match plant {
            Dot::Clean => exact(self.clean()),
            Dot::ScaleIndexTransposed => exact(self.planted_scales(plant)),
            Dot::ScaleAfterLoop => {
                let unit = |codes| TiledRow {
                    codes,
                    scales: &ones,
                };
                let raw = exact(tileq::project_exact(
                    unit(self.a_codes),
                    unit(self.w_codes),
                    Width(BLOCK),
                ));
                let last = self.k_tiles() - 1;
                raw * f64::from(self.a_scales[last]) * f64::from(self.w_scales(Dot::Clean)[last])
            }
            Dot::DropTile => {
                let w = self.w_scales(Dot::Clean);
                let a = TiledRow {
                    codes: &self.a_codes[BLOCK..],
                    scales: &self.a_scales[1..],
                };
                exact(tileq::project_exact(
                    a,
                    TiledRow {
                        codes: &self.w_codes[BLOCK..],
                        scales: &w[1..],
                    },
                    Width(BLOCK),
                ))
            }
            Dot::CodeFlip => {
                let w = self.w_scales(Dot::Clean);
                let term = |k: usize| {
                    (e4m3_to_f32(self.a_codes[k]) * e4m3_to_f32(self.w_codes[k])).abs()
                        * self.a_scales[k / BLOCK]
                        * w[k / BLOCK]
                };
                let k = (0..self.w_codes.len())
                    .max_by(|&i, &j| term(i).total_cmp(&term(j)))
                    .expect("K > 0");
                let mut flipped = self.w_codes.to_vec();
                flipped[k] = if flipped[k] & 0x7f == 0x7e {
                    flipped[k] - 1
                } else {
                    flipped[k] + 1
                };
                exact(self.against(TiledRow {
                    codes: &flipped,
                    scales: &w,
                }))
            }
        }
    }

    /// O6's control: the per-element `(q·a_s)` reassociation, rounded to fp32 per element.
    pub fn reassociated(&self) -> f64 {
        let w = self.w_scales(Dot::Clean);
        self.a_codes
            .iter()
            .zip(self.w_codes)
            .enumerate()
            .map(|(k, (&a, &b))| {
                let qa = e4m3_to_f32(a) * self.a_scales[k / BLOCK];
                f64::from(qa) * f64::from(e4m3_to_f32(b)) * f64::from(w[k / BLOCK])
            })
            .sum()
    }
}

/// The SwiGLU stage (T3) and its O6 plants. `act` is the f32 activation before bf16 rounding:
/// `silu` before the golden exists, the device's measured table after.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Gate {
    Clean,
    /// SwiGLU in fp32, one rounding at the end: the f32 `silu`, never `act`. Against the measured
    /// table `act` is already bf16-valued, so `round(act(g) · u)` IS the clean model and differs
    /// nowhere; with the f32 `silu` the plant misses 347 to 1943 of each case's h (numpy count on
    /// the vendored bytes, both salts, both draws).
    SingleRounding,
    /// Gate and up halves swapped.
    Swapped,
}

pub fn swiglu(gate: Bf16, up: Bf16, plant: Gate, act: &dyn Fn(f32) -> f32) -> Bf16 {
    match plant {
        Gate::Clean => tileq::silu_mul_bf16(GateUp { gate, up }, act),
        Gate::Swapped => tileq::silu_mul_bf16(GateUp { gate: up, up: gate }, act),
        Gate::SingleRounding => Bf16::from_f32(silu(gate.to_f32()) * up.to_f32()),
    }
}

/// The weighting stage (T4): `bf16(down · w)` with `w` the bf16 routing weight, or the fp32 one
/// (the O6 plant "routing weights kept fp32 in the multiply").
pub fn weighted(down: Bf16, w_fp32: f32, keep_fp32: bool) -> Bf16 {
    let w = if keep_fp32 {
        w_fp32
    } else {
        Bf16::from_f32(w_fp32).to_f32()
    };
    Bf16::from_f32(down.to_f32() * w)
}

/// The three host models of the slot combine (T5) the slot table chooses between.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Combine {
    SequentialBf16,
    Fp32ThenRound,
    PairwiseBf16,
}

pub const COMBINES: [Combine; 3] = [
    Combine::SequentialBf16,
    Combine::Fp32ThenRound,
    Combine::PairwiseBf16,
];

fn add_bf16(a: Bf16, b: Bf16) -> Bf16 {
    Bf16::from_f32(a.to_f32() + b.to_f32())
}

pub fn combine(terms: &[Bf16], model: Combine) -> Bf16 {
    match model {
        Combine::SequentialBf16 => terms[1..].iter().fold(terms[0], |s, &t| add_bf16(s, t)),
        Combine::Fp32ThenRound => Bf16::from_f32(terms.iter().map(|&t| t.to_f32()).sum()),
        Combine::PairwiseBf16 => {
            let mut level = terms.to_vec();
            while level.len() > 1 {
                level = level
                    .chunks(2)
                    .map(|p| {
                        if p.len() == 2 {
                            add_bf16(p[0], p[1])
                        } else {
                            p[0]
                        }
                    })
                    .collect();
            }
            level[0]
        }
    }
}

/// The measured `act_fn` table as an activation: bf16 pattern in, the device's bf16 out.
pub fn table_act(table: &[Bf16]) -> impl Fn(f32) -> f32 + '_ {
    move |x| table[usize::from(Bf16::from_f32(x).0)].to_f32()
}

/// A direction along the bf16 line.
#[derive(Clone, Copy, Debug)]
pub enum Toward {
    Up,
    Down,
}

/// The bf16 neighbour of `b` toward `dir` (sign-magnitude order; ±0 step to ±min).
pub fn bf16_step(b: Bf16, dir: Toward) -> Bf16 {
    let (b, up) = (b.0, matches!(dir, Toward::Up));
    let negative = b & 0x8000 != 0;
    Bf16(match (negative, up, b & 0x7fff == 0) {
        (false, false, true) => 0x8001,
        (true, true, true) => 0x0001,
        (false, true, _) | (true, false, _) => b + 1,
        (false, false, false) | (true, true, false) => b - 1,
    })
}

/// O5 row T2: `bf16_down(d − B) <= out <= bf16_up(d + B)` for `d` and `B` of `p`, by stepping
/// from RNE to the directed neighbour (exact: bf16 values are exact in f64).
pub fn bracketed(out: Bf16, p: &Projection) -> bool {
    bracketed_around(out, p.value, p.bound())
}

/// `bf16_down(d − bound) <= out <= bf16_up(d + bound)`: [`bracketed`] about any centre, which
/// S1's explained-flip rule puts at the golden's own `acc`.
pub fn bracketed_around(out: Bf16, d: f64, bound: f64) -> bool {
    let val = |b: Bf16| f64::from(b.to_f32());
    let mut lo = Bf16::from_f32((d - bound) as f32);
    while val(lo) > d - bound {
        lo = bf16_step(lo, Toward::Down);
    }
    let mut hi = Bf16::from_f32((d + bound) as f32);
    while val(hi) < d + bound {
        hi = bf16_step(hi, Toward::Up);
    }
    (val(lo)..=val(hi)).contains(&val(out))
}
