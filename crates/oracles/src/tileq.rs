//! **Per-tile fp8 (e4m3) activation quantiser: the spec oracle of the first-party W8A8 route.**
//!
//! Transliterated from the inline quantiser of the pinned Hub kernel, hub `utils.py:440-441` at
//! kernels-community/finegrained-fp8 @ 3c8fcc86 (`fp8_act_quant_inline`):
//!
//! ```text
//! a_s   = tl.max(tl.abs(a_raw), axis=1) / 448.0
//! a_fp8 = (a_raw / tl.maximum(a_s[:, None], 1e-12)).to(tl.float8e4nv)
//! ```
//!
//! All arithmetic is fp32, as there. The amax starts from 0.0 with no floor, so an all-zero
//! tile has scale 0.0; the 1e-12 guard applies only to the DIVISOR, and dequantisation
//! multiplies back by the unguarded scale (`dot · a_s` in the consumer), so a tile whose scale
//! sits below the guard dequantises to `e4m3(x / 1e-12) · a_s`, not to `≈ x`.
//!
//! The cast is round-to-nearest-even and saturating: measured on the device as arm P1 of
//! `docs/investigations/qwen4-35b-a3b-port.md` §14 (0 of 1,040 targeted inputs differ from an
//! exact RNE reference), and spent here through [`e4m3_encode`], which is RNE down through the
//! subnormal ties; `rivoli_core::num::f32_to_e4m3` rounds those half away from zero. A NaN
//! quotient takes the device's NaN code ([`quantise_tile`]).
//!
//! Both divisions may compile to a reciprocal multiply: the scale's constant `amax / 448`, and
//! the element division, whose divisor is one per-tile value broadcast across the row. Each has
//! both rules ([`Rules`]), differing in that one operation only; the device's codes and scales
//! select the as-written pair alone (§14 O5 row T0).
//!
//! The consumer side of the same route is here too: [`project_exact`] and
//! [`Projection::bound`] score the `acc` tap (§14 O5 row T1), and [`silu_mul_bf16`] models the
//! `h` tap (O5 row T3).

use crate::v4oracle::numerics::e4m3_encode;
use rivoli_core::num::{E4M3_MAX, bf16_to_f32, e4m3_to_f32, f32_to_bf16};

/// The divisor guard of `tl.maximum(a_s, 1e-12)`; an fp32 constant there as here.
const SCALE_GUARD: f32 = 1e-12;

/// A per-tile scale rule: [`amax_scale`] or [`amax_scale_recip`].
pub type ScaleRule = fn(&[f32]) -> f32;

/// An element division rule, `(x, divisor)`: [`div_true`] or [`div_recip`].
pub type DivRule = fn(f32, f32) -> f32;

/// The scale rule and the element division rule, the two choices the device taps decide.
#[derive(Clone, Copy)]
pub struct Rules {
    pub scale: ScaleRule,
    pub div: DivRule,
}

/// A width in elements: a quantiser tile, or the K tile of a projection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Width(pub usize);

/// The whole quantiser as data: the two rules, the cast, the tile width. [`AS_WRITTEN`] is the
/// source's; the W8A8 anchor's defect matrix plants a rule, a cast or a wider tile here (§14 O6).
#[derive(Clone, Copy)]
pub struct Quantiser {
    pub rules: Rules,
    pub cast: fn(f32) -> u8,
    pub tile: Width,
}

/// The source as written (hub `utils.py:440-441`): true divisions, the RNE cast, 128-wide tiles.
pub const AS_WRITTEN: Quantiser = Quantiser {
    rules: Rules {
        scale: amax_scale,
        div: div_true,
    },
    cast: e4m3_encode,
    tile: Width(128),
};

impl Quantiser {
    /// [`AS_WRITTEN`] with the two rules replaced.
    pub const fn with_rules(scale: ScaleRule, div: DivRule) -> Self {
        Self {
            rules: Rules { scale, div },
            ..AS_WRITTEN
        }
    }
}

/// `f32::max` drops a NaN operand, and so does the device's tile max: `adv.x` row 13's two
/// NaN-holding tiles carry the scale of their other elements in both salts of the vendored W8A8
/// goldens, which T0 compares bitwise.
fn amax(tile: &[f32]) -> f32 {
    tile.iter().fold(0.0f32, |m, x| m.max(x.abs()))
}

/// `amax / 448` with a true fp32 division, as the source is written.
pub fn amax_scale(tile: &[f32]) -> f32 {
    amax(tile) / E4M3_MAX
}

/// `amax · fl(1/448)`: the form a compiler produces if it folds the constant division into a
/// reciprocal multiply.
pub fn amax_scale_recip(tile: &[f32]) -> f32 {
    amax(tile) * (1.0 / E4M3_MAX)
}

/// `x / divisor` with a true fp32 division, as the source is written.
pub fn div_true(x: f32, divisor: f32) -> f32 {
    x / divisor
}

/// `x · fl(1/divisor)`: the form a compiler produces if it hoists one reciprocal of the
/// broadcast divisor out of the row and multiplies each element by it.
pub fn div_recip(x: f32, divisor: f32) -> f32 {
    x * (1.0 / divisor)
}

/// Quantise one tile into `codes`: its scale under `q`'s rule, returned, then
/// `codes[i] = cast(div(tile[i], max(scale, 1e-12)))` in fp32.
///
/// A NaN quotient takes the device's NaN code, as the vendored W8A8 goldens record it (`adv.x`
/// row 13, ±inf and NaN inputs, both salts): a NaN `x` keeps its own sign (0x7f, 0xff), and an
/// invalid operation on a non-NaN `x` (`±inf / inf`) gives the negative NaN, 0xff. A rule rather
/// than the host division's NaN sign, which is the host's choice.
fn quantise_tile(tile: &[f32], q: Quantiser, codes: &mut [u8]) -> f32 {
    assert_eq!(tile.len(), codes.len(), "one code per element");
    let scale = (q.rules.scale)(tile);
    let divisor = scale.max(SCALE_GUARD);
    for (code, &x) in codes.iter_mut().zip(tile) {
        let quotient = (q.rules.div)(x, divisor);
        *code = if quotient.is_nan() {
            0x7f | (u8::from(!x.is_nan() || x.is_sign_negative()) << 7)
        } else {
            (q.cast)(quotient)
        };
    }
    scale
}

/// The quantiser's two taps.
pub struct Qdq {
    /// One e4m3 code per element.
    pub codes: Vec<u8>,
    /// One scale per tile, in order: per (row, tile) for rows whose width is a whole number of
    /// tiles.
    pub scales: Vec<f32>,
}

/// Quantise every `q.tile`-wide run of `x`.
pub fn qdq_rows(x: &[f32], q: Quantiser) -> Qdq {
    let tile = q.tile.0;
    assert!(
        tile > 0 && x.len().is_multiple_of(tile),
        "{} elements are not whole tiles of {tile}",
        x.len()
    );
    let mut codes = vec![0u8; x.len()];
    let scales = x
        .chunks_exact(tile)
        .zip(codes.chunks_exact_mut(tile))
        .map(|(t, tile_codes)| quantise_tile(t, q, tile_codes))
        .collect();
    Qdq { codes, scales }
}

impl Qdq {
    /// `fl(code · scale)` per element for `tile`-wide tiles: what the consumer multiplies back,
    /// by the tile's own scale and not the guarded divisor (`dot · a_s`, hub `batched.py:149-160`).
    pub fn dequantised(&self, tile: usize) -> Vec<f32> {
        // A wrong tile width would pair codes with another tile's scale and `zip` would drop the
        // surplus without a word.
        assert_eq!(
            self.codes.len(),
            self.scales.len() * tile,
            "{} codes are not {} tiles of {tile}",
            self.codes.len(),
            self.scales.len()
        );
        self.codes
            .chunks_exact(tile)
            .zip(&self.scales)
            .flat_map(|(c, &s)| c.iter().map(move |&k| e4m3_to_f32(k) * s))
            .collect()
    }
}

/// Why a row cannot be scored against the bound.
#[derive(Debug, PartialEq)]
pub enum RowError {
    /// An e4m3 NaN code (0x7f or 0xff): the row's value, mass and bound would all be NaN, which
    /// a carelessly written `<=` gate reads as a pass.
    NanCode(u8),
}

/// One K row of e4m3 codes with one fp32 scale per `block`-wide tile: an activation row
/// (`up.codes`, `up.scale`), or one weight row with the scales of its n-block.
#[derive(Clone, Copy)]
pub struct TiledRow<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [f32],
}

impl TiledRow<'_> {
    /// `Err` naming the row's first e4m3 NaN code.
    pub fn nan_free(self) -> Result<(), RowError> {
        self.codes
            .iter()
            .find(|&&c| c & 0x7f == 0x7f)
            .map_or(Ok(()), |&c| Err(RowError::NanCode(c)))
    }

    /// The row's tile count. Zero tiles would make the comparison vacuous, so they are refused
    /// outright; a NaN code is the row's [`RowError`].
    fn checked_tiles(self, block: Width) -> Result<usize, RowError> {
        assert!(
            block.0 > 0
                && !self.scales.is_empty()
                && self.codes.len() == self.scales.len() * block.0,
            "{} codes are not a positive number ({}) of tiles of {}",
            self.codes.len(),
            self.scales.len(),
            block.0
        );
        self.nan_free()?;
        Ok(self.scales.len())
    }
}

/// One output of the scaled fp8 dot, in f64.
#[derive(Debug, PartialEq)]
pub struct Projection {
    /// `d = Σ_tiles a_s·b_s·Σ a8·w8`.
    pub value: f64,
    /// `M = Σ_tiles a_s·b_s·Σ |a8·w8|`.
    pub mass: f64,
    /// The K tile count the bound charges one accumulate rounding each.
    pub tiles: usize,
}

/// The exact value and the bound's mass of one output, `a` against `w` over `block`-wide K
/// tiles, or the [`RowError`] of a row holding a NaN code.
///
/// `value` is first-party's `acc += dot(q, b) · a_s · b_s` per tile (port doc §14 E1, line
/// 1673; hub `batched.py:149-160`) without its fp32 roundings. `mass` is O5 row T1 (line 1605):
/// each tile's `Σ |a8·w8|` weighted by that tile's own `a_s·b_s`, because each tile's
/// rounding is charged against its own magnitude. The numerics critique rejected a plain
/// total (under cancellation `|d|` hides the magnitude the roundings scale with) and an
/// extra factor of the tile count (an over-count: no tile's rounding is charged twice).
///
/// Exactness: a decoded e4m3 product has at most 8 significant bits and spans 2^-18 to under
/// 2^18, so a 128-term tile sum needs under 44 bits and is exact in f64; `a_s·b_s` (24 + 24
/// bits) is exact. Only the per-tile scale multiply and the cross-tile sum round, at 2^-53,
/// 2^29 below the 2^-24 terms of [`Projection::bound`].
pub fn project_exact(a: TiledRow, w: TiledRow, block: Width) -> Result<Projection, RowError> {
    let tiles = a.checked_tiles(block)?;
    assert_eq!(
        tiles,
        w.checked_tiles(block)?,
        "activation and weight rows differ in K"
    );
    let (value, mass) = a
        .codes
        .chunks_exact(block.0)
        .zip(w.codes.chunks_exact(block.0))
        .zip(a.scales.iter().zip(w.scales))
        .map(|((ta, tw), (&sa, &sw))| {
            let scale = f64::from(sa) * f64::from(sw);
            let (dot, abs) = ta.iter().zip(tw).fold((0.0, 0.0), |(d, m), (&x, &y)| {
                let p = f64::from(e4m3_to_f32(x)) * f64::from(e4m3_to_f32(y));
                (d + p, m + p.abs())
            });
            (dot * scale, abs * scale)
        })
        .fold((0.0, 0.0), |(value, mass), (v, m)| (value + v, mass + m));
    Ok(Projection { value, mass, tiles })
}

/// `C`, the per-instruction constant of one `v_wmma_f32_16x16x16_f16`. MEASURED: the constant
/// run's K = 16 probe peaked at `|err| / Σ|terms|` = 2^-21.47 (gate-red-proofs §29, salts 0x5101
/// and 0x5102, 2,621,440 outputs per salt), which O5's rule takes to the next power of two and
/// one binade above, 2^-20; its K = 128 probe peaked at 2^-19.88, 2^2.88 under `8·C`, so eight
/// chained instructions are charged `8·C`. ANALYTIC: the form of [`Projection::bound`] around it.
/// The bound's own floor on the pinned Hub kernel is measured too: worst `|acc − d| / B` 0.1217,
/// B 8.2x above it, the W8A8 table of `crates/oracles/tests/common/tolerance.rs`, which the W8A8
/// anchor's T1 recomputes and holds.
const WMMA_C: f64 = 1.0 / (1u64 << 20) as f64;

/// One fp32 rounding, relative.
const FP32_ROUNDING: f64 = 1.0 / (1u64 << 24) as f64;

impl Projection {
    /// `B_oracle = (8·C + (tiles + 2)·2^-24)·M` (O5 row T1, line 1605): eight WMMA
    /// instructions per tile, plus one fp32 rounding per tile accumulate and the two scale
    /// multiplies.
    pub fn bound(&self) -> f64 {
        (8.0 * WMMA_C + (self.tiles as f64 + 2.0) * FP32_ROUNDING) * self.mass
    }
}

/// A bf16 bit pattern: both SwiGLU operands and its result are bf16 by type, not by promise.
/// New code takes this over `v4oracle::numerics::Bf16Bits`, a bare `u16` alias.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bf16(pub u16);

impl Bf16 {
    /// The round-to-nearest-even bf16 of `x`.
    pub fn from_f32(x: f32) -> Self {
        Self(f32_to_bf16(x))
    }

    /// The exact f32 value.
    pub fn to_f32(self) -> f32 {
        bf16_to_f32(self.0)
    }
}

/// One expert's (gate, up) pair, the two halves `_apply_gate` splits `gate_up` into.
#[derive(Clone, Copy)]
pub struct GateUp {
    pub gate: Bf16,
    pub up: Bf16,
}

/// First-party's bf16 SwiGLU of one (gate, up) pair of bf16 bit patterns, returning bf16 bits:
/// `bf16(bf16(act(g))·u)`.
///
/// `_apply_gate` (transformers `integrations/finegrained_fp8.py:799-821`, the venv-t38 copy,
/// read as data) splits the bf16 `gate_up` at line 800 and returns `self.act_fn(gate) * up`
/// at line 821; the softcap, alpha and limit branches above it are off for this member (O4,
/// line 1581). `act_fn` on a bf16 tensor yields a bf16 tensor, and the product of two bf16
/// tensors is bf16: two roundings. The product is the f32 product rounded once to bf16, as
/// torch's bf16 multiply computes it in f32 (T4 measured that rule with no mismatch on its
/// drawn range). That is `bf16_rne` of the exact product wherever the product is a normal
/// f32, since two 8-bit significands multiply exactly there. Where it falls in the f32
/// subnormal range the f32 product is rounded first, and that rounding never moves the bf16
/// result: a product of 16 significant bits cannot lie within half an f32 subnormal quantum
/// (2^-150) of a bf16 midpoint without lying on it. This function rounds in f32 first as torch
/// does; no golden covers that range (T4's draws stay normal), and the engine's
/// `kernel_silu_mul_bf16.rs` prints the subnormal count where the two orders differ.
///
/// `act` is the f32 activation before its bf16 rounding, so the anchor can score against the
/// device golden's measured 65,536-entry `act_fn` table ([`table_act`]; O4 line 1586, O5 row
/// T3). Other callers pass `rivoli_core::num::silu` (`x·sigmoid(x)`); torch writes
/// `x / (1 + exp(-x))`. Rounded to bf16, the two forms, each f32 operation correctly rounded,
/// agree with each other and with the table on all 65,536 inputs (host count,
/// `docs/measurement/gate-red-proofs.md` §36-bis).
pub fn silu_mul_bf16(pair: GateUp, act: impl Fn(f32) -> f32) -> Bf16 {
    let gate = Bf16::from_f32(act(pair.gate.to_f32())).to_f32();
    Bf16::from_f32(gate * pair.up.to_f32())
}

/// A measured `act_fn` table as an activation for [`silu_mul_bf16`]: `table[p]` is the device's
/// bf16 output for bf16 pattern `p`, and the argument is rounded to its pattern first.
pub fn table_act(table: &[Bf16]) -> impl Fn(f32) -> f32 + '_ {
    move |x| table[usize::from(Bf16::from_f32(x).0)].to_f32()
}

#[cfg(test)]
mod tests {
    //! Every expected value is derived by hand in the comment beside it, never by calling the
    //! function under test.
    use super::{
        AS_WRITTEN, Bf16, DivRule, GateUp, Projection, Qdq, Quantiser, RowError, TiledRow, Width,
        amax_scale, amax_scale_recip, div_recip, div_true, project_exact, qdq_rows, quantise_tile,
        silu_mul_bf16,
    };
    use rivoli_core::num::{f32_to_e4m3, silu};

    /// The source's quantiser on `w`-wide tiles.
    fn tiles_of(w: usize) -> Quantiser {
        Quantiser {
            tile: Width(w),
            ..AS_WRITTEN
        }
    }

    /// The dequantised row as bit patterns, so a comparison separates -0 from +0.
    fn dequantised(q: &Qdq, tile: usize) -> Vec<u32> {
        q.dequantised(tile).iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn scale_is_amax_over_448_and_the_two_rules_differ() {
        // 448 / 448 = 1 and 1.75 / 448 = (7/4) / (7·2^6) = 2^-8, both exact in fp32.
        assert_eq!(amax_scale(&[0.5, -448.0, 3.0]), 1.0);
        assert_eq!(amax_scale(&[1.75, -1.0]), 2f32.powi(-8));
        // fl(1/448) = 2^-6·fl(1/7) carries a relative error near 2^-25, so `a·fl(1/448)` is
        // not the correctly rounded `a/448` for some bf16 a. Search the 256 bf16 values in
        // [1, 4); a zero count would make this test vacuous, so the count itself is the claim.
        let differ = (0u32..256)
            .map(|i| f32::from_bits((0x3f80 + i) << 16))
            .filter(|&a| amax_scale(&[a]) != amax_scale_recip(&[a]))
            .count();
        assert!(differ > 0, "no bf16 amax in [1, 4) separates the two rules");
    }

    #[test]
    fn zero_tile_has_zero_scale_and_zero_codes() {
        let tile = [0.0f32; 4];
        let q = qdq_rows(&tile, tiles_of(4));
        // amax 0 → scale 0 (no floor); divisor is the 1e-12 guard, 0 / 1e-12 = +0 → 0x00.
        assert_eq!(q.scales, [0.0]);
        assert_eq!(q.codes, [0u8; 4]);
        assert_eq!(dequantised(&q, 4), [0; 4]);
    }

    #[test]
    fn tiny_amax_divides_by_the_guard_and_multiplies_back_by_the_scale() {
        let x = 2f32.powi(-40);
        let q = qdq_rows(&[x; 4], tiles_of(4));
        // scale = 2^-40 / 448 = 2^-46 · (1/7). fl(1/7) = 0x3E124925 (exponent -3, mantissa
        // 0x124925), so the scale is exponent -49 (biased 78 = 0x4E), same mantissa:
        // 0x4E << 23 | 0x124925 = 0x27124925 ≈ 2.03e-15, far below the 1e-12 guard.
        assert_eq!(q.scales[0].to_bits(), 0x2712_4925);
        // x / fl(1e-12) = 2^-40 / (1.0995116·2^-40) ≈ 0.909495. In e4m3's [0.5, 1) binade the
        // step is 1/16: 0.909495·16 ≈ 14.55, nearest 15 (no tie) → 15/16 = 1.875·2^-1,
        // exponent field -1 + 7 = 6, mantissa 7 → 0x37.
        assert_eq!(f32_to_e4m3(x / 1e-12), 0x37);
        assert_eq!(q.codes, [0x37; 4]);
        // value = 0.9375 · scale. Scale significand 0x924925 = 9,586,981 (·2^-72);
        // ·15 = 143,804,715 (·2^-76); /16 → 8,987,794.6875, RNE up to 8,987,795 (·2^-72),
        // in [2^23, 2^24) so exponent stays -49; mantissa 8,987,795 − 2^23 = 599,187 =
        // 0x092493 → bits 0x27092493.
        assert_eq!(dequantised(&q, 4), [0x2709_2493; 4]);
    }

    #[test]
    fn the_amax_element_quantises_to_448_with_its_sign() {
        // Exact: -1.75 / 2^-8 = -448 → sign | 0x7e = 0xfe.
        let mut codes = [0u8; 2];
        quantise_tile(&[-1.75, 0.5], AS_WRITTEN, &mut codes);
        assert_eq!(codes[0], 0xfe);
        // Inexact: 3 / fl(3/448) lies within 448·(1 ± 2^-23), which rounds or saturates to
        // 448 either way → 0x7e.
        quantise_tile(&[3.0, -1.0], AS_WRITTEN, &mut codes);
        assert_eq!(codes[0], 0x7e);
    }

    #[test]
    fn ties_round_to_the_even_code() {
        // Scale 2^-8 (amax 1.75), so x / scale = x · 2^8 exactly. In the binade of 1.0 the e4m3
        // step is 1/8: 1.0 = 0x38 (exp 7, m 0), 1.125 = 0x39, 1.25 = 0x3a.
        // 1.0625 = midpoint of 0x38 / 0x39 → even mantissa 0 → 0x38.
        // 1.1875 = midpoint of 0x39 / 0x3a → even mantissa 2 → 0x3a.
        let s = 2f32.powi(-8);
        let tile = [1.75, 1.0625 * s, 1.1875 * s, -1.1875 * s];
        let mut codes = [0u8; 4];
        quantise_tile(&tile, AS_WRITTEN, &mut codes);
        assert_eq!(codes[1..], [0x38, 0x3a, 0xba]);
    }

    #[test]
    fn qdq_rows_keeps_one_scale_per_row_and_tile() {
        // Tile amaxes 448, 1.75, 224, 0.4375 → scales 1, 2^-8, 2^-1, 2^-10 (each a power-of-two
        // multiple of 7 over 448 = 7·2^6, so exact).
        let x = [
            [448.0, 1.0, 0.0, -2.0, 0.5, -1.75, 1.0, 0.25],
            [-224.0, 3.0, 0.0, 1.0, 0.4375, 0.25, -0.125, 0.0],
        ]
        .concat();
        let q = qdq_rows(&x, tiles_of(4));
        assert_eq!(q.scales, [1.0, 2f32.powi(-8), 0.5, 2f32.powi(-10)]);
        assert_eq!(q.codes.len(), 16);
    }

    #[test]
    fn subnormal_ties_round_to_even() {
        // Scale 1.0 (the 448 sets the amax), so the quotient is the element itself. e4m3's
        // subnormal step is 2^-9: 2^-10 is halfway between codes 0 and 1 and goes to 0;
        // 3·2^-10 is halfway between 1 and 2 and goes to 2; 5·2^-10 is halfway between 2 and
        // 3 and goes to 2. Half-away-from-zero would give 1, 2, 3.
        let tile = [
            448.0,
            2f32.powi(-10),
            3.0 * 2f32.powi(-10),
            5.0 * 2f32.powi(-10),
        ];
        let mut codes = [0xffu8; 4];
        quantise_tile(&tile, AS_WRITTEN, &mut codes);
        assert_eq!(codes, [0x7e, 0x00, 0x02, 0x02]);
    }

    #[test]
    fn projection_charges_each_tile_its_own_mass() {
        // e4m3 codes (exponent bias 7, 3 mantissa bits): 0x30 = 0.5, 0x38 = 1, 0x3c = 1.5,
        // 0x40 = 2, 0x48 = 4, 0xb8 = -1.
        let a = TiledRow {
            codes: &[0x38, 0x40, 0x3c, 0xb8],
            scales: &[0.5, 0.25],
        };
        let w = TiledRow {
            codes: &[0x40, 0xb8, 0x48, 0x30],
            scales: &[4.0, 2.0],
        };
        // Tile 0: a = [1, 2], w = [2, -1]: dot 2 - 2 = 0, Σ|·| = 4, a_s·b_s = 0.5·4 = 2
        //   → value 0, mass 8.
        // Tile 1: a = [1.5, -1], w = [4, 0.5]: dot 6 - 0.5 = 5.5, Σ|·| = 6.5, a_s·b_s = 0.5
        //   → value 2.75, mass 3.25.
        // Sum: value 2.75, mass 11.25. Cancellation makes mass > |value|, and the per-tile
        // weighting differs from (Σ scales)·(Σ|·|) = 2.5·10.5 = 26.25.
        assert_eq!(
            project_exact(a, w, Width(2)),
            Ok(Projection {
                value: 2.75,
                mass: 11.25,
                tiles: 2,
            })
        );
    }

    #[test]
    fn bound_is_eight_wmma_constants_plus_one_rounding_per_tile_and_two() {
        // C = 2^-20, so 8·C = 2^-17; at M = 2^20 that term is 2^3 = 8. The rounding term is
        // (tiles + 2)·2^-24·2^20 = (tiles + 2)/16: 4/16 = 0.25 at 2 tiles, 8/16 = 0.5 at 6.
        // Every term is a power-of-two multiple of a small integer, so the sums are exact.
        let at = |tiles| Projection {
            value: 0.0,
            mass: 2f64.powi(20),
            tiles,
        };
        assert_eq!([at(2).bound(), at(6).bound()], [8.25, 8.5]);
    }

    /// One `block`-wide tile at scale 1.0 on each side.
    fn one_tile(a: &[u8], w: &[u8]) -> Result<Projection, RowError> {
        project_exact(
            TiledRow {
                codes: a,
                scales: &[1.0],
            },
            TiledRow {
                codes: w,
                scales: &[1.0],
            },
            Width(a.len()),
        )
    }

    #[test]
    fn a_tile_sum_heavy_in_448_is_exact() {
        // Codes: 0x01 = 2^-9 (subnormal, mantissa 1), 0x7e = 448 (exp 15, m 6: 1.75·2^8),
        // 0xfe = -448. Element 0 is 2^-9 · 2^-9 = 2^-18, summed FIRST so every later partial
        // carries it. Elements 1..=127 pair a = +448 (odd index, 64 of them) or -448 (even
        // index, 63 of them) with w = 448. In units of 2^-18, 448² = 200,704 is
        // 200,704·2^18 units, so value = (64 − 63)·200,704·2^18 + 1 = 52,613,349,377 and
        // mass = 127·200,704·2^18 + 1 = 6,681,895,370,753. Both are below 2^53, so the f64
        // path must hit them exactly; fp32 would drop the trailing 1 (it needs 36 bits).
        let a: Vec<u8> = (0..128)
            .map(|i| match i {
                0 => 0x01,
                _ if i % 2 == 1 => 0x7e,
                _ => 0xfe,
            })
            .collect();
        let w: Vec<u8> = (0..128).map(|i| if i == 0 { 0x01 } else { 0x7e }).collect();
        let units = 2f64.powi(18);
        let expected: [i64; 2] = [52_613_349_377, 6_681_895_370_753];
        assert_eq!(
            one_tile(&a, &w).map(|p| [p.value * units, p.mass * units]),
            Ok(expected.map(|u| u as f64))
        );
    }

    #[test]
    #[should_panic(expected = "not a positive number (0) of tiles")]
    fn a_zero_tile_row_is_refused() {
        let empty = TiledRow {
            codes: &[],
            scales: &[],
        };
        let _ = project_exact(empty, empty, Width(128));
    }

    /// The device's NaN codes, whatever NaN sign this host's division returns: a NaN input keeps
    /// its sign, `±inf / inf` is the negative NaN, a finite `x / inf` is ±0.
    #[test]
    fn a_nan_keeps_its_sign_and_an_invalid_quotient_is_the_negative_nan() {
        // The amax skips the NaNs: 448 sets scale 1, so -448 → 0xfe and 0.5 (exp 6, m 0) → 0x30.
        let mut c = [0u8; 4];
        let scale = quantise_tile(&[f32::NAN, -f32::NAN, -448.0, 0.5], AS_WRITTEN, &mut c);
        assert_eq!((scale, c), (1.0, [0x7f, 0xff, 0xfe, 0x30]));
        // amax inf → scale inf, so ±inf / inf is invalid and ±1 / inf is ±0.
        let tile = [f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0];
        quantise_tile(&tile, AS_WRITTEN, &mut c);
        assert_eq!(c, [0xff, 0xff, 0x00, 0x80]);
    }

    #[test]
    fn a_nan_code_is_the_rows_error() {
        // 0xff is -NaN (exp 15, m 7 with the sign set); 0x7f is its positive twin.
        assert_eq!(
            one_tile(&[0x38, 0xff], &[0x38, 0x38]),
            Err(RowError::NanCode(0xff))
        );
        assert_eq!(
            one_tile(&[0x38, 0x38], &[0x7f, 0x38]),
            Err(RowError::NanCode(0x7f))
        );
    }

    #[test]
    fn element_division_and_its_reciprocal_give_different_codes() {
        // Found by reasoning, no search: put the true quotient exactly on an e4m3 tie whose
        // even neighbour is BELOW it, and pick a divisor whose fp32 reciprocal is rounded UP
        // by nearly half an ulp, so the reciprocal product lands above the tie.
        // Divisor 7: 1/7·2^26 = 9,586,980.571 → fl(1/7) = 9,586,981·2^-26 (0x3E124925),
        // rounded up. Quotient 1.8125, midway between e4m3 1.75 (exp 7, m 6: 0x3e) and 1.875
        // (m 7: 0x3f); x = 1.8125·7 = 12.6875 = 203/16, fp32-exact.
        // The tile's amax 3136 = 448·7 sets the divisor 7 exactly.
        // True: 12.6875 / 7 = 1.8125 exactly, a tie → even mantissa 6 → 0x3e.
        // Reciprocal: 203·9,586,981 = 1,946,157,143 (·2^-30), and 1.8125·2^30 =
        // 1,946,157,056, so the exact product is 87 units of 2^-30 above the tie. The fp32
        // ulp there is 2^-23 = 128 units; 87 > 64 rounds up to 1.8125 + 2^-23, past the tie
        // → 0x3f.
        let code = |div: DivRule| {
            let mut c = [0u8; 2];
            quantise_tile(
                &[3136.0, 12.6875],
                Quantiser::with_rules(amax_scale, div),
                &mut c,
            );
            c[1]
        };
        assert_eq!([code(div_true), code(div_recip)], [0x3e, 0x3f]);
    }

    #[test]
    fn silu_mul_rounds_twice() {
        // silu(1) = 1/(1 + e^-1) = 0.73105858; f32 error near 6e-8 moves nothing below.
        // bf16 step in [0.5, 1) is 2^-8: 0.73105858·256 = 187.151 → 187 → sb = 187/256.
        // u = 1 + 2^-7 = 129/128 (bf16-exact: sign 0, exp 0x7f, mantissa 1 → 0x3F81; g = 1.0
        // → 0x3F80). Twice: sb·u = 24123/32768; ·256 = 188.46 → 188 → 188/256 = 0.734375 =
        // 1.46875·2^-1 → bf16 bits 0x3F3C.
        // Once: 0.73105858·129/128 = 0.73677; ·256 = 188.61 → 189 → 0x3F3D. Both sit over
        // 0.04 grid steps from a midpoint, so neither depends on the SiLU formula's ulp.
        // Returning bf16 bits (not f32) keeps the comparison on the 16-bit pattern directly.
        let pair = GateUp {
            gate: Bf16(0x3F80),
            up: Bf16(0x3F81),
        };
        assert_eq!(silu_mul_bf16(pair, silu), Bf16(0x3F3C));
    }
}
