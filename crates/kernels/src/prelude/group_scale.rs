//! A block quantiser's group scale as the round trip spends it (`actquant::act_quant_roundtrip_by`),
//! and the two rules that derive it from the group's amax: `kernel.py::act_quant`'s power of two
//! (`act_quant_f8_prefix`) and first-party W8A8's amax division (`act_quant_f8_amax_prefix`).

use super::actquant::{FP8_MAX, FP8_MAX_INV, fast_round_scale};
use super::llvm::maxnum;

/// A group's scale as the round trip spends it: the element is divided by `div` and its decoded
/// code multiplied by `mul`. The power-of-two rule's two are one value ([`pow2_scales`]);
/// first-party's amax rule divides by the guarded scale and multiplies back by the unguarded
/// one ([`amax_div_scales`]).
#[derive(Clone, Copy)]
pub struct GroupScale {
    pub div: f32,
    pub mul: f32,
}

/// `kernel.py::act_quant`'s scale: one power of two, divisor and multiplier both.
#[inline(always)]
pub fn pow2_scales(amax: f32) -> GroupScale {
    let s = fast_round_scale(amax, FP8_MAX_INV);
    GroupScale { div: s, mul: s }
}

/// `tl.maximum(a_s, 1e-12)`'s guard: it bounds the DIVISOR only.
pub const AMAX_DIV_GUARD: f32 = 1e-12;

/// First-party's per-tile scale, hub `utils.py:440-441` at kernels-community/finegrained-fp8
/// @ 3c8fcc86: `a_s = amax / 448` by a true fp32 division, unfloored (an all-zero tile has
/// scale 0), spent as divisor `max(a_s, 1e-12)` and multiplier `a_s` because the consumer
/// multiplies back by the unguarded `a_s` (`dot · a_s`). The W8A8 golden's bitwise codes and
/// scales select the true division over `amax · fl(1/448)` (T0,
/// `crates/oracles/tests/w8a8_anchor/rules.rs`); `rivoli_oracles::tileq::AS_WRITTEN` is the
/// spec. `maxnum` is `f32::max` there: `s` is never NaN, because the amax skips NaNs.
#[inline(always)]
pub fn amax_div_scales(amax: f32) -> GroupScale {
    let s = amax / FP8_MAX;
    GroupScale {
        div: maxnum(s, AMAX_DIV_GUARD),
        mul: s,
    }
}
