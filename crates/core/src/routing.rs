//! MoE routing, host-pure — INV-1's subject. `route_into` is a pure function of
//! `(gate logits, bias, top_k, scoring)`; the residency layer cannot even be named from
//! this crate, so "routing never consults the cache" is enforced by the DAG before any
//! test asserts it. Ported from the old tree's `math.rs` routing half (`wt/glimmer-s2`
//! @ 6b7f496); the conversions and `Scoring` went to `num.rs` earlier, the frozen
//! `route_into_pre` photograph travels here with its argued exemption.

use crate::num::Scoring;

mod row;
pub use row::RowRouter;

pub fn softmax(v: &mut [f32]) {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    if sum > 0.0 {
        for x in v.iter_mut() {
            *x /= sum;
        }
    }
}

/// Indices of the `k` largest values, descending by value, with index as a
/// deterministic tiebreak. `k` is clamped to `scores.len()`. Partitions with
/// `select_nth_unstable` (≈O(n)) and sorts only the `k` selected, instead of a
/// full O(n log n) sort of all n — on the per-token MoE path n=256, k=8.
///
/// Test-only: production routes through [`topk_into`] (zero per-call allocation);
/// this Vec-returning form survives only as an ergonomic oracle for unit tests
/// (here and in `moe.rs`).
#[cfg(test)]
pub fn topk(scores: &[f32], k: usize) -> Vec<usize> {
    let mut out = Vec::new();
    topk_into(scores, k, &mut out);
    out
}

/// Like [`topk`] but fills a caller-owned buffer (reused across calls, so the
/// per-token MoE router allocates nothing). `out` doubles as the index
/// workspace: filled with `0..n`, partitioned, truncated to `k`, sorted.
pub fn topk_into(scores: &[f32], k: usize, out: &mut Vec<usize>) {
    let k = k.min(scores.len());
    out.clear();
    if k == 0 {
        return;
    }
    out.extend(0..scores.len());
    // value-desc, index-asc tiebreak — deterministic across runs.
    let cmp = |a: &usize, b: &usize| {
        scores[*b]
            .partial_cmp(&scores[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    };
    if k < out.len() {
        out.select_nth_unstable_by(k - 1, cmp);
        out.truncate(k);
    }
    out.sort_by(cmp);
}

/// The "how" half of INV-1's input tuple: how many experts to take, and which affinity to
/// score the gate logits with. One value because both arrive together from the model
/// config, and neither may ever arrive from residency.
#[derive(Debug, Clone, Copy)]
pub struct RoutePolicy {
    pub top_k: usize,
    pub scoring: Scoring,
}

/// The router's per-token workspace, borrowed as ONE value. The caller owns all three
/// buffers for the life of the decode — that is what makes routing allocate nothing per
/// token — and never hands over one without the others, so they travel as a single
/// argument (which is also what keeps `route_into` inside CodeScene's argument budget,
/// 2026-08-15).
pub struct RouteScratch<'a> {
    /// `policy.scoring` applied to each gate logit.
    pub scores: &'a mut [f32],
    /// `scores + bias` — the vector the top-k actually selects on.
    pub choice: &'a mut [f32],
    /// The selected expert ids, `choice`-descending. Cleared and refilled per call.
    pub sel: &'a mut Vec<usize>,
}

/// Host MoE routing: score the gate logits into `out.scores`, add the router `bias` into
/// `out.choice`, and select the top-`policy.top_k` into `out.sel`. A free fn whose scratch
/// borrows are bundled but still disjoint from `bias`, so the GPU engine can borrow `bias`
/// out of `&Pin` while it mutably borrows its own routing scratch. Lives here, not in
/// `gpu.rs`, because it is pure host math and testable without a backend.
///
/// **Routing does not consult the cache, and that is now a load-bearing property.** The
/// `top-m` cache-conditional substitution (arXiv:2412.00099) that used to live here was
/// removed 2026-07-30: it cost +3.63% perplexity on int3-vq and failed outright on int4 at
/// +12.7%. Because selection is now a pure function of (logits, bias, top_k), any cache
/// change — policy, budget, placement — is output-bit-identical by construction. That is
/// the acceptance test every cache change is held to, and re-introducing residency here
/// would silently give it up. See docs/investigations/cache-conditional-routing.md for the retirement record.
pub fn route_into(gate_logits: &[u8], bias: &[f32], policy: RoutePolicy, out: RouteScratch<'_>) {
    let RouteScratch {
        scores,
        choice,
        sel,
    } = out;
    for (s, c) in gate_logits.chunks_exact(4).zip(scores.iter_mut()) {
        *c = policy
            .scoring
            .apply(f32::from_le_bytes([s[0], s[1], s[2], s[3]]));
    }
    for ((c, &s), &b) in choice.iter_mut().zip(scores.iter()).zip(bias) {
        *c = s + b;
    }
    topk_into(choice, policy.top_k, sel);
}

/// The reference implementations' renormalisation guard, `Σ + 1e-20` (Inkling's T5 epsilon,
/// GLM's `norm_topk_prob` branch). An f32 literal on both arms; the type is part of the bits.
const REF_GUARD: f32 = 1e-20;

/// How a guarded arm turns its picks' scores into routing weights. The float op order IS the
/// bits: `s · (scale / Σ)` and `(s / Σ) · scale` differ in the last ulp, so each arm names its
/// own and [`weigh`] reproduces it exactly. The arms that refuse a dead sum instead of guarding
/// it (K3, V4, V4.1, DSpark) call [`weigh_refusing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Guard {
    /// `s · (scale / (Σ + 1e-20))`, one factor per row (Inkling).
    Factor,
    /// `(s / (Σ + 1e-20)) · scale`, normalise first (GLM with `norm_topk_prob`).
    Divide,
    /// `s · scale`, no renormalisation (GLM without `norm_topk_prob`).
    Off,
}

/// One row's score-to-weight map, computed once from the picks and applied per expert score.
#[derive(Debug, Clone, Copy)]
pub enum Combine {
    /// `s · factor`.
    Times(f32),
    /// `(s / sum) · scale`.
    DivTimes { sum: f32, scale: f32 },
}

impl Combine {
    pub fn of(self, score: f32) -> f32 {
        match self {
            Self::Times(f) => score * f,
            Self::DivTimes { sum, scale } => score / sum * scale,
        }
    }

    /// Zero `out` (indexed by absolute expert id), then write each pick's weight. The zeros
    /// matter: an expert kernel skips a zero weight, so a wrongly-computed launch range adds
    /// nothing instead of a stale weight.
    pub fn scatter(self, picks: Picks<'_>, out: &mut [f32]) {
        out.fill(0.0);
        for &e in picks.sel {
            out[e] = self.of(picks.scores[e]);
        }
    }
}

/// One row's routing outcome as the weight math reads it: the affinities and the experts
/// picked from them. `scores` must be the UNBIASED affinities, never `choice` — the bias
/// steers selection only — and `sel` keeps pick order, which is part of the bits.
#[derive(Debug, Clone, Copy)]
pub struct Picks<'a> {
    /// Per-expert affinity, indexed by absolute expert id.
    pub scores: &'a [f32],
    /// The picked expert ids, in pick order (repeats allowed: a hash table can repeat).
    pub sel: &'a [usize],
}

impl Picks<'_> {
    /// The picks' scores summed in pick order.
    fn sum(self) -> f32 {
        self.sel.iter().map(|&e| self.scores[e]).sum()
    }
}

/// The model's routed scaling factor (`routed_scaling_factor` / `route_scale` in the configs):
/// the constant every routed expert weight is multiplied by after any renormalisation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouteScale(pub f32);

/// A guarded arm's map for `picks`. Total: every guard yields a map.
pub fn weigh(picks: Picks<'_>, RouteScale(scale): RouteScale, guard: Guard) -> Combine {
    match guard {
        Guard::Factor => Combine::Times(scale / (picks.sum() + REF_GUARD)),
        Guard::Divide => Combine::DivTimes {
            sum: picks.sum() + REF_GUARD,
            scale,
        },
        Guard::Off => Combine::Times(scale),
    }
}

/// `s · (scale / Σ)`, refusing a non-positive or non-finite `Σ`: on real weights it means the
/// forward pass already produced garbage, and decoding on through a guard division is how that
/// garbage becomes fluent text. The caller prefixes its coordinates (layer, row).
pub fn weigh_refusing(picks: Picks<'_>, RouteScale(scale): RouteScale) -> anyhow::Result<Combine> {
    let sum = picks.sum();
    anyhow::ensure!(
        sum > 0.0 && sum.is_finite(),
        "routing weights sum to {sum} over {} picks",
        picks.sel.len()
    );
    Ok(Combine::Times(scale / sum))
}

/// [`weigh_refusing`]'s map, [`Combine::scatter`]ed into `out` — the dense per-expert weight
/// row the `.f4` arms and K3 launch from.
pub fn weigh_into(picks: Picks<'_>, scale: RouteScale, out: &mut [f32]) -> anyhow::Result<()> {
    weigh_refusing(picks, scale).map(|w| w.scatter(picks, out))
}

/// Append each of `picks` not already in `union`, keeping first-occurrence order — the order
/// the experts are dispatched in. A linear scan: a union holds at most `rows · top_k` ids
/// (a few dozen on every arm), where a per-expert bitmap would clear `n_experts` flags.
pub fn extend_union(union: &mut Vec<usize>, picks: impl IntoIterator<Item = usize>) {
    for e in picks {
        if !union.contains(&e) {
            union.push(e);
        }
    }
}

/// Host math, backend-free by construction: top-k determinism, the flash-softmax
/// recurrence the attention kernel implements, the three narrowing conversions, and the
/// INV-1 routing-purity property at the bottom.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::{
        bf16_to_f32, e4m3_to_f32, f32_to_bf16, f32_to_e4m3, f32_to_f16, sigmoid, sqrt_softplus,
    };

    /// `sqrt(softplus(x))` against values computed from the reference's
    /// `F.softplus(x).sqrt()`, plus the two properties that make it safe to swap in
    /// for sigmoid: it never returns NaN on the f32 range gate logits can reach, and
    /// it is monotonic (so top-k on it is top-k on the raw logits).
    #[test]
    fn sqrt_softplus_matches_the_reference_and_is_monotonic() {
        for (x, want) in [
            (0.0f32, 0.832_554_6f32), // sqrt(ln 2) = sqrt(0.693147)
            (1.0, 1.145_976_7),       // sqrt(ln(1+e)) = sqrt(1.313262)
            (-1.0, 0.559_698_1),      // sqrt(ln(1+1/e)) = sqrt(0.313262)
            (10.0, 3.162_284_6),      // sqrt(10.0000454)
            (-10.0, 0.006_737_9),     // sqrt(4.539889e-5)
        ] {
            let got = sqrt_softplus(x);
            assert!(
                (got - want).abs() < 1e-5,
                "sqrt_softplus({x}) = {got}, want {want}"
            );
        }
        // The naive ln(1+exp(x)) overflows to inf here; the stable form must not.
        for x in [100.0f32, 1e4, f32::MAX] {
            assert!(sqrt_softplus(x).is_finite(), "overflowed at {x}");
        }
        for x in [-1e4f32, -1e30, f32::MIN] {
            let v = sqrt_softplus(x);
            assert!(v.is_finite() && v >= 0.0, "underflowed to {v} at {x}");
        }
        let mut prev = f32::NEG_INFINITY;
        for i in -2000..2000 {
            let v = sqrt_softplus(i as f32 * 0.05);
            assert!(v >= prev, "not monotonic at {i}");
            prev = v;
        }
    }

    /// The scoring function is part of routing's pure input tuple, so changing it
    /// must change the selection and nothing else about the mechanism. Sigmoid is
    /// bounded in (0,1) and sqrt-softplus is not — a bias trained against one scale
    /// applied to the other is exactly the silent-wrong-experts failure.
    #[test]
    fn scoring_choice_changes_selection_not_shape() {
        let mut r = Rng(0xC0FF_EE01);
        let (g, bias) = gate_and_bias(&mut r, 256);
        let mut differed = 0;
        for &k in &[1usize, 6, 8] {
            // One call site, so ONLY the `Scoring` can differ between the two runs.
            let run = |scoring| {
                let (mut s, mut c, mut sel) = (vec![0.0; 256], vec![0.0; 256], Vec::new());
                let scratch = RouteScratch {
                    scores: &mut s,
                    choice: &mut c,
                    sel: &mut sel,
                };
                route_into(&g, &bias, RoutePolicy { top_k: k, scoring }, scratch);
                (s, sel)
            };
            let (s1, sel1) = run(Scoring::Sigmoid);
            let (s2, sel2) = run(Scoring::SqrtSoftplus);
            // The shape is the part that must NOT move with the scoring function.
            assert_eq!(sel1.len(), k);
            assert_eq!(sel2.len(), k);
            // The ranges are the part that does. Reported as the offending VALUE rather
            // than a bare bool, because "sigmoid escaped (0,1)" alone does not say by
            // how much, and a bias trained against one scale applied to the other is the
            // silent-wrong-experts failure this test exists for.
            let escaped = s1.iter().find(|v| !(0.0..=1.0).contains(*v));
            assert_eq!(escaped, None, "sigmoid escaped (0,1)");
            let unbounded = s2.iter().find(|v| !v.is_finite() || **v < 0.0);
            assert_eq!(unbounded, None, "sqrt-softplus not finite or negative");
            if sel1 != sel2 {
                differed += 1;
            }
        }
        assert!(
            differed > 0,
            "sigmoid and sqrt-softplus selected identically at every k — \
             the scoring parameter is not reaching the selection"
        );
    }

    #[test]
    fn topk_picks_largest_with_stable_tiebreak() {
        let s = [0.1f32, 0.9, 0.5, 0.9];
        // two 0.9s at idx 1 and 3 → lower index first.
        assert_eq!(topk(&s, 3), vec![1, 3, 2]);
        assert_eq!(topk(&s, 10), vec![1, 3, 2, 0]);
    }

    /// The MLA attention kernel (crates/kernels/src/attn/mla.rs) replaces the reference two-pass
    /// softmax with a single-pass flash recurrence. The scalar oracle only ever
    /// runs at test-scale context, so this locks — GPU-free, in CI — that the two
    /// forms agree at the 200k regime the kernel actually targets, where the
    /// online rescaling accumulates over the most steps. Mirrors the kernel's
    /// reduction (score → weighted value) with a scalar value per token.
    #[test]
    fn online_softmax_matches_two_pass_at_200k() {
        let n = 200_000usize;
        // Deterministic scores/values (no rand; no Math.random drift).
        let mut st = 0x243f_6a88_85a3_08d3u64;
        let mut next = || {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (st >> 33) as f32 / (1u64 << 31) as f32 - 1.0 // [-1, 1)
        };
        let s: Vec<f32> = (0..n).map(|_| next() * 8.0).collect(); // spread scores
        let v: Vec<f32> = (0..n).map(|_| next()).collect();

        // Two-pass reference: softmax(s) then Σ p_t·v_t.
        let mut p = s.clone();
        softmax(&mut p);
        let two_pass: f32 = p.iter().zip(&v).map(|(&pi, &vi)| pi * vi).sum();

        // Flash online form (as in mla_latent_attend): running max/sum/acc.
        let (mut m, mut l, mut acc) = (f32::NEG_INFINITY, 0.0f32, 0.0f32);
        for (&si, &vi) in s.iter().zip(&v) {
            let m_new = m.max(si);
            let corr = (m - m_new).exp();
            let pi = (si - m_new).exp();
            l = l * corr + pi;
            acc = acc * corr + pi * vi;
            m = m_new;
        }
        let online = acc / l;

        assert!(
            (online - two_pass).abs() <= 1e-4,
            "online={online} two_pass={two_pass} diff={}",
            (online - two_pass).abs()
        );
    }

    #[test]
    fn bf16_known_patterns_and_rne() {
        // Narrowing: exact high-16-bit truncation for representable values, and
        // round-to-nearest-even at the tie — 1.0 + 2^-8 sits exactly between two
        // bf16 values; the even neighbour is 1.0 (mantissa LSB 0), so it rounds
        // DOWN to 0x3f80 rather than up to 0x3f81, and just past the tie it rounds
        // up to the odd neighbour. Inf survives.
        for (x, want) in [
            (0.0f32, 0x0000u16),
            (1.0, 0x3f80),
            (-2.0, 0xc000),
            (1.0 + 2f32.powi(-8), 0x3f80),
            (1.0 + 2f32.powi(-8) + 2f32.powi(-16), 0x3f81),
            (f32::INFINITY, 0x7f80),
        ] {
            assert_eq!(f32_to_bf16(x), want, "f32_to_bf16({x})");
        }
        // Widening back is a pure low-16 zero-fill, so it is exact for every pattern.
        // These pin that the pattern sits in the HIGH half — the whole of the layout.
        for (bits, want) in [(0x3f80u16, 1.0f32), (0xc000, -2.0), (0x7f80, f32::INFINITY)] {
            assert_eq!(bf16_to_f32(bits), want, "bf16_to_f32({bits:#06x})");
        }
        // NaN is the one pattern `==` cannot state: it must stay a NaN rather than
        // truncate into an Inf, which is exactly where `half` differs from the
        // hand-rolled RNE it replaced.
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());
    }

    /// `f32_to_f16` is IEEE binary16 round-to-nearest-even. Written against the FORMAT,
    /// not against the hand-rolled RNE it replaced: an implementation-vs-implementation
    /// test proves agreement, which is not the property anyone needs. Every claim here is
    /// one the HIP `__float2half` the codebook is decoded with must also satisfy.
    #[test]
    fn fp16_is_ieee_rne() {
        // 1. EVERY representable fp16 survives a round trip through f32 — 65,536 values,
        //    so this covers all 1,024 subnormals, both zeros and both infinities. A
        //    narrowing bug in any exponent range shows up here as a changed pattern.
        for bits in 0u32..=0xffff {
            let b = bits as u16;
            let v = half::f16::from_bits(b).to_f32();
            if v.is_nan() {
                continue; // NaN payload is not preserved by design; excluded above too
            }
            assert_eq!(f32_to_f16(v), b, "round trip failed for f16 bits {b:#06x}");
        }
        // Claims 2-5 are all one shape — an input and the bits it must produce — so they
        // ride one table, each group keeping the argument that motivates its rows. A
        // failure names the input, which a wall of bare `assert_eq!` lines does not.
        for (x, want) in [
            // 2. Ties round to EVEN, in both directions. 1.0 + 2^-11 sits exactly between
            //    1.0 (0x3c00, mantissa LSB 0) and the next fp16 up (0x3c01), so it rounds
            //    DOWN; the tie above 0x3c01 rounds UP to the even 0x3c02.
            (1.0 + 2f32.powi(-11), 0x3c00u16),
            (1.0 + 2f32.powi(-11) + 2f32.powi(-20), 0x3c01),
            (1.0 + 2f32.powi(-10) + 2f32.powi(-11), 0x3c02),
            // 3. Overflow saturates to inf, and only past the last tie: 65504 is
            //    fp16::MAX, the tie at 65520 rounds up to inf, and just under it rounds
            //    back to MAX. A true infinity lands on the same code as the saturation.
            (65504.0, 0x7bff),
            (65519.0, 0x7bff),
            (65520.0, 0x7c00),
            (f32::INFINITY, 0x7c00),
            // 4. Underflow through the subnormals: 2^-24 is the smallest positive
            //    subnormal, 2^-25 is its tie and rounds to the even neighbour ZERO, and
            //    just above the tie rounds up to it. Sign is preserved on the way to
            //    zero — the last row is NEGATIVE zero, not 0x0000.
            (2f32.powi(-24), 0x0001),
            (2f32.powi(-25), 0x0000),
            (2f32.powi(-25) + 2f32.powi(-40), 0x0001),
            (-2f32.powi(-30), 0x8000),
            // 5. The subnormal/normal seam: 2^-14 is the smallest NORMAL, and the largest
            //    subnormal is one step below it. Off-by-one in the shift lands here.
            (2f32.powi(-14), 0x0400),
            (2f32.powi(-14) - 2f32.powi(-24), 0x03ff),
        ] {
            assert_eq!(f32_to_f16(x), want, "f32_to_f16({x}) want {want:#06x}");
        }
    }

    #[test]
    fn e4m3_roundtrip_and_known_values() {
        // Exact power-of-two and simple mantissa values round-trip bit-exact.
        for &(x, want) in &[
            (0.0f32, 0.0f32),
            (1.0, 1.0),
            (-2.0, -2.0),
            (448.0, 448.0),   // max normal
            (1.5, 1.5),       // 1 + 4/8
            (0.0625, 0.0625), // 2^-4
        ] {
            let r = e4m3_to_f32(f32_to_e4m3(x));
            assert_eq!(r, want, "{x} -> {r}");
        }
        // Saturation, not inf/NaN, past the max.
        assert_eq!(e4m3_to_f32(f32_to_e4m3(1000.0)), 448.0);
        assert_eq!(e4m3_to_f32(f32_to_e4m3(-1000.0)), -448.0);
        // In-range values land within e4m3's ~2^-3 relative step.
        for &x in &[0.3f32, -1.7, 12.5, 100.0, 0.011, -55.0] {
            let r = e4m3_to_f32(f32_to_e4m3(x));
            let tol = x.abs() * 0.07 + 1e-3; // 3 mantissa bits ≈ 6.25% + subnormal floor
            assert!((r - x).abs() <= tol, "{x} -> {r} (tol {tol})");
        }
        // NaN maps to the e4m3 NaN code and back to NaN.
        assert!(e4m3_to_f32(f32_to_e4m3(f32::NAN)).is_nan());
    }

    // --- routing purity (INV-1) -------------------------------------------------------

    /// Deterministic xorshift, local on purpose: `tests/kernel.rs`'s `Lcg` is another
    /// file's helper and is under repair, and a randomized regression test must not
    /// inherit someone else's generator bug.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        /// A logit in [-8, 8) — the router's actual range, wide enough that exact ties
        /// are rare but not impossible (so the index-asc tiebreak still gets exercised).
        fn logit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / 1_048_576.0 - 8.0
        }
    }

    /// One decision's worth of inputs: `n` gate logits as LE bytes, plus a router bias.
    fn gate_and_bias(r: &mut Rng, n: usize) -> (Vec<u8>, Vec<f32>) {
        let mut g = Vec::with_capacity(n * 4);
        for _ in 0..n {
            g.extend_from_slice(&r.logit().to_le_bytes());
        }
        // The load-balancing bias is small next to the sigmoid it shifts.
        (g, (0..n).map(|_| r.logit() * 0.05).collect())
    }

    // jscpd:ignore-start
    //
    // BEING A VERBATIM COPY IS THE POINT, so the duplication gate is switched off for it.
    // `route_into_pre` is a frozen photograph of `route_into` from before `top-m` existed,
    // and the test below asserts the live function still computes exactly it. Deduplicating
    // the two would delete the oracle and leave a test comparing a function to itself —
    // which is the failure mode this repo has already been bitten by (a check that passes
    // without examining anything). It is 18 lines to pin the routing arithmetic of a
    // mechanism whose removal was the largest behavioural change on this branch.

    /// A VERBATIM copy of `route_into` as it stood before `top-m` was ever added
    /// (HEAD 0894d14) — and, now that `top-m` is removed, also what it must compute
    /// forever after.
    ///
    /// > **SIGNATURE ADAPTED 2026-08-15** under the whole-tree 10/10 mandate: the three
    /// > scratch buffers ride the same `RouteScratch` the live function takes (they are
    /// > plumbing, not arithmetic — the photograph's frozen half is the three statements
    /// > below, which remain byte-identical, and the equality test still pins the live
    /// > function against them).
    fn route_into_pre(gate_logits: &[u8], bias: &[f32], top_k: usize, out: RouteScratch<'_>) {
        let RouteScratch {
            scores,
            choice,
            sel,
        } = out;
        for (s, c) in gate_logits.chunks_exact(4).zip(scores.iter_mut()) {
            *c = sigmoid(f32::from_le_bytes([s[0], s[1], s[2], s[3]]));
        }
        for ((c, &s), &b) in choice.iter_mut().zip(scores.iter()).zip(bias) {
            *c = s + b;
        }
        topk_into(choice, top_k, sel);
    }

    // jscpd:ignore-end

    /// **INV-1: routing is a pure function of (gate logits, bias, top_k) — it never
    /// consults the cache.**
    ///
    /// This test outlived the feature it was written for. It began as `top-m`'s regression
    /// guarantee ("`--cache-policy lru|2q|arc` is byte-identical to pre-top-m"); with
    /// `top-m` deleted it guards the property on its own account. Because selection
    /// cannot see residency, ANY cache change — a policy swap, a different budget, a
    /// different placement — is output-bit-identical BY CONSTRUCTION rather than by
    /// measurement. Re-introducing a residency predicate here would silently cost that,
    /// and no output diff would necessarily catch it (top-m's own damage was +3.63%
    /// perplexity, invisible to a token-ID comparison on a short run).
    ///
    /// Property-style over many random score vectors, asserted against the frozen body
    /// above rather than hand-written expectations, so it is a regression test and not a
    /// restatement of the current code.
    #[test]
    fn inv_1_routing_never_consults_the_cache() {
        let mut r = Rng(0x51D0_9E11);
        for n in [8usize, 32, 256] {
            for _ in 0..64 {
                let (g, bias) = gate_and_bias(&mut r, n);
                for &k in &[1usize, 4, 8] {
                    let k = k.min(n);
                    let (mut s1, mut c1, mut sel1) = (vec![0.0; n], vec![0.0; n], Vec::new());
                    let (mut s2, mut c2, mut sel2) = (vec![0.0; n], vec![0.0; n], Vec::new());
                    let live = RouteScratch {
                        scores: &mut s1,
                        choice: &mut c1,
                        sel: &mut sel1,
                    };
                    let policy = RoutePolicy {
                        top_k: k,
                        scoring: Scoring::Sigmoid,
                    };
                    route_into(&g, &bias, policy, live);
                    route_into_pre(
                        &g,
                        &bias,
                        k,
                        RouteScratch {
                            scores: &mut s2,
                            choice: &mut c2,
                            sel: &mut sel2,
                        },
                    );
                    assert_eq!(sel1, sel2, "selection drifted from the frozen routing");
                    assert_eq!(s1, s2, "scores drifted");
                    assert_eq!(c1, c2, "choice drifted");
                    // Two claims the photograph cannot make on its own: agreeing with the
                    // oracle would still be a pass if BOTH sides drifted the same way.
                    let mut d = sel1.clone();
                    d.sort_unstable();
                    d.dedup();
                    assert_eq!(sel1.len(), k, "selection must be exactly top_k");
                    assert_eq!(d.len(), k, "selection must be DISTINCT experts");
                }
            }
        }
    }

    // --- routing weights: every arm's op order, bit for bit ------------------------------

    /// The old per-arm weight code, transcribed from the engine at 124cd11 so [`weigh`] is
    /// scored against what each arm computed before the family existed. Refuse: K3's
    /// `combine_weights` (V4/V4.1's `weigh_row` and DSpark's `route_one` were the same math
    /// with a different error prefix).
    fn refuse_old(row: &Row) -> Option<Vec<f32>> {
        let (scores, sel, routed_scale) = row.parts();
        let sum: f32 = sel.iter().map(|&e| scores[e]).sum();
        if !(sum > 0.0 && sum.is_finite()) {
            return None;
        }
        let scale = routed_scale / sum;
        Some(sel.iter().map(|&e| scores[e] * scale).collect())
    }

    /// Inkling's `route_host` factor, applied as its three stagers did: `scores[e] * scale`.
    fn guard_factor_old(row: &Row) -> Vec<f32> {
        let (scores, sel, route_scale) = row.parts();
        let sum: f32 = sel.iter().map(|&e| scores[e]).sum::<f32>();
        let scale = route_scale / (sum + 1e-20);
        sel.iter().map(|&e| scores[e] * scale).collect()
    }

    /// GLM's `weigh_row`, verbatim but for `self`.
    fn glm_old(row: &Row, norm_topk_prob: bool) -> Vec<f32> {
        let (scores, sel, routed_scale) = row.parts();
        let mut wr = Vec::new();
        for &e in sel {
            wr.push(scores[e]);
        }
        let mut sm: f32 = wr.iter().sum();
        if norm_topk_prob {
            sm += 1e-20;
            for wi in wr.iter_mut() {
                *wi /= sm;
            }
        }
        for wi in wr.iter_mut() {
            *wi *= routed_scale;
        }
        wr
    }

    impl Rng {
        /// A score drawn to hit the cases op order is sensitive to: ordinary affinities,
        /// exact zeros, subnormals, values tied with an earlier draw, and (when `wild`)
        /// negatives, infinities and NaN for the refusal path.
        fn score(&mut self, prev: &[f32], wild: bool) -> f32 {
            match self.next() % 8 {
                0 => 0.0,
                1 => f32::from_bits((self.next() % 0x7F_FFFF) as u32 + 1),
                2 if !prev.is_empty() => prev[(self.next() as usize) % prev.len()],
                3 if wild => [-1.5, f32::INFINITY, f32::NAN, -0.0][(self.next() % 4) as usize],
                4 => (self.next() >> 40) as f32 * 1e-30,
                _ => (self.next() >> 40) as f32 / 16_777_216.0,
            }
        }
    }

    fn bits(v: impl IntoIterator<Item = f32>) -> Vec<u32> {
        v.into_iter().map(f32::to_bits).collect()
    }

    /// One routing row as every weight arm receives it: the affinities, the picks, the scale.
    struct Row {
        scores: Vec<f32>,
        sel: Vec<usize>,
        scale: RouteScale,
    }

    impl Row {
        /// The row as the old per-arm code took it: three loose arguments.
        fn parts(&self) -> (&[f32], &[usize], f32) {
            (&self.scores, &self.sel, self.scale.0)
        }

        fn picks(&self) -> Picks<'_> {
            Picks {
                scores: &self.scores,
                sel: &self.sel,
            }
        }
    }

    /// One random row: `n` scores, `k ∈ 1..=8` picks (repeats allowed — a hash layer's table
    /// can repeat), and a scale from the arms' real `route_scale`s plus a small one.
    fn random_row(r: &mut Rng, case: usize) -> Row {
        let n = [4usize, 16, 256][case % 3];
        let mut scores = Vec::with_capacity(n);
        for _ in 0..n {
            let s = r.score(&scores, case.is_multiple_of(4));
            scores.push(s);
        }
        let k = 1 + (r.next() as usize) % 8;
        let sel = (0..k).map(|_| (r.next() as usize) % n).collect();
        let scale = RouteScale([1.0f32, 2.5, 2.826, 1.0e-3][(r.next() % 4) as usize]);
        Row { scores, sel, scale }
    }

    /// The scatter form equals the per-pick form, with exact zeros everywhere else.
    fn assert_scatter(w: Combine, Picks { scores, sel }: Picks<'_>, case: usize) {
        let mut dense = vec![f32::NAN; scores.len()];
        w.scatter(Picks { scores, sel }, &mut dense);
        for (e, &d) in dense.iter().enumerate() {
            let want = if sel.contains(&e) {
                w.of(scores[e])
            } else {
                0.0
            };
            assert_eq!(
                d.to_bits(),
                want.to_bits(),
                "scatter case {case} expert {e}"
            );
        }
    }

    /// Every [`Guard`] and [`weigh_refusing`] against its arm's old code over random rows:
    /// weights equal BIT for bit (NaN included, by bits), refusals at exactly the old
    /// refusals, and the scatter form equal to the per-pick form.
    #[test]
    fn every_combine_reproduces_its_arms_old_bits() {
        let mut r = Rng(0xD15C_0BA1);
        let (mut refused, mut accepted) = (0usize, 0usize);
        for case in 0..20_000 {
            let row = random_row(&mut r, case);
            let apply = |w: Combine| bits(row.sel.iter().map(|&e| w.of(row.scores[e])));
            let got = weigh_refusing(row.picks(), row.scale);
            match (refuse_old(&row), &got) {
                (Some(old), Ok(w)) => assert_eq!(bits(old), apply(*w), "refusing case {case}"),
                (None, Err(_)) => {}
                (old, got) => panic!("refusing case {case}: old {old:?} vs new {got:?}"),
            }
            match got {
                Ok(w) => {
                    accepted += 1;
                    assert_scatter(w, row.picks(), case);
                }
                Err(_) => refused += 1,
            }
            let want = [
                (Guard::Factor, guard_factor_old(&row)),
                (Guard::Divide, glm_old(&row, true)),
                (Guard::Off, glm_old(&row, false)),
            ];
            for (g, old) in want {
                assert_eq!(
                    apply(weigh(row.picks(), row.scale, g)),
                    bits(old),
                    "{g:?} case {case}"
                );
            }
        }
        // Both branches of the refusal must have been examined, or the test proved half.
        assert!(
            refused > 1_000 && accepted > 10_000,
            "refused {refused}, accepted {accepted}"
        );
    }

    /// The union keeps first-occurrence order and drops repeats, within and across rows.
    #[test]
    fn extend_union_keeps_first_occurrence_order() {
        let mut u = Vec::new();
        extend_union(&mut u, [5, 2, 5, 9]);
        extend_union(&mut u, [9, 1, 2, 7]);
        assert_eq!(u, [5, 2, 9, 1, 7]);
    }
}
