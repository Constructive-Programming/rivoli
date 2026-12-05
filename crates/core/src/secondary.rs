//! Option 2 — what the secondary discrete GPU holds.
//!
//! The primary device is the unified-memory one; a second, smaller discrete card (the
//! reference part is an RX 5700, ~7.98 GiB of VRAM) can carry two things:
//!
//! 1. **The logit head** — `lm_head` weights, the final norm, and the logit/scratch
//!    buffers. Every architecture reads it exactly once per token, so moving it saves the
//!    primary the bandwidth (~2.05 ms per GB measured on the streaming path) *and* frees
//!    its weight bytes from primary GTT. That second half is why the head goes first:
//!    primary `Floor::always_resident` shrinks by the head's weight bytes, which is
//!    exactly the memory `residency::partition` can turn into pinned experts.
//!
//! 2. **A contiguous suffix of layers**, for a dense model (Glimmer) or any model whose
//!    layers are fully resident. The caller passes layers from the end backwards
//!    (`L_{n-1}, L_{n-2}, …`) and this module takes a *prefix* of that list — which is a
//!    contiguous suffix `[split..n_layers]` in forward order. Contiguity is the whole
//!    point: layers `split..n_layers` plus `lm_head` on the secondary GPU need exactly
//!    ONE hidden-state transfer (primary → secondary, ~10–30 KiB) and ONE 4-byte token id
//!    back (secondary → primary) — ~70 µs of USB4 latency regardless of how many layers
//!    moved. A gap in the suffix would cost a round trip *per* gap, which is why the
//!    first layer that does not fit ends the packing rather than being skipped.
//!
//! 3. **A static slice of the routed experts**, for a streaming MoE. This is the third thing a
//!    discrete card can carry and the one that pays on a model whose weights are *larger than
//!    memory*: `lm_head` leaves 5.7–6.5 GiB of the reference card idle, and every byte of that
//!    is expert weights the primary no longer has to stream. Unlike the layer suffix these
//!    experts need no contiguity — they are independent per-token computations — so the tier is
//!    spread across ALL layers rather than packed from one end, and each layer's share runs on
//!    the second device *concurrently* with the first device's remaining experts.
//!    [`plan_expert_tier`] is that decision; `rivoli_engine::secondary_moe` spends it.
//!
//! Pure planning: plain data in, plain data out. No device, no format, no stream — the
//! engine spends the returned [`TailPlan`] and [`ExpertTierPlan`].

use crate::residency::{Bytes, Unit, UnitId};
use std::num::NonZeroU64;

/// Driver, runtime, and workspace headroom on a discrete card's VRAM. Not a placement
/// decision — it is the part of `free` that was never ours, and it is charged before any
/// weight is considered.
pub const SECONDARY_HEADROOM: Bytes = Bytes(512 << 20);

/// What the secondary device reports as free, and what the run must leave alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SecondaryBudget {
    pub free: Bytes,
    pub headroom: Bytes,
}

impl SecondaryBudget {
    /// The bytes actually available to weights. Saturating: a card with less free memory
    /// than the headroom has nothing to offer, and it must say zero rather than wrap.
    pub fn usable(&self) -> Bytes {
        Bytes(self.free.0.saturating_sub(self.headroom.0))
    }
}

/// The cost of putting the logit head on the secondary device: the weights themselves,
/// plus the logit/scratch buffers the head writes into on that card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadCharge {
    pub weight_bytes: Bytes,
    pub scratch_bytes: Bytes,
}

impl HeadCharge {
    pub fn total(&self) -> Bytes {
        Bytes(self.weight_bytes.0 + self.scratch_bytes.0)
    }
}

/// The placement decision.
///
/// `tail_layers` is returned in **forward execution order** — `[split, split+1, …, n-1]` —
/// because that is the order the secondary device runs them in; the caller's reversed
/// priority list is an input convention, not something to hand back.
///
/// `primary_freed` counts **weight bytes only**. Secondary scratch is not memory the
/// primary had, and pretending otherwise would inflate the expert pin by exactly the
/// scratch size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TailPlan {
    pub offload_head: bool,
    pub tail_layers: Vec<UnitId>,
    pub secondary_bytes: Bytes,
    pub primary_freed: Bytes,
}

impl TailPlan {
    /// Nothing goes to the secondary device.
    pub fn empty() -> Self {
        Self {
            offload_head: false,
            tail_layers: Vec::new(),
            secondary_bytes: Bytes(0),
            primary_freed: Bytes(0),
        }
    }
}

/// The Option 2 planner.
///
/// `layers_from_end` is the caller's priority order: highest layer first, i.e. the reverse
/// of execution order. A prefix of it is a contiguous suffix of the model, so the packing
/// loop may stop at the first unit that does not fit — and must, since skipping ahead
/// would split the suffix.
///
/// The head is all-or-nothing. A tail without the head on the secondary device would add a
/// hidden-state hop *out* and the head's result *back*, so when the head does not fit, the
/// plan is empty: layers are never offloaded alone.
pub fn plan_tail(budget: SecondaryBudget, head: HeadCharge, layers_from_end: &[Unit]) -> TailPlan {
    let head_total = head.total();
    let Some(mut rem) = budget.usable().0.checked_sub(head_total.0) else {
        return TailPlan::empty();
    };

    let mut plan = TailPlan {
        offload_head: true,
        tail_layers: Vec::new(),
        secondary_bytes: head_total,
        primary_freed: head.weight_bytes,
    };
    for u in layers_from_end {
        if u.bytes.get() > rem {
            break;
        }
        rem -= u.bytes.get();
        plan.tail_layers.push(u.id);
        plan.secondary_bytes = Bytes(plan.secondary_bytes.0 + u.bytes.get());
        plan.primary_freed = Bytes(plan.primary_freed.0 + u.bytes.get());
    }
    plan.tail_layers.reverse();
    plan
}

/// What the secondary device's expert tier holds.
///
/// `count` whole experts, each `expert_bytes` long, preloaded into ONE slab on that device.
/// `secondary_bytes` is the WHOLE commitment — the slab (`count · expert_bytes`) PLUS the
/// `scratch_bytes` the caller declared — so a caller can compare it against
/// [`SecondaryBudget::usable`] directly, exactly as it can [`TailPlan::secondary_bytes`]. The
/// slab alone is `count · expert_bytes`; it is not carried as a third field because that
/// product is what the caller needs to size an allocation, and a field that is a function of
/// the other two is a field that can disagree with them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertTierPlan {
    pub count: usize,
    pub secondary_bytes: Bytes,
}

impl ExpertTierPlan {
    /// Nothing goes to the secondary device.
    pub fn empty() -> Self {
        Self {
            count: 0,
            secondary_bytes: Bytes(0),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
}

/// The expert-tier planner: how many whole experts the secondary device can hold.
///
/// `head_used` is what the logit head already claimed on that device and `scratch_bytes` what
/// the tier's own activation/accumulator buffers will — both are charged before the first
/// expert, because an expert slab that leaves no room for the buffers its kernels write is a
/// plan that OOMs on the first token rather than at startup. They are passed as ONE pair: they
/// are the same kind of quantity (a commitment that is not expert weights), they are always
/// subtracted together, and a five-argument function is one argument past the house ceiling.
///
/// **P6-monotone, and integral.** More free memory never yields fewer experts, and the answer
/// is a whole count rather than a byte budget: a partially-resident expert is not a thing this
/// engine can compute with — the slab is a fixed set of slots whose descriptors are built once.
/// The count is capped by `total_experts` because the caller has only that many to place (and
/// the ones the primary already holds are excluded from that number before the call).
pub fn plan_expert_tier(
    budget: SecondaryBudget,
    (head_used, scratch_bytes): (Bytes, Bytes),
    expert_bytes: NonZeroU64,
    total_experts: usize,
) -> ExpertTierPlan {
    let Some(rem) = budget.usable().0.checked_sub(head_used.0) else {
        return ExpertTierPlan::empty();
    };
    let Some(rem) = rem.checked_sub(scratch_bytes.0) else {
        return ExpertTierPlan::empty();
    };
    let capacity = rem / expert_bytes.get();
    let count = capacity.min(u64::try_from(total_experts).unwrap_or(u64::MAX)) as usize;
    if count == 0 {
        return ExpertTierPlan::empty();
    }
    ExpertTierPlan {
        count,
        // `count · expert_bytes` cannot exceed `rem` by construction, so the sum below cannot
        // exceed `usable()`: the two terms were each taken out of it.
        secondary_bytes: Bytes(count as u64 * expert_bytes.get() + scratch_bytes.0),
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)] // tests: panic-on-failure is the idiom

    use super::*;
    use std::num::NonZeroU64;

    const MIB: u64 = 1 << 20;

    fn layer(id: u32, mib: u64) -> Unit {
        Unit {
            id: UnitId(id),
            bytes: NonZeroU64::new(mib * MIB).unwrap(),
        }
    }

    fn head(weight_mib: u64, scratch_mib: u64) -> HeadCharge {
        HeadCharge {
            weight_bytes: Bytes(weight_mib * MIB),
            scratch_bytes: Bytes(scratch_mib * MIB),
        }
    }

    fn budget(free_mib: u64) -> SecondaryBudget {
        SecondaryBudget {
            free: Bytes(free_mib * MIB),
            headroom: SECONDARY_HEADROOM,
        }
    }

    /// The planner's one invariant, asserted from both monotonicity loops: the commitment
    /// never exceeds what the card can actually hold. Same claim, same message, so it is one
    /// function rather than two copies that can drift their arguments.
    fn assert_within_usable(committed: Bytes, b: SecondaryBudget, free: u64) {
        assert!(
            committed.0 <= b.usable().0,
            "over-committed the secondary GPU: {} > {} at free={free}",
            committed.0,
            b.usable().0
        );
    }

    #[test]
    fn below_headroom_offloads_nothing() {
        let plan = plan_tail(budget(400), head(300, 10), &[layer(0, 1)]);
        assert_eq!(plan, TailPlan::empty());
        // A card whose free memory is exactly the headroom offers zero usable bytes.
        assert_eq!(budget(512).usable(), Bytes(0));
    }

    #[test]
    fn head_too_big_offloads_nothing_even_when_layers_would_fit() {
        // 1000 MiB free ⇒ 488 MiB usable; the 600 MiB head does not fit, and the 100 MiB
        // layer must NOT ride along — layers alone would add a hidden-state hop back.
        let plan = plan_tail(budget(1000), head(590, 10), &[layer(0, 100)]);
        assert_eq!(plan, TailPlan::empty());
    }

    #[test]
    fn head_only_when_no_layers_given() {
        // The MoE shape (GLM, V4, K3, Inkling-Small): the head moves, the layers stay put
        // because they stream from NVMe on the primary.
        let plan = plan_tail(budget(8000), head(2754, 64), &[]);
        assert!(plan.offload_head && plan.tail_layers.is_empty());
        assert_eq!(plan.secondary_bytes, Bytes((2754 + 64) * MIB));
        assert_eq!(plan.primary_freed, Bytes(2754 * MIB));
    }

    #[test]
    fn head_plus_contiguous_suffix_in_forward_order() {
        // Glimmer FP8: 52 layers × 484 MiB, 2.69 GiB head, 7.96 GiB free.
        // usable = 8151 − 512 = 7639 MiB; head = 2754 + 64 = 2818 MiB;
        // remaining 4821 MiB fits 9 × 484 = 4356 MiB, the tenth needs 4840 > 4821.
        let n = 52u32;
        let from_end: Vec<Unit> = (0..n).rev().map(|i| layer(i, 484)).collect();
        let plan = plan_tail(budget(8151), head(2754, 64), &from_end);

        assert!(plan.offload_head);
        // A prefix of the reversed list, handed back in execution order: no gaps.
        assert_eq!(
            plan.tail_layers,
            (43u32..52).map(UnitId).collect::<Vec<_>>(),
            "tail must be the contiguous suffix [43..52)"
        );
        assert_eq!(
            (plan.secondary_bytes, plan.primary_freed),
            (Bytes((2818 + 9 * 484) * MIB), Bytes((2754 + 9 * 484) * MIB)),
        );
    }

    #[test]
    fn gap_stops_packing_contiguously() {
        // 1000 MiB usable, 400 MiB head ⇒ 600 MiB left. The 500 MiB top layer packs; the
        // next one (900 MiB) does not fit and ENDS the packing — the 100 MiB layer behind
        // it would fit, and packing it would leave a hole in the suffix.
        let from_end = [layer(10, 500), layer(9, 900), layer(8, 100)];
        let plan = plan_tail(budget(1512), head(400, 0), &from_end);
        assert_eq!(plan.tail_layers, vec![UnitId(10)]);
        assert_eq!(plan.secondary_bytes, Bytes(900 * MIB));
        assert_eq!(plan.primary_freed, Bytes(900 * MIB));
    }

    #[test]
    fn monotonic_in_free_memory() {
        // P6: more free memory never shrinks the plan — not the head decision, not the
        // suffix length, not the bytes freed from the primary.
        let from_end = [layer(4, 100), layer(3, 200), layer(2, 50), layer(1, 300)];
        let h = head(300, 100);
        let (mut prev_head, mut prev_len, mut prev_freed) = (false, 0usize, 0u64);
        for free in (0..=3000).step_by(37) {
            let plan = plan_tail(budget(free), h, &from_end);
            assert!(
                !prev_head || plan.offload_head,
                "head offload vanished as free grew (free={free})"
            );
            assert!(
                plan.tail_layers.len() >= prev_len,
                "tail shrank as free grew (free={free})"
            );
            assert!(
                plan.primary_freed.0 >= prev_freed,
                "primary_freed shrank as free grew (free={free})"
            );
            prev_head = plan.offload_head;
            prev_len = plan.tail_layers.len();
            prev_freed = plan.primary_freed.0;
        }
        // Degenerate top: everything fits, so the whole model moves.
        let top = plan_tail(budget(3000), h, &from_end);
        assert!(top.offload_head);
        assert_eq!(top.tail_layers.len(), 4);
        assert_eq!(
            top.tail_layers,
            vec![UnitId(1), UnitId(2), UnitId(3), UnitId(4)]
        );
    }

    #[test]
    fn secondary_bytes_never_exceeds_usable() {
        let from_end: Vec<Unit> = (0..40u32).rev().map(|i| layer(i, 484)).collect();
        for free in (0..=9000).step_by(13) {
            let b = budget(free);
            let plan = plan_tail(b, head(2754, 64), &from_end);
            assert_within_usable(plan.secondary_bytes, b, free);
        }
    }

    // ── the expert tier ────────────────────────────────────────────────────────────────

    fn expert(mib: u64) -> NonZeroU64 {
        NonZeroU64::new(mib * MIB).unwrap()
    }

    /// `(head_used, scratch)` in MiB, the pair the planner charges before the first expert.
    fn charges(head_mib: u64, scratch_mib: u64) -> (Bytes, Bytes) {
        (Bytes(head_mib * MIB), Bytes(scratch_mib * MIB))
    }

    #[test]
    fn expert_tier_below_the_headroom_holds_nothing() {
        // 400 MiB free is under the 512 MiB headroom: usable is zero, so is the plan.
        let plan = plan_expert_tier(budget(400), charges(0, 0), expert(1), 64);
        assert_eq!(plan, ExpertTierPlan::empty());
        assert!(plan.is_empty());
    }

    #[test]
    fn expert_tier_charges_the_head_and_the_scratch_before_the_first_expert() {
        // 1512 MiB free ⇒ 1000 MiB usable. 100 head + 100 scratch leaves 800: exactly one
        // 800 MiB expert fits, and one byte more of expert does not.
        let b = budget(1512);
        let fit = plan_expert_tier(b, charges(100, 100), expert(800), 64);
        assert_eq!((fit.count, fit.secondary_bytes), (1, Bytes(900 * MIB)));
        assert!(fit.secondary_bytes.0 <= b.usable().0);
        assert_eq!(
            plan_expert_tier(b, charges(100, 100), expert(801), 64),
            ExpertTierPlan::empty(),
            "an expert that does not fit must not be placed partially"
        );
    }

    #[test]
    fn expert_tier_is_capped_by_the_experts_the_caller_has() {
        // 8000 MiB free ⇒ 7488 usable, which would hold thousands; the caller has five.
        let plan = plan_expert_tier(budget(8000), charges(0, 0), expert(1), 5);
        assert_eq!(plan.count, 5);
        assert_eq!(plan.secondary_bytes, Bytes(5 * MIB));
    }

    #[test]
    fn expert_tier_is_monotone_in_free_memory() {
        // P6: more free memory never yields fewer experts, and the commitment tracks the count.
        let (mut prev_count, mut prev_bytes) = (0usize, 0u64);
        for free in (0..=4000).step_by(17) {
            let b = budget(free);
            let plan = plan_expert_tier(b, charges(300, 50), expert(100), 64);
            assert!(
                plan.count >= prev_count,
                "the tier shrank as free grew (free={free}: {} < {prev_count})",
                plan.count
            );
            assert!(
                plan.secondary_bytes.0 >= prev_bytes,
                "the commitment shrank as free grew (free={free})"
            );
            assert_within_usable(plan.secondary_bytes, b, free);
            let want_bytes = if plan.count == 0 {
                0
            } else {
                plan.count as u64 * 100 * MIB + 50 * MIB
            };
            assert_eq!(
                plan.secondary_bytes.0, want_bytes,
                "secondary_bytes is not slab + scratch at free={free}"
            );
            prev_count = plan.count;
            prev_bytes = plan.secondary_bytes.0;
        }
        // Degenerate top: the budget covers far more than the caller has to place
        // (512 headroom + 300 head + 50 scratch + 64 * 100 = 7262 MiB).
        assert_eq!(
            plan_expert_tier(budget(8000), charges(300, 50), expert(100), 64).count,
            64
        );
    }
}
