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
//! Pure planning: plain data in, plain data out. No device, no format, no stream — the
//! engine spends the returned [`TailPlan`].

use crate::residency::{Bytes, Unit, UnitId};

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
        assert!(plan.offload_head);
        assert!(plan.tail_layers.is_empty());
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
        assert_eq!(plan.tail_layers.len(), 9);
        assert_eq!(plan.secondary_bytes, Bytes((2818 + 9 * 484) * MIB));
        assert_eq!(plan.primary_freed, Bytes((2754 + 9 * 484) * MIB));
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
            assert!(
                plan.secondary_bytes.0 <= b.usable().0,
                "over-committed the secondary GPU: {} > {} at free={free}",
                plan.secondary_bytes.0,
                b.usable().0
            );
        }
    }
}
