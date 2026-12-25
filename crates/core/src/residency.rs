//! The residency contract — P6 as a function signature.
//!
//! **The pin is a function of free memory, never of architecture.** The old tree learned
//! this the expensive way: a dense model's pin was built unconditional on the ground that
//! "a dense model has nothing to stream", and the owner caught it as a category error —
//! dense is MORE streaming-bound than MoE (every weight is read every token; resident
//! fraction × bandwidth IS the tok/s; the pin measured worth 5.1×). So there is exactly
//! one author for the placement decision, and its signature has **no architecture
//! parameter to consult**. Per-model pins hold different tensors; which of them are
//! resident is decided here and only here.
//!
//! Everything is plain data in and plain data out — the engine executes the returned
//! [`Partition`]; this module never sees a pointer, a stream, or a weight format.

use std::num::NonZeroU64;

/// Opaque handle to one streamable unit (an expert, a layer, a tensor — the caller
/// decides the granularity and keeps the mapping). Core never learns what it names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct UnitId(pub u32);

/// A byte count. A newtype because the old tree passed bare `usize` byte counts beside
/// element counts and slot indices, and one transposition survived review.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Bytes(pub u64);

/// One placeable unit: an identity and a size. Sizes are nonzero by construction — a
/// zero-byte unit is a bookkeeping error upstream, not a placement decision.
#[derive(Debug, Clone, Copy)]
pub struct Unit {
    pub id: UnitId,
    pub bytes: NonZeroU64,
}

/// What the budget must cover before any weight is pinned. All four are charges the run
/// pays whether or not a single unit is resident: the always-resident set (embeddings,
/// norms, whatever the model cannot stream), KV at the configured max context, scratch,
/// and the streaming slots themselves.
#[derive(Debug, Clone, Copy)]
pub struct Floor {
    pub always_resident: Bytes,
    pub kv_at_max_ctx: Bytes,
    /// Bytes outside the weights and the slots: a dense arm's activation scratch, or a streamed
    /// pool's [`FetchCharge`] (its bounce ring and RAM-resident expert bytes).
    pub scratch: Bytes,
    pub slot_bytes: Bytes,
}

impl Floor {
    pub fn total(&self) -> Bytes {
        Bytes(self.always_resident.0 + self.kv_at_max_ctx.0 + self.scratch.0 + self.slot_bytes.0)
    }
}

/// Why a budget was refused. The numbers ride in the type so the message at the boundary
/// can name them — "refused" without the arithmetic is the unhelpful half of a refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    /// `free` cannot even cover the floor: nothing can be pinned and the streaming path
    /// itself cannot run. The caller refuses the run; it does not degrade.
    BelowFloor { need: Bytes, have: Bytes },
}

impl std::fmt::Display for Refusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Refusal::BelowFloor { need, have } => write!(
                f,
                "budget below floor: the run needs {} bytes before any weight is pinned \
                 and has {}",
                need.0, have.0
            ),
        }
    }
}

/// What a streamed pool holds OUTSIDE its arena for the whole run, sized at open: the fetch
/// ring's bounce slots (one per in-flight read, each one read span wide) and any part of every
/// expert kept in RAM (V4.1's packed scale heads under `--scales-in-ram`). Plain counts, so the
/// charge is decided here and the engine only measures its inputs.
#[derive(Debug, Clone, Copy)]
pub struct FetchShape {
    /// Demand reads one expert costs: one per region of its slot.
    pub reads_per_expert: usize,
    /// Reads beyond that which one layer's experts can add to a batch: a shard boundary inside an
    /// expert splits its regions.
    pub split_reads: usize,
    /// The largest batch one submit sends.
    pub max_batch: usize,
    /// One bounce slot: the widest aligned read the ring can carry.
    pub slot_span: Bytes,
    /// Expert bytes held in RAM for the whole run.
    pub ram_resident: Bytes,
}

/// The ring a pool runs and every byte it costs beyond the arena, charged by
/// [`StreamedFloor`] before a single unit is pinned (P6).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FetchCharge {
    pub ring: usize,
    pub bytes: Bytes,
}

/// [`RingRefusal`]'s message, quoted by the refusal tests and the smoke cell. Its power-of-two
/// clause is a backstop for callers that do not come through the CLI, whose parser refuses a
/// non-power-of-two ring first.
pub const FETCH_RING_BELOW_BATCH: &str = "--fetch-ring must be a power of two at or above the \
     reads one layer's largest batch submits";

/// An asked ring the batch cannot run in: one layer's demand reads would overflow it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RingRefusal {
    pub asked: usize,
    pub need: usize,
}

impl std::fmt::Display for RingRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{FETCH_RING_BELOW_BATCH}: asked {}, this pool needs {}",
            self.asked, self.need
        )
    }
}

impl std::error::Error for RingRefusal {}

/// Ring slots beyond one layer's demand reads. Carried over unchanged from the ring's first
/// sizing, `(top_k + 4).next_power_of_two()`; no measurement of it is on record.
const RING_SLACK: usize = 4;

impl FetchShape {
    /// The ring is one demand read per region of every expert in the largest batch, split ones
    /// included, plus [`RING_SLACK`], rounded up to a power of two: io_uring rounds its SQ that way and the
    /// bounce arena mirrors the SQ slot for slot. An asked ring is honoured exactly when it holds
    /// that, refused otherwise — a floor that silently became a larger ring would be a knob the
    /// run did not spend.
    ///
    /// The ring IS the bounce arena's slot count, host RAM from the same LPDDR as the pool, and
    /// its size costs speed as well as bytes: V4.1 .f4 at max_batch 36 (ring 64, 1148 MiB arena,
    /// not 574) decoded at 4.86-8.74 tok/s against 10.0 at max_batch 24 (2026-12-08, --max-mem
    /// 108). The snapshot's two regions per expert make max_batch 24 ring 64 again
    /// (`standard-formats.md` §3.2).
    pub fn charge(self, asked: Option<usize>) -> Result<FetchCharge, RingRefusal> {
        let reads = self.max_batch * self.reads_per_expert + self.split_reads;
        let need = (reads + RING_SLACK).next_power_of_two();
        let ring = match asked {
            None => need,
            Some(n) if n >= need && n.is_power_of_two() => n,
            Some(asked) => return Err(RingRefusal { asked, need }),
        };
        let bounce = ring as u64 * self.slot_span.0;
        Ok(FetchCharge {
            ring,
            bytes: Bytes(bounce + self.ram_resident.0),
        })
    }
}

/// What a streamed pool pays before pinning: the resident tier, the batch slots, the context's
/// state, and its [`FetchCharge`] — the bytes the pool uses that its arena does not hold.
#[derive(Debug, Clone, Copy)]
pub struct StreamedFloor {
    pub tier: Bytes,
    pub slots: Bytes,
    /// Recurrent and cached state plus activation scratch. 0 for an arm whose `--max-mem`
    /// budgets weights only.
    pub state: Bytes,
    pub fetch: FetchCharge,
}

impl StreamedFloor {
    /// [`partition`] over this floor.
    pub fn place(&self, ordered: &[Unit], free: Bytes) -> Result<Partition, Refusal> {
        let floor = Floor {
            always_resident: self.tier,
            kv_at_max_ctx: self.state,
            scratch: self.fetch.bytes,
            slot_bytes: self.slots,
        };
        partition(ordered, free, floor)
    }

    /// `r` as the `arm`'s refusal, naming the parts a flag can shrink.
    pub fn refusal(&self, arm: &str, r: Refusal) -> String {
        let state = match self.state.0 {
            0 => String::new(),
            bytes => format!("; {bytes} B of it the state and scratch at this --ctx"),
        };
        format!(
            "{r} ({arm} pin, --max-mem; {} B of it the fetch ring of {} and any \
             --scales-in-ram heads{state})",
            self.fetch.bytes.0, self.fetch.ring
        )
    }
}

/// The placement decision: `pinned` is a PREFIX of the caller's `ordered` list, `streamed`
/// is the rest. Prefix-ness is the load-bearing shape — it is what makes the decision
/// monotone in `free` (more memory can only extend the pin, never reshuffle it), and it
/// is what lets a dense cyclic model's optimal policy (a static prefix partition — the
/// Belady degenerate) fall out as the same code path rather than a bolted-on special case.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Partition {
    pub pinned: Vec<UnitId>,
    pub streamed: Vec<UnitId>,
}

/// `count` equal-sized streamable units with dense ascending ids — the priority list
/// `partition()` pins a PREFIX of.
///
/// The ORDER is the caller's claim and stays documented at the caller (the engine's
/// `PoolPlan::for_set` for a set streamed whole). What is here is only the construction, which is where the
/// saturating conversions live and is identical wherever the units are equal.
///
/// `saturating` rather than `?` on both casts: a `usize` that does not fit a `u32` id means
/// four billion experts, and a partition over a truncated list would be a wrong answer where
/// a clamped one is merely a refusal downstream.
pub fn stream_units(count: usize, unit: usize) -> Vec<Unit> {
    let unit = u64::try_from(unit).unwrap_or(u64::MAX);
    let bytes = NonZeroU64::new(unit).unwrap_or(NonZeroU64::MIN);
    (0..count)
        .map(|i| Unit {
            id: UnitId(u32::try_from(i).unwrap_or(u32::MAX)),
            bytes,
        })
        .collect()
}

/// THE P6 function. `ordered` is the caller's priority order (highest value first — for a
/// cyclic dense model, layer order; for MoE, whatever the residency evidence says);
/// `free` is what the machine has at run time; `floor` is what must be paid first.
///
/// All-resident is the degenerate happy case: when everything fits, `streamed` is empty
/// and the streaming path idles — never a separate resident-only design (P1).
pub fn partition(ordered: &[Unit], free: Bytes, floor: Floor) -> Result<Partition, Refusal> {
    let need = floor.total();
    let Some(mut headroom) = free.0.checked_sub(need.0) else {
        return Err(Refusal::BelowFloor { need, have: free });
    };
    let mut pinned = Vec::new();
    let mut streamed = Vec::new();
    let mut still_pinning = true;
    for u in ordered {
        // First unit that does not fit ends the pin: a GAP in the pin (skipping a big
        // unit to pin a later small one) would break prefix-ness and with it monotonicity
        // — the old tree's eviction hints died of exactly that kind of second authority.
        if still_pinning && u.bytes.get() <= headroom {
            headroom -= u.bytes.get();
            pinned.push(u.id);
        } else {
            still_pinning = false;
            streamed.push(u.id);
        }
    }
    Ok(Partition { pinned, streamed })
}

/// What one pool in a CHAIN of single-format pools charges the pools after it
/// (`docs/investigations/inkling-nvfp4.md`, O1): its own `budget` when every unit it holds is
/// pinned, else ALL of `room` — the bytes it could have used — so a later pool pins nothing
/// ahead of an earlier pool's unpinned unit. Charging only `budget` would let a later pool of
/// SMALLER units pin into the earlier pool's leftover (Mini: an `.f4` tail slot of 4,231,168 B
/// fits beside a partly pinned `.nvfp4` pool of 4,481,024 B slots), breaking the one layer-major
/// prefix a single pool pins.
pub fn chain_charge((pinned, total): (usize, usize), budget: usize, room: usize) -> usize {
    if pinned == total { budget } else { room }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)] // tests: panic-on-failure is the idiom

    use super::*;

    /// **A chain of pools pins ONE prefix, whatever the unit sizes.** A partly pinned pool of
    /// large units leaves 4.3 MB over; charging only its budget lets the next pool's smaller unit
    /// pin there (the defect, shown first); [`chain_charge`] charges the room and the next pool
    /// pins nothing. A FULLY pinned first pool still charges only its budget.
    #[test]
    fn a_chain_of_pools_pins_one_prefix_whatever_the_unit_sizes() {
        let (a, b) = (4_481_024u64, 4_231_168u64);
        let pinned = |unit: u64, n: usize, free: u64, charged: u64| {
            let us = stream_units(n, unit as usize);
            let floor = Floor {
                always_resident: Bytes(charged),
                kv_at_max_ctx: Bytes(0),
                scratch: Bytes(0),
                slot_bytes: Bytes(0),
            };
            partition(&us, Bytes(free), floor).unwrap().pinned.len()
        };
        let cap = 2 * a + 4_300_000;
        let p0 = pinned(a, 10, cap, 0);
        assert_eq!(p0, 2);
        assert_eq!(
            pinned(b, 4, cap, p0 as u64 * a),
            1,
            "budget-only charging pins out of order"
        );
        let charge = chain_charge((p0, 10), p0 * a as usize, cap as usize) as u64;
        assert_eq!(pinned(b, 4, cap, charge), 0);
        let cap = 3 * a + b;
        let charge = chain_charge((3, 3), 3 * a as usize, cap as usize) as u64;
        assert_eq!((pinned(a, 3, cap, 0), pinned(b, 4, cap, charge)), (3, 1));
    }

    fn units(sizes: &[u64]) -> Vec<Unit> {
        sizes
            .iter()
            .enumerate()
            .map(|(i, &b)| Unit {
                id: UnitId(u32::try_from(i).unwrap()),
                bytes: NonZeroU64::new(b).unwrap(),
            })
            .collect()
    }

    const FLOOR: Floor = Floor {
        always_resident: Bytes(10),
        kv_at_max_ctx: Bytes(20),
        scratch: Bytes(5),
        slot_bytes: Bytes(15),
    };

    /// INV-8: the pin is a function of `(ordered, free, floor)` ONLY — P6 as a gate.
    /// (Numbered fresh: INV-1 is the old tree's routing-purity invariant, which ported
    /// into `routing.rs` after this test briefly held the number — citations travel on
    /// the old numbers, so the NEW invariant moved, not the inherited one.)
    /// The signature admits no architecture parameter, so the property provable here is
    /// the surviving one: same inputs, same partition, and the partition is monotone in
    /// `free` — more memory only ever EXTENDS the pinned prefix. This is the invariant
    /// whose violation was the old tree's dense-pin category error.
    #[test]
    fn inv_8_the_pin_is_monotone_in_free_memory_and_nothing_else() {
        let us = units(&[100, 50, 200, 25]);
        let mut prev_len = 0;
        for free in (50..=500).step_by(7) {
            let p = partition(&us, Bytes(free), FLOOR).unwrap();
            // Prefix-ness: pinned ++ streamed is exactly the input order.
            let mut all = p.pinned.clone();
            all.extend(&p.streamed);
            assert_eq!(all, us.iter().map(|u| u.id).collect::<Vec<_>>());
            // Monotone: a bigger budget never pins fewer.
            assert!(p.pinned.len() >= prev_len, "pin shrank as free grew");
            prev_len = p.pinned.len();
        }
        // Degenerate top (P1): everything fits ⇒ nothing streams.
        let top = partition(&us, Bytes(1_000_000), FLOOR).unwrap();
        assert!(top.streamed.is_empty());
        assert_eq!(top.pinned.len(), 4);
    }

    #[test]
    fn below_floor_refuses_with_the_arithmetic_in_the_message() {
        let err = partition(&units(&[10]), Bytes(49), FLOOR).unwrap_err();
        assert_eq!(
            err,
            Refusal::BelowFloor {
                need: Bytes(50),
                have: Bytes(49)
            }
        );
        let msg = err.to_string();
        assert!(msg.contains("50") && msg.contains("49"), "message: {msg}");
    }

    /// V4.1's raw snapshot: two reads per expert and a 24-expert batch. The slot is
    /// `slot_span` of the larger read, the 17,694,720 B weight run (4,320 blocks of 4 KiB, plus
    /// one block of straddle).
    const SNAPSHOT: FetchShape = FetchShape {
        reads_per_expert: 2,
        split_reads: 0,
        max_batch: 24,
        slot_span: Bytes(17_698_816),
        ram_resident: Bytes(0),
    };

    /// The ring is the batch's reads rounded up, an asked ring is exact, and one below the
    /// batch (or not a power of two) is refused with the message the smoke cell quotes.
    #[test]
    fn the_fetch_ring_holds_one_layers_reads_and_an_asked_ring_is_exact() {
        assert_eq!(SNAPSHOT.charge(None).unwrap().ring, 64, "24 x 2 + 4 = 52");
        assert_eq!(SNAPSHOT.charge(Some(128)).unwrap().ring, 128);
        let one_read = FetchShape {
            reads_per_expert: 1,
            ..SNAPSHOT
        };
        assert_eq!(one_read.charge(None).unwrap().ring, 32, "24 + 4 = 28");
        // The extra reads of experts a shard boundary splits are ring slots too.
        let ring = |split_reads| {
            FetchShape {
                split_reads,
                ..SNAPSHOT
            }
            .charge(None)
            .unwrap()
            .ring
        };
        assert_eq!([12, 13].map(ring), [64, 128], "52 + 12 = 64");
        for asked in [32, 48, 96] {
            let err = SNAPSHOT.charge(Some(asked)).unwrap_err();
            assert_eq!(err, RingRefusal { asked, need: 64 });
            assert!(err.to_string().contains(FETCH_RING_BELOW_BATCH));
        }
        // The fragment `tests/smoke-v41.sh`'s ring-below-batch cell greps.
        assert!(FETCH_RING_BELOW_BATCH.contains("at or above the reads one layer"));
    }

    /// **The bounce arena and the RAM-resident bytes are charged before the pin.** A budget
    /// that holds the tier and the batch slots but not the ring is refused, and one that holds
    /// all three pins exactly what is left — so a larger `--fetch-ring` or `--scales-in-ram`
    /// shrinks the pin instead of overrunning the budget.
    #[test]
    fn the_fetch_charge_comes_out_of_the_budget_before_any_unit_is_pinned() {
        let shape = FetchShape {
            reads_per_expert: 1,
            split_reads: 0,
            max_batch: 2,
            slot_span: Bytes(10),
            ram_resident: Bytes(7),
        };
        let fetch = shape.charge(Some(8)).unwrap();
        assert_eq!(fetch.bytes, Bytes(8 * 10 + 7));
        let floor = StreamedFloor {
            tier: Bytes(100),
            slots: Bytes(40),
            state: Bytes(0),
            fetch,
        };
        let us = units(&[30, 30, 30]);
        // One byte short of the fetch charge.
        let err = floor.place(&us, Bytes(140 + 86)).unwrap_err();
        assert_eq!(
            floor.refusal("V4.1", err),
            "budget below floor: the run needs 227 bytes before any weight is pinned and has 226 \
             (V4.1 pin, --max-mem; 87 B of it the fetch ring of 8 and any --scales-in-ram heads)"
        );
        assert_eq!(floor.place(&us, Bytes(227 + 60)).unwrap().pinned.len(), 2);
    }

    /// GLM-5.3-Flash at 4,096 tokens: the state is paid before an expert is pinned, and a budget
    /// one byte short names it.
    #[test]
    fn the_state_comes_out_of_the_budget_before_any_unit_is_pinned() {
        let (tier, slot, state) = (15_321_001_976, 25_174_016, 220_000_000);
        let fetch = FetchCharge {
            ring: 32,
            bytes: Bytes(32 * 25_169_920),
        };
        let floor = StreamedFloor {
            tier: Bytes(tier),
            slots: Bytes(8 * slot),
            state: Bytes(state),
            fetch,
        };
        let us = units(&[slot; 4]);
        let need = tier + 8 * slot + state + 32 * 25_169_920;
        let err = floor.place(&us, Bytes(need - 1)).unwrap_err();
        assert_eq!(
            floor.refusal("GLM-5.3-Flash", err),
            "budget below floor: the run needs 16547831544 bytes before any weight is pinned and \
             has 16547831543 (GLM-5.3-Flash pin, --max-mem; 805437440 B of it the fetch ring of \
             32 and any --scales-in-ram heads; 220000000 B of it the state and scratch at this \
             --ctx)"
        );
        let pinned = |free| floor.place(&us, Bytes(free)).unwrap().pinned.len();
        assert_eq!((pinned(need), pinned(need + 2 * slot)), (0, 2));
    }

    #[test]
    fn the_first_unit_that_does_not_fit_ends_the_pin() {
        // 60 headroom after the 50-byte floor at free=110: unit0 (40) pins, unit1 (30)
        // does NOT fit the remaining 20 — and unit2 (10), which would fit, streams
        // anyway, because a gapped pin is a reshuffled pin.
        let p = partition(&units(&[40, 30, 10]), Bytes(110), FLOOR).unwrap();
        assert_eq!(p.pinned, vec![UnitId(0)]);
        assert_eq!(p.streamed, vec![UnitId(1), UnitId(2)]);
    }
}
