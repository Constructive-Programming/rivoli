//! The pool-backed pin: the same placement machinery as its parent, with the experts behind
//! [`RoutedPool`] instead of in resident slabs. **Two containers, one pin** — `.mxfp8` and
//! `.f4` differ in the expert bytes and their scale grid, and in nothing this file decides.
//!
//! **One pin, both members.** Small ships `.mxfp8` natively and Mini's native 24-layer
//! checkpoint does too (layers 20–23) — the converter turns the whole member into one such
//! artifact, so which member is being opened is a property of the CONFIG above this pin (the
//! loop schedule), not of the container.
//!
//! A child module of [`super`] so the private placers (`place_globals`, `place_dense`,
//! `measure_resident`) and [`PIN_SLACK`](super::PIN_SLACK) are readable here without widening
//! one visibility; the split is the 800-line cap's, and the cohesion line is "the parent
//! places resident slabs, this one places a tier beside a pool".

use super::*;
use crate::resident::{Batch, PinCfg, PoolPlan, stream_units};
use crate::routed::RoutedGeom;
use crate::secondary_moe::{TierCfg, TierRequest, plan_tier};
use rivoli_artifact::format::{RoutedFmt, SetDims, routed_layer_plan};
use rivoli_core::residency::{Unit, chain_charge};
use std::ops::Range;

/// The two containers' pins, emitted from one body.
///
/// **The constructors differ in ONE identifier.** `.mxfp8` and `.f4` are the same tier, the same
/// pool and the same floor discipline over different expert bytes, so a hand-written pair is a
/// five-line parameter list followed by a shared `Self::build_pooled(…, RoutedFmt::` prefix —
/// six lines and 66 tokens, measured 2026-11-25 against this tree's `.jscpd.json`, which the
/// build's duplication gate refuses (it reports a clone, not a near miss, because the common
/// prefix ends exactly where the identifier differs). One body, two names, nothing to drift.
macro_rules! build_routed {
    ($( $(#[$doc:meta])* $build:ident => $fmt:ident ),+ $(,)?) => {$(
        $(#[$doc])*
        pub fn $build(
            dir: &str,
            text: &InklingTextConfig,
            pin: PinCfg<'_>,
            n_ctx: usize,
        ) -> Result<Self> {
            Self::build_pooled(dir, text, pin, (n_ctx, RoutedFmt::$fmt))
        }
    )+};
}

impl InklingPin {
    build_routed! {
        /// Open an Inkling 2 member whose experts are native `.mxfp8`: **both** members, because
        /// the container is the ARTIFACT's fact rather than the member's. Small's 48 stored layers
        /// and Mini's looped 24 are the same pool-backed pin; what differs is the loop schedule
        /// above it, which never reaches this file.
        ///
        /// **A looped pass indexes the STORED layer, so it is not a special case here.** Decode
        /// hands the pool `s.layer` (`decode.rs`'s `step((l, l + offset), …)`), so pass 2 over
        /// `core_start..core_end` looks up the same `(layer, expert)` keys pass 1 did and may HIT
        /// them in the pool — an improvement, not a hazard: neither this pin nor
        /// [`RoutedPool::submit`] assumes the layer sequence ascends (the key is
        /// `expert_key(stored_layer, expert)` and the trace's layer field is a label).
        build_mxfp8 => MxFp8,
        /// Open an Inkling 2 member whose experts are MXFP4 (`.f4`): [`Self::build_mxfp8`]'s pin
        /// over the group-32 fp4 blocks and their ue8m0 scale bytes.
        ///
        /// **Nothing above the container changes.** The slot size, the pool's units, the batch
        /// bound and the preload condition are all `ExpertSet`'s answers, so an `.f4` artifact
        /// pins MORE experts in the same budget (half the bytes each) and the placement executes
        /// verbatim, exactly as it does for `.mxfp8` (P6, INV-8).
        build_f4 => F4,
        /// Open Inkling 2 Mini's native artifact: the vendor's NVFP4 experts verbatim for the
        /// layers that ship them (`.nvfp4`), and `.mxfp8` or `.f4` for the rest, as the
        /// manifest's blocks say. One pool per block, each single-format and single-stride, so
        /// every pool's slot arithmetic is the one-format arithmetic it always was
        /// (`docs/investigations/inkling-nvfp4.md`, N1).
        build_nvfp4 => Nvfp4,
    }

    /// Open an Inkling 2 member whose experts are `fmt`'s container — the one body both public
    /// constructors above spend, with the container as its only variable.
    ///
    /// **Everything the run will allocate is charged before the pool is sized.** The floor the
    /// partition sees is the resident tier — globals, dense layers, [`PIN_SLACK`] — PLUS the
    /// whole activation and KV scratch [`ScratchSizes`] names, because the tier ([`DeviceTier`])
    /// allocates the weights while [`crate::inkling::engine::InklingScratch`] allocates the scratch
    /// separately: charging both to `PoolPlan`'s `tier_cap` is what leaves the pool a budget
    /// that cannot OOM the buffers the loop needs (P6, P4's memory knob).
    ///
    /// **`pin.secondary_gpu` can move the head off this device.** When it is set and the
    /// secondary card has room, the head plan takes `final_norm` + `lm_head` there and the
    /// resident charge below drops by exactly those bytes — the same budget then pins that many
    /// more expert slots, which is P6 spending the freed memory rather than banking it.
    ///
    /// **The sets must cover every layer.** Decode runs layers `0..num_hidden_layers` and a
    /// missing expert file would otherwise surface as a read past a pool's table; the artifact's
    /// `<fmt>_source` blocks are held to tiling the layers exactly ([`routed_layer_plan`]), at
    /// load, and `fmt` must be the container of the FIRST block — what the caller sniffed.
    ///
    /// **One pool per block, planned in layer order** ([`plan_pools`]): a single-format artifact
    /// is a list of one, which is exactly the pool it had before per-layer formats existed.
    pub fn build_pooled(
        dir: &str,
        text: &InklingTextConfig,
        pin: PinCfg<'_>,
        (n_ctx, fmt): (usize, RoutedFmt),
    ) -> Result<Self> {
        // The member's NAME, from the one field that distinguishes them: both run this pin, and
        // a log line that said "Small" while a looped Mini was decoding would send the next
        // reader looking for a bug in the wrong member.
        let label = match text.loop_config.is_some() {
            true => "Inkling-2-Mini",
            false => "Inkling-2-Small",
        };
        let path = format!("{dir}/resident.safetensors");
        let st = Safetensors::open_file(&path).with_context(|| format!("open {path}"))?;
        let flags = layer_flags(text);
        let fp8_block = sniff(dir, &st)?;
        let head = plan_head(&st, text, pin.secondary_gpu)?;
        let (globals, dense) = measure_resident(&st, text, &flags)?;
        // P6: the head's `final_norm` + `lm_head` bytes left the primary, so the resident floor
        // the pool is sized against shrinks by exactly what the plan freed — the same budget
        // then pins that many more expert slots on this side.
        let resident = (globals + dense)
            .saturating_sub(head.as_ref().map_or(0, |(_, freed)| *freed))
            + PIN_SLACK;
        let sets = open_routed_sets(dir, text, fmt)?;
        // `--trace` writes one pool's keys to one sink; two pools would interleave two arenas'
        // records into a file the replay simulator reads as one.
        ensure!(
            sets.len() == 1 || pin.trace_path.is_none(),
            "--trace records one routed pool; this artifact streams {} (one per format)",
            sets.len()
        );
        let geoms = sets
            .iter()
            .map(|(_, set)| RoutedGeom::new(set))
            .collect::<Result<Vec<_>>>()?;
        let scratch = ScratchSizes::of(text, n_ctx).total();
        // The batch the pools are sized for travels into the backend: `--verify-probe K` asks
        // for K rows and the k-row verify's union batch must be resident in the pool it runs.
        let batch_rows = pin.batch_rows;
        let units: Vec<Vec<Unit>> = sets
            .iter()
            .map(|(r, set)| stream_units(r.len() * text.n_routed_experts, set.expert_slot()))
            .collect();
        let plans = plan_pools(
            (label, &sets, &geoms),
            (resident, scratch),
            (text, &units),
            pin,
        )?;
        let parts = Parts {
            fp8_block,
            tier_bytes: resident,
            flags: &flags,
            st,
            text,
            head: head.map(|(head, _)| head),
        };
        let tier_cfg = TierCfg {
            hidden: text.hidden_size,
            inter: text.intermediate_size,
            max_k: text.num_experts_per_tok,
        };
        Self::assemble(parts, move |_, _| {
            let pools = Self::open_layer_pools(sets, geoms, plans)?;
            let secondary_moe = plan_secondary_moe(&pools, tier_cfg, pin)?;
            Ok(ExpertBackend::MxFp8 {
                pools,
                secondary_moe: secondary_moe.map(Box::new),
                batch_rows,
            })
        })
    }

    /// Materialise one [`LayerPool`] per routed format block, preloading any fully-pinned pool.
    fn open_layer_pools(
        sets: Vec<(Range<usize>, ExpertSet)>,
        geoms: Vec<RoutedGeom>,
        plans: Vec<(usize, usize, crate::routed::PoolCfg)>,
    ) -> Result<Vec<LayerPool>> {
        sets.into_iter()
            .zip(geoms.into_iter().zip(plans))
            .map(|((layers, set), (geom, (pinned, total, cfg)))| {
                let mut routed = RoutedPool::new(cfg, geom)?;
                if pinned == total {
                    routed.preload_all()?;
                }
                Ok(LayerPool {
                    layers,
                    set,
                    routed: Box::new(routed),
                    pinned,
                    total,
                })
            })
            .collect()
    }
}

/// Every routed set the artifact holds, in layer order, each opened over its own block's layers
/// — refused unless the blocks tile `0..num_hidden_layers` ([`routed_layer_plan`]) and the first
/// block is `fmt`'s container.
fn open_routed_sets(
    dir: &str,
    text: &InklingTextConfig,
    fmt: RoutedFmt,
) -> Result<Vec<(Range<usize>, ExpertSet)>> {
    let plan = routed_layer_plan(dir, text.num_hidden_layers)?;
    ensure!(
        plan.first().map(|(f, _)| *f) == Some(fmt),
        "opened as .{} but the artifact's routed blocks are {plan:?}",
        fmt.ext()
    );
    plan.into_iter()
        .map(|(f, layers)| {
            let dims = SetDims::new(
                layers.clone(),
                text.n_routed_experts,
                text.hidden_size,
                text.intermediate_size,
            );
            Ok((layers, ExpertSet::open_routed(dir, f, dims)?))
        })
        .collect()
}

/// An artifact's routed sets, one per format block, in layer order.
type Sets = [(Range<usize>, ExpertSet)];

/// Each pool's placement, in layer order, by the unchanged [`PoolPlan::decide`] — the choice
/// that answers the plan's O1 without threading a second unit size through shared code.
///
/// Pool `k`'s floor charges the resident tier, the scratch, what pools `0..k` were charged, and the
/// batch reserve of every pool after `k`. A fully pinned pool charges its budget; a partly pinned
/// one charges ALL the room it had ([`chain_charge`]), so a later pool pins nothing until every
/// earlier unit is pinned — the LAYER-MAJOR PREFIX a single pool would pin, for any unit sizes
/// (the `.f4` tail's units are SMALLER than `.nvfp4`'s). P6 is unchanged in form — the pin is
/// still a function of free memory.
fn plan_pools<'a>(
    (label, sets, geoms): (&'static str, &Sets, &[RoutedGeom]),
    (resident, scratch): (usize, usize),
    (text, units): (&InklingTextConfig, &'a [Vec<Unit>]),
    pin: PinCfg<'a>,
) -> Result<Vec<(usize, usize, crate::routed::PoolCfg<'a>)>> {
    // A later pool's batch slots plus its fetch charge (bounce ring), both of which its own
    // floor pays in `PoolPlan::decide` and every earlier pool's floor must leave room for.
    let reserve = |(_, set): &(Range<usize>, ExpertSet), geom: &RoutedGeom| -> Result<usize> {
        let batch = Batch::union(
            text.num_experts_per_tok,
            pin.batch_rows,
            0,
            set.expert_slot(),
        )?;
        let fetch = geom.fetch_shape(batch.max_batch).charge(pin.fetch_ring)?;
        Ok(batch.max_batch * batch.unit_bytes + fetch.bytes.0 as usize)
    };
    let mut earlier = 0;
    let mut plans = Vec::with_capacity(sets.len());
    for (k, ((_, set), geom)) in sets.iter().zip(geoms).enumerate() {
        let later = sets[k + 1..]
            .iter()
            .zip(&geoms[k + 1..])
            .map(|(s, g)| reserve(s, g))
            .sum::<Result<usize>>()?;
        let chained = earlier + later;
        let (pinned, total, cfg) = plan_routed_pool(
            (label, set.fmt(), geom),
            (resident, chained, scratch),
            (text, &units[k]),
            pin,
        )?;
        let room = pin.capacity.saturating_sub(resident + chained + scratch);
        earlier += chain_charge(
            (pinned, total),
            cfg.budget + cfg.fetch.bytes.0 as usize,
            room,
        );
        plans.push((pinned, total, cfg));
    }
    Ok(plans)
}

/// Option 2's expert half for the pool-backed pin, or `None` when it must not run.
///
/// **`None` is the ordinary answer**, and the only answer for a multi-format artifact: the tier
/// is filled from ONE [`ExpertSet`] and [`spread_picks`](crate::secondary_moe::spread_picks)
/// walks that set's own layer range while the pinned prefix it skips is counted over every
/// block. A tier planned across two containers would claim experts whose bytes live in the
/// other pool. The `.nvfp4` container is refused for a second reason: the tier launches the
/// `.mxfp8`/`.f4` SiTU range kernel, so a native NVFP4 slot has no tier arithmetic to run. A
/// homogeneous `.mxfp8`/`.f4` artifact — one pool, the shape every earlier run had — keeps its
/// concurrent tier, and `plan_tier` still answers `None` when the primary's own prefix already
/// holds every expert.
fn plan_secondary_moe(
    pools: &[LayerPool],
    cfg: TierCfg,
    pin: PinCfg<'_>,
) -> Result<Option<SecondaryMoETier>> {
    let [pool] = pools else {
        return Ok(None);
    };
    if pool.set.fmt() == RoutedFmt::Nvfp4 {
        return Ok(None);
    }
    plan_tier(TierRequest {
        set: &pool.set,
        cfg,
        pinned: pool.pinned,
        enabled: pin.secondary_gpu && pin.trace_path.is_none(),
    })
}

/// One pool's placement. `chained` is what the OTHER pools of a multi-format artifact are charged
/// ahead of this one ([`plan_pools`]): part of this pool's floor, but not resident tier, so the log
/// line names it apart. Until 2026-12-01 the native Mini artifact's second pool read "13.1 GiB
/// resident": the tier (2,473 MiB `resident.safetensors`) plus the `.nvfp4` pool's 10.7 GiB budget,
/// `(8 + 2560) × 4,481,024` B. The first pool's "2.5 GiB" also carried the `.mxfp8` batch reserve.
fn plan_routed_pool<'a>(
    (label, fmt, geom): (&'static str, RoutedFmt, &RoutedGeom),
    (resident, chained, scratch): (usize, usize, usize),
    (text, units): (&InklingTextConfig, &'a [Unit]),
    pin: PinCfg<'a>,
) -> Result<(usize, usize, crate::routed::PoolCfg<'a>)> {
    let unit = units.first().map_or(0, |u| u.bytes.get() as usize);
    // `batch_rows` rows: the k-row verify submits the UNION of its rows' picks, so the pool must
    // hold that batch when `--verify-probe K` asks for it; one row otherwise, the stock placement.
    let batch = Batch::union(text.num_experts_per_tok, pin.batch_rows, 0, unit)?;
    // The floor also charges the artifact's OTHER routed pools (`chained`), so a later pool pins
    // nothing until every earlier unit is pinned (P6, [`plan_pools`]).
    let floor = resident + chained + scratch;
    let (placement, pool) = PoolPlan::new(label, units, floor, batch).decide(pin, geom)?;
    for (i, id) in placement.pinned.iter().enumerate() {
        ensure!(
            id.0 as usize == i,
            "the pinned set is not the prefix the layer-major unit order assumes"
        );
    }
    let (pinned, total) = (placement.pinned.len(), units.len());
    tracing::info!(
        "{label} pin (.{}): {:.1} GiB resident (globals + dense, less any offloaded head), \
         {:.1} GiB activation scratch, {:.1} GiB charged to the artifact's other routed pools, \
         {pinned} of {total} experts pinned ({:.1}% of the {:.0} GiB routed set)",
        fmt.ext(),
        resident as f64 / (1u64 << 30) as f64,
        scratch as f64 / (1u64 << 30) as f64,
        chained as f64 / (1u64 << 30) as f64,
        100.0 * pinned as f64 / total.max(1) as f64,
        (total * unit) as f64 / (1u64 << 30) as f64,
    );
    Ok((pinned, total, pool))
}
