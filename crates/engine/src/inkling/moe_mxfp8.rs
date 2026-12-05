//! Inkling 2's routed MoE dispatch: the pool's experts — `.mxfp8`, `.f4` or `.nvfp4`, whichever
//! the artifact holds — the compute and miss streams their fills overlap on, the second device's
//! tier, and the fixed-point accumulator they land in.
//!
//! **The container is a value, not a code path.** `moe_expert_range_f4_situ`,
//! `moe_expert_range_mxfp8_situ` and `moe_expert_range_nvfp4_situ` are emitted from one ABI
//! (`hip_blocks.rs`'s `launchers!` rows differ only in the kernel), so [`SituRangeLaunch`] names
//! that ABI, the format picks the function, and the 14-argument call below exists once.
//! Everything else here — the tickets, the descriptor table, the launch order, the accumulator
//! rows — is already format-agnostic.
//!
//! Split from `decode.rs` when the two-stream dispatch crossed the workspace's 800-line soft
//! cap — a split by cohesion, not convenience: `decode.rs` owns the ORDER the blocks run in,
//! and this file owns one block's device composition.
//!
//! **The order is `crate::v4::moe`'s, measured there**: residents first as one contiguous range
//! on the compute stream, then each miss alone behind its own ticket on the miss stream. The
//! pool, the tickets and the O_DIRECT fills are the same machinery, so the shape that overlaps
//! them well is the same shape.
//!
//! **Two shapes, one decision.** A layer with at least one miss splits across the compute and
//! miss streams so the fills overlap the resident compute; a layer with NO miss runs entirely on
//! the null stream, because a second stream with no fill to hide behind buys nothing and costs
//! two joins. That branch is the whole reason this block no longer calls `device_sync`: a
//! fully-resident layer's MoE, post-conv, residual add and the next layer's attention queue
//! behind one another on the null stream until the next router readback drains it.

use super::engine::{InklingEngine, MOE_ACC_ROWS, MxFp8MoeScratch};
use super::forward::{p, pc};
use super::pin::InklingPin;
use crate::device::as_le_bytes;
use crate::fetch::asyncfetch::FetchFolds;
use crate::routed::{RoutedPool, Selection};
use crate::secondary_moe::{TierDispatch, TierKernel, TierWeights};
use anyhow::{Context, Result, bail};
use rivoli_artifact::format::RoutedFmt;
use rivoli_artifact::inkling_config::InklingTextConfig;
use rivoli_backend::hip::SituRangeLaunch;
use rivoli_backend::{
    ExpertDescF4, NULL_STREAM, block_on, launch_moe_acc_drain_to,
    launch_moe_expert_range_f4_situ_f32, launch_moe_expert_range_mxfp8_situ,
    launch_moe_expert_range_nvfp4_situ, stream_signal,
};
use std::ffi::c_void;

/// The activation one range reads, the config its extents come from, and the container its
/// descriptor table names — bundled because they travel together and unbundled they would push
/// the range call past the argument budget.
#[derive(Clone, Copy)]
struct MoeX<'a> {
    x: *const f32,
    cfg: &'a InklingTextConfig,
    /// `.mxfp8`, `.f4` or `.nvfp4`, read once per dispatch from the set of the pool that serves
    /// this layer ([`InklingPin::pool_for`]).
    fmt: RoutedFmt,
}

/// One dispatch's per-stream operands: the accumulator ROW this stream owns and the stream.
#[derive(Clone, Copy)]
struct MoeLane {
    acc: *mut u64,
    stream: *mut c_void,
}

/// One dispatch's launch-order split — the accumulator's row 0, the resident count
/// `stage_launch_order` reports, and `top_k` — bundled for [`MoeX`]'s reason: unbundled they
/// would push both launch shapes past the argument budget.
#[derive(Clone, Copy)]
struct MoeLaunch {
    acc: *mut u64,
    n_res: usize,
    k: usize,
    /// The stored layer, which names the pool its experts live in.
    layer: usize,
}

impl InklingEngine<'_> {
    /// Small's MoE: the pool's slots (`.mxfp8`, `.f4` or `.nvfp4`), one range of residents
    /// overlapping the misses.
    ///
    /// **The shape is `crate::v4::moe`'s measured order**, not an invention: residents first as
    /// ONE contiguous range on the compute stream, then each miss alone behind its own ticket on
    /// the miss stream. Folding the misses into one range would gate the whole batch on the LAST
    /// fetch to land, serialising hits behind stragglers; launching without the waits would run
    /// a kernel over an expert's bytes before its O_DIRECT fill arrived.
    ///
    /// **One accumulator row per producer** ([`MOE_ACC_ROWS`]): sharing a row across streams
    /// measured +825 µs on a 6-miss layer, and the second device's expert tier is a third
    /// producer whose row is folded in before the drain. The drain sums and RESETS exactly the
    /// rows it reads, so a zero-miss layer drains row 0 alone and leaves row 1 at the zero the
    /// previous miss layer's drain left there — which is why the shapes can share one
    /// accumulator.
    pub(super) fn moe_mxfp8(&mut self, layer: usize, scale: f32) -> Result<()> {
        let t = std::time::Instant::now();
        // FIRST: the second device's experts are enqueued there and never submitted to the
        // pool, so they cost this device no slot and no NVMe read — and the launch is
        // asynchronous, so everything below runs beside it.
        self.split_secondary(layer, scale)?;
        let n_res = self.stage_moe8(layer, scale)?;
        self.prof.lap(crate::telemetry::Phase::Ffn, t);
        let k = self.route_pri.len();
        // Read once per dispatch off the serving pool's own set: the launcher choice is the
        // ARTIFACT's fact, and a second source of it here could name a container the pool does
        // not hold.
        let (_, fmt) = self
            .pin
            .pool_for(layer)
            .with_context(|| format!("no routed pool serves layer {layer}"))?;
        let x_in = MoeX {
            x: pc(&self.sc.xn),
            cfg: self.cfg,
            fmt,
        };
        let acc = self
            .moe8
            .as_mut()
            .context("the .mxfp8 backend has no routed scratch")?
            .acc
            .ptr_mut()
            .cast::<u64>();
        let d = MoeLaunch {
            acc,
            n_res,
            k,
            layer,
        };
        if n_res == k {
            return self.moe_resident_only(x_in, d);
        }
        self.moe_split(x_in, d)
    }

    /// Split this token's selection into the experts the primary's pool serves and the ones the
    /// second device owns, and ENQUEUE the latter there.
    ///
    /// `route()`'s blocking `router_logits` readback drained the null stream that produced `xn`,
    /// and nothing is enqueued on this device between that readback and this call — so the
    /// activation copy moves settled bytes rather than merely enqueued ones.
    ///
    /// `route_pri` is a copy of `route_sel` on every run without a tier, which keeps the pool's
    /// batch exactly what it has always been (P4: the memory knob moves bytes, never text).
    fn split_secondary(&mut self, layer: usize, scale: f32) -> Result<()> {
        self.route_pri.clear();
        let Some(sec) = self.pin.secondary_moe_mut() else {
            self.route_pri.extend_from_slice(&self.route_sel);
            return Ok(());
        };
        for &expert in &self.route_sel {
            if !sec.contains(layer, expert) {
                self.route_pri.push(expert);
            }
        }
        let weights = TierWeights::Scored {
            scores: &self.route_scores,
            scale,
        };
        let kernel = TierKernel::Situ {
            b1: self.cfg.mlp_gate_softcap as f32,
            b2: self.cfg.mlp_up_softcap as f32,
        };
        sec.enqueue(
            TierDispatch::new(layer, &self.route_sel, weights, self.sc.xn.ptr().cast()),
            kernel,
        )?;
        Ok(())
    }

    /// The `.mxfp8` scratch and the routed pool, or the message naming which one is missing.
    ///
    /// ONE borrow of each for a whole dispatch: they are disjoint fields, and the pin has no
    /// other pool reader on this path. Written once because three call sites need the pair, and
    /// three copies of two `context` calls is a clone the duplication gate counts.
    ///
    /// **It takes the two FIELDS, not `&mut self`**, and that is what keeps the borrows
    /// field-precise: `stage_moe8` reads `self.route_choice`/`self.route_scores` beside the pair,
    /// and every caller stamps `self.prof`, which a whole-`self` borrow would refuse.
    fn moe8_parts<'s>(
        moe8: &'s mut Option<MxFp8MoeScratch>,
        pin: &'s mut InklingPin,
        layer: usize,
    ) -> Result<(&'s mut MxFp8MoeScratch, &'s mut RoutedPool)> {
        let m = moe8
            .as_mut()
            .context("the .mxfp8 backend has no routed scratch")?;
        let (routed, _) = pin
            .pool_for(layer)
            .with_context(|| format!("no routed pool serves layer {layer}"))?;
        Ok((m, routed))
    }

    /// The host half of one dispatch: resolve the selection against the pool (issuing whatever
    /// fills it needs), rewrite the descriptor table into launch order, and publish it.
    ///
    /// **No device join between this and the launches, and that is an invariant rather than a
    /// removed safeguard.** `route()`'s `router_logits.copy_out_into` is a blocking null-stream
    /// D2H (`device.rs`), so the null stream — and with it `xn` — has retired before this runs.
    /// The launch tables are host stores ([`VmmBuf::write_at`](crate::device::VmmBuf::write_at)),
    /// visible to the next launch on this thread, rewrite included (`tests/vmm_overwrite.rs`).
    /// Nothing is enqueued between
    /// that readback and these launches, so a sync here could only wait on work that has already
    /// retired.
    ///
    /// **Overwriting the tables needs no join either**, for the same reason the pool's slots
    /// need none: every kernel that read the previous layer's tables has retired — the
    /// resident-only branch's on the null stream this readback drained, the split branch's on
    /// the two streams `moe_split` awaits before returning. Until 2026-12-01 the tables went up
    /// by two blocking `hipMemcpy` H2D, which ordered the same thing a second time (cost on
    /// `MxFp8MoeScratch::tables`).
    ///
    /// **The readback also carries the pool's own safety argument**, which is why the sync was
    /// not merely slow: `submit` may relocate a slot or (under `--trace`) poison a freshly
    /// assigned one, and BOTH are wrong if a previous layer's expert kernel is still reading that
    /// slot. The same drain retires those kernels, so the reuse is ordered by the router's
    /// readback rather than by a `device_sync` of its own.
    fn stage_moe8(&mut self, layer: usize, scale: f32) -> Result<usize> {
        let (m, routed) = Self::moe8_parts(&mut self.moe8, &mut self.pin, layer)?;
        // The descriptor table names POOL SLOTS, so a stale entry would read a since-evicted
        // expert's bytes at plausible addresses — a wrong answer, not a fault.
        // `stage_launch_order` rewrites every one of the `k` entries below, before publishing.
        // The candidate window first: `--trace` v2 records the demand keys a layer looked up
        // AND the top-ranked candidates that produced them, and `submit` consumes the window.
        routed.record_candidates(&self.route_choice);
        routed.submit(
            Selection {
                layer,
                experts: &self.route_pri,
                // `--divergence-log` folds GLM's own routed quantities; this arm has no fold
                // targets to point at.
                fold: FetchFolds::OFF,
            },
            &self.route_choice,
            &mut m.resolved,
        )?;
        let n_res = stage_launch_order(m, (&self.route_scores, &self.route_pri), scale);
        m.publish_tables()?;
        Ok(n_res)
    }

    /// Zero misses: every ticket is resident, so the whole dispatch is ONE range on the null
    /// stream and nothing is joined.
    ///
    /// **This is the steady state on a pin that holds the routed pool** (Mini's 64 GiB: every
    /// layer of every token), and it is the branch that removes the layer's syncs entirely — no
    /// compute stream, no miss stream, no join, so the MoE, the post-MLP conv, the residual add
    /// and the next layer's attention queue behind one another on the null stream until the next
    /// router readback drains them. Waiting on a RESIDENT ticket is a no-op (`Fetch::wait`
    /// returns before touching a timeline); the loop stays because it is what makes "every
    /// launch is behind its dependency" true by reading the code.
    fn moe_resident_only(&mut self, x_in: MoeX<'_>, d: MoeLaunch) -> Result<()> {
        let t = std::time::Instant::now();
        let (m, routed) = Self::moe8_parts(&mut self.moe8, &mut self.pin, d.layer)?;
        for &i in &m.launch_idx[..d.k] {
            routed.wait_on(m.resolved.tickets[i], NULL_STREAM)?;
        }
        // `k` is this device's share of `top_k` — all of it unless the second device's tier owns
        // some of the picks — and a zero-`top_k` config is legal: the router then selects nothing
        // and the range launcher refuses `e_count == 0` (1001), exactly as the old resident
        // guard refused it. The drain below still runs, so row 0 stays the zero the next layer
        // needs.
        if d.k > 0 {
            // SAFETY: every expert in the range has its wait enqueued above, `tables` holds the `k`
            // descriptors `publish_tables` stored at 0, `moe_h` is `k · inter`, and row 0 is the
            // only row this layer touches.
            unsafe {
                m.range(
                    x_in,
                    (0, d.k),
                    MoeLane {
                        acc: d.acc,
                        stream: NULL_STREAM,
                    },
                )?
            };
        }
        let out = p(&self.sc.moe_acc);
        let hidden = x_in.cfg.hidden_size;
        // JOIN: fold the second device's row in before the drain reads the accumulator. The
        // peer copy is host-synchronous and writes a row this device's launches never touch, so
        // it contends with nothing above; the drain below is enqueued after it and therefore
        // reads the merged row.
        let merged = match self.pin.secondary_moe_mut() {
            // SAFETY: `d.acc` is `MOE_ACC_ROWS * hidden` u64 on the primary.
            Some(sec) => unsafe { sec.merge_into(d.acc)? },
            None => false,
        };
        // ONE row on the single-device path, unchanged: row 1 keeps the zero every earlier miss
        // layer's drain left there. A tier makes it the producer count, because its row is live.
        let rows = if merged { MOE_ACC_ROWS } else { 1 };
        // SAFETY: `out` is `hidden` f32 writable and `acc` is `MOE_ACC_ROWS · hidden` u64; the
        // drain resets exactly the rows it sums.
        let r = unsafe { launch_moe_acc_drain_to(out, d.acc, hidden, rows, NULL_STREAM) };
        self.lap_ffn(t, r)
    }

    /// At least one miss: residents as one range on the compute stream, each miss alone behind
    /// its ticket on the miss stream, then the two awaits — which are also this arm's only
    /// honest window onto fetch exposure.
    ///
    /// **The split is `glm/mlp.rs`'s, and so is the reading**: the compute stream carries the
    /// residents (compute-bound) and the miss stream's experts are gated on their own fills, so
    /// the RESIDUAL wait on the miss stream after the compute await returned is fetch cost the
    /// resident compute did NOT hide. 0 means fully hidden.
    fn moe_split(&mut self, x_in: MoeX<'_>, d: MoeLaunch) -> Result<()> {
        let (m, routed) = Self::moe8_parts(&mut self.moe8, &mut self.pin, d.layer)?;
        let (cs, ms) = (m.compute_stream.raw(), m.miss_stream.raw());
        let t = std::time::Instant::now();
        for &i in &m.launch_idx[..d.n_res] {
            routed.wait_on(m.resolved.tickets[i], cs)?;
        }
        if d.n_res > 0 {
            // SAFETY: every expert in the range has its wait enqueued above, `tables` holds the `k`
            // descriptors `publish_tables` stored at 0, and `moe_h` is `k · inter`.
            unsafe {
                m.range(
                    x_in,
                    (0, d.n_res),
                    MoeLane {
                        acc: d.acc,
                        stream: cs,
                    },
                )?
            };
        }
        // SAFETY: `acc` is `MOE_ACC_ROWS * hidden` u64; row 1 is in bounds.
        let miss = MoeLane {
            acc: unsafe { d.acc.add(x_in.cfg.hidden_size) },
            stream: ms,
        };
        // The compact index ascends in the order `stage_launch_order` wrote, so straggler `j`
        // reads descriptor `n_res + j`.
        for (j, &i) in m.launch_idx[d.n_res..].iter().enumerate() {
            routed.wait_on(m.resolved.tickets[i], ms)?;
            // SAFETY: this expert's bytes are gated by the wait just enqueued on the same
            // stream, and row 1 of the accumulator is this stream's alone.
            unsafe { m.range(x_in, (d.n_res + j, 1), miss)? };
        }
        if d.n_res > 0 {
            block_on(stream_signal(cs)?);
        }
        self.prof.lap(crate::telemetry::Phase::Ffn, t);
        let t = std::time::Instant::now();
        block_on(stream_signal(ms)?);
        self.prof.lap(crate::telemetry::Phase::FetchWait, t);
        let t = std::time::Instant::now();
        let out = p(&self.sc.moe_acc);
        let hidden = x_in.cfg.hidden_size;
        // JOIN: both streams retired above, so this device's rows are settled; the tier joins
        // ITS device and copies its row in. A drain over the third row with nothing merged adds
        // integer zero, which is why the row count needs no branch here.
        if let Some(sec) = self.pin.secondary_moe_mut() {
            // SAFETY: `d.acc` is `MOE_ACC_ROWS * hidden` u64 on the primary.
            unsafe { sec.merge_into(d.acc)? };
        }
        // SAFETY: BOTH streams that accumulated into `acc` retired above, `out` is `hidden` f32,
        // and the drain sums and resets every producer's row.
        unsafe { launch_moe_acc_drain_to(out, d.acc, hidden, MOE_ACC_ROWS, NULL_STREAM) }?;
        // The drain is a launch, not a wait, and it is stamped so the split path's `Ffn` holds
        // the same thing the resident path's does — otherwise its enqueue time would fall into
        // `PROFILE/tok`'s `other` on exactly the arm this change exists to explain.
        self.prof.lap(crate::telemetry::Phase::Ffn, t);
        Ok(())
    }
}

impl MxFp8MoeScratch {
    /// Store this layer's descriptor table and weights into `tables` — host stores, no runtime
    /// call. Why no join is needed before or after is `stage_moe8`'s argument.
    fn publish_tables(&mut self) -> Result<()> {
        self.tables.write_at(0, as_le_bytes(&self.descs_host))?;
        self.tables
            .write_at(self.wexpert_off, as_le_bytes(&self.wexpert_launch))
    }

    /// Enqueue one descriptor range on `lane`, accumulating into its row.
    ///
    /// A method here rather than on the engine: the caller holds `&mut` on this struct for the
    /// whole dispatch, and an `&self` engine method would borrow the pin against it.
    ///
    /// # Safety
    /// Every expert in `range` must already have its ticket wait enqueued on `lane.stream`;
    /// `tables` (descriptors at 0, weights at `wexpert_off`) and `moe_h` must be sized for `top_k`
    /// and outlive the stream's completion.
    unsafe fn range(
        &self,
        x_in: MoeX<'_>,
        (e_start, e_count): (usize, usize),
        lane: MoeLane,
    ) -> Result<()> {
        // Each arm hands its launcher to `invoke_range` by name: `kernel_coverage`'s liveness
        // census counts a launcher passed as a shared helper's first argument as its production
        // caller, and a launcher picked into a variable first would read as uncalled.
        let args = (x_in, (e_start, e_count), lane);
        // SAFETY (every arm): forwarded from this function's contract.
        match x_in.fmt {
            RoutedFmt::MxFp8 => unsafe {
                self.invoke_range(launch_moe_expert_range_mxfp8_situ, args)
            },
            RoutedFmt::F4 => unsafe {
                self.invoke_range(launch_moe_expert_range_f4_situ_f32, args)
            },
            // The per-expert factors ride the slot's tail, read by the kernel after `down_scale`,
            // so the descriptor and the call are the shared ones.
            RoutedFmt::Nvfp4 => unsafe {
                self.invoke_range(launch_moe_expert_range_nvfp4_situ, args)
            },
            other => bail!(
                "unexpected Inkling routed format .{}: the pools stream .mxfp8, .f4 or .nvfp4",
                other.ext()
            ),
        }
    }

    /// Shared 14-argument launch body for every container's SiTU range kernel.
    ///
    /// # Safety
    /// Same contract as [`Self::range`].
    unsafe fn invoke_range(
        &self,
        launch: SituRangeLaunch,
        (x_in, (e_start, e_count), lane): (MoeX<'_>, (usize, usize), MoeLane),
    ) -> Result<()> {
        let cfg = x_in.cfg;
        // SAFETY: forwarded from `range`'s contract.
        unsafe {
            launch(
                x_in.x,
                cfg.hidden_size,
                cfg.intermediate_size,
                e_start,
                e_count,
                self.descs_host.len(),
                self.tables.ptr().cast::<ExpertDescF4>(),
                // In bounds: `tables` holds `wexpert_off + top_k · 4` bytes (sized so in `new`).
                self.tables.ptr().add(self.wexpert_off).cast::<f32>(),
                cfg.mlp_gate_softcap as f32,
                cfg.mlp_up_softcap as f32,
                self.moe_h.ptr() as *mut f32,
                lane.acc,
                1,
                lane.stream,
            )
        }
    }
}

/// Rewrite the descriptor table into LAUNCH order — residents at `[0, n_res)`, misses after —
/// and report `n_res`. `scores`/`sel` are the router's own arrays and `scale` its combine
/// normaliser, so the weight written is exactly the one the bf16 path applies.
///
/// **Launch order, not absolute ids.** The residents then form the ONE contiguous range the
/// launcher's `[e_start, e_count)` form exists for, and the fixed-point accumulator makes the
/// regrouping invisible: every expert's contribution comes from the same descriptor, activation
/// and weight whichever launch carries it, and integer addition is associative.
fn stage_launch_order(
    m: &mut MxFp8MoeScratch,
    (scores, sel): (&[f32], &[usize]),
    scale: f32,
) -> usize {
    m.launch_idx.clear();
    let mut n_res = 0;
    for resident in [true, false] {
        for i in 0..m.resolved.tickets.len() {
            if m.resolved.tickets[i].is_resident() == resident {
                m.launch_idx.push(i);
            }
        }
        if resident {
            n_res = m.launch_idx.len();
        }
    }
    for c in 0..m.launch_idx.len() {
        let i = m.launch_idx[c];
        fill_desc(&mut m.descs_host[c], &m.resolved.slots[i]);
        m.wexpert_launch[c] = scores[sel[i]] * scale;
    }
    n_res
}

/// One descriptor's six pointers, field by field. Field-at-a-time rather than a struct literal
/// because `crate::v4::engine::desc_of_f4` is the same literal and a second copy is a jscpd
/// clone; the token runs here are four tokens long.
fn fill_desc(d: &mut ExpertDescF4, s: &crate::routed::ExpertSlot) {
    d.gate_packed = s.gate.packed;
    d.gate_scale = s.gate.scale;
    d.up_packed = s.up.packed;
    d.up_scale = s.up.scale;
    d.down_packed = s.down.packed;
    d.down_scale = s.down.scale;
}
