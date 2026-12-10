//! What a resident weight set is made of: the resolved-weight types every arm's pin hands
//! to a launcher, the placers that build them out of a `Safetensors`, the artifact's own
//! byte total, and the [`Floor`] a weights-only budget states.
//!
//! **This is a factoring, not a new authority.** Every item below was written once per arm
//! in `old:src/memory/pin.rs` — where all three pins shared one file and therefore one copy
//! — and the rewrite's one-file-per-arm split gave each a chance to acquire its own. Two of
//! them already had: [`Fp8Weight`] and [`place_fp8`] were `crate::glm::pin`'s, [`Bf16Weight`]
//! was `crate::glimmer::pin`'s, and the V4 arm needs both. `build.rs`'s duplication gate
//! reports a third copy on the first compile, which is the gate arriving at this file.
//!
//! **What did NOT move, and the rule that decided it.** A placer belongs here when the
//! semantics coincide, not when the shape does. `glimmer::pin::place_proj` checks the tensor
//! against the shape its config implies and `place_norm` checks a norm's extent; those are
//! Glimmer's own artifact contract and they stay with it. `glm::pin::place_i8` stays for the
//! opposite reason — int8 per-row scaling is GLM's embed/head format and no other arm has
//! one. What is here is the intersection: "reserve this tensor's bytes in the tier and
//! resolve the dims off its own shape".
//!
//! Not gated on the backend at the module level, because `lib.rs` gates it: every placer takes
//! a [`DeviceTier`] and every type here is one a placer builds, so nothing in this file exists
//! without one.

use crate::device::DeviceTier;
use crate::routed::{PoolCfg, pool_budget};
use crate::secondary::{
    Bf16Upload, HeadSpec, Int8Upload, SecondaryHead, budget_of, probe_secondary,
};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::{Dtype, ExpertSet, Safetensors};
use rivoli_backend::{DeviceId, NULL_STREAM, launch_gemv_bf16, launch_gemv_fp8};
use rivoli_core::residency::{Bytes, Floor, Partition, Refusal, Unit, UnitId, partition};
use rivoli_core::secondary::{HeadCharge, plan_tail};

/// An fp8-e4m3 block-scaled weight resolved to device addresses, with the dims the launch
/// site needs. Dims ride the weight (taken from the tensor's own shape at place time) rather
/// than `cfg`, so a mis-shaped artifact fails at load, not at launch.
#[derive(Clone, Copy)]
pub struct Fp8Weight {
    pub packed: *const u8,
    pub scale: *const f32,
    pub block: usize,
    pub o_dim: usize,
    pub i_dim: usize,
}

/// A row-batched projection's activation shape: `nrow` rows of `i_dim` f32, contiguous.
#[derive(Clone, Copy)]
pub struct Shape {
    pub i_dim: usize,
    pub nrow: usize,
}

/// One projection in whichever format the artifact stores: bf16, or fp8-e4m3 block-scaled.
///
/// An enum per weight rather than a generic pin, because the two variants genuinely differ in
/// what a launch needs (the fp8 one carries a scale grid and its block) while everything else
/// about the layer — names, order, the slot lifecycle, the partition — is format-blind. Two arms
/// rather than a nullable `Fp8Weight` beside a `Bf16Weight`: a bf16 artifact would then carry
/// dead pointers per projection, and the forward would test one of them per launch. Its users:
/// Glimmer's trunk ([`ProjFmt`](crate::glimmer::geometry::ProjFmt)), the Glimmer DFlash
/// drafter's projections, and Inkling's five large attention projections; [`Self::gemv`] and
/// Glimmer's multi-row chunking are the only consumers that look inside.
#[derive(Clone, Copy)]
pub enum ProjWeight {
    Bf16(Bf16Weight),
    Fp8(Fp8Weight),
}

impl ProjWeight {
    /// `(o_dim, i_dim)` — the one place the two storage arms' fields are read as a pair.
    pub fn dims(&self) -> (usize, usize) {
        match self {
            Self::Bf16(w) => (w.o_dim, w.i_dim),
            Self::Fp8(w) => (w.o_dim, w.i_dim),
        }
    }

    /// The reduction width the activation must match — the one question both formats answer.
    pub fn i_dim(&self) -> usize {
        self.dims().1
    }

    /// The width agreement every projection launch owes its weight: a weight whose `i_dim`
    /// disagrees with the activation it is handed reads past the end of a live allocation and
    /// stays fluent.
    pub fn check_width(&self, i_dim: usize) -> Result<()> {
        let want = self.i_dim();
        ensure!(
            want == i_dim,
            "a projection whose weight is {want} columns wide was handed {i_dim} — launching it \
             would read past a live allocation and stay fluent"
        );
        Ok(())
    }

    /// `out = w · x` over `nrow` (1..=4) contiguous rows sharing ONE read of the weight, each
    /// row bit-identical to its own `nrow = 1` launch (both GEMVs' contracts). Both arms run
    /// on the null stream — `launch_gemv_fp8` takes none and defaults to it — so the dispatch
    /// cannot reorder against the rest of a layer's chain.
    ///
    /// The bf16 arm is the wave-per-ROW GEMV. Glimmer ran `launch_gemm_bf16` at `m = 1` until
    /// 2026-12-05, when the GEMV was priced instead of assumed: the GEMM's one wave per OUTPUT
    /// element ran at 175 GB/s on the 8060S and 251 GB/s on the RX 5700, the GEMV at 235 and
    /// 400+ GB/s. The fp8 arm is `launch_gemv_fp8`, f32 in and f32 out with the block scales
    /// applied inside — **deliberately NOT `launch_gemv_fp8_bf16`**, which rounds its output
    /// to bf16 because V4's reference does; Glimmer's and Inkling's references keep f32
    /// activations, and a rounding the bf16 arm does not have would put arithmetic between the
    /// two rungs that the paired-dNLL gate could not attribute to the weights.
    ///
    /// # Safety
    /// `x` is `nrow · i_dim` live f32, `out` `nrow` rows of `o_dim` writable f32, the two do
    /// not alias, the weight's bytes (bf16, or e4m3 plus its scale grid) are live, and all of
    /// it outlives the next device join.
    pub unsafe fn gemv(&self, x: *const f32, out: *mut f32, sh: Shape) -> Result<()> {
        let Shape { i_dim, nrow } = sh;
        self.check_width(i_dim)?;
        // SAFETY: the caller's contract, plus the width agreement checked above; an fp8 scale
        // grid is the one `place_fp8` verified against this weight's shape.
        match self {
            Self::Bf16(w) => unsafe {
                launch_gemv_bf16(x, w.packed, w.o_dim, w.i_dim, nrow, out, NULL_STREAM)
            },
            Self::Fp8(w) => unsafe {
                launch_gemv_fp8(x, w.packed, w.scale, w.o_dim, w.i_dim, w.block, nrow, out)
            },
        }
    }
}

/// An attention block's four projections. One type for the two decoders that resolve them
/// per layer (Glimmer's `Handles`, the DFlash drafter's `Layer`), whose launch chains read
/// them by these names.
#[derive(Clone, Copy)]
pub struct AttnProj {
    pub q: ProjWeight,
    pub k: ProjWeight,
    pub v: ProjWeight,
    pub o: ProjWeight,
}

/// A three-projection fp8 SwiGLU MLP: gate (`w1`), up (`w3`), down (`w2`).
///
/// GLM's three DENSE layers and V4's always-resident SHARED expert are the same object under
/// two names — one weight set, three fp8 block-scaled projections, read by every row — so
/// this is one type. What differs is which kernel combines them (GLM's plain `swiglu`, V4's
/// `swiglu_clamped_bf16`), and that is a property of the layer loop, not of the weights.
///
/// Named fields rather than an array, on `V4_PROJ`'s argument: `w1` and `w3` have IDENTICAL
/// shapes, so a swap of gate and up is invisible to every structural check there is, and the
/// only defence is that the two names are written once, at each arm's placer.
#[derive(Clone, Copy)]
pub struct Fp8Mlp {
    pub gate: Fp8Weight,
    pub up: Fp8Weight,
    pub down: Fp8Weight,
}

/// One hyper-connection block's three f32 tables: `<base>_base`, `<base>_fn`, `<base>_scale`.
///
/// One type for both routed arms: V4's `layers.{l}.hc_attn`/`hc_ffn` plus its model-level
/// `hc_head`, and V4.1's per-layer pair (which has no model-level table). The three fields are
/// NAMED rather than positional because both consumers take `*const f32` pairs in different
/// orders — `launch_hc_pre` reads `(scale, base)` and the head collapse `(base, scale)` — so a
/// transposed pair compiles, runs, and is finite.
#[derive(Clone, Copy)]
pub struct HyperConn {
    pub base: *const f32,
    /// `_fn` — spelled out because `fn` is a keyword.
    pub func: *const f32,
    pub scale: *const f32,
}

/// A bf16 weight matrix resolved to a device address, with the dims the launch site needs.
///
/// Distinct from an f32 buffer rather than widened at load: V4 carries `embed` and `head` as
/// bf16 and widening them would double 2.1 GB of resident set to 4.2 GB to paper over a
/// missing kernel — and whether to requantize is a quality question with a paired-dNLL
/// measurement attached, not a loader's decision.
///
/// `*const u16` and not `*const u8`, which is what every launcher that consumes one already
/// declares: bf16 is the element type, so the pointer that names it should be the one the
/// ABI wall takes. A refill path that genuinely deals in bytes casts at its own site.
#[derive(Clone, Copy)]
pub struct Bf16Weight {
    pub packed: *const u16,
    pub o_dim: usize,
    pub i_dim: usize,
}

/// A weight matrix's `(o_dim, i_dim)`, refusing anything that is not 2-D. Every placer that
/// carries dims takes them from the tensor's own shape rather than from `cfg`, so this is the
/// one place the rank is confronted.
pub fn dims2(name: &str, shape: &[usize]) -> Result<(usize, usize)> {
    ensure!(shape.len() == 2, "{name}: expected 2-D, got {shape:?}");
    Ok((shape[0], shape[1]))
}

/// Place an F32 tensor (norms, router gate, the hyper-connection tables) into the tier.
pub fn place_f32(tier: &mut DeviceTier, st: &Safetensors, name: &str) -> Result<*const f32> {
    let (bytes, _) = st.typed(name, Dtype::F32)?;
    // f32 LE host == LE device.
    Ok(tier.place(bytes)? as *const f32)
}

/// Place a bf16 matrix verbatim (V4's `embed` / `head`). Dims from its `[o_dim, i_dim]` shape.
pub fn place_bf16(tier: &mut DeviceTier, st: &Safetensors, name: &str) -> Result<Bf16Weight> {
    let (w, shape) = st.typed(name, Dtype::Bf16)?;
    let (o_dim, i_dim) = dims2(name, shape)?;
    Ok(Bf16Weight {
        packed: tier.place(w)? as *const u16,
        o_dim,
        i_dim,
    })
}

/// One bf16 projection over one row (`out = w · x`), dims from the placed [`Bf16Weight`].
///
/// Shared by arms that run single-row bf16 projections on the null stream (`k3`, `qwen`).
///
/// A GEMM at `m = 1`, which is the reference's kernel for every LAYER projection and stays
/// theirs; K3's `lm_head` alone moved to `launch_gemv_bf16` (its `head_tail` carries the
/// measurement). A blanket swap here would move every layer's rounding against the anchors
/// for a bandwidth gain the projections were never measured to need.
///
/// # Safety
/// `x` holds `w.i_dim` live f32 on device, `out` holds `w.o_dim` writable f32, non-aliasing.
pub(crate) unsafe fn bproj(x: *const u8, w: Bf16Weight, out: *mut u8) -> Result<()> {
    unsafe {
        rivoli_backend::launch_gemm_bf16(
            x.cast(),
            w.packed,
            out.cast(),
            1,
            w.o_dim,
            w.i_dim,
            rivoli_backend::NULL_STREAM,
        )
    }
}

/// Zero-centred RMSNorm over `rows` contiguous `dim`-f32 rows, as `rows` single-row
/// `launch_rmsnorm_centered_single` launches on the null stream, in row order.
///
/// `w_stride` is how far the weight advances per row: `0` shares one weight across the rows
/// (Glimmer's batched sandwich PRE norm), `dim` gives each row its own (Qwen's per-branch
/// group norm). One author for the loop both arms had spelled.
#[derive(Clone, Copy)]
pub(crate) struct CenteredRows {
    pub(crate) rows: usize,
    pub(crate) dim: usize,
    pub(crate) w_stride: usize,
    pub(crate) eps: f32,
}

impl CenteredRows {
    /// # Safety
    /// `src` and `dst` each hold `rows * dim` f32 on device (they may be one buffer: the
    /// kernel's in-place form is supported), and `w` holds `(rows - 1) * w_stride + dim` f32.
    pub(crate) unsafe fn run(self, src: *const f32, w: *const f32, dst: *mut f32) -> Result<()> {
        (0..self.rows).try_for_each(|r| {
            // SAFETY: row `r` of `src`/`dst` and its weight row lie inside the extents above.
            unsafe {
                rivoli_backend::launch_rmsnorm_centered_single(
                    src.add(r * self.dim),
                    w.add(r * self.w_stride),
                    self.dim,
                    self.eps,
                    dst.add(r * self.dim),
                    rivoli_backend::NULL_STREAM,
                )
            }
        })
    }
}

/// Place an fp8-e4m3 block-scaled weight (`<name>.weight` F8E4M3 + `.weight_scale_inv` F32)
/// into the tier. Dims come from the weight's `[o_dim, i_dim]` shape.
///
/// **The SCALE GRID's shape is checked.** The kernel indexes
/// `scale[(o/block)·sc_cols + i/block]` with `sc_cols` derived from `i_dim` — so a grid
/// stored `[sc_cols, sc_rows]` has every tile taking a neighbour's scale (fluent wrong text,
/// no error), and a SHORTER grid has the kernel reading past the placement into the next
/// tensor's e4m3 bytes reinterpreted as f32. Found by review in the old tree on the Glimmer
/// fp8 path, where the check ran only for streamed layers and the shipping partition pinned
/// all 52 — it iterated zero times.
///
/// The V4 arm inherited the check by using this placer rather than the reference's, which had
/// none: `old:src/memory/pin.rs::place_fp8` placed both tensors and read the grid's shape not
/// at all. That is the whole return on the factoring above.
pub fn place_fp8(
    tier: &mut DeviceTier,
    st: &Safetensors,
    name: &str,
    block: usize,
) -> Result<Fp8Weight> {
    let (w, shape) = st.typed(&format!("{name}.weight"), Dtype::F8E4M3)?;
    let (o_dim, i_dim) = dims2(&format!("{name}.weight"), shape)?;
    let (sc, sshape) = st.typed(&format!("{name}.weight_scale_inv"), Dtype::F32)?;
    let want = [o_dim.div_ceil(block), i_dim.div_ceil(block)];
    ensure!(
        sshape == want,
        "{name}.weight_scale_inv is {sshape:?}, but a [{o_dim}, {i_dim}] weight at \
         block {block} implies {want:?} — a grid of the wrong extent mis-tiles silently"
    );
    let packed = tier.place(w)?;
    let scale = tier.place(sc)?;
    Ok(Fp8Weight {
        packed,
        scale: scale as *const f32,
        block,
        o_dim,
        i_dim,
    })
}

/// The tier, tensors and fp8 block a GLM/V4 layer placer passes to [`place_fp8`] — one
/// parameter for the triple that enters `place_layers`/`place_shared` together, so their
/// signatures list only what varies (config, layer, range). Built with [`Fp8Source::new`] at
/// every site so the two `build`s do not repeat a five-line literal.
pub struct Fp8Source<'a> {
    pub tier: &'a mut DeviceTier,
    pub st: &'a Safetensors,
    pub block: usize,
}

impl<'a> Fp8Source<'a> {
    pub fn new(tier: &'a mut DeviceTier, st: &'a Safetensors, block: usize) -> Self {
        Self { tier, st, block }
    }
}

/// Every `*.safetensors` byte in `dir`, optionally skipping one file by name.
///
/// **It is the artifact's own file length, not a second derivation of the placement layout.**
/// A converter writes the resident file from exactly the tensor list its pin places, so the
/// file IS the footprint — the old tree replaced 73 lines of per-shard re-derivation with
/// this, because the copy nothing executed was free to drift. The bias is deliberate:
/// over-count only shrinks the routed pool; under-count is what `DeviceTier::place` bails on.
/// It over-counts by each file's header and by whatever the pin reads to the HOST rather than
/// placing (GLM's router bias, V4's `tid2eid` and gate bias).
///
/// `skip` is GLM's unplaced `indexer.safetensors`; V4 and Glimmer pass `None`. It is a
/// parameter rather than a filter each caller applies because the answer is one arithmetic
/// with one exception, and two copies of a directory walk is what this replaced.
pub fn safetensors_bytes(dir: &str, skip: Option<&str>) -> Result<usize> {
    let mut total = 0usize;
    for entry in std::fs::read_dir(dir).with_context(|| format!("read dir {dir}"))? {
        let p = entry.with_context(|| format!("read dir {dir}"))?.path();
        let is_st = p.extension().is_some_and(|x| x == "safetensors");
        let skipped = skip.is_some_and(|s| p.file_name().is_some_and(|n| n == s));
        if !is_st || skipped {
            continue;
        }
        total += p.metadata().with_context(|| format!("stat {p:?}"))?.len() as usize;
    }
    Ok(total)
}

/// The [`Floor`] a **weights-only** budget states: the always-resident tier, plus the pool's
/// minimum batch slots, and nothing for KV or scratch.
///
/// **The two zeros are a semantic claim about `--max-mem`, not an assertion that KV is
/// free.** Both routed-expert arms' `--max-mem` has always budgeted weights only — every
/// recorded benchmark in `docs/measurement/benchmarks.md` reads it that way — so folding KV
/// in is a change to what the flag MEANS, owed its own measured change rather than a quiet
/// one inside a port. `crate::glimmer::pin` deliberately does NOT use this: its floor charges
/// for the KV cache and the activation scratch, because that arm's flag was defined that way
/// from the start and its per-layer state is the same order as its weights.
///
/// What the omission costs, per arm, so a reader can size the lie. GLM allocates its KV slabs
/// outside this (~51 KB/token) and its activation scratch is `MAXROW`-shaped, i.e. constant.
/// **V4's is the larger one and it is NOT constant**: its prefill is one whole-prompt pass, so
/// every `[m, ..]` buffer is sized for `--ctx` — `crate::v4::engine::V4Engine::max_m` states
/// the shape — and the per-layer `[ring ‖ compressed]` cache adds
/// `(window + max_ctx/ratio) · head_dim · 4` bytes per layer on top. Both grow with `--ctx`
/// while this floor does not, which is the direction that matters: raising `--ctx` shrinks the
/// pool by an amount the partition never sees.
///
/// No total is stated here on purpose. It is a product of six config values and would be a
/// prose number nothing checks; what a reader needs is that the term EXISTS, is O(`--ctx`),
/// and is unbudgeted.
///
/// One function and not a literal per pin, because the literal is four fields of one type
/// and a transposed pair type-checks: `always_resident` and `slot_bytes` are both a
/// [`Bytes`] and swapping them sizes the tier from the batch and the batch from the tier.
///
/// Private: [`plan_pool`] is the only caller and the only way a routed arm should reach a
/// [`Floor`], because stating the floor and executing the partition over it are one act.
fn weights_only_floor(tier_cap: usize, slot_bytes: usize) -> Floor {
    Floor {
        always_resident: Bytes(tier_cap as u64),
        kv_at_max_ctx: Bytes(0),
        scratch: Bytes(0),
        slot_bytes: Bytes(slot_bytes as u64),
    }
}

/// `count` equal-sized streamable units with dense ascending ids — the priority list
/// `partition()` pins a PREFIX of.
///
/// The ORDER is the caller's claim and stays documented at the caller ([`PoolPlan::for_set`]
/// for a set streamed whole). What is here is only the construction, which is where the
/// saturating conversions live and is identical wherever the units are equal.
///
/// `saturating` rather than `?` on both casts: a `usize` that does not fit a `u32` id means
/// four billion experts, and a partition over a truncated list would be a wrong answer where
/// a clamped one is merely a refusal downstream.
pub fn stream_units(count: usize, unit: usize) -> Vec<Unit> {
    let unit = u64::try_from(unit).unwrap_or(u64::MAX);
    let bytes = std::num::NonZeroU64::new(unit).unwrap_or(std::num::NonZeroU64::MIN);
    (0..count)
        .map(|i| Unit {
            id: UnitId(u32::try_from(i).unwrap_or(u32::MAX)),
            bytes,
        })
        .collect()
}

/// Every expert of every layer in `layers`, layer-major — [`PoolPlan::for_set`]'s list, split
/// out so the span (the set's own range, never the model's) is testable without a set on disk.
fn units_over(layers: std::ops::Range<usize>, n_experts: usize, slot: usize) -> Vec<Unit> {
    stream_units(layers.len() * n_experts, slot)
}

/// The run's device budget and the routed pool's startup knobs — the four things a pin needs
/// that come from the command line rather than from the artifact.
///
/// One type for both routed arms. **GLM's `--mode` is deliberately NOT in it**: V4's routed
/// format is `.f4` because that is what the checkpoint stores, so it has no `RoutedFmt` to
/// carry and a field it always filled in the same way would be exactly the "knob nothing
/// spends" `rivoli_core::legality` exists to stop. GLM takes its format as its own argument.
#[derive(Clone, Copy)]
pub struct PinCfg<'a> {
    /// Total device budget (`--max-mem`, auto-discovered when absent).
    pub capacity: usize,
    pub cache_policy: &'a str,
    pub two_q: rivoli_core::cache::TwoQSplit,
    pub trace_path: Option<&'a str>,
    /// ARENA REFRESH mitigation — see `fetch::stream` and
    /// `docs/investigations/glm-nondeterminism-worklog.md`.
    pub arena_refresh: bool,
    /// `--copy-via-cpu`: the bounce→slot hop as a host memcpy — the candidate fix. See
    /// `fetch::stream::FetchKnobs::cpu_copy`.
    pub copy_via_cpu: bool,
    /// May a discovered secondary device hold the logit head? The arm's option-2 gate: a pin
    /// that never opted in runs its primary-only path exactly as before.
    pub secondary_gpu: bool,
    /// Token rows one routed submit may carry: 1, unless `--verify-probe K` asks Inkling's k-row
    /// verify for `K` — so a build carrying the probe places experts as stock until the flag.
    pub batch_rows: usize,
}

impl PinCfg<'static> {
    /// The STOCK configuration over `capacity` device bytes: 2q policy, no trace, the
    /// mitigation and the candidate fix both off. Spelled ONCE — the fixtures that must not
    /// silently test a candidate fix (`glm_smoke`, the anchor decodes) all want exactly this,
    /// and two hand-written copies of it is how a field gets updated in one and not the other
    /// (the `arena_refresh` field, then the since-deleted `direct_vmm_dma` — see
    /// `docs/investigations/glm-nondeterminism-closeout.md` — each did exactly that to
    /// `k3_anchor_decode`).
    pub fn stock(capacity: usize) -> PinCfg<'static> {
        PinCfg {
            capacity,
            cache_policy: "2q",
            two_q: rivoli_core::cache::TwoQSplit::default(),
            trace_path: None,
            arena_refresh: false,
            copy_via_cpu: false,
            // Single-GPU by default: every anchor and smoke fixture keeps the deterministic
            // primary-only path unless it explicitly opts in.
            secondary_gpu: false,
            batch_rows: 1,
        }
    }
}

/// An offloaded head together with the primary bytes it freed — `None` when the arm did not
/// opt in, no secondary device was found, or the head did not fit.
pub type OffloadedHead = Option<(SecondaryHead, usize)>;

/// Split an [`OffloadedHead`] into the head and the primary bytes the offload freed.
///
/// The one destructuring every routed arm's pin goes through, so the freed bytes leave the
/// resident set BEFORE the partition that sizes the pinned experts from it (P6); `(None, 0)`
/// is the arm that did not offload, not an error.
pub fn split_offload(offloaded: OffloadedHead) -> (Option<SecondaryHead>, usize) {
    match offloaded {
        Some((head, freed)) => (Some(head), freed),
        None => (None, 0),
    }
}

/// Probe, plan, build, and announce — the one body both head helpers share.
///
/// `weight_bytes` is what the primary gives up, which is exactly what
/// [`plan_tail`]'s `primary_freed` reports back: the head's weights and nothing else
/// (secondary scratch was never primary memory). `build` runs only after the plan says
/// the head fits, so a device too small is never touched.
fn offload_head(
    enabled: bool,
    weight_bytes: usize,
    spec: HeadSpec,
    build: impl FnOnce(DeviceId) -> Result<SecondaryHead>,
) -> Result<OffloadedHead> {
    // No probe at all for an arm that did not opt in.
    let Some(dev) = enabled.then(probe_secondary).flatten() else {
        return Ok(None);
    };
    let charge = HeadCharge {
        weight_bytes: Bytes(u64::try_from(weight_bytes).unwrap_or(u64::MAX)),
        scratch_bytes: Bytes(SecondaryHead::scratch_bytes(spec.hidden, spec.vocab) as u64),
    };
    // No tail layers yet: Option 2 lands the head first, and the plan is all-or-nothing.
    let plan = plan_tail(budget_of(&dev), charge, &[]);
    if !plan.offload_head {
        return Ok(None);
    }
    let head = build(dev.id)?;
    let freed = usize::try_from(plan.primary_freed.0).unwrap_or(usize::MAX);
    tracing::info!(
        "secondary GPU {} ({}): offloaded lm_head + final_norm ({:.2} GiB freed on primary)",
        dev.id.0,
        dev.arch,
        freed as f64 / (1u64 << 30) as f64,
    );
    Ok(Some((head, freed)))
}

/// Offload a bf16 `lm_head` named by `(norm, head)` in `st`, returning the head and the
/// primary bytes it frees. Used by V4 and K3, whose final norm is also uploaded.
pub fn try_offload_bf16_head(
    enabled: bool,
    st: &Safetensors,
    names: (&str, &str),
    spec: HeadSpec,
) -> Result<OffloadedHead> {
    let (norm, _) = st.typed(names.0, Dtype::F32)?;
    let (head, _) = st.typed(names.1, Dtype::Bf16)?;
    try_offload_bf16_head_bytes(enabled, norm, head, spec)
}

/// [`try_offload_bf16_head`] over HOST bytes, for an arm whose final norm is BF16 on disk
/// and must be widened before upload (K3).
pub fn try_offload_bf16_head_bytes(
    enabled: bool,
    norm_f32: &[u8],
    head_bf16: &[u8],
    spec: HeadSpec,
) -> Result<OffloadedHead> {
    let weight_bytes = norm_f32.len() + head_bf16.len();
    offload_head(enabled, weight_bytes, spec, |dev| {
        SecondaryHead::from_bf16(
            dev,
            Bf16Upload {
                norm: norm_f32,
                head: head_bf16,
            },
            spec,
        )
    })
}

/// Offload GLM's int8 `lm_head`: `names.0` is the f32 final norm, `names.1` the i8 matrix,
/// and `<names.1>.scale` its per-row scales.
pub fn try_offload_int8_head(
    enabled: bool,
    st: &Safetensors,
    names: (&str, &str),
    head: HeadSpec,
) -> Result<OffloadedHead> {
    // A disabled arm opens nothing at all: the typed handles below ARE the head's bytes.
    if !enabled {
        return Ok(None);
    }
    let (norm, _) = st.typed(names.0, Dtype::F32)?;
    let (packed, _) = st.typed(names.1, Dtype::I8)?;
    let (scale, _) = st.typed(&format!("{}.scale", names.1), Dtype::F32)?;
    let weight_bytes = norm.len() + packed.len() + scale.len();
    offload_head(enabled, weight_bytes, head, |dev| {
        SecondaryHead::from_int8(
            dev,
            Int8Upload {
                norm,
                packed,
                scale,
            },
            head,
        )
    })
}

/// [`HeadSpec`] for every routed arm: the config's `f64` epsilon rounded to f32, no softcap,
/// and the arm's own kernel — [`launch_gemv_bf16`](rivoli_backend::launch_gemv_bf16), which is
/// the PRIMARY head's kernel since 2026-12-05 too, so the two rungs stay bit-identical.
///
/// It was `launch_gemm_bf16` at `m = 1` until then. The GEMM's one-wave-per-output grid ran
/// the head at 175 GB/s on the 8060S and 251 GB/s on the RX 5700; the GEMV's wave-per-row grid
/// measured 235 and 400+ GB/s — ~4 ms/token on Glimmer's primary and ~2.6 ms on V4's.
///
/// One constructor because the literal is five lines under rustfmt and identical across GLM,
/// V4 and K3.
pub fn head_spec(hidden: usize, vocab: usize, eps: f32) -> HeadSpec {
    HeadSpec {
        hidden,
        vocab,
        eps,
        softcap: None,
        use_gemv_bf16: true,
    }
}

/// The null [`Bf16Weight`] a pin holds in place of an offloaded `head`. The type cannot say
/// "do not read this", so the one construction site does.
pub fn no_bf16_weight() -> Bf16Weight {
    Bf16Weight {
        packed: std::ptr::null(),
        o_dim: 0,
        i_dim: 0,
    }
}

/// Shrink the resident set by the bytes an offloaded head freed on the primary. Must run
/// BEFORE the partition: those bytes are what `partition()` can turn into pinned experts
/// (P6). The check refuses a plan that would subtract more than the artifact holds.
pub fn tier_after_offload(resident: usize, freed: usize) -> Result<usize> {
    ensure!(
        freed <= resident,
        "offloaded head ({freed} bytes) exceeds the resident set ({resident} bytes)"
    );
    Ok(resident - freed)
}

/// How many experts one `submit` carries, and what one costs — the shape an arm's MoE
/// kernels impose on the pool.
///
/// Constructed rather than written, because the bound is the pool's and every arm was
/// checking it with its own `ensure!` and its own wording. `top_k` and `max_batch` are
/// different numbers whenever an arm batches rows (GLM's is the UNION of `rows` rows' picks
/// plus its folded shared expert), and sizing the pool's scratch from `top_k` alone left GLM
/// budgets between 8 and 16 slots passing startup and failing mid-run — which is the case
/// this type exists to make unwriteable.
#[derive(Clone, Copy)]
pub struct Batch {
    /// One layer's demand count; sizes the io_uring ring, not the batch scratch.
    pub top_k: usize,
    /// The largest `submit` batch this arm will send.
    pub max_batch: usize,
    /// One streamed expert's slot stride.
    pub unit_bytes: usize,
}

impl Batch {
    /// The batch a pass of `rows` token rows submits: the UNION of their picks, plus
    /// `n_shared` routed-format shared blocks folded in.
    ///
    /// `rows` and `n_shared` are the two arm-shaped facts. GLM batches up to `MAXROW` rows
    /// and folds ONE shared expert into the routed dispatch; V4 passes `rows = 1` because its
    /// FP4 kernel has no other instantiation and `n_shared = 0` because its shared expert is
    /// fp8 and RESIDENT rather than a `.f4` block. Both facts are stated at the call sites,
    /// where the kernel that imposes them is named.
    ///
    /// The union is an over-estimate whenever two rows pick the same expert (measured ~31%
    /// overlap on GLM), and that is the right direction: it is what the fixed scratch must
    /// hold, not what a typical layer uses.
    pub fn union(top_k: usize, rows: usize, n_shared: usize, unit_bytes: usize) -> Result<Self> {
        let max_batch = top_k * rows + n_shared;
        ensure!(
            max_batch <= crate::routed::MAX_BATCH,
            "top_k {top_k} x {rows} row(s) + {n_shared} shared = {max_batch} exceeds the \
             {}-slot batch scratch",
            crate::routed::MAX_BATCH
        );
        Ok(Self {
            top_k,
            max_batch,
            unit_bytes,
        })
    }
}

/// What a routed arm brings to the placement decision: the units it can stream, what the
/// resident tier takes, and its [`Batch`] shape.
///
/// A named struct rather than four more arguments on [`PoolPlan::decide`], so the pin's three
/// inputs to the decision read as what they are at the one call site each arm has.
pub struct PoolPlan<'a> {
    /// Names the arm in the refusal, so a `--max-mem` message says which pin could not be
    /// placed on a machine that holds more than one artifact.
    arm: &'static str,
    /// The priority list, in the order a prefix of it should be pinned. See [`stream_units`].
    /// Borrowed when one list serves several pools (Inkling's chained formats), owned when
    /// [`Self::for_set`] derives it.
    units: std::borrow::Cow<'a, [Unit]>,
    /// The always-resident tier, INCLUDING its alignment slack — what the floor charges.
    tier_cap: usize,
    batch: Batch,
}

impl<'a> PoolPlan<'a> {
    /// The inputs to one arm's placement decision. Four positional arguments and no
    /// transposition hazard: every type is distinct, which is why this is a constructor
    /// rather than a literal a caller fills in.
    pub fn new(
        arm: &'static str,
        units: impl Into<std::borrow::Cow<'a, [Unit]>>,
        tier_cap: usize,
        batch: Batch,
    ) -> Self {
        Self {
            arm,
            units: units.into(),
            tier_cap,
            batch,
        }
    }

    /// The plan for one routed set streamed whole: every expert of every layer the SET holds,
    /// layer-major, at the set's own slot size.
    ///
    /// Layer-major because decode's access is cyclic over layers: pinning a prefix of it is
    /// the static partition that cyclic access makes optimal (the Belady degenerate), and any
    /// per-expert evidence that beats uniform arrives later as a REORDERING of this list,
    /// never as a second placement author. It spans the ARTIFACT's range rather than the
    /// model's — a partial convert enumerates what it holds, or the partition would size the
    /// pool for experts the set does not contain — and a set opened over `dense..n_layers`
    /// skips the dense layers by construction.
    pub fn for_set(arm: &'static str, set: &ExpertSet, tier_cap: usize, batch: Batch) -> Self {
        let units = units_over(set.layers(), set.n_experts(), set.expert_slot());
        Self::new(arm, units, tier_cap, batch)
    }

    /// **THE PLACEMENT DECISION**, for both routed arms: state the floor, execute the
    /// partition, and turn its answer into the pool's byte budget and config.
    ///
    /// Returns rather than allocates, and that is load-bearing: every caller runs this BEFORE
    /// any device allocation, so a budget below the floor is a refusal with the arithmetic in
    /// it at startup and the run never degrades (P6). Opening the pool here would put a
    /// ~100 GiB VMM reservation ahead of the resident tier's, which is the reverse of the
    /// order both pins want — the tier is the allocation that must not fail.
    ///
    /// The pool's byte budget IS the partition: batch slots plus the pinned prefix.
    /// [`pool_budget`]'s O_DIRECT rounding still applies, because the arena anchors HOT slots
    /// at the high end and an unaligned budget would misalign every hot-slot DMA destination.
    ///
    /// One method and not a sequence per pin, because the sequence is the same five steps over
    /// the same numbers and `build.rs`'s duplication gate said so the moment the second routed
    /// arm landed. What stays at each caller is what differs: which units and which batch
    /// shape. The streamed arms' residency line is [`log_residency`].
    ///
    /// **A method on the plan, so each arm's call is ONE statement.** Two callers of one
    /// function is not duplication, but the residue is still a token run, and a four-field
    /// struct literal is five lines under rustfmt's `struct_lit_width` — long enough for the
    /// gate to match it. Written as a statement it is what it should have been anyway.
    pub fn decide(self, pin: PinCfg<'a>) -> Result<(Partition, PoolCfg<'a>)> {
        let b = self.batch;
        let floor = weights_only_floor(self.tier_cap, b.max_batch * b.unit_bytes);
        let placement = partition(&self.units, Bytes(pin.capacity as u64), floor)
            .map_err(|r: Refusal| anyhow::anyhow!("{r} ({} pin, --max-mem)", self.arm))?;
        let budget = pool_budget(
            self.tier_cap + (b.max_batch + placement.pinned.len()) * b.unit_bytes,
            self.tier_cap,
        );
        tracing::info!(
            "{} partition: {} of {} routed experts fit resident beyond the {} batch slots \
             ({:.1} GiB pool)",
            self.arm,
            placement.pinned.len(),
            self.units.len(),
            b.max_batch,
            budget as f64 / (1u64 << 30) as f64,
        );
        let cfg = PoolCfg {
            arena_refresh: pin.arena_refresh,
            copy_via_cpu: pin.copy_via_cpu,
            budget,
            top_k: b.top_k,
            max_batch: b.max_batch,
            policy: pin.cache_policy,
            two_q: pin.two_q,
            trace: pin.trace_path,
        };
        Ok((placement, cfg))
    }
}

/// The residency line a streamed arm owes after [`PoolPlan::decide`]: the resident tier as
/// allocated (`tier_cap`: after any head offload, slack included), the set's layer range, the
/// routed set's size, and the FRACTION of it pinned.
///
/// The fraction is the number that explains every later measurement of a set that cannot fit
/// (V4's 43-layer `.f4` is 137 GiB against ~115 GiB of budget), so a run whose fraction is not
/// in its log never happened. A log line and not a check: the streaming is the point.
pub fn log_residency(arm: &str, tier_cap: usize, set: &ExpertSet, pinned: usize) {
    let layers = set.layers();
    let gib = |b: f64| b / (1u64 << 30) as f64;
    let units = layers.len() * set.n_experts();
    tracing::info!(
        "{arm} resident {:.2} GiB over layers [{}, {}); routed set {:.2} GiB, {:.1}% resident",
        gib(tier_cap as f64),
        layers.start,
        layers.end,
        gib(units as f64 * set.expert_slot() as f64),
        100.0 * pinned as f64 / units.max(1) as f64,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The unit list is the priority ORDER `partition()` pins a prefix of, and it must span the
    /// SET's own layer range rather than the model's — a partial convert over layers 3..6 that
    /// enumerated six layers' worth would size the pool for experts the set does not hold.
    /// Ids dense and ascending, because the prefix `partition` pins is positional.
    #[test]
    fn the_unit_list_is_layer_major_over_the_sets_own_range() {
        let units = units_over(3..6, 4, 1024);
        assert_eq!(units.len(), 12, "3 layers x 4 experts, not 6 x 4");
        assert!(
            units.iter().enumerate().all(|(i, u)| u.id.0 as usize == i),
            "ids must be dense and ascending — the prefix `partition` pins is positional"
        );
        assert!(units.iter().all(|u| u.bytes.get() == 1024));
    }
}
