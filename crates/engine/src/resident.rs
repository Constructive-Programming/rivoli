//! What a resident weight set is made of: the resolved-weight types every arm's pin hands
//! to a launcher, the placers that build them out of a `Safetensors`, the artifact's own
//! byte total, and the [`StreamedFloor`] a weights-only budget states.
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

mod head;
pub use head::{
    OffloadedHead, head_spec, no_bf16_weight, split_offload, tier_after_offload,
    try_offload_bf16_head, try_offload_bf16_head_bytes, try_offload_int8_head,
};

use crate::device::DeviceTier;
use crate::routed::{PoolCfg, RoutedGeom, pool_budget};
use anyhow::{Context, Result, ensure};
use rivoli_artifact::format::{Dtype, ExpertSet, Safetensors};
use rivoli_backend::{NULL_STREAM, launch_gemv_bf16, launch_gemv_fp8};
use rivoli_core::residency::{Bytes, FetchCharge, Partition, StreamedFloor, Unit, UnitId};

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

impl Fp8Weight {
    /// `[o_dim, i_dim]` codes under their grid of `block`-square scale tiles.
    pub fn new(
        packed: *const u8,
        scale: *const f32,
        block: usize,
        [o_dim, i_dim]: [usize; 2],
    ) -> Self {
        Self {
            packed,
            scale,
            block,
            o_dim,
            i_dim,
        }
    }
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

impl Bf16Weight {
    /// `parts` as one weight, for matrices that read one activation: placed back to back they are
    /// the rows of a single matrix, so one launch computes them all, each row's bits its own.
    pub fn stacked(parts: &[Bf16Weight]) -> Result<Bf16Weight> {
        let (first, rest) = parts.split_first().context("no bf16 weights to stack")?;
        rest.iter().try_fold(*first, |all, w| {
            let end = all.packed.wrapping_add(all.o_dim * all.i_dim);
            ensure!(
                end == w.packed && all.i_dim == w.i_dim,
                "bf16 weights [{}, {}] and [{}, {}] are not placed back to back",
                all.o_dim,
                all.i_dim,
                w.o_dim,
                w.i_dim
            );
            Ok(Bf16Weight {
                o_dim: all.o_dim + w.o_dim,
                ..all
            })
        })
    }
}

/// A weight matrix's `(o_dim, i_dim)`, refusing anything that is not 2-D. Every placer that
/// carries dims takes them from the tensor's own shape rather than from `cfg`, so this is the
/// one place the rank is confronted.
pub fn dims2(name: &str, shape: &[usize]) -> Result<(usize, usize)> {
    ensure!(shape.len() == 2, "{name}: expected 2-D, got {shape:?}");
    Ok((shape[0], shape[1]))
}

/// Place an f32 tensor (norms, router gate, the hyper-connection tables) into the tier — F32
/// as stored, or a snapshot's BF16 widened at load ([`Safetensors::f32_bytes`]).
pub fn place_f32(tier: &mut DeviceTier, st: &Safetensors, name: &str) -> Result<*const f32> {
    let (bytes, _) = st.f32_bytes(name)?;
    // f32 LE host == LE device.
    Ok(tier.place(&bytes)? as *const f32)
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
    // SAFETY: forwarded.
    unsafe { bproj_rows(x, w, out, 1) }
}

/// [`bproj`] over `rows` packed activation rows into as many packed output rows, each row's bits
/// its own.
///
/// # Safety
/// [`bproj`]'s, for every row.
pub(crate) unsafe fn bproj_rows(
    x: *const u8,
    w: Bf16Weight,
    out: *mut u8,
    rows: usize,
) -> Result<()> {
    unsafe {
        rivoli_backend::launch_gemm_bf16(
            x.cast(),
            w.packed,
            out.cast(),
            rows,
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

/// Place an fp8-e4m3 block-scaled weight (`<name>.weight` F8E4M3 + its f32 scale grid, an
/// artifact's `.weight_scale_inv` or a snapshot's e8m0 `.scale` widened at load) into the
/// tier. Dims come from the weight's `[o_dim, i_dim]` shape.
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
    place_fp8_with(st, name, block, |bytes| tier.place(bytes))
}

/// [`place_fp8`] through any tier's placer — the primary's `DeviceTier` or the secondary
/// GPU's `SecondaryTier` — so both check the grid the same way.
pub(crate) fn place_fp8_with(
    st: &Safetensors,
    name: &str,
    block: usize,
    mut place: impl FnMut(&[u8]) -> Result<*mut u8>,
) -> Result<Fp8Weight> {
    ensure!(block > 0, "{name}: fp8 block must be non-zero");
    let wname = format!("{name}.weight");
    let (w, shape) = st.typed(&wname, Dtype::F8E4M3)?;
    let (o_dim, i_dim) = dims2(&wname, shape)?;
    let (sc, sshape) = st.fp8_scale_f32(name)?;
    let want = [o_dim.div_ceil(block), i_dim.div_ceil(block)];
    ensure!(
        sshape == want,
        "{name}'s scale grid is {sshape:?}, but a [{o_dim}, {i_dim}] weight at \
         block {block} implies {want:?} — a grid of the wrong extent mis-tiles silently"
    );
    let (packed, scale) = (place(w)?, place(&sc)?);
    Ok(Fp8Weight::new(
        packed,
        scale as *const f32,
        block,
        [o_dim, i_dim],
    ))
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

/// The [`StreamedFloor`] a **weights-only** budget states: the always-resident tier, the pool's
/// minimum batch slots, and its [`FetchCharge`] — the bounce ring and any RAM-resident expert bytes,
/// which the pool uses beside its arena — and nothing for KV or activation scratch.
///
/// **The missing KV and activation scratch are a semantic claim about `--max-mem`, not an
/// assertion that they are free.** Both routed-expert arms' `--max-mem` has always budgeted weights only — every
/// recorded benchmark in `docs/measurement/benchmarks.md` reads it that way — so folding KV
/// in is a change to what the flag MEANS, owed its own measured change rather than a quiet
/// one inside a port. `crate::glimmer::pin` deliberately does NOT use this: its floor charges
/// for the KV cache and the activation scratch, because that arm's flag was defined that way
/// from the start and its per-layer state is the same order as its weights.
///
/// What the omission costs, per arm, so a reader can size the lie. GLM allocates its KV slabs
/// outside this (~51 KB/token) and its activation scratch is `MAXROW`-shaped, i.e. constant.
/// **V4.1's is the larger one and it is NOT constant**: its prefill is one whole-prompt pass,
/// so every `[m, ..]` buffer is sized for `--ctx` — `crate::v4::engine::Ceiling::max_m` states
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
/// An arm that does budget them states them once, through [`PoolPlan::with_state`].
///
/// Private: [`PoolPlan::decide`] is the only caller and the only way a routed arm should reach a
/// [`StreamedFloor`], because stating the floor and executing the partition over it are one act.
fn weights_only_floor(tier_cap: usize, slot_bytes: usize, fetch: FetchCharge) -> StreamedFloor {
    StreamedFloor {
        tier: Bytes(tier_cap as u64),
        slots: Bytes(slot_bytes as u64),
        state: Bytes(0),
        fetch,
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
    /// Where a routed miss reads from; only V4.1's pin spends anything but `Snapshot`.
    pub expert_source: &'a crate::seam::ExpertSource,
    /// `--fetch-ring`: the exact ring asked for, or `None` for the one the batch needs
    /// ([`rivoli_core::residency::FetchShape::charge`]).
    pub fetch_ring: Option<usize>,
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
            expert_source: &crate::seam::ExpertSource::Snapshot,
            fetch_ring: None,
        }
    }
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
    /// See [`Self::with_state`].
    state: usize,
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
            state: 0,
        }
    }

    /// Charge `bytes` the arm allocates beside the weights (its context's state, its activation
    /// scratch) before any expert is pinned. Without it the plan is weights-only.
    pub fn with_state(self, bytes: usize) -> Self {
        Self {
            state: bytes,
            ..self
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
    ///
    /// `geom` is the pool's read geometry, which sizes its fetch ring: the ring's bounce arena
    /// and any RAM-resident expert bytes come out of `pin.capacity` here, before the pin, so a
    /// larger `--fetch-ring` or `--scales-in-ram` pins fewer experts instead of overrunning the
    /// budget. The charge rides out in [`PoolCfg::fetch`], so
    /// [`RoutedPool::new`](crate::routed::RoutedPool::new) allocates exactly the ring charged.
    pub fn decide(self, pin: PinCfg<'a>, geom: &RoutedGeom) -> Result<(Partition, PoolCfg<'a>)> {
        let b = self.batch;
        let fetch = geom
            .fetch_shape(b.max_batch)
            .charge(pin.fetch_ring)
            .with_context(|| format!("{} pin", self.arm))?;
        let floor = StreamedFloor {
            state: Bytes(self.state as u64),
            ..weights_only_floor(self.tier_cap, b.max_batch * b.unit_bytes, fetch)
        };
        let placement = floor
            .place(&self.units, Bytes(pin.capacity as u64))
            .map_err(|r| anyhow::anyhow!("{}", floor.refusal(self.arm, r)))?;
        let budget = pool_budget(
            self.tier_cap + (b.max_batch + placement.pinned.len()) * b.unit_bytes,
            self.tier_cap,
        );
        tracing::info!(
            "{} partition: {} of {} routed experts fit resident beyond the {} batch slots \
             ({} pool slots, {:.1} GiB pool); fetch ring {} charged {:.1} MiB beside it",
            self.arm,
            placement.pinned.len(),
            self.units.len(),
            b.max_batch,
            b.max_batch + placement.pinned.len(),
            budget as f64 / (1u64 << 30) as f64,
            fetch.ring,
            fetch.bytes.0 as f64 / (1u64 << 20) as f64,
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
            fetch,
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
