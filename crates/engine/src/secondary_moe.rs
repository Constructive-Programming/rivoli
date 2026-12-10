//! The secondary discrete GPU's EXPERT tier: a static slice of the routed experts, preloaded
//! into one VRAM slab and computed CONCURRENTLY with the primary's remaining experts.
//!
//! [`rivoli_core::secondary::plan_expert_tier`] decides HOW MANY experts fit; this module
//! decides which ones, places them, and spends them. The two are one decision split at the
//! pure/imperative seam every other arm of Option 2 uses: the planner is total arithmetic over
//! plain data, and everything below names a device.
//!
//! # Why a tier of whole experts, and why spread across every layer
//!
//! A streaming MoE's routed experts are the mass (V4: 137 GiB against a ~115 GiB budget), and
//! they are independent per token: expert `(l, e)` contributes to the routed sum and to nothing
//! else. So a second device can take a STATIC subset of them, and the only thing that decides
//! which subset is which one buys the most overlap. It is not a prefix of the layer order:
//! decode visits every layer once per token, so a tier concentrated in layers `0..k` would
//! accelerate `k` layers and leave the rest exactly as they were. Round-robin over EXPERTS
//! across all layers ([`spread_picks`]) puts `count / n_layers` experts on every layer, so on
//! every layer the second device has work to run beside the first device's.
//!
//! The second half of the same argument is the one that pays even at `count = 0` hits: an expert
//! the tier owns is never submitted to [`crate::routed::RoutedPool`], so it consumes no pool
//! slot, issues no NVMe read, and leaves the pool's pinned prefix and batch slots to the experts
//! that are actually streamed.
//!
//! # Why the answer is BIT-EXACT (P4)
//!
//! Three facts, and each is a property of code that already exists:
//!
//! 1. **The same kernel computes the same expert.** The tier launches the artifact's own
//!    `.f4`/`.mxfp8` range kernel over descriptors built from the same bytes, the same slot
//!    offsets and a byte copy of the same activation. There is no second arithmetic.
//! 2. **The accumulator is integer.** `launch_moe_expert_range_*` adds into a `u64` fixed-point
//!    row, and integer addition is associative and commutative — so regrouping experts between
//!    devices cannot change the sum.
//! 3. **The drain sums rows, then converts ONCE.** `launch_moe_acc_drain`'s `rows` argument
//!    already exists for "one row per producer stream"; the second device is one more producer,
//!    so it gets row [`SECONDARY_ACC_ROW`], [`merge_into`] copies that row into the primary's
//!    accumulator before the drain, and the drain's single `i64` sum is identical to the
//!    single-device run's. No floating-point reassociation happens anywhere, which is why the
//!    comparison in `tests/secondary_gpu.rs` is `==` and not a tolerance.
//!
//! # The protocol, and where the concurrency comes from
//!
//! HIP's null stream is per-DEVICE, so a launch on the second device's null stream returns to
//! the host immediately and runs beside the first device's work. One layer is therefore:
//!
//! 1. [`SecondaryMoETier::enqueue`] — copy the activation row across, upload the descriptor
//!    table, zero the accumulator row, and launch. The host is free the moment it returns.
//! 2. The primary's own dispatch runs unchanged (pool submit, compute/miss streams, shared
//!    expert) while the second device is still executing.
//! 3. [`SecondaryMoETier::merge_into`] — join the second device, peer-copy its accumulator row
//!    into the primary's row [`SECONDARY_ACC_ROW`], and zero it for the next layer.
//! 4. The primary drains `MOE_ACC_ROWS` rows once, exactly as it drains two today.

use crate::device::as_le_bytes;
use crate::routed::{ExpertSlot, expert_key, slot_at};
use crate::secondary::{PeerStage, SecondaryBuf, budget_of, probe_secondary};
use anyhow::{Context, Result, bail, ensure};
use rivoli_artifact::format::ExpertSet;
use rivoli_artifact::format::RoutedFmt;
use rivoli_backend::{
    DeviceGuard, DeviceId, ExpertDescF4, NULL_STREAM, fill_u32, launch_moe_expert_range_f4,
    launch_moe_expert_range_f4_situ_f32, launch_moe_expert_range_mxfp8_situ,
};
use rivoli_core::residency::Bytes;
use rivoli_core::routing::Combine;
use rivoli_core::secondary::plan_expert_tier;
use std::{
    collections::HashMap,
    fs::File,
    io,
    mem::ManuallyDrop,
    num::NonZeroU64,
    os::fd::{FromRawFd, RawFd},
    os::unix::fs::FileExt,
    time::Instant,
};

/// The accumulator row the second device's experts land in. Row 0 is the primary's compute
/// stream and row 1 its miss stream (`crate::v4::engine::MOE_ACC_ROWS`), so this is the third
/// producer — and the drain's `rows` argument is exactly "how many producers", not "how many
/// experts".
pub const SECONDARY_ACC_ROW: usize = 2;

/// One accumulator row per producer: compute stream, miss stream, second device.
pub const MOE_ACC_ROWS: usize = SECONDARY_ACC_ROW + 1;

/// The O_DIRECT block the routed set's reads are aligned to, repeated from `fetch::stream` so
/// the staging buffer's alignment and the read's are the same number.
const ALIGN: usize = crate::fetch::stream::ALIGN;

/// Slack [`scratch_bytes`] adds over the exact buffer sum: launcher kernarg staging and driver
/// bookkeeping on a card whose free memory the planner also read. Same role, same reason, as
/// `secondary::SCRATCH_SLACK` on the head's side.
const TIER_SCRATCH_SLACK: usize = 4 << 20;

/// The extents one dispatch needs that the artifact does not state: the activation and
/// accumulator width, one expert's intermediate width, and the largest selection a single
/// dispatch may carry (which is also the descriptor table's length).
#[derive(Clone, Copy, Debug)]
pub struct TierCfg {
    pub hidden: usize,
    pub inter: usize,
    pub max_k: usize,
}

/// The buffers' exact sizes, in ONE place: [`scratch_bytes`] charges what [`SecondaryMoETier::build`]
/// allocates, so the floor the partition saw cannot disagree with the allocation.
#[derive(Clone, Copy)]
struct ScratchSizes {
    x: usize,
    h: usize,
    acc: usize,
    descs: usize,
    wexpert: usize,
}

impl ScratchSizes {
    fn of(cfg: TierCfg) -> Self {
        Self {
            x: cfg.hidden * size_of::<f32>(),
            h: cfg.max_k * cfg.inter * size_of::<f32>(),
            acc: cfg.hidden * size_of::<u64>(),
            descs: cfg.max_k * size_of::<ExpertDescF4>(),
            wexpert: cfg.max_k * size_of::<f32>(),
        }
    }

    fn total(&self) -> usize {
        self.x + self.h + self.acc + self.descs + self.wexpert + TIER_SCRATCH_SLACK
    }
}

/// What the tier's scratch costs on the second device — the number [`plan_tier`] charges
/// before it counts a single expert.
pub fn scratch_bytes(cfg: TierCfg) -> usize {
    ScratchSizes::of(cfg).total()
}

/// The `(layer, expert)` pairs the second device owns.
///
/// **Expert-major, over every layer** — see this module's header for why the spread matters.
/// `pinned` is the length of the layer-major prefix the primary's pool holds
/// ([`rivoli_core::residency::partition`] pins a prefix, and both routed pins enumerate
/// layer-major), so those keys are skipped: the two devices never hold the same expert twice,
/// which is what makes "the tier frees a pool slot" true rather than "the tier duplicates one".
pub fn spread_picks(
    count: usize,
    layers: std::ops::Range<usize>,
    n_experts: usize,
    pinned: usize,
) -> Vec<(usize, usize)> {
    let mut picks = Vec::with_capacity(count);
    if count == 0 {
        return picks;
    }
    'outer: for e in 0..n_experts {
        for layer in layers.clone() {
            if (layer - layers.start) * n_experts + e < pinned {
                continue;
            }
            picks.push((layer, e));
            if picks.len() == count {
                break 'outer;
            }
        }
    }
    picks
}

/// The routing weight a dispatch writes into the tier's descriptor table.
///
/// Two arms, two host-side conventions, one gather: V4 scatters every selected expert's weight
/// into an ABSOLUTE-id array (`wexpert_host`) before it stages its descriptors, while Inkling
/// keeps the router's `scores` and multiplies by its combine normaliser as it stages. Naming
/// both here keeps [`SecondaryMoETier::enqueue`] from owning either arm's convention — and from
/// acquiring a second copy of the weight arithmetic, which is the kind of drift that shows up
/// as a slightly wrong magnitude on one device only.
#[derive(Clone, Copy)]
pub enum TierWeights<'a> {
    /// Indexed by absolute expert id.
    Absolute(&'a [f32]),
    /// `combine.of(scores[e])`, the router's combine.
    Scored { scores: &'a [f32], combine: Combine },
}

impl TierWeights<'_> {
    fn of(&self, expert: usize) -> f32 {
        match self {
            Self::Absolute(w) => w[expert],
            Self::Scored { scores, combine } => combine.of(scores[expert]),
        }
    }
}

/// One layer's secondary dispatch, resolved on the host.
#[derive(Clone, Copy)]
pub struct TierDispatch<'a> {
    pub layer: usize,
    /// The layer's WHOLE selection, in rank order. The tier keeps the experts it owns and
    /// ignores the rest, so a caller need not partition twice to hand it over.
    pub experts: &'a [usize],
    pub weights: TierWeights<'a>,
    /// The activation row on the PRIMARY — `xq` for V4, `xn` for Inkling — `hidden` f32, written
    /// by work the caller's own blocking readback has already drained.
    pub x: *const f32,
}

impl<'a> TierDispatch<'a> {
    /// The ONE constructor both arms use: a dispatch is four host-side values and nothing
    /// arm-specific, so the struct literal lives here rather than at every caller.
    pub fn new(
        layer: usize,
        experts: &'a [usize],
        weights: TierWeights<'a>,
        x: *const f32,
    ) -> Self {
        Self {
            layer,
            experts,
            weights,
            x,
        }
    }
}

/// Which arithmetic one dispatch runs. Not a knob: the arm's own kernel, named by the arm.
#[derive(Clone, Copy, Debug)]
pub enum TierKernel {
    /// V4's clamped SwiGLU over `.f4` (the routing weight folded into pass 1).
    F4Swiglu { limit: f32 },
    /// The SiTU-GLU pair, container chosen by the artifact: `.f4` (fp32 latent) or `.mxfp8`.
    Situ { b1: f32, b2: f32 },
}

/// A static set of routed experts on the second device, with the scratch one dispatch needs.
pub struct SecondaryMoETier {
    dev: DeviceId,
    fmt: RoutedFmt,
    cfg: TierCfg,
    /// One `hipMalloc` holding every owned expert at its own `stride` offset — the same layout
    /// a pool slot has, so a descriptor is `slot_at(slab + j·stride, offsets)` and nothing else.
    ///
    /// Held for its LIFETIME, not its bytes: `slots` already carries the pointers built into
    /// it, and dropping the slab would leave them dangling. `_slab` is the same `_tier`
    /// convention [`crate::secondary::SecondaryHead`] uses for an RAII owner nobody reads.
    _slab: SecondaryBuf,
    slots: HashMap<u32, ExpertSlot>,
    x_buf: SecondaryBuf,
    h_buf: SecondaryBuf,
    acc_buf: SecondaryBuf,
    descs_buf: SecondaryBuf,
    wexpert_buf: SecondaryBuf,
    descs_host: Vec<ExpertDescF4>,
    wexpert_host: Vec<f32>,
    /// Pinned host staging buffer for `x` (primary -> secondary) and `acc` (secondary -> primary):
    /// eliminates the ~1.5 ms cold `hipMemcpyPeer` wake-up cliff across idle gaps.
    stage: PeerStage,
    /// A dispatch has been enqueued and not yet merged. One at a time by construction: the
    /// caller joins before it can enqueue again, and asserting that keeps a double-enqueue (two
    /// accumulations into one row, silently) from being reachable.
    pending: bool,
    /// Experts served from this device — a demand access that cost no NVMe read, i.e. a HIT in
    /// the pool's vocabulary.
    hits: u64,
}

impl SecondaryMoETier {
    /// Place `picks` into one slab on `dev` and preload them from the artifact.
    ///
    /// **The read is the pool's own**: `read_spec` gives `(fd, begin, len)` with `begin`
    /// block-aligned, so the aligned superset goes straight into the slot's base — the same
    /// bytes at the same offset the demand path would have produced, which is what makes a
    /// preloaded tier bit-identical to a lazily-filled one.
    pub fn build(
        dev: DeviceId,
        set: &ExpertSet,
        picks: &[(usize, usize)],
        cfg: TierCfg,
    ) -> Result<Self> {
        check_extents(picks, cfg)?;
        let stride = set.expert_slot();
        let sizes = ScratchSizes::of(cfg);
        let mut slab = SecondaryBuf::new(dev, picks.len() * stride)?;
        let mut slots = HashMap::with_capacity(picks.len());
        preload_into(&mut slab, set, picks, &mut slots)?;
        Ok(Self {
            dev,
            fmt: set.fmt(),
            cfg,
            _slab: slab,
            slots,
            x_buf: SecondaryBuf::new(dev, sizes.x)?,
            h_buf: SecondaryBuf::new(dev, sizes.h)?,
            acc_buf: zeroed_acc(dev, sizes.acc)?,
            descs_buf: SecondaryBuf::new(dev, sizes.descs)?,
            wexpert_buf: SecondaryBuf::new(dev, sizes.wexpert)?,
            descs_host: vec![ExpertDescF4::null(); cfg.max_k],
            wexpert_host: vec![0.0; cfg.max_k],
            stage: PeerStage::new(sizes.acc.max(sizes.x))?,
            pending: false,
            hits: 0,
        })
    }

    /// Experts this device holds — the slab's slot count, not its bytes.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Never true: [`Self::build`] refuses an empty pick list. `len` without it is a lint.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Experts served from this device so far — pool HITS that never touched NVMe.
    pub fn hits(&self) -> u64 {
        self.hits
    }

    /// Whether `(layer, expert)` lives here. The ONE residency question a caller asks.
    pub fn contains(&self, layer: usize, expert: usize) -> bool {
        self.slots.contains_key(&expert_key(layer, expert))
    }

    /// Copy the activation, stage this layer's descriptors and weights, zero the accumulator
    /// row, and launch — returning how many experts were enqueued.
    ///
    /// **The host is free when this returns.** The launch goes to this device's NULL stream,
    /// which is per-device and therefore does not order against anything the primary enqueued;
    /// the primary's own dispatch runs while this device is still executing.
    ///
    /// `0` is the ordinary answer for a layer whose selection missed the tier entirely, and it
    /// leaves nothing to join.
    pub fn enqueue(&mut self, d: TierDispatch<'_>, kernel: TierKernel) -> Result<usize> {
        ensure!(!self.pending, "a secondary dispatch is still in flight");
        let mut n = 0;
        for &expert in d.experts {
            let Some(slot) = self.slots.get(&expert_key(d.layer, expert)) else {
                continue;
            };
            self.descs_host[n] = desc_of(slot);
            self.wexpert_host[n] = d.weights.of(expert);
            n += 1;
        }
        if n == 0 {
            return Ok(0);
        }
        ensure!(
            n <= self.cfg.max_k,
            "a {n}-expert selection exceeds the tier's {} descriptor slots",
            self.cfg.max_k
        );
        // SAFETY: `d.x` is `hidden` live f32 on the primary, written by work the caller's
        // blocking readback has already drained. `copy_from_primary` joins the primary first,
        // which is the ordering `hipMemcpyPeer` alone does not give.
        unsafe {
            self.x_buf
                .stage_copy_from_primary(&mut self.stage, d.x.cast(), self.cfg.hidden * 4)?
        };
        let _guard = DeviceGuard::enter(self.dev)?;
        self.descs_buf
            .copy_in_at(0, as_le_bytes(&self.descs_host[..n]))?;
        self.wexpert_buf
            .copy_in_at(0, as_le_bytes(&self.wexpert_host[..n]))?;
        // SAFETY: `acc_buf` is `hidden` u64; the fill is on this device's null stream, which the
        // launch below shares, so the zero precedes the accumulation.
        unsafe { fill_u32(self.acc_buf.ptr_mut(), 0, self.cfg.hidden * 8)? };
        self.launch(n, kernel)?;
        self.pending = true;
        self.hits += n as u64;
        Ok(n)
    }

    /// Enqueue one descriptor range: `[0, n)` of this tier's table.
    ///
    /// The two launches are kept compact on purpose: they differ only in the kernel-specific
    /// parameter, so the shared extent list is read as one table instead of two lists a line
    /// at a time — and the arm's argument list exists once.
    #[rustfmt::skip]
    fn launch(&mut self, n: usize, kernel: TierKernel) -> Result<()> {
        let (hidden, inter, max_k) = (self.cfg.hidden, self.cfg.inter, self.cfg.max_k);
        let x = self.x_buf.ptr().cast::<f32>();
        let descs = self.descs_buf.ptr().cast::<ExpertDescF4>();
        let wexpert = self.wexpert_buf.ptr().cast::<f32>();
        let h = self.h_buf.ptr_mut().cast::<f32>();
        let acc = self.acc_buf.ptr_mut().cast::<u64>();
        // SAFETY: every pointer names a buffer this tier owns and sized from `ScratchSizes`;
        // `n <= max_k` bounds the range (checked by the caller), and the buffers outlive this
        // device's null stream because the tier owns them until `merge_into` has drained it.
        unsafe { match (kernel, self.fmt) {
            (TierKernel::F4Swiglu { limit }, RoutedFmt::F4) => launch_moe_expert_range_f4(
                x, hidden, inter, 0, n, max_k, descs, wexpert, limit, h, acc, 1, NULL_STREAM),
            (TierKernel::Situ { b1, b2 }, fmt) => {
                // The two `Situ` launchers take the SAME argument list and differ only in the
                // container they decode, so the arm selects one as a value and spells the call
                // once. A second copy of fourteen positional arguments is a pair that can drift
                // one extent at a time.
                let situ = match fmt {
                    RoutedFmt::F4 => launch_moe_expert_range_f4_situ_f32,
                    RoutedFmt::MxFp8 => launch_moe_expert_range_mxfp8_situ,
                    fmt => bail!("secondary tier: {kernel:?} cannot decode a .{} routed set", fmt.ext()),
                };
                situ(x, hidden, inter, 0, n, max_k, descs, wexpert, b1, b2, h, acc, 1, NULL_STREAM)
            }
            (kernel, fmt) => bail!("secondary tier: {kernel:?} cannot decode a .{} routed set", fmt.ext()),
        } }
    }

    /// Join this device and fold its accumulator row into the primary's
    /// [`SECONDARY_ACC_ROW`], then zero it for the next layer.
    ///
    /// Returns whether anything was in flight, which is the caller's answer to "how many rows
    /// must the drain sum" — `false` leaves the primary's row untouched (it is already zero from
    /// the previous drain, which resets every row it reads).
    ///
    /// **The peer copy is the whole merge.** The accumulator is `u64` fixed point, so the copy
    /// moves an exact integer vector; the primary's drain adds it to the other rows in `i64` and
    /// converts once. No float crosses the bus here, which is why there is nothing to reassociate.
    /// # Safety
    /// `acc_primary` is the primary's `MOE_ACC_ROWS * hidden` u64 accumulator, live for the call.
    pub unsafe fn merge_into(&mut self, acc_primary: *mut u64) -> Result<bool> {
        if !self.pending {
            return Ok(false);
        }
        self.pending = false;
        let bytes = self.cfg.hidden * size_of::<u64>();
        // SAFETY: `acc_primary` holds `MOE_ACC_ROWS * hidden` u64 on the primary (caller contract).
        // `secondary_to_primary`'s blocking D2H on `self.dev` implicitly joins this device's null
        // stream before staging into the primary's `SECONDARY_ACC_ROW`.
        unsafe {
            self.stage.secondary_to_primary(
                acc_primary.add(SECONDARY_ACC_ROW * self.cfg.hidden).cast(),
                &self.acc_buf,
                bytes,
            )?;
        }
        let _guard = DeviceGuard::enter(self.dev)?;
        // SAFETY: `acc_buf` is `bytes` bytes; reset async on `self.dev`'s null stream after the
        // blocking D2H above retired.
        unsafe { fill_u32(self.acc_buf.ptr_mut(), 0, bytes)? };
        Ok(true)
    }

    pub const fn dev(&self) -> DeviceId {
        self.dev
    }
}

/// Refuse a tier the kernels cannot run: at least one expert, non-zero extents, and an `inter`
/// that keeps `h`'s rows 16-byte aligned.
fn check_extents(picks: &[(usize, usize)], cfg: TierCfg) -> Result<()> {
    ensure!(!picks.is_empty(), "a secondary expert tier needs an expert");
    ensure!(
        cfg.hidden > 0 && cfg.inter > 0 && cfg.max_k > 0,
        "the tier's extents must be non-zero (hidden {}, inter {}, max_k {})",
        cfg.hidden,
        cfg.inter,
        cfg.max_k
    );
    // `h` is indexed by descriptor, so row `e` starts `e·inter` floats in; the launcher's
    // `float4` loads require that to be 16-byte aligned, which it is exactly when `inter`
    // is a multiple of 4. Refused here rather than faulting inside the kernel.
    ensure!(
        cfg.inter.is_multiple_of(4),
        "inter {} is not a multiple of 4, so h's rows would not be 16-byte aligned",
        cfg.inter
    );
    Ok(())
}

/// Place every pick: one aligned superset per expert, read once into its slot's own base.
///
/// One staging buffer for the whole load: `want <= stride` is the destination bound, so
/// `stride + ALIGN` always holds the aligned superset at any `align_offset`.
fn preload_into(
    slab: &mut SecondaryBuf,
    set: &ExpertSet,
    picks: &[(usize, usize)],
    slots: &mut HashMap<u32, ExpertSlot>,
) -> Result<()> {
    let stride = set.expert_slot();
    let offs = set.slot_offsets();
    let mut staging = vec![0u8; stride + ALIGN];
    let pad = staging.as_ptr().align_offset(ALIGN);
    ensure!(
        pad != usize::MAX,
        "a {ALIGN}-byte aligned staging offset is unreachable"
    );
    let started = Instant::now();
    for (j, &(layer, expert)) in picks.iter().enumerate() {
        let (fd, begin, len) = set.read_spec(layer, expert)?;
        let want = len.next_multiple_of(ALIGN);
        ensure!(
            want <= stride,
            "expert ({layer}, {expert}) needs {want} bytes but its slot is {stride}: the \
             pread's aligned superset would spill into the neighbouring expert"
        );
        pread_expert(fd, (begin, len), &mut staging[pad..pad + want])?;
        slab.copy_in_at(j * stride, &staging[pad..pad + want])?;
        // SAFETY: slot `j` lies inside the slab and every offset the set states lies inside
        // one expert block — the artifact's own layout, validated when the set opened.
        let slot = unsafe { slot_at(slab.ptr().add(j * stride), &offs) };
        slots.insert(expert_key(layer, expert), slot);
    }
    ensure!(
        slots.len() == picks.len(),
        "the tier was handed {} picks but resolved {} keys — a duplicate (layer, expert)",
        picks.len(),
        slots.len()
    );
    let secs = started.elapsed().as_secs_f64().max(1e-6);
    let mib = (picks.len() * stride) as f64 / (1u64 << 20) as f64;
    tracing::info!(
        device = slab.dev().0,
        experts = picks.len(),
        "secondary expert tier: {:.0} MiB preloaded in {secs:.2} s ({:.2} GiB/s)",
        mib,
        mib / 1024.0 / secs,
    );
    Ok(())
}

/// `hipMalloc` does not zero and the first merge must never read a leftover: a garbage
/// accumulator row is a plausible wrong number added to layer 0's first token.
fn zeroed_acc(dev: DeviceId, bytes: usize) -> Result<SecondaryBuf> {
    let mut acc = SecondaryBuf::new(dev, bytes)?;
    let _guard = DeviceGuard::enter(dev)?;
    // SAFETY: `acc` owns exactly `bytes` (a multiple of 4).
    unsafe { fill_u32(acc.ptr_mut(), 0, bytes)? };
    Ok(acc)
}

/// One descriptor's six pointers — THE definition, shared by every arm's launch-order gather and
/// this tier's, because a second copy of six field assignments is a clone the duplication gate
/// counts and a pair that can drift field by field.
///
/// Six byte addresses in, six out — which is the whole reason [`ExpertSlot`] stopped carrying a
/// typed `scales` pointer: `.f4`'s e8m0 scales are ONE byte, `.i4`'s are f32 and `.vq3`'s bf16,
/// and `ExpertDescF4` already says `*const u8`.
///
/// What it cannot check: `.f4` and `.i4` tile IDENTICALLY for 25% of all `i_dim`, both models'
/// dimensions included, so a slot resolved through the wrong format's offsets finds every
/// projection at exactly the right address and then decodes e2m1 nibbles against the wrong scale
/// grid. The header magic and the descriptor TYPE are the entire separation — the type is this
/// function's return and the magic is `ExpertSet::open_routed`'s.
pub fn desc_of(s: &ExpertSlot) -> ExpertDescF4 {
    ExpertDescF4 {
        gate_packed: s.gate.packed,
        gate_scale: s.gate.scale,
        up_packed: s.up.packed,
        up_scale: s.up.scale,
        down_packed: s.down.packed,
        down_scale: s.down.scale,
    }
}

/// Read one expert's aligned superset, judged exactly as the pool's preload judges a read: the
/// useful window is `len`, so a short read that still covers it is the trailing-EOF truncation
/// the demand path accepts (the bytes past `len` are never read by a kernel), while one that
/// does not is a real mid-file short read.
fn pread_expert(fd: RawFd, (begin, len): (usize, usize), dst: &mut [u8]) -> Result<()> {
    // SAFETY: `fd` is one of the routed set's live O_DIRECT descriptors — owned by the
    // `ExpertSet` the tier was planned from, which outlives this call — and `ManuallyDrop`
    // makes this a BORROW: the wrapper must never close an fd it does not own. `read_at` is
    // `pread(2)`, which touches no shared file offset.
    let file = ManuallyDrop::new(unsafe { File::from_raw_fd(fd) });
    let got = loop {
        match file.read_at(dst, begin as u64) {
            // A caught signal before the transfer started; the request is still the same
            // aligned one, so retry rather than fail a multi-gigabyte startup load.
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            other => break other,
        }
    }
    .with_context(|| {
        format!(
            "secondary tier: read of {} bytes at offset {begin} failed",
            dst.len()
        )
    })?;
    ensure!(
        got >= len,
        "secondary tier: short read at offset {begin} — {got} of {len} useful bytes (the \
         aligned superset was {})",
        dst.len(),
    );
    Ok(())
}

/// What one pin brings to [`plan_tier`].
pub struct TierRequest<'a> {
    /// The routed set the tier would be filled from — its own layer range and expert count are
    /// the population, never a config's, so a partial artifact cannot be over-planned.
    pub set: &'a ExpertSet,
    pub cfg: TierCfg,
    /// How many leading layer-major keys the PRIMARY's pool holds.
    pub pinned: usize,
    /// The run asked for a second device AND is not capturing a trace (`--trace` records the
    /// demand path, which a preloaded tier would leave empty).
    pub enabled: bool,
}

/// Probe the second device, ask [`plan_expert_tier`] how many experts fit, and build the tier.
///
/// `None` is the ordinary answer: the run did not opt in, the machine has no second device with
/// room, or the primary already holds every expert (a small fixture — spending its upload time
/// would slow every test that fits).
///
/// **The probe runs AFTER the logit head's allocation** (both pins build the head first), so the
/// device's own free counter already excludes it: `head_used` is zero here, and charging the
/// head again would under-count the tier by its bytes.
pub fn plan_tier(r: TierRequest<'_>) -> Result<Option<SecondaryMoETier>> {
    if !r.enabled {
        return Ok(None);
    }
    let layers = r.set.layers();
    let n_experts = r.set.n_experts();
    let total = layers.len() * n_experts;
    if r.pinned >= total {
        return Ok(None);
    }
    let Some(info) = probe_secondary() else {
        return Ok(None);
    };
    let slot = NonZeroU64::new(r.set.expert_slot() as u64)
        .context("the routed set's expert slot is zero bytes")?;
    let plan = plan_expert_tier(
        budget_of(&info),
        (Bytes(0), Bytes(scratch_bytes(r.cfg) as u64)),
        slot,
        total - r.pinned,
    );
    if plan.is_empty() {
        tracing::info!(
            device = info.id.0,
            "secondary GPU: no room for an expert beyond the logit head and the tier's scratch"
        );
        return Ok(None);
    }
    let picks = spread_picks(plan.count, layers, n_experts, r.pinned);
    let tier = SecondaryMoETier::build(info.id, r.set, &picks, r.cfg)?;
    tracing::info!(
        device = info.id.0,
        experts = tier.len(),
        "secondary expert tier: {} of {total} routed experts, spread across every layer",
        tier.len(),
    );
    Ok(Some(tier))
}
