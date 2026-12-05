//! Option 2's execution half: the logit head — and, later, a contiguous layer suffix — on a
//! SECONDARY DISCRETE GPU.
//!
//! The primary is the unified-memory APU, where weights are host-fillable through VMM; a
//! discrete card has no such mapping (without ReBAR only 256 MiB of VRAM is host-visible), so
//! everything here is `hipMalloc` plus `hipMemcpy`. [`SecondaryBuf`] wraps the primary's own
//! [`DeviceBuf`] and adds the one thing it cannot know — WHICH device — via a [`DeviceGuard`].
//!
//! [`SecondaryBuf::copy_from_primary`] joins the PRIMARY before the peer copy: `hipMemcpyPeer`
//! is synchronous with respect to the HOST, which says nothing about the primary's null stream.
//! Doing the join in the primitive keeps that stale read out of every call site.
//!
//! The per-token transfers ride [`PeerStage`] instead — a pinned host bounce buffer — because a
//! cold `hipMemcpyPeer` pays a 1.5–10 ms wake-up before its first byte moves, where a blocking
//! D2H followed by a blocking H2D costs tens of microseconds. `copy_from_primary` stays for a
//! caller that wants the direct peer copy.
//!
//! [`HeadSpec::use_gemv_bf16`] is not a tuning knob: the two bf16 kernels reduce in different
//! orders, so the primary and the secondary head must select the SAME one or every logit moves.

use std::mem::ManuallyDrop;

use anyhow::{Result, ensure};
use rivoli_artifact::format::{Dtype, Safetensors};
use rivoli_backend::{
    DeviceGuard, DeviceId, DeviceInfo, NULL_STREAM, PeerDst, PeerSrc, PinnedHostBuf,
    device_sync_on, discover_devices, launch_argmax, launch_gemm_bf16, launch_gemv_bf16,
    launch_gemv_i8, launch_logit_softcap, launch_rmsnorm_single, memcpy_d2h, memcpy_h2d,
    memcpy_peer,
};
use rivoli_core::residency::Bytes;
use rivoli_core::secondary::{SECONDARY_HEADROOM, SecondaryBudget};
use tracing::{debug, info};

use crate::device::DeviceBuf;
use crate::resident::{Bf16Weight, Fp8Weight, dims2};

/// Bump alignment for [`SecondaryTier`] — the primary tier's (`device::bump`) 256 bytes,
/// repeated rather than shared because that cursor is private to `device.rs`.
const ALIGN: usize = 256;

/// One argmax result: an `i32` index followed by an `f32` value.
const PICK_BYTES: usize = 8;

/// Slack [`SecondaryHead::scratch_bytes`] adds over the exact buffer sum: driver scratch and
/// the launcher's own kernarg staging on a card whose free memory the planner also read.
const SCRATCH_SLACK: usize = 4 << 20;

/// The first supported secondary GPU with room to be worth using, or `None`.
///
/// `None` is the ordinary answer on a one-GPU box and under `--no-secondary-gpu`: no error, no
/// device touched. `supported` already answers "can this BUILD launch there", so an unsupported
/// device is skipped here rather than discovered at the first launch.
pub fn probe_secondary() -> Option<DeviceInfo> {
    let devices = match discover_devices() {
        Ok(d) => d,
        Err(e) => {
            debug!("secondary GPU probe skipped: device discovery failed: {e:#}");
            return None;
        }
    };
    let headroom = SECONDARY_HEADROOM.0 as usize;
    let found = devices
        .into_iter()
        .find(|d| d.id != DeviceId::PRIMARY && d.supported && d.free_bytes > headroom);
    match &found {
        Some(dev) => info!(
            device = dev.id.0,
            name = %dev.name,
            arch = %dev.arch,
            free_mib = dev.free_bytes >> 20,
            "secondary GPU available"
        ),
        None => debug!("no supported secondary GPU with more than {headroom} bytes free"),
    }
    found
}

/// The planner's view of a probed device: free bytes and the headroom this run must leave.
pub fn budget_of(info: &DeviceInfo) -> SecondaryBudget {
    SecondaryBudget {
        free: Bytes(info.free_bytes as u64),
        headroom: SECONDARY_HEADROOM,
    }
}

/// `len` bytes of `hipMalloc`'d memory on `dev`, owned.
///
/// The primary's [`DeviceBuf`] does the work; the guard is the addition, because those calls act
/// on the CALLING THREAD's current device and their types do not say which one that is.
pub struct SecondaryBuf {
    dev: DeviceId,
    /// `ManuallyDrop` so [`Drop`] can free it while the owning device is current — field
    /// drops run after this type's `Drop::drop` has already restored the previous device.
    buf: ManuallyDrop<DeviceBuf>,
    len: usize,
}

impl SecondaryBuf {
    /// Allocate `len` uninitialized bytes on `dev`. A zero-byte request is refused: a buffer
    /// with no extent is a sizing mistake upstream, and `hipMalloc(0)` is not a useful answer.
    pub fn new(dev: DeviceId, len: usize) -> Result<Self> {
        ensure!(len > 0, "secondary buffer must have a non-zero extent");
        let _guard = DeviceGuard::enter(dev)?;
        let buf = DeviceBuf::new(len)?;
        Ok(Self {
            dev,
            buf: ManuallyDrop::new(buf),
            len,
        })
    }

    pub fn dev(&self) -> DeviceId {
        self.dev
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// Never true — [`Self::new`] refuses a zero extent — but `len` without it is a lint.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn ptr(&self) -> *const u8 {
        self.buf.ptr()
    }

    pub fn ptr_mut(&mut self) -> *mut u8 {
        self.buf.ptr_mut()
    }

    /// H2D `bytes` at byte offset `off` on `dev`.
    pub fn copy_in_at(&mut self, off: usize, bytes: &[u8]) -> Result<()> {
        let _guard = DeviceGuard::enter(self.dev)?;
        self.buf.copy_in_at(off, bytes)
    }

    /// D2H the whole buffer into `out` (cleared, then refilled to `len`).
    pub fn copy_out_into(&self, out: &mut Vec<u8>) -> Result<()> {
        let _guard = DeviceGuard::enter(self.dev)?;
        self.buf.copy_out_into(out)
    }

    /// D2H the first `len` bytes into `out`.
    pub fn copy_out_prefix(&self, out: &mut Vec<u8>, len: usize) -> Result<()> {
        let _guard = DeviceGuard::enter(self.dev)?;
        self.buf.copy_out_prefix(out, len)
    }

    /// D2H the whole buffer as a fresh `Vec`.
    pub fn copy_out(&self) -> Result<Vec<u8>> {
        let _guard = DeviceGuard::enter(self.dev)?;
        self.buf.copy_out()
    }

    /// Peer-copy `bytes` from the PRIMARY into this buffer's start, joining the primary first.
    /// # Safety
    /// `src_primary` is `bytes` live readable bytes on [`DeviceId::PRIMARY`], and
    /// `bytes <= self.len()`.
    pub unsafe fn copy_from_primary(&mut self, src_primary: *const u8, bytes: usize) -> Result<()> {
        ensure!(
            bytes <= self.len,
            "peer copy of {bytes} into a {} byte buffer",
            self.len
        );
        // The ordering half of this primitive: the host being ready is not the stream being
        // drained, and `hipMemcpyPeer` only guarantees the former.
        device_sync_on(DeviceId::PRIMARY)?;
        // SAFETY: the caller's contract plus the bound above; both regions are live.
        unsafe {
            memcpy_peer(
                PeerDst {
                    dev: self.dev,
                    ptr: self.buf.ptr_mut(),
                },
                PeerSrc {
                    dev: DeviceId::PRIMARY,
                    ptr: src_primary,
                },
                bytes,
            )
        }
    }

    /// Peer-copy `bytes` from the PRIMARY into this buffer's start through `stage` — the
    /// pinned bounce route, and the one every per-token transfer uses.
    ///
    /// Kept beside [`Self::copy_from_primary`] rather than replacing it: that one is the
    /// direct peer copy a caller may still want, and it is what the ordering test scores.
    ///
    /// # Safety
    /// `src_primary` is `bytes` live readable bytes on [`DeviceId::PRIMARY`], and
    /// `bytes <= self.len()`.
    pub unsafe fn stage_copy_from_primary(
        &mut self,
        stage: &mut PeerStage,
        src_primary: *const u8,
        bytes: usize,
    ) -> Result<()> {
        // SAFETY: the caller's contract.
        unsafe { stage.primary_to_secondary(self, src_primary, bytes) }
    }
}

impl Drop for SecondaryBuf {
    fn drop(&mut self) {
        // `hipFree` names the allocation, not the current device; this guard keeps it so.
        let _guard = DeviceGuard::enter(self.dev);
        // SAFETY: this `ManuallyDrop` is dropped here and nowhere else.
        unsafe { ManuallyDrop::drop(&mut self.buf) };
    }
}

/// A pinned host bounce buffer for primary↔secondary traffic.
///
/// **Why not `hipMemcpyPeer`.** A peer copy is the obvious primitive and it is not the fast
/// one: on a cold pair the driver's peer path pays a 1.5–10 ms wake-up before the first bytes
/// move, and Option 2 pays a transfer per token. The same bytes through host-pinned memory
/// are two copies of tens of microseconds — a blocking D2H on the source device, then a
/// blocking H2D on the destination — and the D2H is itself the join, because `hipMemcpy` on
/// the null stream drains it. That is why there is no `device_sync_on` in either direction
/// here: the copy's blocking form is the barrier.
///
/// **One per owner, never per transfer.** `hipHostMalloc` is a driver call; a fresh arena per
/// token would trade one cliff for another. [`SecondaryHead`] and Glimmer's tail each hold
/// one, sized to their own transfer, and free it with the rest of their state.
pub struct PeerStage {
    pinned: PinnedHostBuf,
}

impl PeerStage {
    /// A stage holding `bytes` pinned host bytes — the largest transfer it will carry.
    pub fn new(bytes: usize) -> Result<Self> {
        Ok(Self {
            pinned: PinnedHostBuf::new(bytes)?,
        })
    }

    pub fn len(&self) -> usize {
        self.pinned.len()
    }

    /// Never true — [`Self::new`] refuses a zero extent — but `len` without it is a lint.
    pub fn is_empty(&self) -> bool {
        self.pinned.is_empty()
    }

    /// Copy `bytes` from the PRIMARY into `dst`'s start on its own device, through this
    /// stage.
    ///
    /// # Safety
    /// `src_primary` is `bytes` live readable bytes on [`DeviceId::PRIMARY`], and
    /// `bytes <= self.len()` and `bytes <= dst.len()`.
    pub unsafe fn primary_to_secondary(
        &mut self,
        dst: &mut SecondaryBuf,
        src_primary: *const u8,
        bytes: usize,
    ) -> Result<()> {
        self.check_extents(bytes, dst.len(), "into")?;
        {
            let _guard = DeviceGuard::enter(DeviceId::PRIMARY)?;
            // SAFETY: the caller's contract; the stage is `bytes` long by the check above.
            unsafe { memcpy_d2h(self.pinned.ptr_mut(), src_primary, bytes)? };
        }
        let _guard = DeviceGuard::enter(dst.dev())?;
        // SAFETY: as above, and `dst` owns `bytes` bytes by the bound above.
        unsafe { memcpy_h2d(dst.ptr_mut(), self.pinned.ptr(), bytes) }
    }

    /// Copy `bytes` from `src`'s start on its own device into `dst_primary` on the PRIMARY,
    /// through this stage — the return leg (a sampled token, a logits row).
    ///
    /// # Safety
    /// `dst_primary` owns `bytes` writable bytes on [`DeviceId::PRIMARY`], and
    /// `bytes <= self.len()` and `bytes <= src.len()`.
    pub unsafe fn secondary_to_primary(
        &mut self,
        dst_primary: *mut u8,
        src: &SecondaryBuf,
        bytes: usize,
    ) -> Result<()> {
        self.check_extents(bytes, src.len(), "out of")?;
        {
            let _guard = DeviceGuard::enter(src.dev())?;
            // SAFETY: the caller's contract; `src` owns `bytes` bytes by the bound above.
            unsafe { memcpy_d2h(self.pinned.ptr_mut(), src.ptr(), bytes)? };
        }
        let _guard = DeviceGuard::enter(DeviceId::PRIMARY)?;
        // SAFETY: the caller's contract; the stage is `bytes` long by the check above.
        unsafe { memcpy_h2d(dst_primary, self.pinned.ptr(), bytes) }
    }

    /// Both directions' bounds: the stage is long enough, and so is the far end. One body
    /// because the two directions ask the same two questions, only `direction` reads
    /// differently in the message.
    fn check_extents(&self, bytes: usize, far_len: usize, direction: &str) -> Result<()> {
        ensure!(
            bytes <= self.pinned.len(),
            "staging {bytes} bytes through a {} byte stage",
            self.pinned.len()
        );
        ensure!(
            bytes <= far_len,
            "peer copy of {bytes} {direction} a {far_len} byte buffer"
        );
        Ok(())
    }
}

/// A bump-allocated weight slab on `dev`, backed by ONE [`SecondaryBuf`].
///
/// The primary's [`DeviceTier`](crate::device::DeviceTier) is host-fillable VMM and this cannot
/// be: a discrete card's VRAM is not host-visible in bulk. One `hipMalloc` at load time, each
/// [`place`](Self::place) uploading its bytes — never the decode path, and no free list.
pub struct SecondaryTier {
    slab: SecondaryBuf,
    used: usize,
}

impl SecondaryTier {
    /// Allocate `capacity` bytes on `dev` once. Every placement comes out of this slab.
    pub fn new(dev: DeviceId, capacity: usize) -> Result<Self> {
        ensure!(capacity > 0, "secondary tier must have a non-zero capacity");
        let slab = SecondaryBuf::new(dev, capacity)?;
        Ok(Self { slab, used: 0 })
    }

    pub fn dev(&self) -> DeviceId {
        self.slab.dev()
    }

    /// The slab itself — the peer-copy destination or a checksum read.
    pub fn slab(&self) -> &SecondaryBuf {
        &self.slab
    }

    /// Reserve `bytes` at a 256-byte aligned offset, upload them, and return the device pointer
    /// the kernels read.
    pub fn place(&mut self, bytes: &[u8]) -> Result<*mut u8> {
        let off = self.used.next_multiple_of(ALIGN);
        let end = off + bytes.len();
        ensure!(
            end <= self.slab.len(),
            "secondary tier OOM: {end} bytes needed, capacity {}",
            self.slab.len()
        );
        self.slab.copy_in_at(off, bytes)?;
        self.used = end;
        // SAFETY: `off + bytes.len() <= capacity`, checked above, and the slab is live.
        Ok(unsafe { self.slab.ptr_mut().add(off) })
    }

    /// Place an F32 tensor (the final norm) and hand back its device address.
    pub fn place_f32(&mut self, st: &Safetensors, name: &str) -> Result<*const f32> {
        let (bytes, _) = st.typed(name, Dtype::F32)?;
        Ok(self.place(bytes)? as *const f32)
    }

    /// Place a bf16 matrix verbatim (the `lm_head`), dims from its `[o_dim, i_dim]` shape.
    pub fn place_bf16(&mut self, st: &Safetensors, name: &str) -> Result<Bf16Weight> {
        let (w, shape) = st.typed(name, Dtype::Bf16)?;
        let (o_dim, i_dim) = dims2(name, shape)?;
        let packed = self.place(w)? as *const u16;
        Ok(Bf16Weight {
            packed,
            o_dim,
            i_dim,
        })
    }

    /// Place an fp8-e4m3 block-scaled weight (`<name>.weight` + `<name>.weight_scale_inv`).
    ///
    /// The SCALE GRID is checked for `resident::place_fp8`'s reason: the kernel derives `sc_cols`
    /// from `i_dim`, so a transposed grid takes a neighbour's scale and a short one reads past the
    /// placement. Silent either way.
    pub fn place_fp8(&mut self, st: &Safetensors, name: &str, block: usize) -> Result<Fp8Weight> {
        ensure!(block > 0, "{name}: fp8 block must be non-zero");
        let wname = format!("{name}.weight");
        let (w, shape) = st.typed(&wname, Dtype::F8E4M3)?;
        let (o_dim, i_dim) = dims2(&wname, shape)?;
        let (sc, sshape) = st.typed(&format!("{name}.weight_scale_inv"), Dtype::F32)?;
        check_grid(name, sshape, (o_dim, i_dim), block)?;
        let packed = self.place(w)? as *const u8;
        let scale = self.place(sc)? as *const f32;
        Ok(Fp8Weight {
            packed,
            scale,
            block,
            o_dim,
            i_dim,
        })
    }
}

/// The fp8 scale grid must be `[o_dim/block, i_dim/block]`; see [`SecondaryTier::place_fp8`].
fn check_grid(name: &str, shape: &[usize], dims: (usize, usize), block: usize) -> Result<()> {
    let (o_dim, i_dim) = dims;
    let want = [o_dim.div_ceil(block), i_dim.div_ceil(block)];
    ensure!(
        shape == want,
        "{name}.weight_scale_inv is {shape:?}, but [{o_dim}, {i_dim}] at block {block} implies \
         {want:?} — a grid of the wrong extent mis-tiles silently"
    );
    Ok(())
}

/// The final norm must be exactly `hidden` f32: a short one reads into the head matrix.
fn check_norm(bytes: usize, hidden: usize) -> Result<()> {
    let want = hidden * 4;
    ensure!(
        bytes == want,
        "final norm is {bytes} bytes, hidden {hidden} implies {want}"
    );
    Ok(())
}

/// The logit head's weight matrix, in the form its architecture's kernel takes.
#[derive(Clone, Copy)]
pub enum HeadWeight {
    /// bf16 `[vocab, hidden]` — Glimmer, Inkling, V4, K3.
    Bf16(Bf16Weight),
    /// int8 `[vocab, hidden]` with one f32 scale per output row — GLM's per-row int8 head.
    Int8 {
        packed: *const u8,
        scale: *const f32,
        o_dim: usize,
        i_dim: usize,
    },
}

/// Everything about the head that is not the weights: extents, epsilon, softcap, and kernel.
#[derive(Clone, Copy, Debug)]
pub struct HeadSpec {
    pub hidden: usize,
    pub vocab: usize,
    pub eps: f32,
    /// `(output_multiplier, cap)`: Glimmer `Some((mult, cap))`, Inkling `Some((1.0, cap))`,
    /// GLM/V4/K3 `None`.
    pub softcap: Option<(f32, f32)>,
    /// The head kernel a bf16 head runs: [`launch_gemv_bf16`] when true — every arm since
    /// 2026-12-05, measured at 175 → 235 GB/s on gfx1151 and 251 → 400+ GB/s on gfx1010 — and
    /// the `m = 1` [`launch_gemm_bf16`] otherwise. Not a knob: the two kernels reduce in
    /// different orders, so the PRIMARY head and this one must select the SAME kernel or every
    /// logit moves.
    pub use_gemv_bf16: bool,
}

/// A bf16 head's host bytes: the final norm and the `[vocab, hidden]` matrix.
pub struct Bf16Upload<'a> {
    pub norm: &'a [u8],
    pub head: &'a [u8],
}

/// An int8 head's host bytes: the final norm, the `[vocab, hidden]` matrix, and per-row scales.
pub struct Int8Upload<'a> {
    pub norm: &'a [u8],
    pub packed: &'a [u8],
    pub scale: &'a [u8],
}

/// What both constructors build before the buffers — bundled for the four-argument ceiling.
struct HeadParts {
    tier: SecondaryTier,
    final_norm: *const f32,
    weight: HeadWeight,
    spec: HeadSpec,
}

impl HeadParts {
    fn new(tier: SecondaryTier, norm: *const f32, w: HeadWeight, spec: HeadSpec) -> Self {
        Self {
            tier,
            final_norm: norm,
            weight: w,
            spec,
        }
    }
}

/// The complete logit head on the secondary device: final RMSNorm, the arm's own GEMV/GEMM, the
/// optional softcap, argmax, and the logits readback `--ppl`'s teacher forcing needs. It owns its
/// weight slab and its scratch, so a caller transfers a hidden state in and gets a token (or a
/// logit vector) back with no other device state to keep straight.
pub struct SecondaryHead {
    dev: DeviceId,
    /// Owns the norm and head weights; `final_norm` and `weight` point into its slab, so it must
    /// outlive them and is never read directly.
    _tier: SecondaryTier,
    final_norm: *const f32,
    weight: HeadWeight,
    spec: HeadSpec,
    x_buf: SecondaryBuf,
    xn_buf: SecondaryBuf,
    logits_buf: SecondaryBuf,
    pick_buf: SecondaryBuf,
    pick_host: Vec<u8>,
    /// The pinned bounce buffer the hidden row travels through, sized to `hidden · 4`. Held
    /// here rather than allocated per call: `hipHostMalloc` is a driver call, and this is the
    /// per-token path.
    stage: PeerStage,
}

impl SecondaryHead {
    /// The exact bytes the scratch buffers occupy, plus [`SCRATCH_SLACK`] — ONE formula, used to
    /// populate `HeadCharge::scratch_bytes` and to size the buffers, so the two cannot disagree.
    pub fn scratch_bytes(hidden: usize, vocab: usize) -> usize {
        let x = hidden * 4;
        let logits = vocab * 4;
        x + x + logits + PICK_BYTES + SCRATCH_SLACK
    }

    /// A bf16 head: `norm` is `hidden` f32, `head` is `[vocab, hidden]` bf16.
    pub fn from_bf16(dev: DeviceId, up: Bf16Upload<'_>, spec: HeadSpec) -> Result<Self> {
        check_norm(up.norm.len(), spec.hidden)?;
        let want = spec.vocab * spec.hidden * 2;
        ensure!(
            up.head.len() == want,
            "bf16 lm_head is {} bytes, [{} x {}] implies {want}",
            up.head.len(),
            spec.vocab,
            spec.hidden
        );
        let capacity =
            up.norm.len().next_multiple_of(ALIGN) + up.head.len().next_multiple_of(ALIGN);
        let mut tier = SecondaryTier::new(dev, capacity)?;
        let final_norm = tier.place(up.norm)? as *const f32;
        let packed = tier.place(up.head)? as *const u16;
        let weight = HeadWeight::Bf16(Bf16Weight {
            packed,
            o_dim: spec.vocab,
            i_dim: spec.hidden,
        });
        Self::with_parts(dev, HeadParts::new(tier, final_norm, weight, spec))
    }

    /// An int8 head: `norm` is `hidden` f32, `packed` is `[vocab, hidden]` i8, `scale` is
    /// `vocab` f32.
    pub fn from_int8(dev: DeviceId, up: Int8Upload<'_>, spec: HeadSpec) -> Result<Self> {
        check_norm(up.norm.len(), spec.hidden)?;
        let want = spec.vocab * spec.hidden;
        ensure!(
            up.packed.len() == want,
            "int8 lm_head is {} bytes, [{} x {}] implies {want}",
            up.packed.len(),
            spec.vocab,
            spec.hidden
        );
        ensure!(
            up.scale.len() == spec.vocab * 4,
            "int8 head scales are {} bytes, {} rows imply {}",
            up.scale.len(),
            spec.vocab,
            spec.vocab * 4
        );
        let capacity = up.norm.len().next_multiple_of(ALIGN)
            + up.packed.len().next_multiple_of(ALIGN)
            + up.scale.len().next_multiple_of(ALIGN);
        let mut tier = SecondaryTier::new(dev, capacity)?;
        let final_norm = tier.place(up.norm)? as *const f32;
        let packed = tier.place(up.packed)? as *const u8;
        let scale = tier.place(up.scale)? as *const f32;
        let weight = HeadWeight::Int8 {
            packed,
            scale,
            o_dim: spec.vocab,
            i_dim: spec.hidden,
        };
        Self::with_parts(dev, HeadParts::new(tier, final_norm, weight, spec))
    }

    fn with_parts(dev: DeviceId, parts: HeadParts) -> Result<Self> {
        let HeadParts {
            tier,
            final_norm,
            weight,
            spec,
        } = parts;
        ensure!(spec.hidden > 0, "head hidden extent must be non-zero");
        ensure!(spec.vocab > 0, "head vocab extent must be non-zero");
        Ok(Self {
            dev,
            _tier: tier,
            final_norm,
            weight,
            spec,
            x_buf: SecondaryBuf::new(dev, spec.hidden * 4)?,
            xn_buf: SecondaryBuf::new(dev, spec.hidden * 4)?,
            logits_buf: SecondaryBuf::new(dev, spec.vocab * 4)?,
            pick_buf: SecondaryBuf::new(dev, PICK_BYTES)?,
            pick_host: Vec::with_capacity(PICK_BYTES),
            stage: PeerStage::new(spec.hidden * 4)?,
        })
    }

    /// Pull `x_primary` (hidden f32 on the primary), run the final norm and the projection here,
    /// and stop before argmax — the split GLM/V4/K3 need: tail in `forward()`, argmax in `decode`.
    ///
    /// # Safety
    /// `x_primary` is `hidden` live f32 on [`DeviceId::PRIMARY`], written by work the primary
    /// has already enqueued. The stage's blocking D2H drains the primary's null stream, so
    /// "enqueued" is enough.
    pub unsafe fn project_from_primary(&mut self, x_primary: *const f32) -> Result<()> {
        let bytes = self.spec.hidden * 4;
        // SAFETY: the caller's contract; `bytes` is the buffer's own extent by construction.
        unsafe {
            self.stage
                .primary_to_secondary(&mut self.x_buf, x_primary.cast(), bytes)?
        };
        let _guard = DeviceGuard::enter(self.dev)?;
        let x = self.x_buf.ptr().cast::<f32>();
        let xn = self.xn_buf.ptr_mut().cast::<f32>();
        // SAFETY: `x` and `xn` are `hidden` f32 on this device, the norm is `hidden` f32 in the
        // tier, and neither aliases the other.
        unsafe {
            launch_rmsnorm_single(x, self.final_norm, self.spec.hidden, self.spec.eps, xn)?;
        }
        self.project_normed()
    }

    /// Pull an already-normed `xn` (hidden f32 on the primary) and run only the projection —
    /// the form V4/K3 use when their final norm ran on the primary.
    ///
    /// # Safety
    /// As [`Self::project_from_primary`].
    pub unsafe fn project_pre_normed_from_primary(&mut self, xn_primary: *const f32) -> Result<()> {
        let bytes = self.spec.hidden * 4;
        // SAFETY: the caller's contract.
        unsafe {
            self.stage
                .primary_to_secondary(&mut self.xn_buf, xn_primary.cast(), bytes)?
        };
        let _guard = DeviceGuard::enter(self.dev)?;
        self.project_normed()
    }

    /// The GEMV/GEMM and the optional softcap — everything after `xn` is ready.
    fn project_normed(&mut self) -> Result<()> {
        let xn = self.xn_buf.ptr().cast::<f32>();
        let out = self.logits_buf.ptr_mut().cast::<f32>();
        let spec = self.spec;
        match self.weight {
            HeadWeight::Bf16(w) if spec.use_gemv_bf16 => {
                // SAFETY: `xn` is `hidden` f32, `w` is `[vocab, hidden]` bf16 in the tier and
                // `out` is `vocab` f32; none aliases another.
                unsafe { launch_gemv_bf16(xn, w.packed, w.o_dim, w.i_dim, 1, out, NULL_STREAM)? };
            }
            HeadWeight::Bf16(w) => {
                // SAFETY: as above; the GEMM computes the same row at `m = 1`.
                unsafe { launch_gemm_bf16(xn, w.packed, out, 1, w.o_dim, w.i_dim, NULL_STREAM)? };
            }
            HeadWeight::Int8 {
                packed,
                scale,
                o_dim,
                i_dim,
            } => {
                // SAFETY: `xn` is `hidden` f32, `packed` is `o_dim · i_dim` bytes and `scale` is
                // `o_dim` f32 in the tier, and `out` is `o_dim` f32.
                unsafe { launch_gemv_i8(xn, packed, scale, o_dim, i_dim, 1, out)? };
            }
        }
        if let Some((mult, cap)) = spec.softcap {
            // SAFETY: `out` is `vocab` f32 on this device.
            unsafe { launch_logit_softcap(out, spec.vocab, mult, cap, NULL_STREAM)? };
        }
        Ok(())
    }

    /// Argmax over the logits the last projection wrote, and the winner's value. The D2H is the
    /// join: a blocking null-stream copy, so every launch before it on this device has retired.
    pub fn argmax(&mut self) -> Result<(u32, f32)> {
        let _guard = DeviceGuard::enter(self.dev)?;
        let logits = self.logits_buf.ptr().cast::<f32>();
        let pick = self.pick_buf.ptr_mut();
        // SAFETY: `logits` is `vocab` f32; `pick` owns 8 bytes, an i32 at +0 and an f32 at +4.
        unsafe {
            launch_argmax(
                logits,
                self.spec.vocab,
                pick.cast::<i32>(),
                pick.add(4).cast::<f32>(),
            )?;
        }
        // `copy_out_into` refills to `pick_buf`'s own 8 bytes, so the two words below are
        // exactly what the kernel wrote; the conversion is fallible rather than a panic.
        self.pick_buf.copy_out_into(&mut self.pick_host)?;
        let index = i32::from_ne_bytes(self.pick_host[0..4].try_into()?);
        let value = f32::from_ne_bytes(self.pick_host[4..8].try_into()?);
        ensure!(
            index >= 0,
            "argmax returned a negative token index ({index})"
        );
        Ok((index as u32, value))
    }

    /// [`Self::project_from_primary`] then [`Self::argmax`] — one token's greedy sample. The
    /// value is returned rather than checked: each arm's non-finite message is its own.
    ///
    /// # Safety
    /// As [`Self::project_from_primary`].
    pub unsafe fn sample_from_primary(&mut self, x_primary: *const f32) -> Result<(u32, f32)> {
        // SAFETY: the caller's contract.
        unsafe { self.project_from_primary(x_primary)? };
        self.argmax()
    }

    /// The last projection's `vocab` logits on the host — what `--ppl`'s teacher forcing scores.
    pub fn logits(&self) -> Result<Vec<f32>> {
        let bytes = self.logits_buf.copy_out()?;
        ensure!(
            bytes.len() == self.spec.vocab * 4,
            "logits readback was {} bytes, expected {}",
            bytes.len(),
            self.spec.vocab * 4
        );
        Ok(rivoli_artifact::quant::read_f32(&bytes))
    }
}
