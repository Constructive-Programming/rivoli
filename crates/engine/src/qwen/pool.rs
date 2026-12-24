//! Dedicated safetensors-backed FP8 block-128 routed expert pool for Qwen3.8-Flash-Next.
//!
//! `convert_qwen` writes `L{layer:02}.experts.safetensors` with per-expert F8_E4M3 weights and
//! F32 `weight_scale_inv` grids (`[out/128, in/128]`), widened from BF16 or copied from F32 by
//! the source member. This pool maps those files directly
//! and manages a fixed-capacity device slab (`VmmBuf`) sized by `rivoli_core::residency::partition`
//! (P6): the partition's `pinned` prefix is preloaded and protected through
//! `rivoli_core::hybrid::policy_for` (`lru|2q|arc`), and cold misses stream into policy-evicted
//! slots without dequantizing experts to f32.

use super::geometry::Speculative;
use crate::device::VmmBuf;
use crate::resident::{Fp8Mlp, Fp8Weight};
use crate::seam::Fetched;
use anyhow::{Context as _, Result, ensure};
use rivoli_artifact::format::{Dtype, Safetensors};
use rivoli_artifact::quant::FP8_BLOCK;
use rivoli_artifact::qwen_config::QwenTextConfig;
use rivoli_core::cache::TwoQSplit;
use rivoli_core::hybrid::{HybridPolicy, TierStrides, policy_for};
use rivoli_core::residency::UnitId;
use std::collections::{HashMap, HashSet};

/// Resolved device pointers for one FP8 block-128 routed expert (`gate`, `up`, `down`).
pub type Fp8ExpertSlot = Fp8Mlp;

/// One tensor region inside a contiguous expert slot (`[off .. off + len)`).
#[derive(Clone, Copy)]
struct Region {
    off: usize,
    len: usize,
}

/// One FP8 projection's packed weight + scale regions and matrix dimensions inside a slot.
#[derive(Clone, Copy)]
struct ProjLayout {
    weight: Region,
    scale: Region,
    o_dim: usize,
    i_dim: usize,
}

impl ProjLayout {
    /// Assemble one projection's slot regions; `weight` then `scale` is the allocation order the
    /// slot's byte layout depends on, so it is fixed here rather than at every call site.
    fn new(weight: Region, scale: Region, o_dim: usize, i_dim: usize) -> Self {
        Self {
            weight,
            scale,
            o_dim,
            i_dim,
        }
    }
}

/// Single-authority byte layout of the six tensors inside one contiguous FP8 block-128 expert slot.
#[derive(Clone, Copy)]
struct SlotLayout {
    gate: ProjLayout,
    up: ProjLayout,
    down: ProjLayout,
    slot_bytes: usize,
}

/// Partition and hybrid replacement policy inputs to [`Fp8ExpertPool::open`].
#[derive(Clone, Copy)]
pub struct PoolPolicyCfg<'a> {
    pub pinned: &'a [UnitId],
    pub cache_policy: &'a str,
    pub two_q: TwoQSplit,
    /// Whether the draft layer's experts are part of the pool.
    pub speculative: Speculative,
}
impl SlotLayout {
    fn new(hidden: usize, inter: usize) -> Self {
        let gu_w = inter * hidden;
        let gu_s = inter.div_ceil(FP8_BLOCK) * hidden.div_ceil(FP8_BLOCK) * size_of::<f32>();
        let dn_w = hidden * inter;
        let dn_s = hidden.div_ceil(FP8_BLOCK) * inter.div_ceil(FP8_BLOCK) * size_of::<f32>();

        let mut off = 0usize;
        let mut alloc = |len: usize| {
            let start = off.next_multiple_of(256);
            off = start + len;
            Region { off: start, len }
        };
        let gate = ProjLayout::new(alloc(gu_w), alloc(gu_s), inter, hidden);
        let up = ProjLayout::new(alloc(gu_w), alloc(gu_s), inter, hidden);
        let down = ProjLayout::new(alloc(dn_w), alloc(dn_s), hidden, inter);
        let slot_bytes = off.next_multiple_of(256);
        Self {
            gate,
            up,
            down,
            slot_bytes,
        }
    }

    /// Expected `(name_suffix, dtype, shape, region)` for all six tensors in one expert slot.
    fn specs(self) -> [(&'static str, Dtype, [usize; 2], Region); 6] {
        let sc = |p: ProjLayout| [p.o_dim.div_ceil(FP8_BLOCK), p.i_dim.div_ceil(FP8_BLOCK)];
        [
            (
                "gate_proj.weight",
                Dtype::F8E4M3,
                [self.gate.o_dim, self.gate.i_dim],
                self.gate.weight,
            ),
            (
                "gate_proj.weight_scale_inv",
                Dtype::F32,
                sc(self.gate),
                self.gate.scale,
            ),
            (
                "up_proj.weight",
                Dtype::F8E4M3,
                [self.up.o_dim, self.up.i_dim],
                self.up.weight,
            ),
            (
                "up_proj.weight_scale_inv",
                Dtype::F32,
                sc(self.up),
                self.up.scale,
            ),
            (
                "down_proj.weight",
                Dtype::F8E4M3,
                [self.down.o_dim, self.down.i_dim],
                self.down.weight,
            ),
            (
                "down_proj.weight_scale_inv",
                Dtype::F32,
                sc(self.down),
                self.down.scale,
            ),
        ]
    }

    /// Build device pointers for one projection after checking its regions fit inside `slot_bytes`.
    ///
    /// # Safety
    /// `p` must be the device base of a slot holding `self.slot_bytes` readable bytes.
    unsafe fn weight_at(self, p: *const u8, proj: ProjLayout) -> Fp8Weight {
        assert!(
            proj.weight.off + proj.weight.len <= self.slot_bytes
                && proj.scale.off + proj.scale.len <= self.slot_bytes,
            "SlotLayout region exceeds slot_bytes ({})",
            self.slot_bytes
        );
        Fp8Weight {
            packed: unsafe { p.add(proj.weight.off) },
            scale: unsafe { p.add(proj.scale.off) as *const f32 },
            block: FP8_BLOCK,
            o_dim: proj.o_dim,
            i_dim: proj.i_dim,
        }
    }

    /// Build device pointers for slot `idx` from the slab's device base.
    ///
    /// # Safety
    /// `base` must be the device base of a slab holding at least `(idx + 1) * self.slot_bytes`.
    unsafe fn slot_at(self, base: *const u8, idx: usize) -> Fp8ExpertSlot {
        let p = unsafe { base.add(idx * self.slot_bytes) };
        Fp8Mlp {
            gate: unsafe { self.weight_at(p, self.gate) },
            up: unsafe { self.weight_at(p, self.up) },
            down: unsafe { self.weight_at(p, self.down) },
        }
    }
}

/// Validated byte slices and destination slot regions for one expert — guarantees
/// [`Fp8ExpertPool::load_into_slot`] is infallible and cannot overrun or leave stale bytes.
struct ValidatedExpert<'a> {
    copies: [(&'a [u8], Region); 6],
}

/// Safetensors-backed FP8 block-128 routed expert pool driven by `rivoli_core::hybrid`.
pub struct Fp8ExpertPool {
    /// Per-layer mmap'd `L{layer:02}.experts.safetensors`.
    files: Vec<Safetensors>,
    n_experts: usize,
    layout: SlotLayout,
    /// Single device-local, host-fillable slab holding `n_slots` expert slots.
    slab: VmmBuf,
    /// Hybrid replacement policy (`lru|2q|arc`) over `n_slots * slot_bytes`.
    policy: Box<dyn HybridPolicy>,
    /// Partition-pinned expert IDs that remain protected across sequence resets.
    pinned_ids: HashSet<u32>,
    /// Non-pinned expert IDs protected in the current batch (bounded by the streaming slots).
    batch_protected: HashSet<u32>,
    /// Policy key (`layer * n_experts + expert`) -> slot index.
    resident: HashMap<u32, usize>,
    /// Free slot indices (popped before eviction, refilled on eviction).
    free: Vec<usize>,
    hits: u64,
    misses: u64,
}

impl Fp8ExpertPool {
    /// Aligned byte size of one expert slot in the device slab (for P6 floor & partition sizing).
    pub fn slot_bytes(hidden: usize, inter: usize) -> usize {
        SlotLayout::new(hidden, inter).slot_bytes
    }

    /// Open every layer's `L{l:02}.experts.safetensors`, validate every expert's exact tensor
    /// shapes and byte lengths, allocate the streaming slots plus `pinned.len()` device slots,
    /// and preload + protect the P6 partition's `pinned` IDs through `policy_for`.
    pub fn open(dir: &str, cfg: &QwenTextConfig, policy_cfg: PoolPolicyCfg<'_>) -> Result<Self> {
        let n_layers = policy_cfg.speculative.moe_layers(cfg);
        let streaming = policy_cfg.speculative.streaming_slots(cfg);
        let total_experts = n_layers
            .checked_mul(cfg.num_experts)
            .context("FP8 expert count overflow")?;
        ensure!(
            u32::try_from(total_experts).is_ok(),
            "FP8 expert count {total_experts} exceeds u32 key space"
        );
        let n_slots = streaming
            .checked_add(policy_cfg.pinned.len())
            .context("FP8 expert pool slot count overflow")?;

        let layout = SlotLayout::new(cfg.hidden, cfg.moe_inter);
        let mut files = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let sub = if l < cfg.n_layers { "" } else { "drafter/" };
            let path = format!("{dir}/{sub}L{l:02}.experts.safetensors");
            let st = Safetensors::open_file(&path)
                .with_context(|| format!("open routed experts {path}"))?;
            for e in 0..cfg.num_experts {
                validate_expert(&st, l, e, layout)?;
            }
            files.push(st);
        }

        let budget = n_slots
            .checked_mul(layout.slot_bytes)
            .context("FP8 expert pool byte size overflow")?;
        let policy = policy_for(
            policy_cfg.cache_policy,
            budget,
            TierStrides {
                cold: layout.slot_bytes,
                hot: layout.slot_bytes,
            },
            policy_cfg.two_q,
        )
        .with_context(|| {
            format!(
                "unknown --cache-policy {} (lru|2q|arc)",
                policy_cfg.cache_policy
            )
        })?;

        let slab = VmmBuf::new(budget)?;
        let free: Vec<usize> = (0..n_slots).rev().collect();
        let mut pool = Self {
            files,
            n_experts: cfg.num_experts,
            layout,
            slab,
            policy,
            pinned_ids: HashSet::with_capacity(policy_cfg.pinned.len()),
            batch_protected: HashSet::with_capacity(streaming),
            resident: HashMap::with_capacity(n_slots),
            free,
            hits: 0,
            misses: 0,
        };
        pool.preload_pinned(policy_cfg.pinned)?;
        Ok(pool)
    }

    /// End the last batch's protection. The P6 partition's pinned experts keep theirs from the
    /// preload, so this touches only the batch's own keys: decode calls it once per layer, and
    /// protecting all 10,240 pinned experts again each time idled the device for 30 ms per token
    /// (Qwen4-35B-A3B fully resident, 2026-12-24).
    pub fn begin_batch(&mut self) {
        self.policy.unprotect(&self.batch_protected);
        self.batch_protected.clear();
    }

    /// Resolve one `(layer, expert)` into a resident device slot, streaming from mmap on miss.
    pub fn resolve(&mut self, layer: usize, expert: usize) -> Result<Fp8ExpertSlot> {
        let id = self.expert_id(layer, expert)?;
        let slot = match self.resident.get(&id).copied() {
            Some(slot) => self.on_hit(id, slot),
            None => self.on_miss(layer, expert, id)?,
        };
        // SAFETY: `slot` is a live index allocated from `0..n_slots`.
        Ok(unsafe { self.layout.slot_at(self.slab.ptr_mut(), slot) })
    }

    fn on_hit(&mut self, id: u32, slot: usize) -> usize {
        let hit = self.policy.hit(id);
        debug_assert!(hit, "resident expert {id} missing from hybrid policy");
        if !self.pinned_ids.contains(&id) {
            self.batch_protected.insert(id);
        }
        self.policy.protect(id);
        self.hits += 1;
        slot
    }

    fn on_miss(&mut self, layer: usize, expert: usize, id: u32) -> Result<usize> {
        // Validate exact shapes and byte lengths BEFORE mutating policy or evicting any slot.
        let validated = validate_expert(&self.files[layer], layer, expert, self.layout)?;
        // `moe_sublayer` opens ONE batch per layer before any resolve. Rotation here would be a
        // race: an earlier expert's NULL_STREAM GEMVs may still be reading its slot.
        let admission = self.policy.admit(id);
        for victim in admission.evicted {
            if let Some(slot) = self.resident.remove(&victim) {
                self.free.push(slot);
            }
        }
        let Some(slot) = self.free.pop() else {
            anyhow::bail!(
                "FP8 expert pool exhausted ({} resident, {} pinned) — no unpinned victim",
                self.resident.len(),
                self.pinned_ids.len()
            );
        };
        Self::load_into_slot(&mut self.slab, self.layout, &validated, slot);
        self.policy.protect(id);
        self.batch_protected.insert(id);
        self.resident.insert(id, slot);
        self.misses += 1;
        Ok(slot)
    }

    /// Cumulative hit/miss counters.
    pub fn fetched(&self) -> Fetched {
        Fetched::new(self.hits, self.misses)
    }

    fn expert_id(&self, layer: usize, expert: usize) -> Result<u32> {
        ensure!(
            layer < self.files.len() && expert < self.n_experts,
            "expert ({layer}, {expert}) out of bounds ({} layers, {} experts)",
            self.files.len(),
            self.n_experts
        );
        u32::try_from(layer * self.n_experts + expert).context("expert id exceeds u32")
    }

    fn preload_pinned(&mut self, pinned: &[UnitId]) -> Result<()> {
        let total = self.files.len() * self.n_experts;
        for &UnitId(id) in pinned {
            let idx = id as usize;
            ensure!(
                idx < total,
                "partition pinned UnitId({id}) out of bounds for {total} experts"
            );
            if !self.pinned_ids.insert(id) {
                continue;
            }
            let layer = idx / self.n_experts;
            let expert = idx % self.n_experts;
            let validated = validate_expert(&self.files[layer], layer, expert, self.layout)?;
            let admission = self.policy.admit(id);
            ensure!(
                admission.evicted.is_empty(),
                "preloading pinned expert ({layer}, {expert}) unexpectedly evicted {:?}",
                admission.evicted
            );
            let slot = self
                .free
                .pop()
                .context("FP8 expert pool ran out of free slots during pinned preload")?;
            Self::load_into_slot(&mut self.slab, self.layout, &validated, slot);
            self.policy.protect(id);
            self.resident.insert(id, slot);
        }
        Ok(())
    }

    /// Infallibly copy one pre-validated expert into `slot`, guarded against any overrun by
    /// [`SlotLayout`]'s exact region bounds. Takes the slab separately so the validated slices
    /// may continue borrowing `self.files` while the slot is written.
    fn load_into_slot(
        slab: &mut VmmBuf,
        layout: SlotLayout,
        expert: &ValidatedExpert<'_>,
        slot: usize,
    ) {
        let host_base = unsafe { slab.host_mut().add(slot * layout.slot_bytes) };
        for &(bytes, region) in &expert.copies {
            assert_eq!(
                bytes.len(),
                region.len,
                "validated expert tensor byte length mismatch"
            );
            assert!(
                region.off + region.len <= layout.slot_bytes,
                "expert tensor region overruns slot"
            );
            // SAFETY: `host_base + region.off .. + region.len` is inside `slot` of `self.slab`,
            // disjoint from the mmap'd safetensors slice `bytes`.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    host_base.add(region.off),
                    region.len,
                );
            }
        }
    }
}

fn validate_expert<'a>(
    st: &'a Safetensors,
    layer: usize,
    expert: usize,
    layout: SlotLayout,
) -> Result<ValidatedExpert<'a>> {
    let base = format!("model.language_model.layers.{layer}.mlp.experts.{expert}");
    let specs = layout.specs();
    let mut copies: [(&'a [u8], Region); 6] = [(&[], Region { off: 0, len: 0 }); 6];
    for (i, (suffix, dtype, want_shape, region)) in specs.into_iter().enumerate() {
        let name = format!("{base}.{suffix}");
        let (bytes, shape) = st.typed(&name, dtype)?;
        ensure!(
            shape == want_shape,
            "{name}: expected shape {want_shape:?}, got {shape:?}"
        );
        ensure!(
            bytes.len() == region.len,
            "{name}: expected {} bytes, got {}",
            region.len,
            bytes.len()
        );
        ensure!(
            region.off + region.len <= layout.slot_bytes,
            "{name}: slot region {}..{} exceeds slot_bytes {}",
            region.off,
            region.off + region.len,
            layout.slot_bytes
        );
        copies[i] = (bytes, region);
    }
    Ok(ValidatedExpert { copies })
}
