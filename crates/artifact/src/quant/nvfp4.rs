//! The **NVFP4** (`.nvfp4`) routed-expert container: Inkling 2 Mini's vendor bytes for layers
//! 0–19, stored VERBATIM — no decode, no re-rounding (`docs/investigations/inkling-nvfp4.md`, N1).
//!
//! The vendor ships each projection as four tensors: e2m1 codes two per byte (low nibble first),
//! one e4m3 scale per 16 values along the input dim, a per-expert f32 `amax`, and one f32
//! `outer_scale_denominator` per projection; the value is `(code · scale) · (amax / denom)`
//! (LOAD:800–814, `inkling_dequant::Nvfp4`). One expert block here is
//!
//! ```text
//! gate ‖ gate_scale ‖ up ‖ up_scale ‖ down ‖ down_scale ‖ tail
//! ```
//!
//! — the six-span order every routed format shares ([`super::slot_offsets`]), so the descriptor
//! (`ExpertDescF4`, six pointers) is unchanged — followed by a 16-byte TAIL holding the vendor's
//! `w13_amax[e]`, `w13_denom`, `w2_amax[e]`, `w2_denom` as their own f32 bytes. Where the tail
//! fits in padding the 4096-byte stride already had, it costs no alignment step (Mini: a
//! 4,478,992-byte block, tail included, in a 4,481,024-byte stride); at Small's width it does
//! not: the block is exactly 4374 × 4096 B before the tail, so the 16 bytes buy a 4375th page
//! (`nvfp4_expert_stride` = 17,920,000, +0.023% — `native-fp4-census.md` §1). The kernel finds
//! the tail right after `down_scale`, so the factor costs no descriptor field.
//!
//! **The only transformation is a row permutation.** The vendor's `w13` rows interleave gate and
//! up (`[g0, u0, g1, u1, …]`, `Interleave` LOAD:243–250); the block stores gate rows then up rows
//! so the kernel reads each contiguously. A row is moved whole — its code bytes and its scale
//! bytes — so every vendor byte appears exactly once, which is what the census proves by hashing
//! each vendor tensor back out of the blocks ([`Nvfp4Layout::unpack`]).
//!
//! **One segment map, two directions.** [`Nvfp4Layout::pack`] (the converter) and
//! [`Nvfp4Layout::unpack`] (the census) both walk [`Nvfp4Layout::segments`], so the packer and
//! the check that scores it cannot hold two versions of the permutation. That they share it is
//! also why the census alone cannot catch a permutation that is wrong in BOTH directions; the
//! map's meaning (gate is the even rows) is anchored separately against the S2-gated
//! `deinterleave_rows` (`tests/nvfp4_container.rs`).

use crate::format::{Dtype, Safetensors};
use anyhow::{Context, Result, ensure};
use rivoli_core::hash::fnv1a;

use super::{expert_bytes, expert_stride, slot_offsets};

/// Values per e4m3 block scale along the input dim — the vendor's `[E, rows, cols/16]` grid.
pub const NVFP4_GROUP: usize = 16;

/// The tail: `w13_amax[e]`, `w13_denom`, `w2_amax[e]`, `w2_denom`, four little-endian f32.
pub const NVFP4_TAIL_BYTES: usize = 16;

/// The vendor's eight tensor suffixes for one NVFP4 layer, in the order [`Nvfp4Layout`] indexes
/// them (`model.llm.layers.{L}.mlp.experts.` + suffix).
pub const NVFP4_TENSORS: [&str; 8] = [
    "w13_weight",
    "w13_weight_scale",
    "w13_weight_amax",
    "w13_weight_outer_scale_denominator",
    "w2_weight",
    "w2_weight_scale",
    "w2_weight_amax",
    "w2_weight_outer_scale_denominator",
];

/// On-disk bytes of one NVFP4 projection `W[o, i]`: the packed codes, then the e4m3 scales.
pub fn nvfp4_proj_bytes(o_dim: usize, i_dim: usize) -> usize {
    let (packed, scales) = nvfp4_span(o_dim, i_dim);
    packed + scales
}

/// `(packed bytes, scale bytes)` of one projection — the span [`super::slot_offsets`] walks.
fn nvfp4_span(o_dim: usize, i_dim: usize) -> (usize, usize) {
    (o_dim * i_dim / 2, o_dim * i_dim / NVFP4_GROUP)
}

/// Unpadded bytes of one NVFP4 expert block, tail included.
pub fn nvfp4_expert_bytes(expert_in: usize, moe_inter: usize) -> usize {
    expert_bytes(expert_in, moe_inter, nvfp4_proj_bytes) + NVFP4_TAIL_BYTES
}

/// Per-expert on-disk stride: [`nvfp4_expert_bytes`] padded to [`super::VQ_ALIGN`].
pub fn nvfp4_expert_stride(expert_in: usize, moe_inter: usize) -> usize {
    expert_stride(nvfp4_expert_bytes(expert_in, moe_inter))
}

/// The six span offsets in `ExpertDescF4` field order.
pub fn nvfp4_slot_offsets(expert_in: usize, moe_inter: usize) -> [usize; 6] {
    slot_offsets(expert_in, moe_inter, nvfp4_span)
}

/// One copy: `len` bytes of vendor tensor `t` (an index into [`NVFP4_TENSORS`]) at `vendor`
/// within that expert's share of it, to or from offset `slot` of the block.
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub t: usize,
    pub vendor: usize,
    pub slot: usize,
    pub len: usize,
}

/// One NVFP4 layer's geometry: `hidden` (the gate/up input width and the down output width) and
/// `inter`.
#[derive(Clone, Copy, Debug)]
pub struct Nvfp4Layout {
    pub hidden: usize,
    pub inter: usize,
}

impl Nvfp4Layout {
    /// Each vendor tensor's bytes for ONE expert, in [`NVFP4_TENSORS`] order. The two
    /// denominators are per projection, not per expert: every block carries a copy of the same 4.
    pub fn per_expert(&self) -> [usize; 8] {
        let (h, i) = (self.hidden, self.inter);
        let (w13, s13) = nvfp4_span(2 * i, h);
        let (w2, s2) = nvfp4_span(h, i);
        [w13, s13, 4, 4, w2, s2, 4, 4]
    }

    /// Whether tensor `t` is an e4m3 block-scale tensor, by its dtype in the table.
    pub fn is_scale(t: usize) -> bool {
        NVFP4_DTYPES[t] == Dtype::F8E4M3
    }

    /// Whether tensor `t` is shared by every expert (the denominators) rather than sliced per
    /// expert.
    pub fn shared(t: usize) -> bool {
        t == 3 || t == 7
    }

    /// Every copy that moves one expert between the vendor tensors and its block.
    ///
    /// `w13` row `r` of the vendor goes to gate row `r/2` when `r` is even and up row `r/2` when
    /// odd — the de-interleave — taking its scale row with it. `w2` and both scale planes keep
    /// their order, so down is two whole-span copies. The tail is the four f32.
    pub fn segments(&self) -> Vec<Segment> {
        let (h, i) = (self.hidden, self.inter);
        let off = nvfp4_slot_offsets(h, i);
        let (row, srow) = (h / 2, h / NVFP4_GROUP);
        let mut segs = Vec::with_capacity(4 * i + 6);
        for r in 0..2 * i {
            let (packed, scale) = match r % 2 {
                0 => (off[0], off[1]),
                _ => (off[2], off[3]),
            };
            let dst = r / 2;
            segs.push(seg(0, r * row, packed + dst * row, row));
            segs.push(seg(1, r * srow, scale + dst * srow, srow));
        }
        let [_, _, _, _, w2, s2, _, _] = self.per_expert();
        segs.push(seg(4, 0, off[4], w2));
        segs.push(seg(5, 0, off[5], s2));
        let tail = nvfp4_expert_bytes(h, i) - NVFP4_TAIL_BYTES;
        for (k, t) in [2, 3, 6, 7].into_iter().enumerate() {
            segs.push(seg(t, 0, tail + 4 * k, 4));
        }
        segs
    }

    /// Where expert `e`'s share of tensor `t` starts in the whole vendor tensor.
    fn base(&self, t: usize, e: usize) -> usize {
        if Self::shared(t) {
            0
        } else {
            e * self.per_expert()[t]
        }
    }

    /// Write expert `e`'s block from the eight whole vendor tensors. `slot` must be exactly
    /// [`nvfp4_expert_bytes`] long; every byte of it is written.
    pub fn pack(&self, e: usize, vendor: &[&[u8]; 8], slot: &mut [u8]) -> Result<()> {
        self.check_slot(slot.len())?;
        for s in self.segments() {
            let src = self.base(s.t, e) + s.vendor;
            ensure!(
                src + s.len <= vendor[s.t].len(),
                "{} is {} bytes; expert {e} needs [{src}, {})",
                NVFP4_TENSORS[s.t],
                vendor[s.t].len(),
                src + s.len
            );
            let bytes = &vendor[s.t][src..src + s.len];
            if Self::is_scale(s.t) {
                check_e4m3_scales(bytes)
                    .with_context(|| format!("{} expert {e}", NVFP4_TENSORS[s.t]))?;
            }
            slot[s.slot..s.slot + s.len].copy_from_slice(bytes);
        }
        Ok(())
    }

    /// The inverse of [`Self::pack`]: copy expert `e`'s block back into the eight vendor-order
    /// tensors in `out` (each pre-sized to the whole tensor). A shared denominator that expert
    /// `e` disagrees about with an earlier expert is refused — every block carries the same one.
    pub fn unpack(&self, e: usize, slot: &[u8], out: &mut [Vec<u8>; 8]) -> Result<()> {
        self.check_slot(slot.len())?;
        for s in self.segments() {
            let dst = self.base(s.t, e) + s.vendor;
            let src = &slot[s.slot..s.slot + s.len];
            let at = &mut out[s.t][dst..dst + s.len];
            ensure!(
                !(Self::shared(s.t) && e > 0) || at == src,
                "expert {e}'s {} disagrees with expert 0's",
                NVFP4_TENSORS[s.t]
            );
            at.copy_from_slice(src);
        }
        Ok(())
    }

    /// **Gate g1**: every vendor tensor hashed back out of `blocks` (expert order) against the
    /// vendor's own bytes — fnv1a64 over the whole tensor, never a decode. Returns the names that
    /// differ, empty when the layer is the vendor's bytes exactly.
    pub fn census_mismatches(
        &self,
        blocks: &[&[u8]],
        vendor: &[&[u8]; 8],
    ) -> Result<Vec<&'static str>> {
        let per = self.per_expert();
        let mut out: [Vec<u8>; 8] = core::array::from_fn(|t| {
            vec![
                0u8;
                if Self::shared(t) {
                    per[t]
                } else {
                    per[t] * blocks.len()
                }
            ]
        });
        for (e, b) in blocks.iter().enumerate() {
            self.unpack(e, b, &mut out)?;
        }
        Ok((0..8)
            .filter(|&t| fnv1a(&out[t]) != fnv1a(vendor[t]))
            .map(|t| NVFP4_TENSORS[t])
            .collect())
    }

    /// One layer's eight vendor tensors, each checked against its dtype and its exact length for
    /// `n_experts` — the input [`Self::pack`] takes. The shapes decide every segment, so a
    /// mis-shaped source would otherwise pack the right number of bytes in the wrong places.
    pub fn read_vendor_layer<'s>(
        &self,
        src: &'s Safetensors,
        prefix: &str,
        n_experts: usize,
    ) -> Result<[&'s [u8]; 8]> {
        let per = self.per_expert();
        let mut out: [&[u8]; 8] = [&[]; 8];
        for (t, b) in out.iter_mut().enumerate() {
            *b = vendor_tensor(src, prefix, t)?;
            let want = if Self::shared(t) {
                per[t]
            } else {
                per[t] * n_experts
            };
            ensure!(
                b.len() == want,
                "{prefix}{}: {} bytes, the layout wants {want}",
                NVFP4_TENSORS[t],
                b.len()
            );
        }
        Ok(out)
    }

    /// Expert `e`'s share of a layer's eight vendor tensors — the input [`Self::pack`] takes at
    /// `e = 0`, for a caller (an oracle suite) that wants one expert's block without the rest.
    pub fn read_vendor_expert(
        &self,
        src: &Safetensors,
        prefix: &str,
        e: usize,
    ) -> Result<[Vec<u8>; 8]> {
        let per = self.per_expert();
        let mut out: [Vec<u8>; 8] = Default::default();
        for (t, o) in out.iter_mut().enumerate() {
            let b = vendor_tensor(src, prefix, t)?;
            let at = self.base(t, e);
            ensure!(
                at + per[t] <= b.len(),
                "{prefix}{}: {} bytes, expert {e} needs [{at}, {})",
                NVFP4_TENSORS[t],
                b.len(),
                at + per[t]
            );
            *o = b[at..at + per[t]].to_vec();
        }
        Ok(out)
    }

    /// Decode one expert's vendor shares ([`Self::read_vendor_expert`]) to the f32 planes an
    /// oracle reads: gate_up `[2·inter, hidden]` de-interleaved to `[gate; up]`, and down
    /// `[hidden, inter]` — through the S2-gated `inkling_dequant::Nvfp4` and `deinterleave_rows`,
    /// never a second decode.
    pub fn decode_expert(&self, v: &[Vec<u8>; 8]) -> Result<(Vec<f32>, Vec<f32>)> {
        let (h, i) = (self.hidden, self.inter);
        let f32_at = |t: usize| {
            super::read_f32(&v[t])
                .first()
                .copied()
                .with_context(|| format!("{} is empty", NVFP4_TENSORS[t]))
        };
        let plane = |t: usize, rows: usize, cols: usize| {
            decode_plane(
                (&v[t], &v[t + 1]),
                (rows, cols),
                (f32_at(t + 2)?, f32_at(t + 3)?),
            )
        };
        let w13 = plane(0, 2 * i, h)?;
        let gate_up = crate::inkling_dequant::deinterleave_rows(&w13, 1, 2 * i, h)?;
        Ok((gate_up, plane(4, h, i)?))
    }

    /// Decode one BLOCK as the kernel reads it: the gate, up and down spans at
    /// [`nvfp4_slot_offsets`], each under the factor its own tail carries — `[gate; up]` and
    /// `down`, the shape [`Self::decode_expert`] returns from the vendor's bytes. Independent of
    /// [`Self::segments`], so equality with `decode_expert` anchors what the map MEANS, which the
    /// hash census (sharing the map in both directions) cannot see.
    pub fn decode_block(&self, b: &[u8]) -> Result<(Vec<f32>, Vec<f32>)> {
        self.check_slot(b.len())?;
        let (h, i) = (self.hidden, self.inter);
        let off = nvfp4_slot_offsets(h, i);
        let word = super::read_f32(&b[b.len() - NVFP4_TAIL_BYTES..]);
        let span = |k: usize, dims: (usize, usize), factor: (f32, f32)| {
            let (packed, scales) = nvfp4_span(dims.0, dims.1);
            let spans = (
                &b[off[k]..off[k] + packed],
                &b[off[k + 1]..off[k + 1] + scales],
            );
            decode_plane(spans, dims, factor)
        };
        let f13 = (word[0], word[1]);
        let mut gate_up = span(0, (i, h), f13)?;
        gate_up.extend(span(2, (i, h), f13)?);
        Ok((gate_up, span(4, (h, i), (word[2], word[3]))?))
    }

    fn check_slot(&self, len: usize) -> Result<()> {
        let want = nvfp4_expert_bytes(self.hidden, self.inter);
        ensure!(
            len == want,
            "NVFP4 block: {len} bytes, the layout is {want}"
        );
        Ok(())
    }
}

/// One `[rows, cols]` NVFP4 plane of one expert through the S2-gated `inkling_dequant::Nvfp4`:
/// `(codes, scales)`, `(rows, cols)`, `(amax, denom)`.
fn decode_plane(
    (weight, scale): (&[u8], &[u8]),
    (rows, cols): (usize, usize),
    (amax, denom): (f32, f32),
) -> Result<Vec<f32>> {
    crate::inkling_dequant::Nvfp4 {
        weight,
        scale,
        amax: &[amax],
        denom,
        rows,
        cols_packed: cols / 2,
    }
    .dequant()
}

/// Refuse an e4m3 scale code outside what the NVFP4 kernel's scale decode is scored on: the two NaN
/// codes (`0x7F`, `0xFF`), which the shared branch-free `e4m3_byte` reads as ±480, and the nonzero
/// subnormals (exponent field 0). Those decode exactly on gfx1151, but no NVFP4 suite has scored
/// one, because Mini ships none: 0 of either in 1,274,019,840 scale bytes
/// (`docs/investigations/inkling-nvfp4.md` window 15). Zero is allowed. A refusal here is a new
/// checkpoint reaching an unscored or divergent path.
pub fn check_e4m3_scales(scales: &[u8]) -> Result<()> {
    let bad = |b: u8| b & 0x7F == 0x7F || (b & 0x78 == 0 && b & 0x07 != 0);
    if let Some(at) = scales.iter().position(|&b| bad(b)) {
        anyhow::bail!(
            "e4m3 scale byte {at} of this expert's slice is {:#04x}: a NaN or subnormal code, \
             outside what the NVFP4 kernel's scale decode is scored on",
            scales[at]
        );
    }
    Ok(())
}

/// The dtype of each vendor tensor, [`NVFP4_TENSORS`] order: e2m1 codes as U8, e4m3 scales, f32.
const NVFP4_DTYPES: [Dtype; 8] = [
    Dtype::U8,
    Dtype::F8E4M3,
    Dtype::F32,
    Dtype::F32,
    Dtype::U8,
    Dtype::F8E4M3,
    Dtype::F32,
    Dtype::F32,
];

/// Vendor tensor `t` of the layer at `prefix`, refused unless it carries its dtype.
fn vendor_tensor<'s>(src: &'s Safetensors, prefix: &str, t: usize) -> Result<&'s [u8]> {
    Ok(src
        .typed(&format!("{prefix}{}", NVFP4_TENSORS[t]), NVFP4_DTYPES[t])?
        .0)
}

fn seg(t: usize, vendor: usize, slot: usize, len: usize) -> Segment {
    Segment {
        t,
        vendor,
        slot,
        len,
    }
}
