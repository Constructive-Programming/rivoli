//! Attention over the token list a row's selected indexer blocks encode: the loop that shares each
//! tile of the cache between the waves of a workgroup ([`each_tile`]), which `gqa_selected_attend`
//! runs too, and `latent_selected_attend` over it.

use super::Running;
use crate::gpu::{bid, bid_y, fma, lds, tid};
use crate::prelude::formats::bf16f;
use crate::prelude::reduce::sync_threads;
use crate::prelude::rowview::U32x4;
use core::arch::amdgpu::{permlane16_u32, permlanex16_u32};
use core::array::from_fn;
use core::intrinsics::{exp, unchecked_div, unchecked_rem};
use rivoli_abi::geom::{
    LATENT_ACC, LATENT_DIM, LATENT_HEADS, LATENT_THREADS, SELECTED_LOADS, WAVE,
};
use rivoli_abi::kernarg::{LatentSelected, SelectedBlocks};

/// The rows of the token list a query row's selected blocks encode: every token of each block in
/// ascending block order, then the causally visible tail no block covers yet.
pub(super) struct Selected {
    blocks: *const u32,
    ratio: i32,
    /// Tokens the blocks cover, and the first position after the last complete block.
    in_blocks: i32,
    tail: i32,
    total: i32,
}

impl Selected {
    #[inline(always)]
    pub(super) unsafe fn of(a: &SelectedBlocks, row: usize) -> Self {
        let visible = a.pos0 + row as i32 + 1;
        // SAFETY: `ratio > 0` (1001).
        let complete = unchecked_div(visible, a.ratio);
        let in_blocks = complete.min(a.block_topk) * a.ratio;
        let tail = complete * a.ratio;
        Self {
            blocks: a.blocks.add(row * a.block_topk as usize),
            ratio: a.ratio,
            in_blocks,
            tail,
            total: in_blocks + visible - tail,
        }
    }

    /// The block id behind list entry `at`; any id when the entry is in the tail.
    #[inline(always)]
    unsafe fn block(&self, at: i32) -> i32 {
        let at = at.min(self.in_blocks - 1).max(0);
        *self.blocks.add(unchecked_div(at, self.ratio) as usize) as i32
    }

    /// The cache position of list entry `at`, whose block id is `block`.
    #[inline(always)]
    unsafe fn position(&self, at: i32, block: i32) -> usize {
        let at = at.min(self.total - 1);
        (if at < self.in_blocks {
            block * self.ratio + unchecked_rem(at, self.ratio)
        } else {
            self.tail + at - self.in_blocks
        }) as usize
    }
}

/// The loads one lane makes for a tile, sixteen bytes of each operand.
pub(super) const LOADS: usize = SELECTED_LOADS as usize;

/// One wave's part in [`each_tile`]: what a lane loads, where the group parks it, and what the wave
/// does with a parked token.
pub(super) trait TileWave {
    /// Sixteen bytes of each operand.
    type Load: Copy;
    /// The columns in one.
    const PER_LOAD: usize;
    /// The workgroup's lanes, and the columns of a token.
    fn shape(&self) -> (usize, usize);
    /// Columns `col ..` of cache position `slot`.
    unsafe fn load(&self, slot: usize, col: usize) -> Self::Load;
    /// Put a load at column `at` of tile `park`, 0 or 1.
    unsafe fn store(&self, park: usize, at: usize, got: Self::Load);
    /// Fold token `tt` of tile `park` into the wave's state.
    unsafe fn fold(&mut self, park: usize, tt: usize);
}

/// Fold every token of `sel` into `wave`, in list order.
///
/// The group loads each tile ONCE for all its waves, sixteen bytes a load, and asks for the next
/// tile before it folds this one: two parks, swapped at one barrier a tile. A wave past that
/// barrier knows every other has folded the park it is about to fill.
///
/// # Safety
/// Every lane of the workgroup calls this with the same `sel` and shape; `0 < d` and a tile holds
/// at least one token.
#[inline(always)]
pub(super) unsafe fn each_tile<W: TileWave>(sel: &Selected, wave: &mut W) {
    let (threads, d) = wave.shape();
    let t = tid() as usize;
    let per_tile = unchecked_div(threads * W::PER_LOAD * LOADS, d);
    // This lane's share of a tile: the tile's columns a load at a time, `threads` apart.
    let share = |s: usize| {
        let at = (t + s * threads) * W::PER_LOAD;
        let tt = unchecked_div(at, d).min(per_tile - 1);
        (at, tt, at - tt * d)
    };
    let shares: [(usize, usize, usize); LOADS] = [share(0), share(1)];
    let ids = |j0: usize| shares.map(|(_, tt, _)| sel.block((j0 + tt) as i32));
    let load = |wave: &W, j0: usize, ids: [i32; LOADS]| {
        let one = |s: usize| {
            let (_, tt, col) = shares[s];
            wave.load(sel.position((j0 + tt) as i32, ids[s]), col.min(d - W::PER_LOAD))
        };
        [one(0), one(1)]
    };
    let store = |wave: &W, park: usize, got: [W::Load; LOADS]| {
        for ((at, _, _), got) in shares.into_iter().zip(got) {
            wave.store(park, at, got);
        }
    };

    let mut ahead = ids(per_tile);
    store(wave, 0, load(wave, 0, ids(0)));
    let (mut j0, mut park) = (0usize, 0usize);
    let total = sel.total as usize;
    while j0 < total {
        sync_threads();
        let next = load(wave, j0 + per_tile, ahead);
        ahead = ids(j0 + 2 * per_tile);
        for tt in 0..per_tile.min(total - j0) {
            wave.fold(park, tt);
        }
        park ^= 1;
        store(wave, park, next);
        j0 += per_tile;
    }
}

const DIM: usize = LATENT_DIM as usize;
const ACC: usize = LATENT_ACC as usize;

/// The wave's sum of `v`, on every lane. Each step adds the partner's partial sum, and `a + b` is
/// `b + a`, so partners agree and at the end all lanes do: no broadcast. The permutes are vector
/// ALU instructions, where a `wave_shuffle` ladder goes through the LDS queue six times a token.
#[inline(always)]
fn wave_total(v: f32) -> f32 {
    // SAFETY: gfx10+, whole waves, constant selects.
    unsafe {
        let x = v.to_bits();
        let far = permlanex16_u32::<false, false>(x, x, 0x7654_3210, 0xfedc_ba98);
        // The partner 8, 4, 2 and 1 lanes away, a nibble a lane.
        [
            (0xfedc_ba98, 0x7654_3210),
            (0x3210_7654, 0xba98_fedc),
            (0x5476_1032, 0xdcfe_98ba),
            (0x6745_2301, 0xefcd_ab89),
        ]
        .into_iter()
        .fold(v + f32::from_bits(far), |v, (lo, hi)| {
            let x = v.to_bits();
            v + f32::from_bits(permlane16_u32::<false, false>(x, x, lo, hi))
        })
    }
}

/// This lane's column `c` of a latent: `ACC` of them, in runs of the eight a load holds.
#[inline(always)]
fn column(c: usize) -> usize {
    let lane = (tid() % WAVE) as usize;
    (c / 8 * WAVE as usize + lane) * 8 + c % 8
}

/// [`latent_selected_attend`]'s wave: one query head, its query columns and softmax state in
/// registers.
struct LatentWave {
    latents: *const u16,
    scale: f32,
    q: [f32; ACC],
    r: Running<ACC>,
}

impl LatentWave {
    #[inline(always)]
    fn park(p: usize) -> *mut u16 {
        // SAFETY: the launch requests two tiles (`SELECTED_LDS_PER_THREAD`).
        unsafe { lds::<u16>().add(p * LATENT_THREADS as usize * 8 * LOADS) }
    }

    /// This lane's columns of the parked latent at `row`, widened.
    #[inline(always)]
    unsafe fn latent(row: *const u16) -> [f32; ACC] {
        let run = |r: usize| U32x4::load(row.add(column(r * 8))).0;
        let words = [run(0), run(1)];
        from_fn(|c| bf16f((words[c / 8][c % 8 / 2] >> (c % 2 * 16)) as u16))
    }
}

impl TileWave for LatentWave {
    type Load = [u32; 4];
    const PER_LOAD: usize = 8;

    #[inline(always)]
    fn shape(&self) -> (usize, usize) {
        (LATENT_THREADS as usize, DIM)
    }

    #[inline(always)]
    unsafe fn load(&self, slot: usize, col: usize) -> [u32; 4] {
        *self.latents.add(slot * DIM + col).cast()
    }

    #[inline(always)]
    unsafe fn store(&self, park: usize, at: usize, got: [u32; 4]) {
        *Self::park(park).add(at).cast() = U32x4 { 0: got };
    }

    /// The running maximum rises about `ln(tokens)` times a row, so the rescale is a branch.
    #[inline(always)]
    unsafe fn fold(&mut self, park: usize, tt: usize) {
        let l = Self::latent(Self::park(park).add(tt * DIM));
        let part = (0..ACC).fold(0.0, |part, c| fma(self.q[c], l[c], part));
        let s = wave_total(part) * self.scale;
        let r = &mut self.r;
        if s > r.m {
            let rescale = exp(r.m - s);
            r.acc = r.acc.map(|acc| acc * rescale);
            r.l *= rescale;
            r.m = s;
        }
        let w = exp(s - r.m);
        for c in 0..ACC {
            r.acc[c] = fma(w, l[c], r.acc[c]);
        }
        r.l += w;
    }
}

/// Absorbed queries over one latent cache that is both K and V: one block per (`LATENT_HEADS`
/// heads, row), one wave a head, so a row's latents are read `h / LATENT_HEADS` times. No C twin,
/// so the products are fused where they are written `fma`.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn latent_selected_attend(a: LatentSelected) {
    let row = bid_y() as usize;
    let head = (bid() * LATENT_HEADS + tid() / WAVE) as usize;
    let at = (row * a.h as usize + head) * DIM;
    let mut wave = LatentWave {
        latents: a.latents,
        scale: a.scale,
        q: from_fn(|c| *a.q.add(at + column(c))),
        r: Running::START,
    };
    each_tile(&Selected::of(&a.sel, row), &mut wave);
    // A row always has its own token, so the sum is positive unless a logit was not finite.
    let inv = 1.0 / wave.r.l;
    for c in 0..ACC {
        *a.out.add(at + column(c)) = wave.r.acc[c] * inv;
    }
}
