//! Grouped-query attention, one wave per (query row, Q head): `gqa_attend` (causal, with an
//! optional sliding-window ring) and `gqa_block_attend` (the DFlash drafter's bidirectional
//! block). The C spells the two bodies twice and they differ only in the row window and the
//! slot a position reads; here they are one body over a [`Window`]. Contraction is off in the
//! C, so nothing here is fused.

use super::{Running, wave_total};
use crate::gpu::{bid, bid_y, lds, tid};
use crate::prelude::llvm::maxnum;
use crate::prelude::reduce::sync_threads;
use crate::prelude::rowview::Align16;
use core::intrinsics::{exp, unchecked_div, unchecked_rem};
use rivoli_abi::geom::{GQA_ACC, GQA_SELECTED_LOADS, GQA_THREADS, GQA_TILE};
use rivoli_abi::kernarg::{Gqa, GqaBlock, GqaRing, GqaSelected};

const ACC: usize = GQA_ACC as usize;
const TILE: i32 = GQA_TILE as i32;

/// The KV positions one query row attends, `lo..=hi`, and the cache slot holding position
/// `j` (`ring_cap` 0 = the slot is the position).
#[derive(Clone, Copy)]
struct Window {
    lo: i32,
    hi: i32,
    ring_cap: i32,
}

/// This lane's column `c` of a `d`-wide row — `lane + c·GQA_THREADS` — or `None` past the
/// `nacc` registers or past `d` (a `d` that does not tile the wave leaves tail lanes idle).
#[inline(always)]
fn column(c: usize, d: i32) -> Option<usize> {
    let i = (tid() % GQA_THREADS) as i32 + c as i32 * GQA_THREADS as i32;
    let nacc = (d + GQA_THREADS as i32 - 1) / GQA_THREADS as i32;
    ((c as i32) < nacc && i < d).then_some(i as usize)
}

/// `f(c, i)` for each of this lane's live columns, in register order.
#[inline(always)]
fn each_column(d: i32, mut f: impl FnMut(usize, usize)) {
    for c in 0..ACC {
        if let Some(i) = column(c, d) {
            f(c, i);
        }
    }
}

/// The staged K and V tiles (`GQA_TILE · d` floats each) and the KV head this block reads.
#[derive(Clone, Copy)]
struct Tile {
    k: *mut f32,
    v: *mut f32,
    kvh: usize,
}

/// The cooperative load of positions `j0 .. j0 + cnt`: K and V share the slot, so one index
/// serves both.
#[inline(always)]
unsafe fn stage(g: &Gqa, win: Window, tile: Tile, (j0, cnt): (i32, i32)) {
    let d = g.d;
    let slot = |j: i32| {
        if win.ring_cap != 0 {
            unchecked_rem(j, win.ring_cap) as usize
        } else {
            j as usize
        }
    };
    let mut idx = tid() as i32;
    while idx < cnt * d {
        // C `int` division, unchecked as the C's is UB on a zero divisor or `MIN / -1`. Rust's `/`
        // and `%` kept divide-by-zero and overflow panic paths here (`s_trap` blocks plus the
        // per-lane exec-mask branching the checks need): 915 → 684 static instructions with
        // them gone, hipcc 689, its exec-mask structure restored (Phase 1 integration,
        // 2026-11-19). The same rule holds wherever a kernel divides by a runtime value.
        // SAFETY: `d > 0` (1001) and `ring_cap != 0` on this branch.
        let tt = unchecked_div(idx, d);
        let at = (slot(j0 + tt) * g.hkv as usize + tile.kvh) * d as usize + (idx - tt * d) as usize;
        *tile.k.add(idx as usize) = *g.k.add(at);
        *tile.v.add(idx as usize) = *g.v.add(at);
        idx += GQA_THREADS as i32;
    }
}

/// One query row's lane-owned query columns and online-softmax state, all in registers.
struct Online {
    q: [f32; ACC],
    r: Running<ACC>,
}

impl Online {
    /// The state before the first position, for the query head whose floats start at `at`.
    #[inline(always)]
    unsafe fn start(g: &Gqa, at: usize) -> Self {
        let mut st = Self {
            q: [0.0; ACC],
            r: Running::START,
        };
        each_column(g.d, |c, i| st.q[c] = *g.q.add(at + i));
        st
    }

    /// Write `acc / l` — unguarded, so a query that attended nothing poisons its row (the C's
    /// argument).
    #[inline(always)]
    unsafe fn finish(self, g: &Gqa, at: usize) {
        let inv = 1.0 / self.r.l;
        each_column(g.d, |c, i| *g.out.add(at + i) = self.r.acc[c] * inv);
    }
}

/// Fold staged row `tt` into `st`: the wave's score, then the rescale.
#[inline(always)]
unsafe fn fold(g: &Gqa, tile: Tile, tt: i32, st: &mut Online) {
    let d = g.d;
    let at = |i: usize| (tt * d) as usize + i;
    let mut part = 0.0f32;
    each_column(d, |c, i| part += st.q[c] * *tile.k.add(at(i)));
    let s = wave_total(part) * g.scale;
    let mx = maxnum(st.r.m, s);
    let (rescale, w) = (exp(st.r.m - mx), exp(s - mx));
    each_column(d, |c, i| {
        st.r.acc[c] = st.r.acc[c] * rescale + w * *tile.v.add(at(i))
    });
    st.r.l = st.r.l * rescale + w;
    st.r.m = mx;
}

/// The shared body: stage `GQA_TILE` K/V rows at a time, fold each into the online softmax.
#[inline(always)]
unsafe fn attend(g: Gqa, row: usize, win: Window) {
    let total = win.hi - win.lo + 1;
    let d = g.d;
    let kt = lds::<f32>();
    let head = bid() as i32;
    let tile = Tile {
        k: kt,
        v: kt.add((TILE * d) as usize),
        // A per-head block repeat, not an interleave. SAFETY: `hkv > 0` and `hq % hkv == 0`, so
        // `hq / hkv >= 1` (1001, 1003).
        kvh: unchecked_div(head, unchecked_div(g.hq, g.hkv)) as usize,
    };
    let at = (row * g.hq as usize + head as usize) * d as usize;
    let mut st = Online::start(&g, at);
    let mut j0 = 0;
    while j0 < total {
        let cnt = TILE.min(total - j0);
        stage(&g, win, tile, (j0 + win.lo, cnt));
        sync_threads();
        for tt in 0..cnt {
            fold(&g, tile, tt, &mut st);
        }
        sync_threads(); // the tile is consumed before the next load overwrites it
        j0 += TILE;
    }
    st.finish(&g, at);
}

/// The rows of the token list a query row's selected blocks encode: every token of each block in
/// ascending block order, then the causally visible tail no block covers yet.
struct Selected {
    blocks: *const u32,
    ratio: i32,
    /// Tokens the blocks cover, and the first position after the last complete block.
    in_blocks: i32,
    tail: i32,
    total: i32,
}

impl Selected {
    #[inline(always)]
    unsafe fn of(a: &GqaSelected, row: usize) -> Self {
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

/// The K/V loads one lane makes for a tile, sixteen bytes each.
const LOADS: usize = GQA_SELECTED_LOADS as usize;

/// One block per (KV head, row), one wave per query head that reads it: `fold` and its order are
/// [`attend`]'s over the same token list, so the bits are too.
///
/// A row reads up to `block_topk * ratio` positions, 4 MiB of K and V a head at this family's
/// widths. One wave a head loading them for itself, a `float` a lane, waits on one load at a time:
/// 7 ms for a decoded token at 2,048 positions (gfx1151, 2026-12-24). So the group loads each tile
/// ONCE for all its heads, sixteen bytes a load, and asks for the next tile before it folds this
/// one: two parks, swapped at one barrier a tile. A wave past that barrier knows every other has
/// folded the park it is about to fill.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gqa_selected_attend(a: GqaSelected) {
    let g = a.gqa;
    let (row, kvh, t) = (bid_y() as usize, bid() as usize, tid() as usize);
    // SAFETY: `hkv > 0` and `hq % hkv == 0`, so `hq / hkv >= 1` (1001, 1003); `0 < d` and
    // `d <= GQA_THREADS * GQA_ACC`, so a tile holds at least one position.
    let group = unchecked_div(g.hq, g.hkv) as usize;
    let threads = group * GQA_THREADS as usize;
    let d = g.d as usize;
    let per_tile = unchecked_div(threads * 4 * LOADS, d);
    let sel = Selected::of(&a, row);

    let park = |p: usize| {
        let len = threads * 4 * LOADS;
        let k = lds::<f32>().add(p * 2 * len);
        Tile {
            k,
            v: k.add(len),
            kvh,
        }
    };
    // This lane's share of a tile: the tile's floats four at a time, `threads` apart.
    let share = |s: usize| {
        let at = (t + s * threads) * 4;
        let tt = unchecked_div(at, d).min(per_tile - 1);
        (at, tt, at - tt * d)
    };
    let shares: [(usize, usize, usize); LOADS] = [share(0), share(1)];
    let ids = |j0: usize| shares.map(|(_, tt, _)| sel.block((j0 + tt) as i32));
    let load = |j0: usize, ids: [i32; LOADS]| {
        let one = |s: usize| {
            let (_, tt, col) = shares[s];
            let slot = sel.position((j0 + tt) as i32, ids[s]);
            let at = (slot * g.hkv as usize + kvh) * d + col.min(d - 4);
            (
                *g.k.add(at).cast::<[f32; 4]>(),
                *g.v.add(at).cast::<[f32; 4]>(),
            )
        };
        [one(0), one(1)]
    };
    let store = |tile: Tile, got: [([f32; 4], [f32; 4]); LOADS]| {
        for ((at, _, _), (k, v)) in shares.into_iter().zip(got) {
            *tile.k.add(at).cast() = Align16(k);
            *tile.v.add(at).cast() = Align16(v);
        }
    };

    let head = kvh * group + t / GQA_THREADS as usize;
    let at = (row * g.hq as usize + head) * d;
    let mut st = Online::start(&g, at);

    let mut ahead = ids(per_tile);
    store(park(0), load(0, ids(0)));
    let (mut j0, mut p) = (0usize, 0usize);
    let total = sel.total as usize;
    while j0 < total {
        sync_threads();
        let next = load(j0 + per_tile, ahead);
        ahead = ids(j0 + 2 * per_tile);
        for tt in 0..per_tile.min(total - j0) {
            fold(&g, park(p), tt as i32, &mut st);
        }
        p ^= 1;
        store(park(p), next);
        j0 += per_tile;
    }
    st.finish(&g, at);
}

/// Causal: `[pos − win + 1, pos]` INCLUSIVE of `pos` (trap 14), the whole prefix at `win` 0.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gqa_attend(a: GqaRing) {
    let row = bid_y() as i32;
    let pos = a.start_pos + row;
    let win = a.gqa.win;
    let lo = if win > 0 { (pos - win + 1).max(0) } else { 0 };
    let window = Window {
        lo,
        hi: pos,
        ring_cap: a.ring_cap,
    };
    attend(a.gqa, row as usize, window);
}

/// Bidirectional: `[pos − win, pos + win] ∩ [0, kv_len)`, inclusive BOTH sides, no ring.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gqa_block_attend(a: GqaBlock) {
    let row = bid_y() as i32;
    let pos = a.q_offset + row;
    let win = a.gqa.win;
    let window = Window {
        lo: 0.max(pos - win),
        hi: (a.kv_len - 1).min(pos + win),
        ring_cap: 0,
    };
    attend(a.gqa, row as usize, window);
}
