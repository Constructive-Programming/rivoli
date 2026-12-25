//! Grouped-query attention, one wave per (query row, Q head): `gqa_attend` (causal, with an
//! optional sliding-window ring) and `gqa_block_attend` (the DFlash drafter's bidirectional
//! block). The C spells the two bodies twice and they differ only in the row window and the
//! slot a position reads; here they are one body over a [`Window`]. Contraction is off in the
//! C, so nothing here is fused.

use super::selected::{LOADS, Selected, TileWave, each_tile};
use super::{Running, wave_total};
use crate::gpu::{bid, bid_y, lds, tid};
use crate::prelude::llvm::maxnum;
use crate::prelude::reduce::sync_threads;
use crate::prelude::rowview::Align16;
use core::intrinsics::{exp, unchecked_div, unchecked_rem};
use rivoli_abi::geom::{GQA_ACC, GQA_THREADS, GQA_TILE};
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

/// [`gqa_selected_attend`]'s wave: 16-byte loads of K and of V, tiles of `f32`.
struct GqaWave {
    g: Gqa,
    kvh: usize,
    threads: usize,
    st: Online,
}

impl GqaWave {
    /// Tile `p` of the two in LDS.
    #[inline(always)]
    fn park(&self, p: usize) -> Tile {
        let len = self.threads * 4 * LOADS;
        // SAFETY: the launch requests two tiles of K and V (`GQA_SELECTED_LDS_PER_THREAD`).
        let k = unsafe { lds::<f32>().add(p * 2 * len) };
        Tile {
            k,
            v: unsafe { k.add(len) },
            kvh: self.kvh,
        }
    }
}

impl TileWave for GqaWave {
    type Load = ([f32; 4], [f32; 4]);
    const PER_LOAD: usize = 4;

    #[inline(always)]
    fn shape(&self) -> (usize, usize) {
        (self.threads, self.g.d as usize)
    }

    #[inline(always)]
    unsafe fn load(&self, slot: usize, col: usize) -> Self::Load {
        let at = (slot * self.g.hkv as usize + self.kvh) * self.g.d as usize + col;
        (
            *self.g.k.add(at).cast::<[f32; 4]>(),
            *self.g.v.add(at).cast::<[f32; 4]>(),
        )
    }

    #[inline(always)]
    unsafe fn store(&self, p: usize, at: usize, (k, v): Self::Load) {
        let tile = self.park(p);
        *tile.k.add(at).cast() = Align16(k);
        *tile.v.add(at).cast() = Align16(v);
    }

    #[inline(always)]
    unsafe fn fold(&mut self, p: usize, tt: usize) {
        let tile = self.park(p);
        fold(&self.g, tile, tt as i32, &mut self.st);
    }
}

/// One block per (KV head, row), one wave per query head that reads it: `fold` and its order are
/// [`attend`]'s over the same token list, so the bits are too.
///
/// A row reads up to `block_topk * ratio` positions, 4 MiB of K and V a head at this family's
/// widths. One wave a head loading them for itself, a `float` a lane, waits on one load at a time:
/// 7 ms for a decoded token at 2,048 positions (gfx1151, 2026-12-24). So the group shares its
/// loads ([`each_tile`]).
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gqa_selected_attend(a: GqaSelected) {
    let g = a.gqa;
    let (row, kvh) = (bid_y() as usize, bid() as usize);
    // SAFETY: `hkv > 0` and `hq % hkv == 0`, so `hq / hkv >= 1` (1001, 1003).
    let group = unchecked_div(g.hq, g.hkv) as usize;
    let head = kvh * group + (tid() / GQA_THREADS) as usize;
    let at = (row * g.hq as usize + head) * g.d as usize;
    let mut wave = GqaWave {
        g,
        kvh,
        threads: group * GQA_THREADS as usize,
        st: Online::start(&g, at),
    };
    each_tile(&Selected::of(&a.sel, row), &mut wave);
    wave.st.finish(&g, at);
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
