//! Grouped-query attention, one wave per (query row, Q head): `gqa_attend` (causal, with an
//! optional sliding-window ring) and `gqa_block_attend` (the DFlash drafter's bidirectional
//! block). The C spells the two bodies twice and they differ only in the row window and the
//! slot a position reads; here they are one body over a [`Window`]. Contraction is off in the
//! C, so nothing here is fused.

use super::{Running, wave_total};
use crate::gpu::{bid, bid_y, lds, tid};
use crate::prelude::llvm::maxnum;
use crate::prelude::reduce::sync_threads;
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
    let i = tid() as i32 + c as i32 * GQA_THREADS as i32;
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
/// serves both. `slot` maps a logical position to a cache row.
#[inline(always)]
unsafe fn stage_with(
    g: &Gqa,
    tile: Tile,
    (j0, cnt): (i32, i32),
    mut slot: impl FnMut(i32) -> usize,
) {
    let d = g.d;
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

#[inline(always)]
unsafe fn stage(g: &Gqa, win: Window, tile: Tile, span: (i32, i32)) {
    stage_with(g, tile, span, |j| {
        if win.ring_cap != 0 {
            unchecked_rem(j, win.ring_cap) as usize
        } else {
            j as usize
        }
    });
}

/// One query row's lane-owned query columns and online-softmax state, all in registers.
struct Online {
    q: [f32; ACC],
    r: Running<ACC>,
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

/// The shared body: stage `GQA_TILE` K/V rows at a time, fold each into the online softmax,
/// write `acc / l` — unguarded, so a query that attended nothing poisons its row (the C's
/// argument). `stage_row` supplies the cache mapping for this row.
#[inline(always)]
unsafe fn attend_with(
    g: Gqa,
    row: usize,
    total: i32,
    mut stage_row: impl FnMut(&Gqa, Tile, i32, i32),
) {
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
    let mut st = Online {
        q: [0.0; ACC],
        r: Running::START,
    };
    each_column(d, |c, i| st.q[c] = *g.q.add(at + i));
    let mut j0 = 0;
    while j0 < total {
        let cnt = TILE.min(total - j0);
        stage_row(&g, tile, j0, cnt);
        sync_threads();
        for tt in 0..cnt {
            fold(&g, tile, tt, &mut st);
        }
        sync_threads(); // the tile is consumed before the next load overwrites it
        j0 += TILE;
    }
    let inv = 1.0 / st.r.l;
    each_column(d, |c, i| *g.out.add(at + i) = st.r.acc[c] * inv);
}

#[inline(always)]
unsafe fn attend(g: Gqa, row: usize, win: Window) {
    let total = win.hi - win.lo + 1;
    attend_with(g, row, total, |g, tile, j0, cnt| {
        stage(g, win, tile, (j0 + win.lo, cnt));
    });
}

/// Stage the token list encoded by a row's selected blocks. Complete blocks are expanded in
/// ascending order, then the causally visible unscored tail follows, exactly `expand_blocks`.
#[inline(always)]
unsafe fn stage_selected(a: &GqaSelected, row: usize, tile: Tile, span: (i32, i32)) {
    let visible = a.pos0 + row as i32 + 1;
    let complete = visible / a.ratio;
    let selected = complete.min(a.block_topk);
    let block_tokens = selected * a.ratio;
    stage_with(&a.gqa, tile, span, |ordinal| {
        if ordinal < block_tokens {
            let block = *a.blocks.add(row * a.block_topk as usize + ordinal as usize / a.ratio as usize);
            (block as i32 * a.ratio + ordinal % a.ratio) as usize
        } else {
            (complete * a.ratio + ordinal - block_tokens) as usize
        }
    });
}

/// One wave per (row, head), with no gathered K/V copy: the selected-token order is the same
/// contiguous order the old gather followed, so `fold` and its online-softmax bits are unchanged.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn gqa_selected_attend(a: GqaSelected) {
    let row = bid_y() as usize;
    let visible = a.pos0 + row as i32 + 1;
    let complete = visible / a.ratio;
    let selected = complete.min(a.block_topk);
    let total = visible - (complete - selected) * a.ratio;
    attend_with(a.gqa, row, total, |_g, tile, j0, cnt| {
        stage_selected(&a, row, tile, (j0, cnt));
    });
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
