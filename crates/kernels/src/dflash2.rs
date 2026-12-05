//! DFlash2's two kernels — the grouped DYNAMIC causal convolution and the per-row top-16.
//!
//! Both are new-model kernels with no C twin: the reference is `z-lab/dflash/model.py`
//! (`_grouped_dynamic_convolve`, `CandidateSelector.select`), and the oracles are first-party
//! CPU ports in `crates/engine/tests/kernel_dflash2.rs`. They are on `kernel_coverage.rs`'s
//! `ORACLE_VALIDATED` route, not the bit-identity harness.
//!
//! Neither is a twin of an existing kernel, and the near-misses are worth naming: the conv is
//! NOT `sconv_dynamic` (that one advances a state in place over a k-tap window with a per-head
//! tap vector; this one is stateless over a whole `L ≤ 16` block, with a per-(row, tap, group)
//! learned kernel and a per-channel static base), and the top-16 is NOT `argmax` (it keeps 16
//! ranked pairs per row, not one winner, and its tie rule is the deterministic one the greedy
//! selector needs where `torch.topk` leaves ties unspecified).

use crate::gpu::{bid, elementwise, fma, lds, tid};
use crate::prelude::reduce::sync_threads;
use core::intrinsics::unchecked_div;
use rivoli_abi::geom::{TOPK16, TOPK16_BLOCK};
use rivoli_abi::kernarg::{GroupedDynConv, RowTopK16};

/// One stage of DFlash2's `GroupedDynamicCausalConv`, in one launch over the whole block.
///
/// For row `t` and channel `d` with `g = d / group_size`:
///
/// ```text
/// out[t,d] = Σ_tap ( base[tap,d] + dyn[t, stage, tap, g] ) · hidden[t - tap, d]
/// ```
///
/// summed over `tap <= t` — the reference's `F.pad(blocks[:, :-offset], (…, offset, 0))`, whose
/// padded rows are zeros. `fma` is the fused form hipcc emits for `output + kernel*values`
/// followed by `addcmul`; the oracle comparison is relative for exactly that reason.
///
/// Safe in place (`out == hidden`): thread `(t, d)` reads rows `t` and `t-1` at channel `d`
/// before writing its own output, and no other thread touches that element.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn grouped_dyn_conv_f32(a: GroupedDynConv) {
    let h = a.hidden_size as usize;
    let taps = a.taps as usize;
    let groups = a.groups as usize;
    let stage = a.stage as usize;
    let stride = a.dyn_row_stride as usize;
    let stage_base = stage * taps * groups;
    elementwise(a.length * a.hidden_size, |i| {
        let t = unchecked_div(i as i32, a.hidden_size) as usize;
        let d = i - t * h;
        let g = unchecked_div(d as i32, a.group_size) as usize;
        let mut acc = 0.0f32;
        let mut tap = 0usize;
        while tap < taps && tap <= t {
            let w = *a.base.add(tap * h + d)
                + *a.dyn_kernel.add(t * stride + stage_base + tap * groups + g);
            acc = fma(w, *a.hidden.add((t - tap) * h + d), acc);
            tap += 1;
        }
        *a.out.add(i) = acc;
    });
}

/// The candidate count, as the register-array width.
const K: usize = TOPK16 as usize;

/// One `(value, index)` candidate in a descending top-`K`.
#[derive(Clone, Copy)]
struct Cand {
    val: f32,
    idx: i32,
}

impl Cand {
    /// An empty slot: below every finite logit, and beaten by any finite candidate. The `-1`
    /// index is the padding the engine refuses, so an unfilled slot is exactly the `-inf/-1`
    /// padding the previous count-tracked form left behind.
    const EMPTY: Self = Self {
        val: f32::NEG_INFINITY,
        idx: -1,
    };

    /// Value descending, ties to the LOWER index.
    fn beats(self, other: Self) -> bool {
        self.val > other.val || (self.val == other.val && self.idx < other.idx)
    }
}

/// Insert one candidate into a descending top-`K`, dropping the smallest.
///
/// **Ties go to the LOWER index**, which is what makes this kernel deterministic where the
/// reference's `torch.topk(sorted=False)` is not: the selector walks candidates by value, and
/// two equal logits must yield the same path on every run or the parity gate's arm-to-arm
/// comparison is measuring nondeterminism rather than the drafter.
///
/// Non-finite values are skipped, and so is a candidate that loses to the tail. The softcapped
/// logits are finite by construction, so the first is a refusal to rank an exploded row rather
/// than a case the selector meets; a row with fewer than `K` finite values leaves `-inf/-1`
/// padding the engine refuses.
///
/// The slots are seeded with [`Cand::EMPTY`], so no separate count is carried: an unfilled slot
/// sorts below every finite candidate and falls off the end on its own.
#[inline(always)]
fn insert(vals: &mut [Cand; K], cand: Cand) {
    if !cand.val.is_finite() || !cand.beats(vals[K - 1]) {
        return;
    }
    let mut pos = K - 1;
    while pos > 0 && cand.beats(vals[pos - 1]) {
        vals[pos] = vals[pos - 1];
        pos -= 1;
    }
    vals[pos] = cand;
}

/// `row_topk16_f32` — the 16 largest `(value, index)` pairs per logits row, descending.
///
/// One block of [`TOPK16_BLOCK`] threads per row: each thread folds its `vocab / block` stride
/// into a register top-16, the block publishes all `block × 16` candidates into LDS, and thread
/// 0 merges them. The two-stage shape is what keeps the D2H at 1.9 KB for a 15-row block
/// instead of the 12 MB the logits would cost.
#[unsafe(no_mangle)]
pub unsafe extern "gpu-kernel" fn row_topk16_f32(a: RowTopK16) {
    let row = bid() as usize;
    let n = a.vocab as usize;
    let t = tid() as usize;
    let block = TOPK16_BLOCK as usize;
    let base = a.logits.add(row * n);

    let mut vals = [Cand::EMPTY; K];
    let mut i = t;
    while i < n {
        insert(
            &mut vals,
            Cand {
                val: *base.add(i),
                idx: i as i32,
            },
        );
        i += block;
    }

    // values occupy the first `block · K` f32, indices the next `block · K` — the layout
    // `geom::TOPK16_LDS_BYTES` sizes.
    let lds_vals = lds::<f32>();
    let lds_ids = lds_vals.add(block * K) as *mut i32;
    let mut j = 0usize;
    while j < K {
        *lds_vals.add(t * K + j) = vals[j].val;
        *lds_ids.add(t * K + j) = vals[j].idx;
        j += 1;
    }
    sync_threads();

    if t != 0 {
        return;
    }
    let mut merged = [Cand::EMPTY; K];
    let mut c = 0usize;
    while c < block * K {
        insert(
            &mut merged,
            Cand {
                val: *lds_vals.add(c),
                idx: *lds_ids.add(c),
            },
        );
        c += 1;
    }
    let mut j = 0usize;
    while j < K {
        *a.values.add(row * K + j) = merged[j].val;
        *a.indices.add(row * K + j) = merged[j].idx;
        j += 1;
    }
}
