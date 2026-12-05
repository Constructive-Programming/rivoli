//! The host halves of DFlash2's two kernels: the grouped dynamic causal convolution and the
//! per-row top-16. No C twin — the `ORACLE_VALIDATED` route
//! (`crates/engine/tests/kernel_dflash2.rs`).
//!
//! The guards are the kernel's own contracts, not a copy of a C launcher's: every extent
//! positive, the group map exact, and the top-16's `vocab >= 16`. Codes follow the house
//! convention — 1001 for geometry, because a launch that would read past a buffer must refuse
//! before it enqueues.

#![cfg(feature = "rocm")]

use super::{Checked, any_nonpositive, elementwise, run};
use crate::module::{Geometry, Kernel, LdsBytes};
use rivoli_abi::geom::{TOPK16, TOPK16_BLOCK, TOPK16_LDS_BYTES};
use rivoli_abi::kernarg::{GroupedDynConv, RowTopK16};
use std::ffi::c_void;

static GROUPED_DYN_CONV_F32: Kernel<GroupedDynConv> = Kernel::new(c"grouped_dyn_conv_f32");
static ROW_TOPK16_F32: Kernel<RowTopK16> = Kernel::new(c"row_topk16_f32");

/// The conv's geometry: `length · hidden_size` elements, one thread each.
///
/// `stage` is 0 or 1 and is checked separately from the positive extents — zero is a
/// legitimate stage, so folding it into [`any_nonpositive`] would refuse the prepare half.
/// `groups · group_size == hidden_size` is the exact channel map the kernel divides by; a
/// partial group would read the wrong dynamic entry and stay fluent.
fn conv_checked(a: &GroupedDynConv) -> Checked {
    if any_nonpositive(&[a.length, a.hidden_size, a.groups, a.group_size, a.taps]) {
        return Err(1001);
    }
    if !(0..2).contains(&a.stage) || a.taps > 2 {
        return Err(1001);
    }
    let want = a.groups.checked_mul(a.group_size);
    if want != Some(a.hidden_size) || a.dyn_row_stride < 2 * a.taps * a.groups {
        return Err(1001);
    }
    let n = i64::from(a.length) * i64::from(a.hidden_size);
    if n > i64::from(i32::MAX) {
        return Err(1001);
    }
    elementwise(n)
}

/// The top-16's geometry: one [`TOPK16_BLOCK`]-thread block per row, with the merge's LDS.
fn topk_checked(a: &RowTopK16) -> Checked {
    if any_nonpositive(&[a.rows, a.vocab]) || a.vocab < TOPK16 as i32 {
        return Err(1001);
    }
    Ok(Geometry {
        blocks: a.rows as u32,
        threads: TOPK16_BLOCK,
        lds: LdsBytes(TOPK16_LDS_BYTES),
    })
}

/// # Safety
/// The `launch_grouped_dyn_conv_f32` contract: `hidden` and `out` are `length·hidden_size` f32
/// (may alias), `dyn_kernel` is `length · dyn_row_stride` f32, and `base` is `taps·hidden_size`
/// f32 for the requested stage.
pub(crate) unsafe fn rivoli_grouped_dyn_conv_f32(a: GroupedDynConv, stream: *mut c_void) -> i32 {
    unsafe { run(&GROUPED_DYN_CONV_F32, conv_checked(&a), stream, &a) }
}

/// # Safety
/// The `launch_row_topk16_f32` contract: `logits` is `rows·vocab` f32, `values` is
/// `rows·16` f32 and `indices` `rows·16` i32, none of the outputs aliasing the input.
pub(crate) unsafe fn rivoli_row_topk16_f32(a: RowTopK16, stream: *mut c_void) -> i32 {
    unsafe { run(&ROW_TOPK16_F32, topk_checked(&a), stream, &a) }
}
