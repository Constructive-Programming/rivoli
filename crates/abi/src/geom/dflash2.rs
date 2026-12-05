//! DFlash2's kernel geometry: the top-16 kernel's block, its LDS layout, and the candidate
//! count both sides index by.

use super::{F32, ROW_BLOCK};

/// The candidate count DFlash2's selector walks — `dflash_config.selector_top_k`, and the
/// width of [`rivoli_abi::kernarg::RowTopK16`]'s outputs. The kernel's register/LDS arrays are
/// sized at it, so a checkpoint with a different value is refused at open rather than
/// half-supported.
pub const TOPK16: u32 = 16;

/// One block per logits row: the same 256 threads the row norms use, so the LDS merge below
/// has one leaf per thread.
pub const TOPK16_BLOCK: u32 = ROW_BLOCK;

/// The merge's LDS: `TOPK16_BLOCK × TOPK16` f32 values, then the same count of i32 indices —
/// 16 KiB + 16 KiB, half of gfx1151's 64 KiB workgroup budget.
pub const TOPK16_LDS_BYTES: u32 = TOPK16_BLOCK * TOPK16 * F32 * 2;
const _: () = assert!(TOPK16_LDS_BYTES <= 65_536);
const _: () = assert!(TOPK16_BLOCK.is_power_of_two());
