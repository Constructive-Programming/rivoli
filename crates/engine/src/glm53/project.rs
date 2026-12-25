//! The arm's bf16 projections.

use crate::resident::{Bf16Weight, bproj_rows};
use anyhow::Result;
use rivoli_backend::NULL_STREAM;
use rivoli_backend::hip::launch_bf16_scale_inplace_f32;

/// One projection over `n` rows, rounded to bf16 as the first party's bf16 linear leaves it: a
/// scale by one rounds its operand and changes nothing else.
///
/// # Safety
/// `x` holds `n` rows of `w.i_dim` live f32, `out` `n` rows of `w.o_dim` writable f32, apart.
pub(crate) unsafe fn project(x: *const u8, w: Bf16Weight, out: *mut u8, n: usize) -> Result<()> {
    // SAFETY: forwarded.
    unsafe {
        bproj_rows(x, w, out, n)?;
        launch_bf16_scale_inplace_f32(out.cast(), n * w.o_dim, 1.0, NULL_STREAM)
    }
}
