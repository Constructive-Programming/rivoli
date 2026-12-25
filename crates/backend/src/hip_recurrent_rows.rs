//! Launchers that carry a recurrent layer's state over several token rows in one launch. Host halves:
//! `launch/recurrent.rs`; kernels: `crates/kernels/src/recurrent.rs`. Each takes its kernel's
//! argument block, whose named fields keep the many same-typed operands apart.

use crate::hip::{ensure_hip_status, launchers};
use crate::launch::{rivoli_gated_delta_recurrent_rows_f32, rivoli_short_conv_silu_rows_f32};
use anyhow::Result;
pub use rivoli_abi::kernarg::{DeltaInputs, GatedDelta, GatedDeltaRows, ShortConv, ShortConvRows};
use std::ffi::c_void;

launchers! {
    /// `tile.rows` consecutive [`launch_short_conv_silu_f32`](crate::hip::launch_short_conv_silu_f32)
    /// calls in one launch, bit for bit: `win` ends as the last of them leaves it.
    ///
    /// # Safety
    /// `tile`'s buffers have the shapes [`ShortConvRows`] gives; `win` and `out` alias nothing. All
    /// live until `stream` completes; `stream` is live, or null for the default.
    launch_short_conv_silu_rows_f32 => rivoli_short_conv_silu_rows_f32(tile, stream), "short_conv_silu_rows_f32" (
        tile: ShortConvRows,
        stream: *mut c_void,
    );

    /// `tile.rows` consecutive
    /// [`launch_gated_delta_recurrent_f32`](crate::hip::launch_gated_delta_recurrent_f32) calls in
    /// one launch, bit for bit; the inputs are as raw as that launcher's. `head_dim` above 128 is
    /// refused (1002): a block keeps its columns of the state in LDS.
    ///
    /// # Safety
    /// `tile`'s buffers have the shapes [`GatedDeltaRows`] gives; `state` and `out` alias nothing.
    /// All live until `stream` completes; `stream` is live, or null for the default.
    launch_gated_delta_recurrent_rows_f32 => rivoli_gated_delta_recurrent_rows_f32(tile, stream), "gated_delta_recurrent_rows_f32" (
        tile: GatedDeltaRows,
        stream: *mut c_void,
    );
}
