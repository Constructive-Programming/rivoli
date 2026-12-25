//! The launcher of the attend over one latent cache that is both K and V.

use crate::hip::{ensure_hip_status, launchers};
use crate::launch::{Rows, rivoli_latent_selected_attend};
use anyhow::Result;
use std::ffi::c_void;

/// What [`launch_latent_selected_attend`] takes.
pub use rivoli_abi::kernarg::{LatentSelected, SelectedBlocks};

launchers! {
    /// Absorbed queries over the token list of each row's selected blocks:
    /// `out[r][head] = softmax(scale * q[r][head] . L) . L` in f32, unrounded. `h` is a multiple of
    /// 16 and `d` is 512, or the launch is refused.
    ///
    /// Row `r` is at position `sel.pos0 + r` and reads no later token: the first
    /// `min(block_topk, (pos0 + r + 1) / ratio)` ids of `blocks[r]`, ascending as
    /// `launch_index_topk_rows` writes them, `ratio` tokens each, then the tokens after its last
    /// complete block. The ids past that count may hold anything.
    ///
    /// # Safety
    /// `a.q`/`a.out` are `rows · h · d` f32 that do not alias, `a.latents` is `(pos0 + rows) · d`
    /// bf16 at a 4-byte aligned address, and `a.sel.blocks` is `rows · block_topk` u32, whose used
    /// ids name complete blocks of their row. All live until `stream` completes; `stream` is live,
    /// or null for the default.
    launch_latent_selected_attend => rivoli_latent_selected_attend(Rows(rows as i32), a, stream), "latent_selected_attend" (
        a: LatentSelected,
        rows: usize,
        stream: *mut c_void,
    );
}
