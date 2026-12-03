//! The row-batched prefill kernels' argument blocks.
//!
//! `moe_combine_rows` runs the decode path's rank fold over a prefill's `rows` tokens in ONE
//! launch instead of `top_k` `launch_vaxpy` calls per token. The block is shaped so the kernel
//! keeps the shipped computation element for element — the row count is a runtime argument,
//! never a new numeric algorithm — and the differential gate
//! (`crates/engine/tests/kernel_qwen_prefill_gemm.rs`) holds every output element bit-identical
//! to the sequential `vaxpy` calls it batches.
//!
//! The two GEMM rows take the shipped `kernarg::GemmBf16` / `kernarg::GemvFp8Bf16` blocks
//! themselves (`m` is the row count, `groups` is fixed at 1): a second struct with the same
//! field list would be the same wall written twice, and the shipped one is already the single
//! definition the device and the host agree on. Only the MoE fold, which has no single-row
//! kernarg twin, needs a block here.
//!
//! The layout is `repr(C)` because the device and the host compile this one definition; the
//! size assert below catches a field added, removed or re-widened on one side, which a runtime
//! guard cannot see.

/// `moe_combine_rows` — the per-token rank fold that decode runs as `top_k` sequential
/// `vaxpy` launches.
///
/// `sub` is `rows · hidden` f32 (the token's shared-expert output), `acc` is
/// `rows · top_k · hidden` f32 (rank `rank` of token `r` at `(r · top_k + rank) · hidden`),
/// `weights` is `rows · top_k` f32, `out` is `rows · hidden` f32. Each token folds its own
/// ranks in rank order into its own `sub`; no element is shared between tokens.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MoeCombineRows {
    pub sub: *const f32,
    pub acc: *const f32,
    pub weights: *const f32,
    pub out: *mut f32,
    pub rows: i32,
    pub hidden: i32,
    pub top_k: i32,
}
const _: () = assert!(size_of::<MoeCombineRows>() == 48);
