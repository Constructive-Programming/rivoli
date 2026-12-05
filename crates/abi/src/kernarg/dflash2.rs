//! DFlash2's two kernels: the grouped dynamic causal convolution and the per-row top-16 over
//! the vocabulary logits.
//!
//! Both are new-model kernels with no C twin (`crates/kernels/src/dflash2.rs`), validated
//! against first-party CPU oracles in `crates/engine/tests/kernel_dflash2.rs` — the
//! `ORACLE_VALIDATED` route, not the C→Rust bit-identity harness.

/// `grouped_dyn_conv_f32` — one stage of DFlash2's `GroupedDynamicCausalConv`.
///
/// `hidden` is `[length, hidden_size]`; `dyn_kernel` is the projection's output
/// `[length, 2 stages, taps, groups]` with `dyn_row_stride = 2·taps·groups` floats between rows;
/// `base` is this stage's `[taps, hidden_size]` slice of the rank-3 `base_kernel`
/// (`base_kernel[stage]`); `out` is `[length, hidden_size]` and MAY alias `hidden` (each thread
/// reads its own two source rows before writing its one output). `stage` selects the
/// `stage·taps·groups` offset into each dynamic row.
///
/// `hidden_size % group_size == 0`, `groups = hidden_size / group_size`, and every extent
/// positive — the launcher's 1001. Field order is pointers first, then the seven scalars, so
/// the block packs to 64 bytes with no interior padding.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupedDynConv {
    pub hidden: *const f32,
    pub dyn_kernel: *const f32,
    pub base: *const f32,
    pub out: *mut f32,
    pub length: i32,
    pub hidden_size: i32,
    pub groups: i32,
    pub group_size: i32,
    pub taps: i32,
    pub stage: i32,
    pub dyn_row_stride: i32,
}
const _: () = assert!(size_of::<GroupedDynConv>() == 64);

/// `row_topk16_f32` — the greedy candidate set: the 16 largest `(value, index)` pairs per row of
/// `[rows, vocab]` f32 logits, sorted descending by value (ties: lower index first, so the
/// kernel is deterministic where `torch.topk` is not).
///
/// `values` is `[rows, 16]` f32 and `indices` `[rows, 16]` i32 — 1.9 KB for a 15-row block,
/// where the logits themselves are 12 MB. That ratio is the reason the selector runs on the
/// host: only these 240 candidates and the 256-wide hidden projection ever leave the device.
///
/// `vocab >= 16` is the launcher's guard; the reference's `torch.topk` would refuse `k > n`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RowTopK16 {
    pub logits: *const f32,
    pub values: *mut f32,
    pub indices: *mut i32,
    pub rows: i32,
    pub vocab: i32,
}
const _: () = assert!(size_of::<RowTopK16>() == 32);
