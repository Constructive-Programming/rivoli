//! The row-wise helper kernels layer-major chunked prefill needs: one launch over a batch of
//! rows instead of one launch per row.
//!
//! Every struct here is the BATCHED twin of an existing single-row operation, and the contract
//! that makes the twins comparable is arithmetic rather than shape: row `r`'s body is the
//! existing body with its pointers advanced by `r · width`, the same `exp`/`fma`/`pow` calls,
//! and the same association. The differential suites in
//! `crates/engine/tests/kernel_qwen_prefill_ops.rs` score that claim bitwise against the
//! existing single-row launchers (or the named host function for the pure data movements).
//!
//! Field order is chosen for packing — pointers first — because these structs no longer have a
//! C twin to mirror. The size assert after each one compiles on BOTH targets, so a target whose
//! ABI laid one out differently fails the build rather than reaching a kernel with shifted
//! offsets.

/// `rmsnorm_centered_rows_f32` — `rows` rows of `n`, each the existing
/// `rmsnorm_centered_single`: `y = x · rsqrt(mean(x²) + eps) · (1 + w)`.
///
/// `x`, `w` and `y` are `rows · n` f32 and row `r` reads/writes `r · n`. `w` is per row, not
/// shared: the existing `GroupNorm::run` loop hands each branch its own `w + b · dim` slice, so
/// the batched kernel reproduces that call exactly. `y` may alias `x` (the block reduction
/// barriers every read before any write). `eps` is refused unless positive and finite.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RmsNormCenteredRows {
    pub x: *const f32,
    pub w: *const f32,
    pub y: *mut f32,
    pub rows: i32,
    pub n: i32,
    pub eps: f32,
}
const _: () = assert!(size_of::<RmsNormCenteredRows>() == 40);

/// `rope_split_half_rows` — `rows` segments of `row_len`, each rotated at its own position
/// `pos0 + row` over the FIRST `rotary_dim` elements only.
///
/// `base` is `rows · row_len` f32. Row `r` starts at `r · row_len`; the pair is
/// `(j, j + rotary_dim/2)` and the tail `[rotary_dim, row_len)` is never written, which is the
/// partial-RoPE contract Qwen's 64-of-256 rotary needs. `row_len >= rotary_dim`, `rotary_dim`
/// even and `rotary_dim/2 <= 1024` (HIP's block ceiling).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RopeSplitHalfRows {
    pub base: *mut f32,
    pub theta: f64,
    pub rows: i32,
    pub row_len: i32,
    pub rotary_dim: i32,
    pub pos0: i32,
}
const _: () = assert!(size_of::<RopeSplitHalfRows>() == 32);

/// `gated_residual_collapse_rows_f32` — `rows` rows of the existing
/// `gated_residual_collapse_f32`.
///
/// Row `r` owns `rhat`/`mix` at `r · n_r · dim`, `inject` at `r · inject_stride`, `x` at `r · dim` and
/// `scale` at `r · n_r`. The per-row body is the single-row body: accumulate `i = 0..n_r`
/// ASCENDING, `x[j] = acc / n_r` (division, not `(1/n_r) · acc` — the single-row kernel
/// divides), and `scale[i] = 2 / (1 + exp(-inject[i] / n_r))`. `n_r <= 64`, the single-row
/// launcher's width cap.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GatedResidualRows {
    pub mix: *const f32,
    pub rhat: *const f32,
    pub inject: *const f32,
    pub x: *mut f32,
    pub scale: *mut f32,
    pub rows: i32,
    pub n_r: i32,
    pub dim: i32,
    pub inject_stride: i32,
}
const _: () = assert!(size_of::<GatedResidualRows>() == 56);

/// `vaxpy_rows` — `rows` rows of `x[i] += alpha[row] · y[i]` over `n`.
///
/// `x` and `y` are `rows · n` f32, `alpha` is `rows` f32. This is the sequential
/// `launch_vaxpy` loop batched: each row's update is the same one-multiply-add, so the result
/// is bit-identical to `rows` single-row launches. `alpha` is a DEVICE pointer, so the
/// launcher cannot inspect its finiteness; a caller that would have been refused by
/// `launch_vaxpy`'s 1006 guard must validate on the host before uploading.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VaxpyRows {
    pub x: *mut f32,
    pub y: *const f32,
    pub alpha: *const f32,
    pub rows: i32,
    pub n: i32,
}
const _: () = assert!(size_of::<VaxpyRows>() == 32);

/// `topk_rows_i32` — `rows` rows of `n` scores, each producing `k` indices.
///
/// `out` is `rows · k` i32, row `r` at `r · k`. The order is
/// `rivoli_core::routing::topk_into`'s: value-descending with index-ascending as the tiebreak,
/// `k` clamped to `n` by the launcher. The kernel ranks by counting the strictly better
/// indices, so the result is the same total order the host sort produces on comparable
/// (non-NaN) scores. NaN is NOT given a total order — there is no NaN-tolerance rewrite here;
/// routing scores are finite by construction.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TopkRows {
    pub scores: *const f32,
    pub out: *mut i32,
    pub n: i32,
    pub k: i32,
    pub rows: i32,
}
const _: () = assert!(size_of::<TopkRows>() == 32);

/// `split_q_gate_rows` — `rows` rows of Qwen's per-head `[q | gate]` split.
///
/// `q_proj` is `rows · 2 · n_heads · head_dim`; `q` and `gate` are
/// `rows · n_heads · head_dim`. Row `r`, head `h`, element `d` copies
/// `q_proj[r · 2H + h · 2·head_dim + d]` to `q[r · H + h · head_dim + d]` and the next
/// `head_dim` block to `gate` — the per-head layout `QsaGeom::split_q_and_gate_per_head`
/// implements, NOT a block `[all q | all gate]` split.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SplitQGateRows {
    pub q_proj: *const f32,
    pub q: *mut f32,
    pub gate: *mut f32,
    pub rows: i32,
    pub n_heads: i32,
    pub head_dim: i32,
}
const _: () = assert!(size_of::<SplitQGateRows>() == 40);

/// `moe_gather_rows` / `moe_scatter_rows` — one block per selected `(row, rank)` pair.
///
/// `pairs` is `n` interleaved u32 pairs, `(row, rank)` at `2 · i` and `2 · i + 1`. Gather is
/// the token table → contiguous selection move, `dst[i · hidden + j] = src[row · hidden + j]`;
/// scatter is its inverse into an expert group's rows,
/// `dst[(row · top_k + rank) · hidden + j] = src[i · hidden + j]`. Both are pure data
/// movement — no arithmetic and no conversion — so the differential suite scores them bitwise
/// against a host copy.
///
/// `top_k` is the group row's slot count and is read by scatter only; it is carried by BOTH
/// operations so one launcher shape serves the pair. The pair list is a DEVICE pointer, so
/// the launcher cannot range-check `row` or `rank`: the caller's routing table is the
/// contract, and a pair naming a slot outside `dst` is out-of-bounds, not a refusal.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IndexedRows {
    pub src: *const f32,
    pub dst: *mut f32,
    pub pairs: *const u32,
    pub n: i32,
    pub hidden: i32,
    pub top_k: i32,
}
const _: () = assert!(size_of::<IndexedRows>() == 40);
