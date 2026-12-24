//! The row-wise prefill helpers' launchers: the safe `launch_*` wrappers the engine calls,
//! wrapping the unsafe `rivoli_*` host halves in the private `host` module.
//!
//! The guards mirror the single-row launchers they batch: `rows > 0` and every extent positive
//! (1001), `eps` positive finite (1002, the centered norm's), the gated residual's
//! `n_r <= 64` width cap (1003), and a product that still indexes in `i32` (1001). What cannot
//! be mirrored is a per-row value on the DEVICE — `vaxpy_rows`' `alpha` array — so its
//! finiteness is the caller's contract, stated at the row. The indexed pair family
//! (`moe_gather_rows`/`moe_scatter_rows`) shares one guard for the same reason: `n`, `hidden`
//! and `top_k` positive and `n · hidden` inside `i32` (1001), one block per pair.
//!
//! The geometry ties are the `rivoli_abi::geom` constants the kernels themselves stride by:
//! `ROW_BLOCK` for the norm rows, `ELEMENTWISE_BLOCK` for the elementwise families,
//! `rotary_dim/2` threads for RoPE (the single-row launcher's `seg/2`, capped at HIP's 1024).

use crate::hip::{ensure_hip_status, launchers};
use anyhow::Result;
use rivoli_abi::prefill_ops::{
    GatedResidualRows, IndexedRows, RmsNormCenteredRows, RopeSplitHalfRows, SplitQGateRows,
    TopkRows,
};
use std::ffi::c_void;

/// The indexed pair family's launcher arguments before the ABI's `i32` narrowing: the three
/// buffers and the three extents travel together because `moe_gather_rows` and
/// `moe_scatter_rows` keep one shape (`n`, `hidden` and `top_k` positive, `n · hidden` inside
/// `i32`), so the narrowing happens once here rather than in each `launchers!` row.
struct IndexedArgs {
    src: *const f32,
    dst: *mut f32,
    pairs: *const u32,
    n: usize,
    hidden: usize,
    top_k: usize,
}

impl From<IndexedArgs> for IndexedRows {
    fn from(a: IndexedArgs) -> Self {
        IndexedRows {
            src: a.src,
            dst: a.dst,
            pairs: a.pairs,
            n: a.n as i32,
            hidden: a.hidden as i32,
            top_k: a.top_k as i32,
        }
    }
}

mod host {
    //! The unsafe host halves. They live here rather than in `launch/` because this family's
    //! four-file integration is the parent's, and the `launchers!` rows below need the symbols
    //! in scope; the module keeps the file's public surface to the safe wrappers.

    use crate::module::{Geometry, Kernel, LdsBytes};
    use rivoli_abi::geom::{ELEMENTWISE_BLOCK, GATED_RESIDUAL_MAX_NR, ROW_BLOCK, ROW_LDS_BYTES};
    use rivoli_abi::prefill_ops::{
        GatedResidualRows, IndexedRows, RmsNormCenteredRows, RopeSplitHalfRows, SplitQGateRows,
        TopkRows, VaxpyRows,
    };
    use std::ffi::c_void;

    static RMSNORM_CENTERED_ROWS_F32: Kernel<RmsNormCenteredRows> =
        Kernel::new(c"rmsnorm_centered_rows_f32");
    static ROPE_SPLIT_HALF_ROWS: Kernel<RopeSplitHalfRows> = Kernel::new(c"rope_split_half_rows");
    static GATED_RESIDUAL_COLLAPSE_ROWS_F32: Kernel<GatedResidualRows> =
        Kernel::new(c"gated_residual_collapse_rows_f32");
    static VAXPY_ROWS: Kernel<VaxpyRows> = Kernel::new(c"vaxpy_rows");
    static TOPK_ROWS_I32: Kernel<TopkRows> = Kernel::new(c"topk_rows_i32");
    static SPLIT_Q_GATE_ROWS: Kernel<SplitQGateRows> = Kernel::new(c"split_q_gate_rows");
    pub(crate) static MOE_GATHER_ROWS: Kernel<IndexedRows> = Kernel::new(c"moe_gather_rows");
    pub(crate) static MOE_SCATTER_ROWS: Kernel<IndexedRows> = Kernel::new(c"moe_scatter_rows");

    /// A 1-D grid at the launcher's fixed block size.
    fn rows_geom(blocks: i32, threads: u32, lds: u32) -> Geometry {
        let blocks = blocks as u32;
        Geometry {
            blocks,
            threads,
            lds: LdsBytes(lds),
        }
    }

    fn extents_positive(vals: &[i32]) -> bool {
        vals.iter().all(|&v| v > 0)
    }

    fn positive_finite(x: f32) -> bool {
        x > 0.0 && x < f32::INFINITY
    }

    /// The row-offset products are `usize` in the kernel but the C-era launchers narrowed their
    /// extents to `i32`; a product past `i32::MAX` would make the kernel's `row · width`
    /// arithmetic disagree with the guard, so it is refused here.
    fn product_fits_i32(vals: &[i32]) -> bool {
        vals.iter()
            .try_fold(1i64, |p, &v| p.checked_mul(i64::from(v)))
            .is_some_and(|p| p <= i64::from(i32::MAX))
    }

    /// The elementwise families' shared guard: every extent positive, the row product inside
    /// `i32`, then one block per row of `ELEMENTWISE_BLOCK`.
    fn elementwise_rows_checked(
        rows: i32,
        extents: &[i32],
        product: &[i32],
    ) -> Result<Geometry, i32> {
        if !extents_positive(extents) || !product_fits_i32(product) {
            Err(1001)
        } else {
            Ok(rows_geom(rows, ELEMENTWISE_BLOCK, 0))
        }
    }

    /// The indexed pair families' shared guard: `n`, `hidden` and `top_k` positive and the
    /// contiguous side's `n · hidden` inside `i32`; one block per selected pair. `top_k` is
    /// unused by gather, but both launchers carry it so the pair keeps one shape.
    fn indexed_checked(a: &IndexedRows) -> Result<Geometry, i32> {
        elementwise_rows_checked(a.n, &[a.n, a.hidden, a.top_k], &[a.n, a.hidden])
    }

    /// The top-k launcher's extents: the score row and the output row must both index in
    /// `i32`. Early returns keep the guard itself free of a compound conditional.
    fn topk_rows_ready(a: &TopkRows) -> bool {
        if !extents_positive(&[a.rows, a.n]) {
            return false;
        }
        if !product_fits_i32(&[a.rows, a.n]) {
            return false;
        }
        product_fits_i32(&[a.rows, a.k])
    }

    unsafe fn run<A: Copy>(
        k: &Kernel<A>,
        checked: Result<Geometry, i32>,
        stream: *mut c_void,
        args: &A,
    ) -> i32 {
        checked.map_or_else(|code| code, |geom| unsafe { k.launch(geom, stream, args) })
    }

    /// # Safety
    /// `a`'s pointers satisfy [`RmsNormCenteredRows`]'s contract; `stream` is live or null.
    pub(crate) unsafe fn rivoli_rmsnorm_centered_rows_f32(
        a: RmsNormCenteredRows,
        stream: *mut c_void,
    ) -> i32 {
        let checked = if !extents_positive(&[a.rows, a.n]) || !product_fits_i32(&[a.rows, a.n]) {
            Err(1001)
        } else if !positive_finite(a.eps) {
            Err(1002)
        } else {
            Ok(rows_geom(a.rows, ROW_BLOCK, ROW_LDS_BYTES))
        };
        unsafe { run(&RMSNORM_CENTERED_ROWS_F32, checked, stream, &a) }
    }

    /// # Safety
    /// `a`'s pointer satisfies [`RopeSplitHalfRows`]'s contract; `stream` is live or null.
    pub(crate) unsafe fn rivoli_rope_split_half_rows(
        a: RopeSplitHalfRows,
        stream: *mut c_void,
    ) -> i32 {
        let half = a.rotary_dim / 2;
        let launchable = extents_positive(&[a.rows, a.row_len, a.rotary_dim])
            && a.rotary_dim % 2 == 0
            && half <= 1024
            && a.row_len >= a.rotary_dim
            && a.pos0 >= 0
            && i64::from(a.pos0) + i64::from(a.rows) <= i64::from(i32::MAX)
            && product_fits_i32(&[a.rows, a.row_len]);
        let checked = if launchable {
            Ok(rows_geom(a.rows, half as u32, 0))
        } else {
            Err(1001)
        };
        unsafe { run(&ROPE_SPLIT_HALF_ROWS, checked, stream, &a) }
    }

    /// # Safety
    /// `a`'s pointers satisfy [`GatedResidualRows`]'s contract; `stream` is live or null.
    pub(crate) unsafe fn rivoli_gated_residual_collapse_rows_f32(
        a: GatedResidualRows,
        stream: *mut c_void,
    ) -> i32 {
        // The single-row launcher's order: both extents (1001) before the width cap (1003).
        let checked = if !extents_positive(&[a.rows, a.n_r, a.dim]) || a.inject_stride < 0 {
            Err(1001)
        } else if a.n_r > GATED_RESIDUAL_MAX_NR as i32 {
            Err(1003)
        } else if !product_fits_i32(&[a.rows, a.n_r, a.dim]) {
            Err(1001)
        } else {
            Ok(rows_geom(a.rows, ELEMENTWISE_BLOCK, 0))
        };
        unsafe { run(&GATED_RESIDUAL_COLLAPSE_ROWS_F32, checked, stream, &a) }
    }

    /// # Safety
    /// `a`'s pointers satisfy [`VaxpyRows`]'s contract; `stream` is live or null.
    pub(crate) unsafe fn rivoli_vaxpy_rows(a: VaxpyRows, stream: *mut c_void) -> i32 {
        let checked = elementwise_rows_checked(a.rows, &[a.rows, a.n], &[a.rows, a.n]);
        unsafe { run(&VAXPY_ROWS, checked, stream, &a) }
    }

    /// # Safety
    /// `a`'s pointers satisfy [`TopkRows`]'s contract; `stream` is live or null.
    pub(crate) unsafe fn rivoli_topk_rows_i32(a: TopkRows, stream: *mut c_void) -> i32 {
        if !topk_rows_ready(&a) {
            return 1001;
        }
        // `topk_into` clamps `k` to `scores.len()`; the `launchers!` row has already done the
        // same clamp, so a zero `k` is the only empty case and it writes nothing.
        if a.k <= 0 {
            return 0;
        }
        let checked = Ok(rows_geom(a.rows, ELEMENTWISE_BLOCK, 0));
        unsafe { run(&TOPK_ROWS_I32, checked, stream, &a) }
    }

    /// # Safety
    /// `a`'s pointers satisfy [`SplitQGateRows`]'s contract; `stream` is live or null.
    pub(crate) unsafe fn rivoli_split_q_gate_rows(a: SplitQGateRows, stream: *mut c_void) -> i32 {
        let checked = elementwise_rows_checked(
            a.rows,
            &[a.rows, a.n_heads, a.head_dim],
            &[a.rows, 2, a.n_heads, a.head_dim],
        );
        unsafe { run(&SPLIT_Q_GATE_ROWS, checked, stream, &a) }
    }

    pub(crate) unsafe fn rivoli_moe_gather_rows(a: IndexedRows, stream: *mut c_void) -> i32 {
        unsafe { rivoli_moe_indexed_rows(a, stream, &MOE_GATHER_ROWS) }
    }
    pub(crate) unsafe fn rivoli_moe_scatter_rows(a: IndexedRows, stream: *mut c_void) -> i32 {
        unsafe { rivoli_moe_indexed_rows(a, stream, &MOE_SCATTER_ROWS) }
    }

    pub(crate) unsafe fn rivoli_moe_indexed_rows(
        a: IndexedRows,
        stream: *mut c_void,
        kernel: &Kernel<IndexedRows>,
    ) -> i32 {
        let checked = indexed_checked(&a);
        unsafe { run(kernel, checked, stream, &a) }
    }
}

use host::*;

launchers! {
    /// One block per row of `n`: the batched `rmsnorm_centered_single`.
    ///
    /// `x`, `w` and `y` are `rows · n` f32, row `r` at `r · n`; `y` may alias `x`. `rows`/`n`
    /// positive (1001), `eps` positive finite (1002).
    ///
    /// # Safety
    /// Device pointers (`x`, `w`, `y` each `rows · n` f32) live until the next
    /// [`crate::hip::device_sync`]; `stream` is null or a live stream ordering every producer.
    launch_rmsnorm_centered_rows_f32 => rivoli_rmsnorm_centered_rows_f32(
        RmsNormCenteredRows { x, w, y, rows: rows as i32, n: n as i32, eps }, stream),
    "rmsnorm_centered_rows_f32" (
        x: *const f32,
        w: *const f32,
        rows: usize,
        n: usize,
        eps: f32,
        y: *mut f32,
        stream: *mut c_void,
    );

    /// One block per row, `rotary_dim/2` threads: the batched partial split-half RoPE.
    ///
    /// Row `r` starts at `r · row_len` and rotates to `pos0 + r`; only `[0, rotary_dim)` is
    /// written. `rows`, `row_len`, `rotary_dim` positive, `rotary_dim` even and at most 2048,
    /// `row_len >= rotary_dim`, `pos0 >= 0`, `pos0 + rows` in `i32` (1001).
    ///
    /// # Safety
    /// `base` is `rows · row_len` f32 live until the next [`crate::hip::device_sync`]; `stream`
    /// is null or a live stream ordering every producer.
    launch_rope_split_half_rows => rivoli_rope_split_half_rows(
        RopeSplitHalfRows { base, theta, rows: rows as i32, row_len: row_len as i32,
            rotary_dim: rotary_dim as i32, pos0: pos0 as i32 }, stream),
    "rope_split_half_rows" (
        base: *mut f32,
        rows: usize,
        row_len: usize,
        rotary_dim: usize,
        pos0: usize,
        theta: f64,
        stream: *mut c_void,
    );

    /// One block per row: the batched `gated_residual_collapse_f32`.
    ///
    /// Row `r` owns `rhat`/`mix` at `r · n_r · dim`, `inject` at `r · inject_stride` (0: every row
    /// reads the same scales' inputs), `x` at `r · dim`
    /// and `scale` at `r · n_r`. `rows`/`n_r`/`dim` positive (1001), `n_r <= 64` (1003), and
    /// no parameter may alias another.
    ///
    /// # Safety
    /// The five device pointers hold the extents the doc names and live until the next
    /// [`crate::hip::device_sync`]; `stream` is null or a live stream ordering every producer.
    launch_gated_residual_collapse_rows_f32 => rivoli_gated_residual_collapse_rows_f32(
        GatedResidualRows { rhat, mix, inject, x, scale, rows: rows as i32, n_r: n_r as i32,
            dim: dim as i32, inject_stride: inject_stride as i32 }, stream),
    "gated_residual_collapse_rows_f32" (
        rhat: *const f32,
        mix: *const f32,
        inject: *const f32,
        inject_stride: usize,
        rows: usize,
        n_r: usize,
        dim: usize,
        x: *mut f32,
        scale: *mut f32,
        stream: *mut c_void,
    );

    /// One block per row: `x[row] += alpha[row] · y[row]` over `n`, the sequential
    /// `launch_vaxpy` loop batched. `rows`/`n` positive (1001).
    ///
    /// `alpha` is a DEVICE array, so this launcher cannot inspect it; a caller that would have
    /// been refused by `launch_vaxpy`'s 1006 finite-alpha guard must validate before uploading.
    ///
    /// # Safety
    /// `x`/`y` are `rows · n` f32, `alpha` is `rows` f32; all live until the next
    /// [`crate::hip::device_sync`]. `stream` is null or a live stream ordering every producer.
    launch_vaxpy_rows => rivoli_vaxpy_rows(
        rivoli_abi::prefill_ops::VaxpyRows { x, y, alpha, rows: rows as i32, n: n as i32 },
        stream),
    "vaxpy_rows" (
        x: *mut f32,
        y: *const f32,
        alpha: *const f32,
        rows: usize,
        n: usize,
        stream: *mut c_void,
    );

    /// One block per row: `k` top indices per row, value-descending with index-ascending
    /// tiebreak, matching `rivoli_core::routing::topk_into`. `k` is clamped to `n` here, as
    /// `topk_into` clamps it. `rows`/`n` positive (1001).
    ///
    /// # Safety
    /// `scores` is `rows · n` f32, `out` is `rows · k` i32; both live until the next
    /// [`crate::hip::device_sync`]. `stream` is null or a live stream ordering every producer.
    launch_topk_rows_i32 => rivoli_topk_rows_i32(
        TopkRows { scores, out, rows: rows as i32, n: n as i32, k: k.min(n) as i32 }, stream),
    "topk_rows_i32" (
        scores: *const f32,
        out: *mut i32,
        rows: usize,
        n: usize,
        k: usize,
        stream: *mut c_void,
    );

    /// One block per row: Qwen's per-head `[q | gate]` split, matching
    /// `QsaGeom::split_q_and_gate_per_head`. `rows`/`n_heads`/`head_dim` positive (1001).
    ///
    /// # Safety
    /// `q_proj` is `rows · 2 · n_heads · head_dim` f32, `q`/`gate` are
    /// `rows · n_heads · head_dim` f32; all live until the next [`crate::hip::device_sync`].
    /// `stream` is null or a live stream ordering every producer.
    launch_split_q_gate_rows => rivoli_split_q_gate_rows(
        SplitQGateRows { q_proj, q, gate, rows: rows as i32, n_heads: n_heads as i32,
            head_dim: head_dim as i32 }, stream),
    "split_q_gate_rows" (
        q_proj: *const f32,
        q: *mut f32,
        gate: *mut f32,
        rows: usize,
        n_heads: usize,
        head_dim: usize,
        stream: *mut c_void,
    );

    /// One block per selected pair: `dst[i · hidden + j] = src[pairs[2i] · hidden + j]`.
    ///
    /// `pairs` is `n` interleaved `(row, rank)` u32 pairs. `n`/`hidden`/`top_k` positive and
    /// `n · hidden` inside `i32` (1001); `top_k` is unused here but keeps this launcher and
    /// [`launch_moe_scatter_rows`] one shape. The pair list is DEVICE data, so `row` is not
    /// range-checked — the caller's routing table is the contract.
    ///
    /// # Safety
    /// `src` is the token table, `dst` is `n · hidden` f32, `pairs` is `2 · n` u32; all live
    /// until the next [`crate::hip::device_sync`]. `stream` is null or a live stream ordering
    /// every producer.
    launch_moe_gather_rows => rivoli_moe_gather_rows(
        IndexedArgs { src, dst, pairs, n, hidden, top_k }.into(), stream),
    "moe_gather_rows" (src: *const f32, dst: *mut f32, pairs: *const u32, n: usize, hidden: usize, top_k: usize, stream: *mut c_void,);

    /// One block per selected pair: `dst[(row · top_k + rank) · hidden + j] = src[i · hidden + j]`.
    ///
    /// `pairs` is `n` interleaved `(row, rank)` u32 pairs; `top_k` is the group row's slot
    /// count. `n`/`hidden`/`top_k` positive and `n · hidden` inside `i32` (1001). The pair list
    /// is DEVICE data, so neither `row` nor `rank` is range-checked — a pair naming a slot
    /// outside `dst` is out-of-bounds, and the caller's routing table is the contract.
    ///
    /// # Safety
    /// `src` is `n · hidden` f32, `dst` is the group row table the pairs index, `pairs` is
    /// `2 · n` u32; all live until the next [`crate::hip::device_sync`]. `stream` is null or a
    /// live stream ordering every producer.
    launch_moe_scatter_rows => rivoli_moe_scatter_rows(
        IndexedArgs { src, dst, pairs, n, hidden, top_k }.into(), stream),
    "moe_scatter_rows" (src: *const f32, dst: *mut f32, pairs: *const u32, n: usize, hidden: usize, top_k: usize, stream: *mut c_void,);
}
