//! Launchers for the Gated Residual's two prefill kernels: the direct stream write and the
//! branch-cycled centred norm.
//!
//! Guards follow the twins they replace: extents positive and every row-offset product inside
//! `i32` (1001); the write also refuses `n_r` past the collapse's 64-wide cap (1003), and the
//! norm refuses a non-positive or non-finite `eps` (1002). The write's `scale` rows are DEVICE
//! data, so their finiteness stays the caller's contract — the same one
//! [`crate::hip::launch_vaxpy_rows`] states for `alpha`.
//!
//! Grids: `rows · n_r` blocks of `ELEMENTWISE_BLOCK` for the write (one block per stream row,
//! as `vaxpy_rows`), and `rows` blocks of `ROW_BLOCK` with the `ROW_LDS_BYTES` tree for the
//! norm (the rows norm's geometry).

use crate::hip::{ensure_hip_status, launchers};
use anyhow::Result;
use rivoli_abi::prefill_gr::{GatedResidualWriteRows, RmsNormCenteredCycleRows};
use rivoli_abi::prefill_ops::RmsNormCenteredRows;
use std::ffi::c_void;

mod host {
    //! The unsafe halves behind the two safe wrappers. They sit here rather than under
    //! `launch/` so the `launchers!` rows below can name their symbols; the module boundary is
    //! what keeps this file's public surface to the `launch_*` pair.

    use crate::module::{Geometry, Kernel, LdsBytes};
    use rivoli_abi::geom::{ELEMENTWISE_BLOCK, GATED_RESIDUAL_MAX_NR, ROW_BLOCK, ROW_LDS_BYTES};
    use rivoli_abi::prefill_gr::{GatedResidualWriteRows, RmsNormCenteredCycleRows};
    use std::ffi::c_void;

    static GATED_RESIDUAL_WRITE_ROWS: Kernel<GatedResidualWriteRows> =
        Kernel::new(c"gated_residual_write_rows");
    static RMSNORM_CENTERED_CYCLE_ROWS: Kernel<RmsNormCenteredCycleRows> =
        Kernel::new(c"rmsnorm_centered_cycle_rows");

    /// The write's three extents are all at least one.
    fn write_extents_ok(a: &GatedResidualWriteRows) -> bool {
        a.rows.min(a.n_r).min(a.dim) > 0
    }

    /// The norm's three extents are all at least one.
    fn cycle_extents_ok(a: &RmsNormCenteredCycleRows) -> bool {
        a.norm.rows.min(a.norm.n).min(a.n_r) > 0
    }

    /// The write's `rows · n_r · dim` product, which its row offsets index, inside `i32` —
    /// checked, because three `i32`s multiply past `i64`'s own range otherwise.
    fn write_spans_i32(a: &GatedResidualWriteRows) -> bool {
        let product = i64::from(a.rows)
            .checked_mul(i64::from(a.n_r))
            .and_then(|p| p.checked_mul(i64::from(a.dim)));
        product.is_some_and(|p| p <= i64::from(i32::MAX))
    }

    /// # Safety
    /// `a`'s pointers satisfy [`GatedResidualWriteRows`]'s contract; `stream` is live or null.
    pub(crate) unsafe fn rivoli_gated_residual_write_rows(
        a: GatedResidualWriteRows,
        stream: *mut c_void,
    ) -> i32 {
        // The collapse launcher's order: the extents (1001) before the width cap (1003).
        if !write_extents_ok(&a) {
            return 1001;
        }
        if a.n_r > GATED_RESIDUAL_MAX_NR as i32 {
            return 1003;
        }
        if !write_spans_i32(&a) {
            return 1001;
        }
        let geom = Geometry {
            blocks: (a.rows * a.n_r) as u32,
            threads: ELEMENTWISE_BLOCK,
            lds: LdsBytes(0),
        };
        unsafe { GATED_RESIDUAL_WRITE_ROWS.launch(geom, stream, &a) }
    }

    /// # Safety
    /// `a`'s pointers satisfy [`RmsNormCenteredCycleRows`]'s contract; `stream` is live or null.
    pub(crate) unsafe fn rivoli_rmsnorm_centered_cycle_rows(
        a: RmsNormCenteredCycleRows,
        stream: *mut c_void,
    ) -> i32 {
        let (rows, n) = (a.norm.rows, a.norm.n);
        if !cycle_extents_ok(&a) {
            return 1001;
        }
        let finite_eps = a.norm.eps > 0.0 && a.norm.eps < f32::INFINITY;
        if !finite_eps {
            return 1002;
        }
        // Both the `rows · n` output span and the `n_r · n` weight table must index in `i32`.
        let spans = i64::from(rows) * i64::from(n) <= i64::from(i32::MAX)
            && i64::from(a.n_r) * i64::from(n) <= i64::from(i32::MAX);
        if !spans {
            return 1001;
        }
        let geom = Geometry {
            blocks: rows as u32,
            threads: ROW_BLOCK,
            lds: LdsBytes(ROW_LDS_BYTES),
        };
        unsafe { RMSNORM_CENTERED_CYCLE_ROWS.launch(geom, stream, &a) }
    }
}

use host::{rivoli_gated_residual_write_rows, rivoli_rmsnorm_centered_cycle_rows};

launchers! {
    /// One block per stream row `r · n_r + b`, `ELEMENTWISE_BLOCK` threads striding `dim`:
    /// `x[row] += scale[row] · sub[row / n_r]`.
    ///
    /// `x` is `rows · n_r · dim` f32 at the tile's first stream row, `sub` is `rows · dim`,
    /// `scale` is `rows · n_r`. Extents positive (1001) and `n_r` inside the collapse's cap
    /// (1003). The multiply and the add stay separate, so this equals the replicated
    /// `vaxpy_rows` bit for bit.
    ///
    /// # Safety
    /// The three device pointers must outlive the stream's next [`crate::hip::device_sync`];
    /// `stream` is null or a live stream ordering every producer.
    launch_gated_residual_write_rows => rivoli_gated_residual_write_rows(
        GatedResidualWriteRows { x, sub, scale, rows: rows as i32, dim: dim as i32,
            n_r: n_r as i32 }, stream),
    "gated_residual_write_rows" (
        x: *mut f32, sub: *const f32, scale: *const f32,
        rows: usize, n_r: usize, dim: usize, stream: *mut c_void,
    );

    /// One block per row: the centred norm whose weight row is `row mod n_r`.
    ///
    /// `x`/`y` are `rows · n` f32, `w` is `n_r · n` f32, and `y` may alias `x`. Extents
    /// positive (1001), `eps` positive finite (1002), `rows · n` and `n_r · n` inside `i32`
    /// (1001). `n_r = 1` shares one weight row; `n_r = hc` cycles the branch weights.
    ///
    /// # Safety
    /// `x`/`y` (`rows · n` f32 each) and `w` (`n_r · n` f32) must outlive the stream's next
    /// [`crate::hip::device_sync`]; `stream` is null or a live stream ordering every producer.
    launch_rmsnorm_centered_cycle_rows => rivoli_rmsnorm_centered_cycle_rows(
        RmsNormCenteredCycleRows { norm: RmsNormCenteredRows { x, w, y, rows: rows as i32,
            n: n as i32, eps }, n_r: n_r as i32 }, stream),
    "rmsnorm_centered_cycle_rows" (
        x: *const f32, w: *const f32, y: *mut f32,
        rows: usize, n: usize, n_r: usize, eps: f32, stream: *mut c_void,
    );
}
