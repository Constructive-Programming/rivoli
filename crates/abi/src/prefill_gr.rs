//! The Gated Residual's prefill kernels: the direct write into the `hc`-wide stream, and the
//! zero-centred norm whose weight row is CYCLED instead of replicated.
//!
//! Both replace a copy that existed only to fit a kernel's shape, and neither changes the
//! arithmetic. [`GatedResidualWriteRows`] is `vaxpy_rows`'s body with the activation row
//! selected inside the kernel (`row / n_r`), where the shipped path first replicated each
//! tile row across the stream's branches with `hc` device-to-device copies — the same
//! multiply-then-add, never fused. [`RmsNormCenteredCycleRows`] is
//! `rmsnorm_centered_rows_f32`'s body with the weight row read as `(row mod n_r) · n`, where
//! the shipped path copied the `hc_stream`-wide weight once per tile row — the same LDS tree,
//! the same `(x · inv) · (1 + w)` association.
//!
//! The differential gate is `crates/engine/tests/kernel_qwen_prefill_gr.rs`: both are scored
//! bitwise against the operations they replace (the replication plus `vaxpy_rows`, and the
//! rows norm over a host-replicated weight table), with red proofs for a wrong row, a wrong
//! branch and a dropped row.
//!
//! `repr(C)` because the device and the host compile this one definition; the size assert
//! after each struct catches a field added, removed or re-widened on one side, which no
//! run-time guard can see. Pointers come first for packing, as in [`crate::prefill_ops`].

use crate::prefill_ops::RmsNormCenteredRows;

/// `gated_residual_write_rows` — `rows · n_r` stream rows, each the shipped `vaxpy` body.
///
/// `x` is `rows · n_r · dim` f32 at the tile's first stream row, `sub` is `rows · dim` f32 and
/// `scale` is `rows · n_r` f32. Flat row `row = r · n_r + b` does
/// `x[row · dim + j] += scale[row] · sub[(row / n_r) · dim + j]` — one multiply and one add,
/// exactly as `vaxpy_rows` does it, so the result is bit-identical to the replicated form.
/// `n_r <= 64`, the collapse's width cap (the same scale row the collapse wrote).
///
/// `scale` is a DEVICE pointer, so the launcher cannot inspect its finiteness; a caller that
/// would have been refused by `launch_vaxpy`'s finite-alpha guard must validate before
/// uploading, which is [`crate::prefill_ops::VaxpyRows`]'s contract one level up.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GatedResidualWriteRows {
    pub x: *mut f32,
    pub sub: *const f32,
    pub scale: *const f32,
    // The extents in the order the kernel addresses them: the flat row count, the element
    // stride inside a row, then the branch count that divides a row back to its token.
    pub rows: i32,
    pub dim: i32,
    pub n_r: i32,
}
const _: () = assert!(size_of::<GatedResidualWriteRows>() == 40);

/// `rmsnorm_centered_cycle_rows` — the rows norm's own argument block plus the cycle width.
///
/// `norm` is [`RmsNormCenteredRows`] verbatim: `rows` rows of `n`, `y` possibly aliasing `x`,
/// `eps` refused unless positive and finite. `n_r` is how many weight rows `w` holds — row `i`
/// reads `w[(i mod n_r) · n ..]` — so `n_r = 1` is one shared weight row and `n_r = hc_count`
/// cycles the `hc`-branch concatenation across the collapse's flat rows `r · hc + b`.
///
/// Composing rather than repeating the six fields is deliberate: a second copy of that layout
/// would be a second definition to keep in step, and the kernel reaches the same members
/// through `a.norm`. The size assert below covers the pair as one object.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct RmsNormCenteredCycleRows {
    pub norm: RmsNormCenteredRows,
    pub n_r: i32,
}
const _: () = assert!(size_of::<RmsNormCenteredCycleRows>() == 48);
