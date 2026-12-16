//! The host model of the engine's fp8 consumer, `gemv_fp8_bf16` (`crates/kernels/src/mla.rs`)
//! and `gemm_fp8_bf16_rows` (`prefill_gemm.rs`), which share `dot_fp8_wave_r` and the bf16
//! store: ONE definition of the fold, because two host copies of it could drift into agreement
//! with each other and not with the kernel.
//!
//! Two users hold it to two different things. `crates/engine/tests/kernel_v4_quant.rs`
//! (`the_fp8_dot_sums_in_source_order_through_both_loops`) compares it bitwise against the
//! shipped kernel on the device, which is what makes it the kernel; the W8A8 anchor's S1
//! (`crates/oracles/tests/w8a8_anchor/consumer.rs`) runs it deviceless over the vendored
//! goldens and pins what it produces there.

use crate::v4oracle::forward::wave_ladder;

/// Lanes per wave (`crates/abi/src/geom/mod.rs:21`); one wave folds one output.
pub const WAVE: usize = 32;

/// One output row's operands: the fp32 activation row `x`, the weight row's e4m3 codes `w`
/// (both `k` long), its tile scales from the row's own scale row on (`scales[i >> bsh]` for
/// column `i`), the 256-entry decode table the kernel stages in LDS, and the scale tile width.
pub struct Fp8Dot<'a> {
    pub x: &'a [f32],
    pub w: &'a [u8],
    pub scales: &'a [f32],
    pub lut: &'a [f32],
    pub block: usize,
}

impl Fp8Dot<'_> {
    /// One THREAD's strided share, in the kernel's emitted contraction (`prelude/dot_fp8.rs`;
    /// fused sites read from hipcc's gfx1151 ISA, `dot_fp8.rs:7-9`). The dword pass
    /// (`fp8_dword_pass`, `dot_fp8.rs:199-224`) visits dwords `start, start + stride, …`
    /// ascending (`for_strided`; an unroll depth only issues loads earlier) and folds each as
    /// `acc = fma(s, quad, acc)`, `quad` = `x1·l1` rounded, then fused `x0·l0`, `x2·l2`, `x3·l3`
    /// (`rowview::quad`, `rowview.rs:123-129`). It runs only at `block >= 4` (`fp8_steps`); the
    /// scalar tail after it (`fp8_tail`) is `acc = fma(x·l, s, acc)` per column.
    pub fn chain(&self, start: usize, stride: usize) -> f32 {
        let (x, w, k) = (self.x, self.w, self.w.len());
        let bsh = self.block.trailing_zeros();
        let n4 = if self.block >= 4 { k >> 2 } else { 0 };
        let l = |i: usize| self.lut[usize::from(w[i])];
        let mut acc = 0.0f32;
        for jj in (start..n4).step_by(stride) {
            let i0 = jj * 4;
            let mut q = x[i0 + 1] * l(i0 + 1);
            q = x[i0].mul_add(l(i0), q);
            q = x[i0 + 2].mul_add(l(i0 + 2), q);
            q = x[i0 + 3].mul_add(l(i0 + 3), q);
            acc = self.scales[i0 >> bsh].mul_add(q, acc);
        }
        for i in ((n4 * 4 + start)..k).step_by(stride) {
            acc = (x[i] * l(i)).mul_add(self.scales[i >> bsh], acc);
        }
        acc
    }

    /// The output under the wave-per-row fold: lane `l`'s chain at `(l, WAVE)`, then
    /// `wave_sum`'s ladder ([`wave_ladder`]). UNROUNDED: the caller applies the bf16 store
    /// (`rbf16`, RNE) where the kernel does.
    pub fn wave(&self) -> f32 {
        let mut lanes = [0.0f32; WAVE];
        for (lane, acc) in lanes.iter_mut().enumerate() {
            *acc = self.chain(lane, WAVE);
        }
        wave_ladder(lanes)
    }
}
