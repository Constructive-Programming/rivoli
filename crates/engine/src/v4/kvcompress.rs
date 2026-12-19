//! Narrowing a pin's f32 compressor and indexer weights to the bf16 `launch_gemm_bf16` reads.
//!
//! > **CORRECTED 2026-12-19.** This was V4-Flash-0731's on-device KV compressor (one layer's
//! > pooling state, the `Compressor.forward` launch sequence and the placement of its blocks,
//! > ported from `old:src/kvcompress.rs` and `old:src/f4gpu.rs`). V4-0731 was dropped; the V4.1
//! > arm drives the same launchers from `crate::v41::compress`, and the one helper it shared
//! > from here is what remains.

use crate::device::{DeviceBuf, as_le_bytes};
use anyhow::Result;
use rivoli_artifact::quant::read_f32;
use rivoli_core::num::f32_to_bf16;

/// Narrow a `[n]` f32 device buffer to the bf16 `launch_gemm_bf16` reads.
///
/// **This exists because handing that launcher the pin's f32 pointer is not a precision loss
/// — it is a ROW-STRIDE error**, and a review caught it in the reference before any device
/// ran. The kernel indexes `w + c * k` in `unsigned short` units, so output row `c` would read
/// f32 elements `[c·k/2, (c+1)·k/2)` — a different row's data, not the low halves of its own.
/// Every compressing layer would pool the wrong weights, finitely and without ever reading out
/// of bounds.
///
/// **The narrowing is EXACT, which is why this is the right fix rather than a conversion
/// cost.** `compressor.{wkv,wgate}.weight` are BF16 in the checkpoint; the converter widens
/// them to f32 because `Compressor.__init__` declares the module fp32, and this narrows the
/// same values back. A widened bf16 round-trips bit-identically, so no value moves — which
/// also means it is not a deviation to name.
///
/// It costs one read-back per tensor at startup and a bf16 copy beside the pin's f32 (~0.5 GB
/// over V4-0731's 43 layers, where it was measured). Placing bf16 in the pin instead would be
/// strictly better — it would REPLACE the f32 rather than adding to it — but that changes the
/// pin's `CompressorWeights` field types and every reader with them.
pub(crate) fn narrow_to_bf16(src: *const f32, n: usize) -> Result<DeviceBuf> {
    let mut bytes = Vec::new();
    // SAFETY: `src` is a pin placement of at least `n` f32 (its `[cd, dim]` extent, computed
    // by the caller from the same `Geom` the kernel is handed), and no kernel is in flight —
    // this runs once, at engine construction, after the pin is fully built.
    unsafe { DeviceBuf::copy_out_raw(src.cast(), n * size_of::<f32>(), &mut bytes)? };
    // `copy_out_raw` sets `bytes` to exactly the length it was given, so the half-width vector
    // is `n` long by construction. What a caller CAN get wrong — passing the wrong extent —
    // is invisible from inside here; that extent is the caller's, computed from the same
    // geometry the kernel is handed.
    let half: Vec<u16> = read_f32(&bytes).into_iter().map(f32_to_bf16).collect();
    let mut d = DeviceBuf::new(std::mem::size_of_val(half.as_slice()))?;
    d.copy_in_at(0, as_le_bytes(&half))?;
    Ok(d)
}
