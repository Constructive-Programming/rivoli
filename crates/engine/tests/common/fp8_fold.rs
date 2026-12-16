//! The host side of an FP8 block-128 projection: the two activation quantise-dequantise rules
//! and the consumer's fold. One home because every reader scores the same chain — quantise,
//! then fold — and a drift between two copies of either step is indistinguishable from the
//! kernel drift they exist to catch.

use rivoli_oracles::fp8_consumer::Fp8Dot;
use rivoli_oracles::tileq::{self, AS_WRITTEN};
use rivoli_oracles::v4oracle::numerics::{act_quant_inplace, e4m3_decode};

/// First-party W8A8's quantise-dequantise: `tileq::AS_WRITTEN` over whole 128-wide tiles, each
/// code times its tile's unguarded scale — the value `act_quant_f8_amax_prefix` writes.
pub fn w8a8_qdq(x: &[f32]) -> Vec<f32> {
    tileq::qdq_rows(x, AS_WRITTEN).dequantised(AS_WRITTEN.tile.0)
}

/// The power-of-two rule with its 1e-4 amax floor at the same tile, `act_quant_f8_prefix`'s
/// oracle (held bitwise by `kernel_v4_quant.rs`).
pub fn pow2_qdq(x: &[f32]) -> Vec<f32> {
    let mut v = x.to_vec();
    act_quant_inplace(&mut v, AS_WRITTEN.tile.0, true);
    v
}

/// One `gemv_fp8_bf16` shape: `m` rows of `k`, `n_out` outputs, at scale-tile `block`, groups 1.
///
/// A struct because four bare `usize` in a row are each plausible in another's position at the
/// launcher AND at [`serial_fold`], and a transposed pair moves BOTH sides identically — the
/// comparison still agrees and the gate is blind. `common::geometry`'s `Mla` makes this argument
/// about six.
#[derive(Clone, Copy)]
pub struct Gemv {
    pub m: usize,
    pub n_out: usize,
    pub k: usize,
    pub block: usize,
}

/// The host reference for an `m = 1` wave-per-row fp8 launch: [`Fp8Dot::wave`] per output row,
/// bf16-stored where the kernel stores.
///
/// The fold itself is `rivoli_oracles`' one host model of the consumer, shared with the W8A8
/// anchor's S1.
pub fn serial_fold(x: &[f32], w: &[u8], sc: &[f32], g: Gemv) -> Vec<f32> {
    let bsh = g.block.trailing_zeros() as usize;
    let sc_cols = g.k.div_ceil(g.block);
    let lut: Vec<f32> = (0..256).map(|b| e4m3_decode(b as u8)).collect();
    (0..g.n_out)
        .map(|j| {
            let row = Fp8Dot {
                x,
                w: &w[j * g.k..(j + 1) * g.k],
                scales: &sc[(j >> bsh) * sc_cols..],
                lut: &lut,
                block: g.block,
            };
            super::rbf16(row.wave())
        })
        .collect()
}
