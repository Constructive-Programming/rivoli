//! The two dense halves of the MoE path that need no pool: the router GEMV and the shared
//! expert. V4 and V4.1 call them from [`super::MoeState`]; DSpark's drafter calls them directly,
//! so one launch sequence serves all three.

use crate::resident::Fp8Mlp;
use crate::v4::engine::Fp8Bf16Gemv;
use crate::v4::geometry::FP8_BLOCK;
use anyhow::Result;
use rivoli_backend::{
    NULL_STREAM, launch_act_quant_f8, launch_act_quant_f8_prefix, launch_gemv_f32,
    launch_swiglu_clamped_bf16,
};

/// The router's weight pointer (`[n_routed_experts, dim]` f32 on both V4 and V4.1).
#[derive(Clone, Copy)]
pub(crate) enum GateWeight {
    F32(*const f32),
}

impl GateWeight {
    /// The router over `m` rows: `out = x · wᵀ`, eight rows per weight read through a prefill
    /// and pairs below that, so a verify's 2..=4 rows stay at `R <= 2`. `nrow = 2` and `8` are
    /// bit-identical to `1` (`dim % 4 == 0`; `gemv_f32_r8`'s note). It reads the UNQUANTIZED
    /// activation.
    ///
    /// # Safety
    /// `x` holds `m · dim` f32, `out` holds `m · n_experts` f32, and the weight is a resident
    /// `[n_experts, dim]` f32 placement; `dim % 4 == 0`; none aliases another and all outlive
    /// `NULL_STREAM`.
    pub(crate) unsafe fn rows(
        self,
        (x, out): (*const f32, *mut f32),
        m: usize,
        (dim, n_experts): (usize, usize),
    ) -> Result<()> {
        let GateWeight::F32(w) = self;
        let mut t = 0usize;
        while t < m {
            let r = if m - t >= 8 { 8 } else { (m - t).min(2) };
            // SAFETY: rows `t .. t + r` lie inside both buffers by this function's contract.
            unsafe {
                let (xr, or) = (x.add(t * dim), out.add(t * n_experts));
                launch_gemv_f32(xr, w, n_experts, dim, r, or, NULL_STREAM)?;
            }
            t += r;
        }
        Ok(())
    }
}

/// One shared-expert pass: its activation-side GEMV geometry (`from_xq`: the quantized input,
/// `m`, `k = dim`, the fp8 block and the stream that orders the chain), and its buffers. V4 and
/// V4.1 run it on `shared_stream` beside the routed experts; DSpark on the null stream.
#[derive(Clone, Copy)]
pub(crate) struct SharedMlp {
    pub from_xq: Fp8Bf16Gemv,
    pub inter: usize,
    pub limit: f32,
    /// `[m, inter]` scratch each; `g` also carries the re-quantized SwiGLU into `down`.
    pub g: *mut f32,
    pub u: *mut f32,
    /// `[m, dim]`.
    pub out: *mut f32,
}

impl SharedMlp {
    /// gate/up, clamped SwiGLU, re-quantize, down. The re-quantization is the dedicated kernel
    /// at its own block (128) and the prefix kernel at any other (V4.1 and DSpark run 32), so
    /// each arm launches exactly what it launched before the chain was shared.
    ///
    /// # Safety
    /// The buffers hold the sizes their fields name, the weights are resident placements, none
    /// aliases another, and all live until `from_xq.stream` completes.
    pub(crate) unsafe fn run(self, w: Fp8Mlp) -> Result<()> {
        let Self {
            from_xq,
            inter,
            limit,
            g,
            u,
            out,
        } = self;
        let Fp8Bf16Gemv {
            m,
            k: dim,
            block,
            stream,
            ..
        } = from_xq;
        // SAFETY: forwarded from this function's own contract; one stream orders the chain.
        unsafe {
            for (w, dst) in [(w.gate, g), (w.up, u)] {
                from_xq.proj(w, inter, dst)?;
            }
            launch_swiglu_clamped_bf16(g, u, m * inter, limit, g, stream)?;
            if block == FP8_BLOCK {
                launch_act_quant_f8(g, m, inter, stream)?;
            } else {
                launch_act_quant_f8_prefix(g, g, m, inter, inter, block, stream)?;
            }
            let from_g = Fp8Bf16Gemv {
                x: g.cast_const(),
                k: inter,
                ..from_xq
            };
            from_g.proj(w.down, dim, out)
        }
    }
}
