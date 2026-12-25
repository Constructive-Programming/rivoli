//! The two dense halves of the MoE path that need no pool: the router GEMV and the shared
//! expert. The V4.1 engine calls them from [`super::MoeState`]; DSpark's drafter calls them
//! directly, so one launch sequence serves both.

use crate::moe_table::arith::{DeviceRows, expert_activation};
use crate::resident::{Fp8Mlp, Shape};
use crate::v4::engine::{Cores, Fp8Bf16Gemv};
use anyhow::Result;
use rivoli_artifact::quant::ExpertArith;
use rivoli_backend::{NULL_STREAM, launch_gemv_f32};

/// The router's weight pointer (`[n_routed_experts, dim]` f32).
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

/// One fp8 MLP pass (a shared expert, a dense layer): its activation-side GEMV geometry
/// (`from_xq`: the quantized input, `m`, `k = dim`, the fp8 block and the stream that orders the
/// chain), and its buffers. The V4.1 engine runs it on `shared_stream` beside the routed
/// experts; DSpark on the null stream.
#[derive(Clone, Copy)]
pub(crate) struct SharedMlp {
    pub from_xq: Fp8Bf16Gemv,
    pub inter: usize,
    pub arith: ExpertArith,
    /// `[m, inter]` scratch each; `g` also carries the re-quantized SwiGLU into `down`.
    pub g: *mut f32,
    pub u: *mut f32,
    /// `[m, dim]`.
    pub out: *mut f32,
}

impl SharedMlp {
    /// gate/up, the activation (SwiGLU, re-quantize at the caller's block), down.
    ///
    /// # Safety
    /// The buffers hold the sizes their fields name, the weights are resident placements, none
    /// aliases another, and all live until `from_xq.stream` completes.
    pub(crate) unsafe fn run(self, w: Fp8Mlp) -> Result<()> {
        let Self {
            from_xq,
            inter,
            arith,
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
        // The matrix cores read the activation as bf16, which `fl(amax/448)` codes do not fit.
        let cores = if arith.divides_by_amax() {
            Cores::Never
        } else {
            Cores::May
        };
        let gates = DeviceRows {
            buf: g.cast(),
            shape: Shape {
                i_dim: inter,
                nrow: m,
            },
            block,
            stream,
        };
        // SAFETY: forwarded from this function's own contract; one stream orders the chain.
        unsafe {
            for (w, dst) in [(w.gate, g), (w.up, u)] {
                from_xq.grouped((w, cores), (inter, 1), dst)?;
            }
            expert_activation(arith, gates, u.cast_const().cast())?;
            let from_g = Fp8Bf16Gemv {
                x: g.cast_const(),
                k: inter,
                ..from_xq
            };
            from_g.grouped((w.down, cores), (dim, 1), out)
        }
    }
}
