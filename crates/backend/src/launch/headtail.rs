//! `headtail.hip`'s launchers: V4's bf16 embedding broadcast and `Block.hc_head`.

use super::{elementwise, row_gather, run};
use crate::module::{Geometry, Kernel, LdsBytes};
use rivoli_abi::geom::WAVE;
use rivoli_abi::kernarg::{Bf16Scale, EmbedBf16, EngramGate, HcHeadBlend, HcHeadGate};
use std::ffi::c_void;

static EMBED_BF16_ROW_BCAST: Kernel<EmbedBf16> = Kernel::new(c"embed_bf16_row_bcast");
static HC_HEAD_COLLAPSE_GATE: Kernel<HcHeadGate> = Kernel::new(c"hc_head_collapse_gate");
static HC_HEAD_COLLAPSE_BLEND: Kernel<HcHeadBlend> = Kernel::new(c"hc_head_collapse_blend");
static ENGRAM_GATE_F32: Kernel<EngramGate> = Kernel::new(c"engram_gate_f32");
static BF16_SCALE_INPLACE_F32: Kernel<Bf16Scale> = Kernel::new(c"bf16_scale_inplace_f32");
/// # Safety
/// The `launch_embed_bf16_row_bcast` contract.
pub(crate) unsafe fn rivoli_embed_bf16_row_bcast(a: EmbedBf16, stream: *mut c_void) -> i32 {
    // Every refusal is 1001, so the C's order (`hidden`, `token`, `hc`) is moot.
    let checked = if a.hc <= 0 {
        Err(1001)
    } else {
        row_gather(a.token, a.hidden)
    };
    unsafe { run(&EMBED_BF16_ROW_BCAST, checked, stream, &a) }
}

/// The gate (one full wave per token), then the blend on the SAME stream, so the gate's
/// writes precede the blend's reads without a host sync. A failed gate launch returns before
/// the blend, as the C.
///
/// # Safety
/// The `launch_hc_head_collapse` contract.
pub(crate) unsafe fn rivoli_hc_head_collapse(
    g: HcHeadGate,
    y: *mut f32,
    stream: *mut c_void,
) -> i32 {
    if [g.s, g.hc, g.dim].iter().any(|&v| v <= 0) {
        return 1001;
    }
    let gate = Geometry {
        // One full wave per `(token, mix)`: `wave_sum` needs every lane.
        blocks: (g.s as u32).saturating_mul(g.hc as u32),
        threads: WAVE,
        lds: LdsBytes(0),
    };
    let rc = unsafe { run(&HC_HEAD_COLLAPSE_GATE, Ok(gate), stream, &g) };
    if rc != 0 {
        return rc;
    }
    let b = HcHeadBlend {
        h: g.h,
        pre: g.pre,
        y,
        hc: g.hc,
        dim: g.dim,
        s: g.s,
    };
    let n = i64::from(g.s) * i64::from(g.dim);
    unsafe { run(&HC_HEAD_COLLAPSE_BLEND, elementwise(n), stream, &b) }
}

/// Blend `h` (`[s, hc, dim]`) with a pre-computed `pre` (`[s, hc]`) into `y` (`[s, dim]`),
/// bf16-rounded — the second half of [`rivoli_hc_head_collapse`] on its own, for V4.1's
/// shift-by-one `pre_mix` discipline where `pre` came from the previous sublayer.
///
/// # Safety
/// `h` is `s * hc * dim` f32, `pre` is `s * hc` f32, `y` is `s * dim` writable f32,
/// non-overlapping and live until `stream` completes.
pub unsafe fn rivoli_hc_blend_only(
    (h, pre, y): (*const f32, *const f32, *mut f32),
    (s, hc, dim): (usize, usize, usize),
    stream: *mut c_void,
) -> i32 {
    if [s, hc, dim].contains(&0) {
        return 1001;
    }
    let b = HcHeadBlend {
        h,
        pre,
        y,
        hc: hc as i32,
        dim: dim as i32,
        s: s as i32,
    };
    let n = (s as i64) * (dim as i64);
    unsafe { run(&HC_HEAD_COLLAPSE_BLEND, elementwise(n), stream, &b) }
}

/// # Safety
/// `h` is `rows · hc · dim` writable f32, `kv` is `rows · (hc + 1) · dim` f32, `weight` is
/// `hc · dim` f32; non-overlapping and live until `stream` completes.
pub(crate) unsafe fn rivoli_engram_gate_f32(a: EngramGate, stream: *mut c_void) -> i32 {
    let checked = if [a.rows, a.hc, a.dim].iter().any(|&v| v <= 0) {
        Err(1001)
    } else {
        Ok(Geometry {
            blocks: (a.rows as u32).saturating_mul(a.hc as u32),
            threads: WAVE,
            lds: LdsBytes(0),
        })
    };
    unsafe { run(&ENGRAM_GATE_F32, checked, stream, &a) }
}

/// # Safety
/// `x` is `n` writable f32, live until `stream` completes.
pub(crate) unsafe fn rivoli_bf16_scale_inplace_f32(a: Bf16Scale, stream: *mut c_void) -> i32 {
    unsafe {
        run(
            &BF16_SCALE_INPLACE_F32,
            elementwise(i64::from(a.n)),
            stream,
            &a,
        )
    }
}
