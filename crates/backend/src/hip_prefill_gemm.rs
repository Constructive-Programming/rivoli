//! The row-batched prefill kernels' host halves: argument guards, grid geometry, launch.
//!
//! These are the launchers behind `crates/kernels/src/prefill_gemm.rs`; each keeps the shipped
//! single-row kernel's guard codes (`1001` extents, `1002` a grid or index past the `i32`/`u32`
//! the kernel indexes with, `1003` a non-power-of-two fp8 scale tile) and sizes its grid from
//! the same `rivoli_abi::geom` constants the kernel strides by.
//!
//! Read `hip.rs` for the `launchers!` DSL and the return-code check. This file is both halves of
//! the wall for its family — the `rivoli_*` launchers and the `launch_*` rows — because the
//! family arrived after the `launch/` split and is small enough to stay one file.
//!
//! The two fp8 activation quantisers' rows live here too, emitted by
//! `launcher_family!` from one parameter list: they are one ABI
//! (`ActQuantPrefix`, one guard in `launch/mla.rs`) and differ only in the scale rule, so
//! the engine can hold either behind one `unsafe fn` pointer type. Their host halves stay
//! with the MLA family that introduced the first of them.

use crate::hip::{ensure_hip_status, launchers};
use crate::launch::{
    Rows, elementwise_cells, rivoli_act_quant_f8_amax_prefix, rivoli_act_quant_f8_prefix,
    rivoli_gemm_bf16_grouped, rivoli_layernorm_rows_bf16, rivoli_softmax_pool4_bf16,
};
use crate::module::{Geometry, Kernel, LdsBytes};
use anyhow::Result;
use rivoli_abi::geom::{
    FP8_LUT_LDS_BYTES, GEMM_FP8_ROWS, ROWS_PER_BLOCK, WAVE_ROWS_BLOCK, gemm_fp8_outputs,
};
use rivoli_abi::kernarg::{
    ActQuantPrefix, FP8_WMMA_COLS, GemmBf16, GemmBf16Grouped, GemvFp8Bf16, LayerNormRows,
    SoftmaxPool4,
};
pub use rivoli_abi::kernarg::{LayerNorm, RowNorm};
use rivoli_abi::prefill_gemm::MoeCombineRows;
use std::ffi::c_void;

// Doc links only.
#[allow(unused_imports)]
use crate::hip::launch_gemm_bf16;

/// The decode projection's kernel: it indexes `m · n` outputs, so a tile is the same launch.
static GEMM_FP8_BF16_ROWS: Kernel<GemvFp8Bf16> = Kernel::new(c"gemm_fp8_bf16_rows");
static GEMM_FP8_BF16_W16: Kernel<GemvFp8Bf16> = Kernel::new(c"gemm_fp8_bf16_w16");
static MOE_COMBINE_ROWS: Kernel<MoeCombineRows> = Kernel::new(c"moe_combine_rows");

/// A guard's verdict: the geometry to launch at, or the POSITIVE code to return.
pub(crate) type Checked = std::result::Result<Geometry, i32>;

/// Every extent positive — the `1001` refusal the three launchers share.
pub(crate) fn extents_positive(extents: &[i32]) -> bool {
    extents.iter().all(|&e| e > 0)
}

/// `ceil(count / divisor)` blocks of `threads` with `lds` bytes of dynamic LDS.
///
/// `count` is in the units the kernel strides (waves, output elements, or elements), so
/// `divisor` and `threads` differ for the wave-per-row family: 8 outputs per 256-thread block.
/// `count <= 0` is the extent refusal (1001); a grid past HIP's `u32` x axis is 1002.
pub(crate) fn blocks(count: i64, divisor: u32, threads: u32, lds: u32) -> Checked {
    if count <= 0 {
        return Err(1001);
    }
    let n = (count as u64).div_ceil(u64::from(divisor));
    if n > u64::from(u32::MAX) {
        return Err(1002);
    }
    Ok(Geometry {
        blocks: n as u32,
        threads,
        lds: LdsBytes(lds),
    })
}

/// Launch `k` with `args` if the guard passed, else return its code.
///
/// # Safety
/// `args` is `k`'s argument block and satisfies its buffer contract; `stream` is live or null.
unsafe fn run<A: Copy>(k: &Kernel<A>, checked: Checked, stream: *mut c_void, args: &A) -> i32 {
    checked.map_or_else(|code| code, |geom| unsafe { k.launch(geom, stream, args) })
}

/// The fp8 family's shared refusals: every extent positive, the tile width included (1001), and a
/// power-of-two scale tile (1003) — the kernels shift by `log2(block)`.
pub(crate) fn fp8_guard(extents: &[i32], block: i32) -> Result<(), i32> {
    if !extents_positive(extents) || block <= 0 {
        Err(1001)
    } else if block & (block - 1) != 0 {
        Err(1003)
    } else {
        Ok(())
    }
}

/// [`fp8_guard`] over a `gemv_fp8_bf16`-shaped block, `groups` included.
fn gemv_guard(a: &GemvFp8Bf16) -> Result<(), i32> {
    fp8_guard(&[a.m, a.n_out, a.k, a.groups], a.block)
}

/// `count` waves, `ROWS_PER_BLOCK` per `WAVE_ROWS_BLOCK`-thread block, with the fp8 LUT's LDS.
pub(crate) fn fp8_waves(count: i64) -> Checked {
    blocks(count, ROWS_PER_BLOCK, WAVE_ROWS_BLOCK, FP8_LUT_LDS_BYTES)
}

/// Extents and the tile width (1001), a power-of-two tile (1003), then a block per `ROWS_PER_BLOCK`
/// waves of [`gemm_fp8_outputs`] outputs and per [`GEMM_FP8_ROWS`] rows, with the fp8 LUT's LDS.
///
/// # Safety
/// The `launch_gemm_fp8_bf16_rows` contract.
pub(crate) unsafe fn rivoli_gemm_fp8_bf16_rows(a: GemvFp8Bf16, stream: *mut c_void) -> i32 {
    let checked = gemv_guard(&a).and_then(|()| {
        let (m, n_out) = (a.m.cast_unsigned(), a.n_out.cast_unsigned());
        let row_groups = m.div_ceil(GEMM_FP8_ROWS);
        let waves = n_out.div_ceil(gemm_fp8_outputs(m));
        fp8_waves(i64::from(row_groups) * i64::from(waves.next_multiple_of(ROWS_PER_BLOCK)))
    });
    unsafe { run(&GEMM_FP8_BF16_ROWS, checked, stream, &a) }
}

/// Whether [`launch_gemm_fp8_bf16_w16`] takes this shape: each group's `n_out / groups` whole
/// `FP8_WMMA_COLS`-wide blocks (a wave's outputs share one activation slice), `k` whole 32-wide
/// groups, `block` a power of two of at least one group (its scale is applied per group).
pub fn gemm_fp8_w16_fits(n_out: usize, k: usize, block: usize, groups: usize) -> bool {
    groups > 0
        && n_out.is_multiple_of(groups)
        && (n_out / groups).is_multiple_of(FP8_WMMA_COLS)
        && k.is_multiple_of(32)
        && block >= 32
        && block.is_power_of_two()
}

/// Extents (1001), a power-of-two tile (1003), whole groups (1004) — `gemv_fp8_bf16`'s guards —
/// then [`gemm_fp8_w16_fits`] (1005). One wave per `16 × FP8_WMMA_COLS` output tile, `WAVE_ROWS_BLOCK`
/// blocks with the fp8 LUT's LDS; a grid past `u32` is 1002.
///
/// # Safety
/// The `launch_gemm_fp8_bf16_w16` contract.
pub(crate) unsafe fn rivoli_gemm_fp8_bf16_w16(a: GemvFp8Bf16, stream: *mut c_void) -> i32 {
    let (n_out, k) = (a.n_out as usize, a.k as usize);
    let checked = gemv_guard(&a).and_then(|()| {
        if a.n_out % a.groups != 0 {
            Err(1004)
        } else if !gemm_fp8_w16_fits(n_out, k, a.block as usize, a.groups as usize) {
            Err(1005)
        } else {
            fp8_waves((i64::from(a.m) + 15) / 16 * i64::from(a.n_out) / FP8_WMMA_COLS as i64)
        }
    });
    unsafe { run(&GEMM_FP8_BF16_W16, checked, stream, &a) }
}

/// Extents (1001), then `rows · hidden <= i32::MAX` (1002): the kernel's `elementwise` index is
/// an `i32`. One thread per output element in `ELEMENTWISE_BLOCK` blocks.
///
/// # Safety
/// The `launch_moe_combine_rows` contract.
pub(crate) unsafe fn rivoli_moe_combine_rows(a: MoeCombineRows, stream: *mut c_void) -> i32 {
    let checked = if extents_positive(&[a.rows, a.hidden, a.top_k]) {
        elementwise_cells(a.rows, a.hidden)
    } else {
        Err(1001)
    };
    unsafe { run(&MOE_COMBINE_ROWS, checked, stream, &a) }
}

/// `launchers!` rows sharing one parameter list and one call, written once: `(p: T, ..,) =>
/// (Block { .. }, stream);`, then `launch_x => rivoli_x, "tag";` per row. Both come from the
/// invocation, so hygiene lets the call see the parameters (a `stream` spelled here could not).
macro_rules! launcher_family {
    ($params:tt => $call:tt; $($(#[$m:meta])* $rust:ident => $sym:ident, $tag:literal;)*) => {
        launchers! {$($(#[$m])* $rust => $sym $call, $tag $params;)*}
    };
}

pub(crate) use launcher_family;

// The prefix quantisers: one parameter list and one `ActQuantPrefix` block, so a caller picks a
// scale rule through one `unsafe fn` pointer type. The `i32` casts are in the block: a `=>`
// row's call is its block alone.
launcher_family! {
    (src: *const f32, dst: *mut f32, rows: usize, row_stride: usize, n: usize, block: usize,
     stream: *mut c_void,)
        => (ActQuantPrefix { src, dst, rows: rows as i32, row_stride: row_stride as i32, n: n as i32, block: block as i32 }, stream);

    /// `kernel.py::act_quant(x, block, "ue8m0", inplace=True)` over `rows` rows of
    /// `row_stride` floats, quantizing the first `n` of each — reading `src`, writing
    /// `dst` at the same offsets. `src == dst` is the reference's in-place form;
    /// `n < row_stride` is then the KV entry's PARTIAL quantization (model.py:512, dims
    /// `[0, head_dim - rope_head_dim)` at block 64). `src != dst` is the M10 fused
    /// quantize-copy — one launch where the qkv chain ran `memcpy_dtod_async` + this,
    /// leaving `src` untouched for its other readers — and the launcher REFUSES it at
    /// `n != row_stride` (code 1002), because a partial-width quant-from-source would
    /// leave `dst`'s row tails stale where the copy it replaces filled them.
    /// `n == row_stride` at block 128 is what every quantized `Linear` does to its
    /// activation before the GEMM.
    ///
    /// # Safety
    /// `src` and `dst` are device buffers of at least `rows * row_stride` f32 (the same
    /// buffer, or non-overlapping ones), and must outlive `stream`'s completion. `stream`
    /// is a live `hipStream_t`, or null for the default stream.
    launch_act_quant_f8_prefix => rivoli_act_quant_f8_prefix, "act_quant_f8_prefix";

    /// [`launch_act_quant_f8_prefix`] under first-party W8A8's scale rule (hub `utils.py:440-441`
    /// at kernels-community/finegrained-fp8 @ 3c8fcc86): per `block`-wide group, `s = amax / 448`
    /// with the amax taken from zero (no floor), each element divided by `max(s, 1e-12)`, cast
    /// RNE to e4m3 and multiplied back by `s` — `rivoli_oracles::tileq::AS_WRITTEN`, bitwise
    /// (`crates/engine/tests/kernel_act_quant_amax.rs`). Qwen4-35B-A3B's routed experts. No C
    /// twin.
    ///
    /// # Safety
    /// [`launch_act_quant_f8_prefix`]'s.
    launch_act_quant_f8_amax_prefix => rivoli_act_quant_f8_amax_prefix, "act_quant_f8_amax_prefix";
}

launchers! {
    /// `out[r][j] = bf16(x[r][:] · w[j][:])` with `w` fp8-e4m3 tile-scaled, `groups = 1` —
    /// the prefill form of `launch_gemv_fp8_bf16`, which computes one such row per launch.
    ///
    /// `block` is the scale-tile width (`FP8_BLOCK`, 128 in production); `wscale` is
    /// `ceil(n_out / block) · ceil(k / block)` f32. The output is bf16-rounded, as shipped.
    ///
    /// # Safety
    /// `x` is `rows · k` live f32, `w` is `n_out · k` live bytes, `wscale` is
    /// `ceil(n_out/block) · ceil(k/block)` live f32, `out` is `rows · n_out` writable f32, none
    /// aliasing another, all live until `stream` completes. `stream` is a live `hipStream_t`,
    /// or null for the default stream.
    launch_gemm_fp8_bf16_rows => rivoli_gemm_fp8_bf16_rows(GemvFp8Bf16 { x, w, wscale, out, m: rows as i32, n_out: n_out as i32, k: k as i32, block: block as i32, groups: 1 }, stream), "gemm_fp8_bf16_rows" (
        x: *const f32,
        w: *const u8,
        wscale: *const f32,
        out: *mut f32,
        rows: usize as i32,
        n_out: usize as i32,
        k: usize as i32,
        block: usize as i32,
        stream: *mut c_void,
    );

    /// [`launch_gemv_fp8_bf16`] on the matrix cores, for a prefill's `m` rows: one read of each
    /// weight row per 16 rows. Same arguments and buffer contract; the shape must also pass
    /// [`gemm_fp8_w16_fits`] (else 1005). Products are exact and the summation is the matrix
    /// core's, so the output is NOT bit-identical to the GEMV's: it is scored against an f64
    /// oracle at the measured accumulator bound (`kernel_gemm_fp8_w16.rs`). gfx1151 only.
    ///
    /// # Safety
    /// [`launch_gemv_fp8_bf16`]'s.
    launch_gemm_fp8_bf16_w16 => rivoli_gemm_fp8_bf16_w16(GemvFp8Bf16 { x, w, wscale, out, m: m as i32, n_out: n_out as i32, k: k as i32, block: block as i32, groups: groups as i32 }, stream), "gemm_fp8_bf16_w16" (
        x: *const f32,
        w: *const u8,
        wscale: *const f32,
        m: usize as i32,
        n_out: usize as i32,
        k: usize as i32,
        block: usize as i32,
        groups: usize as i32,
        out: *mut f32,
        stream: *mut c_void,
    );

    /// The per-token MoE rank fold for `rows` tokens — what decode runs as `top_k` sequential
    /// `launch_vaxpy` calls per token, in one launch.
    ///
    /// Token `r` starts from `sub[r]` and folds ranks in order, one multiply and one add per
    /// rank; the result is bit-identical to those `vaxpy` launches.
    ///
    /// # Safety
    /// `sub` is `rows · hidden` live f32, `acc` is `rows · top_k · hidden` live f32, `weights`
    /// is `rows · top_k` live f32, `out` is `rows · hidden` writable f32, none aliasing
    /// another, all live until `stream` completes. `stream` is a live `hipStream_t`, or null
    /// for the default stream.
    launch_moe_combine_rows => rivoli_moe_combine_rows(MoeCombineRows { sub, acc, weights, out, rows: rows as i32, hidden: hidden as i32, top_k: top_k as i32 }, stream), "moe_combine_rows" (
        sub: *const f32,
        acc: *const f32,
        weights: *const f32,
        out: *mut f32,
        rows: usize as i32,
        hidden: usize as i32,
        top_k: usize as i32,
        stream: *mut c_void,
    );

    /// [`launch_gemm_bf16`] over grouped activations: `x` is `[m][groups][k]`, `w` `[n][k]` bf16,
    /// `out` `[m][n]` f32 (unrounded), and output `c` reads slice `c / (n / groups)`. Every output is
    /// bit-identical to a [`launch_gemm_bf16`] of its own group. `groups` divides `n` (1004) into
    /// multiples of 8 (1005). GLM-5.3-Flash absorbs its queries through a per-head `kv_b` with it
    /// and reads its values out. No C twin.
    ///
    /// # Safety
    /// `x` is `m · groups · k` live f32, `w` is `n · k` live u16, `out` is `m · n` writable f32,
    /// none aliasing another, all live until `stream` completes. `stream` is a live `hipStream_t`,
    /// or null for the default stream.
    launch_gemm_bf16_grouped => rivoli_gemm_bf16_grouped(GemmBf16Grouped { gemm: GemmBf16 { x, w, out, m: m as i32, n: n as i32, k: k as i32 }, groups: groups as i32 }, stream), "gemm_bf16_grouped" (
        x: *const f32,
        w: *const u16,
        out: *mut f32,
        m: usize as i32,
        n: usize as i32,
        k: usize as i32,
        groups: usize as i32,
        stream: *mut c_void,
    );

    /// LayerNorm with bias over `rows` rows, each `norm`'s `n` wide: `y = rbf16((x-mean)/sqrt(var+eps)·w + b)`:
    /// row `r` of `x` and of `y` starts at `r · stride`, and the words between rows are not written.
    /// Safe in place (`y == x`). `stride >= n` (1001), `eps` positive and finite (1006).
    /// GLM-5.3-Flash's indexer `k_norm`. No C twin.
    ///
    /// # Safety
    /// `x` is live and `y` writable for `(rows - 1) · stride + n` f32, the same buffer or disjoint
    /// ones; `w` and `b` are `n` live f32 each, aliasing neither; all live until `stream` completes.
    /// `stream` is a live `hipStream_t`, or null for the default stream.
    launch_layernorm_rows_bf16 => rivoli_layernorm_rows_bf16(Rows(rows as i32), LayerNormRows { norm, stride: stride as i32 }, stream), "layernorm_rows_bf16" (
        norm: LayerNorm,
        rows: usize as i32,
        stride: usize as i32,
        stream: *mut c_void,
    );

    /// Softmax-gated pooling of four tokens into one key, per channel: `out[p][c]` is the bf16 sum
    /// over `j` of `rbf16(rbf16(softmax_j(gate + ape)) · key)`, over tokens `4p .. 4p + 4` whose
    /// rows are `stride` words apart in `key` and in `gate`. `ape` is `[4][d]`, `out` `[pools][d]`.
    /// `key` and `gate` hold bf16 values (they are not rounded), so two columns of one stacked
    /// projection serve. `stride >= d` (1001). GLM-5.3-Flash's indexer. No C twin.
    ///
    /// # Safety
    /// `key` and `gate` are live for `(4 · pools - 1) · stride + d` f32, `ape` is `4 · d` live f32,
    /// `out` is `pools · d` writable f32 aliasing none of them, all live until `stream` completes.
    /// `stream` is a live `hipStream_t`, or null for the default stream.
    launch_softmax_pool4_bf16 => rivoli_softmax_pool4_bf16(SoftmaxPool4 { key, gate, ape, out, pools: pools as i32, d: d as i32, stride: stride as i32 }, stream), "softmax_pool4_bf16" (
        key: *const f32,
        gate: *const f32,
        ape: *const f32,
        out: *mut f32,
        pools: usize as i32,
        d: usize as i32,
        stride: usize as i32,
        stream: *mut c_void,
    );
}
