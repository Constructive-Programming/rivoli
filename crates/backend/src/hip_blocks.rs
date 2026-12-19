//! The RESIDUAL-STREAM third of the HIP ABI wall's fused-block half: one launch per model
//! sub-block on the token's spine — a streaming MoE expert range and the fixed-point
//! accumulator it lands in, and the residual mixers (V4's mHC multi-copy pair, K3's
//! `attn_res`).
//!
//! Split out of `hip.rs` 2026-08-15 under the 800-line file ceiling; a move, not a rewrite —
//! every declaration is byte-identical to the one it replaced and `hip.rs` re-exports this
//! module, so `rivoli_backend::hip::launch_moe_expert_range` resolves as before. Split AGAIN
//! 2026-08-16 under the same ceiling when the M9 (Kimi-K3) launchers landed: the attention
//! blocks — MLA/GQA/MHA, the sparse indexer, the KV compressor, and the KDA recurrent-state
//! family — moved whole to `hip_attn.rs`, on the cut "what mixes the residual stream" against
//! "what reads or writes per-position context state".
//!
//! The MoE launchers are Rust since Phase 1 L2 (`launch/moe.rs`, kernels in
//! `crates/kernels/src/moe{,_f4}.rs`); the `kernels/moe.hip` and `moe_f4.hip` their docs cite are
//! at tag `archive/hip-kernels`, which keeps the arguments those docs point at.
//!
//! What separates these from `hip_linalg.rs`'s primitives is a contract, not a size: a block
//! launcher owns intermediate device buffers the caller must size but never reads (`h`,
//! `post`, `comb`, `pre`, the partial scratch), it is stream-ordered as a SET with its
//! neighbours rather than individually, and its `# Safety` block is where the sizing relation
//! between those buffers is written down. A primitive has operands; these have a layout.

use crate::hip::{ExpertDesc, ExpertDescF4, ensure_hip_status, launchers};
use crate::launch::{
    DescRows, Rows, rivoli_attn_res, rivoli_gated_residual_collapse_f32, rivoli_hc_head_collapse,
    rivoli_hc_post, rivoli_hc_pre, rivoli_moe_acc_drain_s, rivoli_moe_acc_drain_to_s,
    rivoli_moe_expert_range, rivoli_moe_expert_range_f4, rivoli_moe_expert_range_f4_batch,
    rivoli_moe_expert_range_f4_gather, rivoli_moe_expert_range_f4_situ,
    rivoli_moe_expert_range_f4_situ_f32, rivoli_moe_expert_range_i4,
    rivoli_moe_expert_range_mxfp8_rans_situ, rivoli_moe_expert_range_mxfp8_situ,
    rivoli_moe_expert_range_nvfp4_situ,
};
use anyhow::Result;
use rivoli_abi::kernarg::{
    AccDrain, AccDrainTo, AttnRes, GatedResidual, HcHeadGate, HcPost, HcPre, MoeF4, MoeF4Gather,
    MoeF4Situ, MoeRange, MoeSpan, MoeVq,
};
use std::ffi::c_void;

// Doc links only — see the same block in `hip_linalg.rs` for why these are imports and not
// twenty rewritten comments. (`CompFinish`/`CompGeom` and the attention-side links left with
// their launchers in the 2026-08-16 split.)
#[allow(unused_imports)]
use crate::{hip::device_sync, hip_activation::launch_act_quant_f8, hip_linalg::launch_vadd};

/// The ONE signature the SiTU routed-expert range launchers below share — `.f4` (fp32-latent),
/// `.mxfp8` and `.nvfp4` differ only in the kernel they call, because the storage format lives in
/// the kernel and not in the call. Named here, beside the rows that share it, so the engine's
/// per-layer dispatch and the timing suite hold one spelling of it rather than two.
pub type SituRangeLaunch = unsafe fn(
    *const f32,
    usize,
    usize,
    usize,
    usize,
    usize,
    *const ExpertDescF4,
    *const f32,
    f32,
    f32,
    *mut f32,
    *mut u64,
    usize,
    *mut c_void,
) -> Result<()>;

// jscpd:ignore-start
//
// EXEMPT FROM THE DUPLICATION GATE — the declarations below, and nothing else in this file.
//
// The other half of the wall, and the same exemption for the same reason. `hip_linalg.rs`
// carries the argument in full and it is not restated here; what IS specific to this half is
// which declarations collide, because that is what a reviewer has to weigh against deleting
// the marker:
//
//   `moe_expert_range` / `_i4` / `_f4`  share `x, hidden, inter, e_start, e_count` and then
//                                       diverge — three weight formats, three kernels, one
//                                       range convention. Measured 2026-08-15 with the
//                                       markers deleted: four of the region's clones are
//                                       runs inside this trio.
//   `moe_expert_range_f4` / `_f4_situ`  (M9) share everything down to `wexpert` and then
//                                       diverge — `swiglu_limit` against the two betas. The
//                                       separation IS the two models' arithmetic and the
//                                       declarations carry it; the shared prefix is the
//                                       collision. (`mla_absorb_fp8`/`mla_value_fp8`, listed
//                                       here until 2026-08-16, moved to `hip_attn.rs` with
//                                       their chain — that file's marker carries them now.)
//   `moe_expert_range_f4` / `_f4_batch` (2026-12-07) identical declarations BY CONSTRUCTION:
//                                       the batch row is the same C-twin ABI with a row-generic
//                                       kernel behind it, and the one thing that differs —
//                                       `nrow`'s 1..=4 table — is not in the signature. The
//                                       census's `=>` rule wants each launcher to name its own
//                                       statics, so there is no body to share either.
//
// Factoring either group behind a shared prefix is the thing this wall exists to prevent:
// you could no longer read the C signature off the Rust declaration, and for the MoE trio it
// would move exactly the three declarations that [`ExpertDescF4`](crate::hip::ExpertDescF4)'s
// own note says have no downstream check between them — an `.f4` block dispatched through
// the i4 path decodes e2m1 nibbles at the wrong group size, finite and plausible and wrong.
//
// The region is anchored to the macro invocation, so anything added to this file outside it
// is gated. That is deliberate and is the lesson of the old tree's markers, which bracketed
// nearly a whole file, stayed put while the code moved out from under them, and silently
// exempted whatever drifted in.
//
// **Inside the region, review is the only duplication gate.** jscpd is excluded here by
// construction and clippy only asks whether a `# Safety` section EXISTS, not whether it
// belongs to the item under it — the old tree shipped a launcher carrying THREE concatenated
// docs describing two other kernels' buffers that way. When adding a launcher, put the item
// immediately under its own doc and re-read the launcher above it, because that is the one an
// insertion breaks.
launchers! {
    // ── streaming MoE and its fixed-point accumulator ───────────────────────────────────────

    /// Streaming MoE: gate/up + down for the absolute expert range `[e_start,
    /// e_start+e_count)` on `stream`, atomically accumulating into the shared fixed-point
    /// `acc` row. Drain it with [`launch_moe_acc_drain`] once every range has landed.
    ///
    /// `acc` is `hidden` u64 per token row — ONE row per row, not `e·hidden`. Ranges on
    /// DIFFERENT streams may accumulate concurrently and the result is unchanged, because
    /// integer addition is associative; that is the whole reason this is not an f32 slab plus
    /// a reduce.
    ///
    /// `nrow` token rows (1 or 2) share ONE read of the expert weights — the batched verify
    /// pass a speculative decode needs. Every buffer puts the token row FASTEST:
    /// `x[t·hidden + i]`, `h[(e·nrow + t)·inter + j]`, `wexpert[e·nrow + t]`,
    /// `acc[t·hidden + o]`. `wexpert[e·nrow + t] == 0` means row `t` did not route to expert
    /// `e`, which is how the caller passes the UNION of two tokens' picks with no mask.
    ///
    /// At `nrow == 1` every one of those indices collapses to the single-row form, so the
    /// shipping decode path's layout and arithmetic are unchanged.
    ///
    /// # Safety
    /// Every device pointer (`descs`/codebooks/`wexpert`/`x`/`h`/`acc`) must outlive
    /// `stream`'s completion — await its [`Signal`](crate::gpustream::Signal), and each must
    /// own `nrow` rows in the layout above.
    launch_moe_expert_range => rivoli_moe_expert_range(MoeVq { range: MoeRange { x, descs, h, wexpert, acc, span: MoeSpan { hidden: hidden as i32, inter: inter as i32, e_start: e_start as i32, e_count: e_count as i32 } }, cb: [gate_cb, up_cb, down_cb] }, nrow as i32, stream), "moe_expert_range" (
        x: *const f32,
        hidden: usize as i32,
        inter: usize as i32,
        e_start: usize as i32,
        e_count: usize as i32,
        descs: *const ExpertDesc,
        gate_cb: *const u16,
        up_cb: *const u16,
        down_cb: *const u16,
        wexpert: *const f32,
        h: *mut f32,
        acc: *mut u64,
        nrow: usize as i32,
        stream: *mut c_void,
    );

    /// int4 counterpart of [`launch_moe_expert_range`]: gate/up + down for the absolute
    /// range `[e_start, e_start+e_count)` on `stream`, decoding int4 (f32 group scales).
    /// `descs` are [`ExpertDesc`]; contributions land in the same fixed-point `acc` row,
    /// so int4 and VQ experts of one layer mix freely within a batch.
    ///
    /// # Safety
    /// Every device pointer (`descs`/packed weights/`wexpert`/`x`/`h`/`acc`) must
    /// outlive `stream`'s completion — await its [`Signal`](crate::gpustream::Signal).
    launch_moe_expert_range_i4 => rivoli_moe_expert_range_i4(MoeRange { x, descs, h, wexpert, acc, span: MoeSpan { hidden: hidden as i32, inter: inter as i32, e_start: e_start as i32, e_count: e_count as i32 } }, nrow as i32, stream), "moe_expert_range_i4" (
        x: *const f32,
        hidden: usize as i32,
        inter: usize as i32,
        e_start: usize as i32,
        e_count: usize as i32,
        descs: *const ExpertDesc,
        wexpert: *const f32,
        h: *mut f32,
        acc: *mut u64,
        nrow: usize as i32,
        stream: *mut c_void,
    );

    /// DeepSeek-V4 counterpart of [`launch_moe_expert_range_i4`]: FP4 experts (e2m1 nibbles,
    /// one e8m0 scale per 32 weights along the reduction dim) for the descriptor range
    /// `[e_start, e_start+e_count)` on `stream`. Contributions land in the same fixed-point
    /// `acc` row, so this shares [`launch_moe_acc_drain`] with the other two formats.
    ///
    /// **`x` must already be fp8-quantized** by [`launch_act_quant_f8`] — V4 quantizes the
    /// activation in front of every quantized `Linear` and this path cannot do it per output
    /// row (see `crates/kernels/src/activation.rs::act_quant_f8`). The `h` re-quantization between the two passes IS
    /// done here, because forgetting it is silent.
    ///
    /// `n_desc` is the length of the `descs` array. It exists because `.f4` holds
    /// `n_experts` blocks and **no shared block** — V4's shared expert is fp8 e4m3 at 128x128
    /// and stays resident — unlike `.vq3`/`.i4`, which hold `n_experts + 1` with the shared
    /// expert last. An index one past the end there reads the wrong expert; here it reads
    /// something that is not e2m1 nibbles at all, i.e. the wrong ARITHMETIC.
    ///
    /// `swiglu_limit` comes from the config (`10.0`); the launcher refuses every value that
    /// would disable the clamp — `<= 0`, NaN and `+/-inf` — because an
    /// unclamped SwiGLU on this path is a known silent defect, not a configuration.
    ///
    /// # Safety
    /// Every device pointer (`descs`/packed weights/`wexpert`/`x`/`h`/`acc`) must outlive
    /// `stream`'s completion — await its [`Signal`](crate::gpustream::Signal).
    ///
    /// **`wexpert` and `h` are indexed by the DESCRIPTOR index — whatever placement the
    /// caller chose for `descs` — not by position within `[e_start, e_start+e_count)`.**
    /// (`f4gpu::routed_experts` writes launch order since 2026-08-07; the GLM twins'
    /// callers write absolute ids.) So both must be sized for `n_desc`, not for `e_count`:
    /// `wexpert` is `n_desc·nrow` f32 and `h` is `n_desc·nrow·inter` f32. A caller that read
    /// these as range-relative and allocated `e_count` of them would run off the end the first
    /// time it passed `e_start > 0`, which is the first thing a two-stream pipeline does.
    /// `x` is `nrow` rows of `hidden` f32 and `acc` is `nrow` rows of `hidden` u64.
    ///
    /// `x` and `h` must be **16-byte aligned**, and this is UNCHECKED: `dot_f4_wave_r`'s fast
    /// path gates on the WEIGHT row's 4-byte alignment and then issues `float4` loads on the
    /// activation regardless, so a misaligned `x` faults rather than falling back to the scalar
    /// tail. Every `DeviceBuf` allocation satisfies it (`hipMalloc`); a pointer into the middle
    /// of one need not.
    ///
    /// `x` and `h` must not ALIAS: both are `__restrict__` in the kernel.
    launch_moe_expert_range_f4 => rivoli_moe_expert_range_f4(MoeF4 { range: MoeRange { x, descs, h, wexpert, acc, span: MoeSpan { hidden: hidden as i32, inter: inter as i32, e_start: e_start as i32, e_count: e_count as i32 } }, limit: swiglu_limit }, DescRows { n_desc: n_desc as i32, nrow: nrow as i32 }, stream), "moe_expert_range_f4" (
        x: *const f32,
        hidden: usize as i32,
        inter: usize as i32,
        e_start: usize as i32,
        e_count: usize as i32,
        n_desc: usize as i32,
        descs: *const ExpertDescF4,
        wexpert: *const f32,
        swiglu_limit: f32,
        h: *mut f32,
        acc: *mut u64,
        nrow: usize as i32,
        stream: *mut c_void,
    );

    /// **DeepSeek-V4's k-row speculative verify** — [`launch_moe_expert_range_f4`]'s arithmetic
    /// at `nrow = k` token rows through ONE read of each expert's weights, `k` in `1..=4`
    /// (1003 outside it; the C-twin launcher above refuses `nrow > 1` at the same code, and its
    /// bit-identity row pins that).
    ///
    /// Same ABI, same 1001–1006 refusals, same between-pass fp8 `h` re-quantization and the
    /// same `wexpert`/`h` layout as [`launch_moe_expert_range_f4`] — **both indexed by the
    /// ABSOLUTE descriptor id, so both are sized for `n_desc` and not for `e_count`**. The one
    /// difference is that `nrow` picks the `R = k` instantiation of each pass instead of being
    /// fixed at 1. Token `t`'s activation is `x[t·hidden ..]`; descriptor `e`'s routing weight
    /// for token `t` is `wexpert[e·k + t]` (exactly `0` where token `t` did not route to `e` —
    /// run the UNION of the `k` tokens' experts as one range); `h` row `e·k + t` holds that
    /// pair's `inter` fp8-quantized activations; token `t` accumulates into
    /// `acc[t·hidden + o]`.
    ///
    /// Row `t`'s accumulator words and drained value are BIT-IDENTICAL to an `nrow = 1` launch
    /// over token `t` alone: each row's dots keep `R = 1`'s order, the between-pass quantize is
    /// per row, and the fixed-point add is an integer, so arrival order is moot
    /// (`kernel_rows_moe_f4.rs`). Draining `k` tokens takes
    /// [`launch_moe_expert_range_f4_situ_f32`]'s form —
    /// `launch_moe_acc_drain_to(out, acc, n = k·hidden, rows = lanes)`, `out` being `k·hidden`
    /// f32 with token `t` at `t·hidden` and lane `l` at `acc + l·k·hidden`.
    ///
    /// # Safety
    /// [`launch_moe_expert_range_f4`]'s alignment, aliasing and stream-lifetime contract, with
    /// its buffers widened by `nrow`: `x` is `nrow·hidden` f32, `wexpert` `>= (e_start +
    /// e_count)·nrow` f32, `h` `>= (e_start + e_count)·nrow·inter` f32, `acc` `nrow·hidden`
    /// u64.
    launch_moe_expert_range_f4_batch => rivoli_moe_expert_range_f4_batch(MoeF4 { range: MoeRange { x, descs, h, wexpert, acc, span: MoeSpan { hidden: hidden as i32, inter: inter as i32, e_start: e_start as i32, e_count: e_count as i32 } }, limit: swiglu_limit }, DescRows { n_desc: n_desc as i32, nrow: nrow as i32 }, stream), "moe_expert_range_f4_batch" (
        x: *const f32,
        hidden: usize as i32,
        inter: usize as i32,
        e_start: usize as i32,
        e_count: usize as i32,
        n_desc: usize as i32,
        descs: *const ExpertDescF4,
        wexpert: *const f32,
        swiglu_limit: f32,
        h: *mut f32,
        acc: *mut u64,
        nrow: usize as i32,
        stream: *mut c_void,
    );

    /// **The routed PREFILL's expert range** — [`launch_moe_expert_range_f4_batch`] with each
    /// descriptor one expert over its own tile of `nrow` prompt rows instead of every descriptor
    /// sharing the same `nrow` rows. Descriptor `e`'s tile is `rows[e·nrow .. (e+1)·nrow]`: pass
    /// 1 reads those rows of `x` (the whole prompt's fp8-quantized activation, `hidden` apart)
    /// and pass 2 adds each tile row's output into `acc` at the prompt row it came from.
    /// `wexpert[e·nrow + t]` and `h` row `e·nrow + t` keep the batch's layout; a short tile pads
    /// with weight exactly `0` (its `h` row is then `0`, and it adds nothing that is not `0`).
    ///
    /// Two tile heights, two kernel pairs (anything else is 1003):
    ///
    /// - **`nrow = 8`** (`MOE_GATHER_ROWS`, the `_g8` pair): each tile row's dots, between-pass
    ///   quantize and fixed-point add are the batch kernel's at `R = 8`, so a row's accumulator
    ///   words equal an `nrow = 1` launch of the same experts over that row alone
    ///   (`kernel_rows_moe_f4.rs`).
    /// - **`nrow = 16`** (`MOE_WMMA_ROWS`, the `_w16` pair): the same contract on the matrix
    ///   cores, bf16 WMMA. Products are exact, summation is not the dot kernels', so it is
    ///   scored against an oracle at a measured tolerance (`kernel_moe_f4_w16.rs`), not bitwise.
    ///   gfx1151 only.
    ///
    /// What it buys: one read of an expert's weights per tile of prompt rows routed to it, where
    /// the 4-row verify chunks re-read every expert of their union for about one row each
    /// (2026-12-09: 7608 rows, 320 s prefill).
    ///
    /// # Safety
    /// [`launch_moe_expert_range_f4_batch`]'s contract at `nrow`, except that `x` holds every
    /// row `rows` names (`max(rows) + 1` rows of `hidden` f32) and `acc` holds the same rows of
    /// `hidden` u64; `rows` holds `n_desc · nrow` u32.
    launch_moe_expert_range_f4_gather => rivoli_moe_expert_range_f4_gather(MoeF4Gather { f4: MoeF4 { range: MoeRange { x, descs, h, wexpert, acc, span: MoeSpan { hidden: hidden as i32, inter: inter as i32, e_start: e_start as i32, e_count: e_count as i32 } }, limit: swiglu_limit }, rows }, DescRows { n_desc: n_desc as i32, nrow: nrow as i32 }, stream), "moe_expert_range_f4_gather" (
        x: *const f32,
        hidden: usize as i32,
        inter: usize as i32,
        e_start: usize as i32,
        e_count: usize as i32,
        n_desc: usize as i32,
        descs: *const ExpertDescF4,
        wexpert: *const f32,
        swiglu_limit: f32,
        h: *mut f32,
        acc: *mut u64,
        rows: *const u32,
        nrow: usize as i32,
        stream: *mut c_void,
    );

    /// **Kimi-K3's routed expert range** — the fp4 pair with SiTU-GLU fused and the routing weight
    /// applied AFTER `w2`. `k3-architecture.md` §6, plan §3b; ported from `k3:src/backend/hip.rs`
    /// (M9).
    ///
    /// Four differences from [`launch_moe_expert_range_f4`], each of which passes every length
    /// check if it is got wrong, and each argued at the kernel it lives in (`moe_f4.hip`):
    ///
    /// 1. **`situ_glu`, not `swiglu_clamped`** — and no `swiglu_limit`, because SiTU-GLU's
    ///    saturation is `tanh` inside the function rather than a parameter. The two **betas** are
    ///    refused instead (1006): `<= 0`, NaN and `+/-inf` all fail quietly, `+inf` most quietly of
    ///    all, since `b·tanh(x/b) -> x`.
    /// 2. **The routing weight is applied in pass 2**, to the bf16 `w2` output — `rbf16(dv)·w`, not
    ///    `rbf16(dv·w)`. The reference is `moe_infer`'s
    ///    `.type(topk_weight.dtype).mul_(topk_weight).sum(dim=1)` on the expert's full output.
    ///    `w2` is linear, so this looks like a free reassociation of V4's fold; it is not, because a
    ///    bf16 store sits between the passes and pass 2 sums in fixed point.
    /// 3. **TWO launches, not three.** No `act_quant_f8` between the passes: K3's `w2` takes a plain
    ///    fp32 activation (§6's `k3_matmul_mxfp4(edn, act, ...)`), where V4's fp8 `Linear`
    ///    quantizes its own input. Quantizing here would add an error the reference does not have.
    /// 4. **`expert_in` is the LATENT width** (3584), not `cfg.hidden` (7168) — the experts run in
    ///    latent space, and it is both `w1`/`w3`'s reduction dim and `w2`'s output dim. S1a item 3
    ///    renamed the k3 tree's Rust expert-geometry layer to `expert_in` for this distinction; a
    ///    caller binding `cfg.hidden` positionally here computes a wrong row and is refused by
    ///    nothing.
    ///
    /// `acc` is the latent-wide accumulator [`launch_moe_acc_drain_to`] drains, not the residual.
    ///
    /// # Safety
    /// `x` is `expert_in` live f32 and **16-byte aligned** (an unchecked obligation of the `float4`
    /// loads in `dot_f4_wave_r`, exactly as the fp8 twin requires). `descs` is `n_desc`
    /// `ExpertDescF4`, whose spans must cover `inter x expert_in` fp4 weights and their group-32
    /// scales. `wexpert` is `>= e_start + e_count` f32, `h` is `>= (e_start + e_count) * inter` f32,
    /// `acc` is `expert_in` u64. All outlive `stream`'s completion; `stream` is a live
    /// `hipStream_t`, or null for the default stream.
    ///
    /// **`h` must be 16-byte aligned too, and it is the one a caller is likely to get wrong.** Pass
    /// 2 issues the same `float4` loads on `h_in + e * inter`, so a caller that sub-slices `h` out
    /// of a shared per-layer scratch arena at an unaligned offset faults inside `dot_f4_wave_r`
    /// rather than falling back to the scalar tail — and only at the real widths, where
    /// `inter >= 256` enters the fast path. `x` and `h` must also **not alias**: both are
    /// `__restrict__` in the kernel. Both sentences are in the fp8 twin's doc and were dropped from
    /// this one; restored 2026-08-12 by review, and no fixture allocates `h` unaligned, so neither
    /// has a negative test.
    ///
    /// `nrow` must be 1 (guard 1003) — K3 has no speculative decode (`num_nextn_predict_layers` is
    /// 0), and pass 1 is the one kernel of the pair that is NOT row-templated, so `nrow > 1` is a
    /// two-kernel change rather than a parameter. (2026-12-01: the shared fp4 bodies are
    /// row-generic now — [`launch_moe_expert_range_f4_situ_f32`] instantiates R = 2..=4 — but
    /// this pair stays R = 1, held there by its C twin's 1003 in the bit-identity gate.)
    launch_moe_expert_range_f4_situ => rivoli_moe_expert_range_f4_situ(MoeF4Situ { range: MoeRange { x, descs, h, wexpert, acc, span: MoeSpan { hidden: expert_in as i32, inter: inter as i32, e_start: e_start as i32, e_count: e_count as i32 } }, b1, b2 }, DescRows { n_desc: n_desc as i32, nrow: nrow as i32 }, stream), "moe_expert_range_f4_situ" (
        x: *const f32,
        expert_in: usize as i32,
        inter: usize as i32,
        e_start: usize as i32,
        e_count: usize as i32,
        n_desc: usize as i32,
        descs: *const ExpertDescF4,
        wexpert: *const f32,
        b1: f32,
        b2: f32,
        h: *mut f32,
        acc: *mut u64,
        nrow: usize as i32,
        stream: *mut c_void,
    );

    /// **Inkling-2's fp32-latent MXFP4 routed-expert range** — [`launch_moe_expert_range_f4_situ`]
    /// without Kimi-K3's between-pass `rbf16` rounding on `h` and `dv`. Same ABI, same guards
    /// (1001–1006), same `.f4` storage, zero extra bandwidth — except that `nrow` is `1..=4`
    /// (1003 outside it), for the k-row speculative verify.
    ///
    /// **`nrow = k` token rows through ONE read of each expert's weights.** Token `t`'s
    /// activation is `x[t·expert_in ..]`; descriptor `e`'s routing weight for token `t` is
    /// `wexpert[e·k + t]` (expert-major, token-minor; exactly `0` where token `t` did not route
    /// to `e`, which skips it — run the UNION of the `k` tokens' experts as one range); `h` row
    /// `e·k + t` holds that pair's `inter` activations; token `t` accumulates into
    /// `acc[t·expert_in + o]`. Row `t`'s accumulator words are BIT-IDENTICAL to an `nrow = 1`
    /// launch on token `t` alone over the same range (the per-row dots keep `R = 1`'s order and
    /// the fixed-point add is an integer, so arrival order is moot; `kernel_rows_moe_f4.rs`).
    ///
    /// **Draining `k` tokens:** each accumulator lane is `k·expert_in` words, so drain with
    /// `launch_moe_acc_drain_to(out, acc, n = k·expert_in, rows = lanes)`, `out` being
    /// `k·expert_in` f32 (token `t` at `t·expert_in`), and place lane `l` at `acc + l·k·expert_in`
    /// — the drain sums `rows` words at stride `n`, and its per-element f64 conversion does not
    /// depend on `n`, so token `t`'s drained value is the `k = 1` drain's.
    ///
    /// # Safety
    /// [`launch_moe_expert_range_f4_situ`]'s alignment and stream-lifetime contract, with its
    /// buffers widened by `nrow`: `x` is `nrow·expert_in` f32, `wexpert` `>= (e_start +
    /// e_count)·nrow` f32, `h` `>= (e_start + e_count)·nrow·inter` f32, `acc` `nrow·expert_in`
    /// u64.
    launch_moe_expert_range_f4_situ_f32 => rivoli_moe_expert_range_f4_situ_f32(MoeF4Situ { range: MoeRange { x, descs, h, wexpert, acc, span: MoeSpan { hidden: expert_in as i32, inter: inter as i32, e_start: e_start as i32, e_count: e_count as i32 } }, b1, b2 }, DescRows { n_desc: n_desc as i32, nrow: nrow as i32 }, stream), "moe_expert_range_f4_situ_f32" (
        x: *const f32,
        expert_in: usize as i32,
        inter: usize as i32,
        e_start: usize as i32,
        e_count: usize as i32,
        n_desc: usize as i32,
        descs: *const ExpertDescF4,
        wexpert: *const f32,
        b1: f32,
        b2: f32,
        h: *mut f32,
        acc: *mut u64,
        nrow: usize as i32,
        stream: *mut c_void,
    );

    /// **Inkling-2 Small's routed expert range** — the K3 pair's SiTU-GLU arithmetic at
    /// MXFP8's weight format: one e4m3 value per byte with ONE raw ue8m0 exponent per 32
    /// values along the reduction dim, ROW-wise `[1, 32]` (`inkling_dequant::Mxfp8`, trap T1:
    /// the scale byte is an exponent, not an e4m3 code — decoded as e4m3, `0x80` would be
    /// `-0` and `0x70` would be `224`).
    ///
    /// Everything else is [`launch_moe_expert_range_f4_situ`]'s contract, because MXFP8's
    /// group is 32 columns like fp4's: the same 1001/1002/1003/1004/1006 refusals, the same
    /// ABSOLUTE-index `wexpert`/`h` layout — indexed by descriptor id, never by position
    /// within the range, so a caller that sized either by `e_count` runs off the end the first
    /// time it passes `e_start > 0` — the same 16-byte alignment of `x` and `h` on `dot_mxfp8_wave`'s
    /// dword loads — and the same ban on `x`/`h` aliasing.
    ///
    /// Two differences, both at the kernel:
    ///
    /// 1. **`h` stays f32 between the passes.** The fp4 pair rounds it through `rbf16`
    ///    because K3's `w2` takes a bf16 latent; Inkling-2's experts run fp32, so the
    ///    truncation would be an error the reference does not have.
    /// 2. **The routing weight lands on pass 2's f32 output**, `fixed(dv·w)`, skipping
    ///    `w == 0` — K3's placement without the bf16 store in front of it.
    ///
    /// The experts run in the model's own width, so `expert_in` here IS the hidden width
    /// (Small: 4608) — unlike the K3 twin's 3584-wide latent. Binding `inter` positionally
    /// swaps two numbers nothing type-checks.
    ///
    /// `nrow` must be 1 (guard 1003): pass 1 is not row-templated.
    ///
    /// # Safety
    /// `x` is `expert_in` live f32, **16-byte aligned**; `descs` is `n_desc` `ExpertDescF4`
    /// whose spans cover `inter × expert_in` e4m3 weights and their group-32 ue8m0 scales;
    /// `wexpert` is `>= e_start + e_count` f32; `h` is `>= (e_start + e_count) · inter` f32,
    /// **also 16-byte aligned**; `acc` is `expert_in` u64. All outlive `stream`'s completion.
    launch_moe_expert_range_mxfp8_situ => rivoli_moe_expert_range_mxfp8_situ(MoeF4Situ { range: MoeRange { x, descs, h, wexpert, acc, span: MoeSpan { hidden: expert_in as i32, inter: inter as i32, e_start: e_start as i32, e_count: e_count as i32 } }, b1, b2 }, DescRows { n_desc: n_desc as i32, nrow: nrow as i32 }, stream), "moe_expert_range_mxfp8_situ" (
        x: *const f32,
        expert_in: usize as i32,
        inter: usize as i32,
        e_start: usize as i32,
        e_count: usize as i32,
        n_desc: usize as i32,
        descs: *const ExpertDescF4,
        wexpert: *const f32,
        b1: f32,
        b2: f32,
        h: *mut f32,
        acc: *mut u64,
        nrow: usize as i32,
        stream: *mut c_void,
    );

    /// Fused on-the-fly Wave32 11-bit 4-state-ILP rANS decompression + MXFP8 SiTU MoE range.
    ///
    /// Reads compressed `FMX8` records directly from `descs[e].gate_packed` with zero
    /// intermediate scratch VMM traffic, producing bit-identical outputs to
    /// [`launch_moe_expert_range_mxfp8_situ`] for `expert_in` and `inter` multiples of 128.
    ///
    /// # Safety
    /// Same contract as [`launch_moe_expert_range_mxfp8_situ`], except each descriptor's
    /// `gate_packed` points to a valid `FMX8` record for `(expert_in, inter)`.
    launch_moe_expert_range_mxfp8_rans_situ => rivoli_moe_expert_range_mxfp8_rans_situ(MoeF4Situ { range: MoeRange { x, descs, h, wexpert, acc, span: MoeSpan { hidden: expert_in as i32, inter: inter as i32, e_start: e_start as i32, e_count: e_count as i32 } }, b1, b2 }, DescRows { n_desc: n_desc as i32, nrow: nrow as i32 }, stream), "moe_expert_range_mxfp8_rans_situ" (
        x: *const f32,
        expert_in: usize as i32,
        inter: usize as i32,
        e_start: usize as i32,
        e_count: usize as i32,
        n_desc: usize as i32,
        descs: *const ExpertDescF4,
        wexpert: *const f32,
        b1: f32,
        b2: f32,
        h: *mut f32,
        acc: *mut u64,
        nrow: usize as i32,
        stream: *mut c_void,
    );

    /// **Inkling 2 Mini's native NVFP4 routed-expert range** — the vendor's e2m1 codes under one
    /// e4m3 scale per 16 columns (`inkling_dequant::Nvfp4`), each projection's dot multiplied by
    /// its per-expert factor `amax / denom`, which the kernel derives from the 16-byte tail each
    /// `.nvfp4` block carries right after `down`'s scales (`quant::nvfp4`). Everything else is
    /// [`launch_moe_expert_range_mxfp8_situ`]'s contract: the same 1001–1006 refusals (the
    /// group-32 width check is stricter than NVFP4's 16 and Mini's widths pass it), the same
    /// absolute-index `wexpert`/`h`, the same 16-byte alignment of `x` and `h`, `h` f32 between
    /// the passes, the routing weight on pass 2's output, `nrow == 1`.
    ///
    /// # Safety
    /// [`launch_moe_expert_range_mxfp8_situ`]'s, with each descriptor's spans covering
    /// `inter × expert_in` NVFP4 codes and their per-16 e4m3 scales, and `down_scale` followed by
    /// the block's four-f32 tail.
    launch_moe_expert_range_nvfp4_situ => rivoli_moe_expert_range_nvfp4_situ(MoeF4Situ { range: MoeRange { x, descs, h, wexpert, acc, span: MoeSpan { hidden: expert_in as i32, inter: inter as i32, e_start: e_start as i32, e_count: e_count as i32 } }, b1, b2 }, DescRows { n_desc: n_desc as i32, nrow: nrow as i32 }, stream), "moe_expert_range_nvfp4_situ" (
        x: *const f32,
        expert_in: usize as i32,
        inter: usize as i32,
        e_start: usize as i32,
        e_count: usize as i32,
        n_desc: usize as i32,
        descs: *const ExpertDescF4,
        wexpert: *const f32,
        b1: f32,
        b2: f32,
        h: *mut f32,
        acc: *mut u64,
        nrow: usize as i32,
        stream: *mut c_void,
    );

    /// Drain the fixed-point MoE accumulator into the residual:
    /// `x[o] += gain·(Σ_r acc[r][o])·2⁻⁴⁴`, resetting `acc` to zero for the next layer.
    ///
    /// `rows` is ONE ROW PER STREAM, not per expert. Every expert on a given stream shares a
    /// row; separate streams get separate rows because sharing one measured +825 µs on a
    /// 6-miss layer — same atomic count as a 0-miss layer, so the cost was cache lines
    /// bouncing between queues, not the atomics themselves.
    ///
    /// This IS the residual add on a MoE layer — it replaces [`launch_vadd`] there rather
    /// than running before it, so the convert costs no extra pass and needs no barrier of
    /// its own: the end-of-layer `device_sync` already stands between this and the next
    /// layer's first atomic.
    ///
    /// # Safety
    /// `x` and `acc` hold `n` f32 / `n` u64; EVERY stream that accumulated into `acc` must
    /// already have completed.
    launch_moe_acc_drain => rivoli_moe_acc_drain_s(AccDrain { to: AccDrainTo { out: x, acc, n: n as i32, rows: rows as i32 }, gain }, stream), "moe_acc_drain" (
        x: *mut f32,
        acc: *mut u64,
        n: usize as i32,
        rows: usize as i32,
        gain: f32,
        stream: *mut c_void,
    );

    /// Drain the fixed-point MoE accumulator into a SEPARATE buffer:
    /// `out[o] = (Σ_r acc[r][o])·2⁻⁴⁴`, resetting `acc` for the next layer.
    ///
    /// **For Kimi-K3, whose MoE block does not end at the residual.** Its routed sum lives in a
    /// 3584-wide latent that must be RMSNormed as an AGGREGATE and up-projected to 7168 before it
    /// can be added to anything — so the sum has to be intercepted, not folded in.
    ///
    /// [`launch_moe_acc_drain`] is the right kernel for GLM and V4 and the wrong one here. The ONE
    /// difference the code cannot show — `=` against `+=` — is argued at `kernels/moe.hip`; the two
    /// kernels now share a templated body, so the rest is not a difference at all.
    ///
    /// **No `gain`, and the sibling's is not an oversight to copy**: a positive scalar applied to
    /// this buffer is erased by the RMSNorm that immediately follows it, so the parameter could not
    /// be used correctly — `kernels/moe.hip` carries the arithmetic. `routed_scaling_factor` is not
    /// it either; that multiplies the router weights inside the sum.
    ///
    /// `n` is the accumulator's row width — `nrow · latent`, and K3's `nrow` is 1. Passing `hidden`
    /// overruns on the LAST row, not the first: with `MOE_ACC_ROWS = 2` and a 3584-wide latent, a
    /// `n = 7168` reads `[0, 7168)` for `r = 0`, which is exactly the whole buffer and in bounds,
    /// then `[7168, 14336)` for `r = 1`, which is entirely outside it. That 2x coincidence between
    /// `hidden/latent` and `rows` is what makes the bug survive the first row.
    ///
    /// # Safety
    /// `out` holds `n` f32 and `acc` holds `rows·n` u64; EVERY stream that accumulated into `acc`
    /// must already have completed. `out` must not alias `acc`, and — unlike the sibling — it does
    /// NOT need to be zeroed first, because this assigns.
    launch_moe_acc_drain_to => rivoli_moe_acc_drain_to_s(AccDrainTo { out, acc, n: n as i32, rows: rows as i32 }, stream), "moe_acc_drain_to" (
        out: *mut f32,
        acc: *mut u64,
        n: usize as i32,
        rows: usize as i32,
        stream: *mut c_void,
    );

    // ── mHC — the multi-copy residual ───────────────────────────────────────────────────────

    /// `model.py::Block.hc_pre` over `s` tokens: reduce the `hc` residual copies to one with
    /// Sinkhorn-normalised learned weights, and emit the `post`/`comb` the matching
    /// [`launch_hc_post`] consumes.
    ///
    /// `iters` is `hc_sinkhorn_iters` from the config. Passing it from the config schema rather
    /// than baking it in is what keeps the count from drifting from `config.json`; what the tests
    /// here prove is that the parameter is LIVE (2 and 20 disagree).
    ///
    /// > **CORRECTED 2026-08-07.** This said a numerical comparison *cannot* gate the exact
    /// > value, "at 20 passes a 4x4 positive matrix is far past convergence, so 19 and 20
    /// > agree bit-for-bit". True of the toy fixture, false of the checkpoint — 19 vs 20
    /// > moves 39,893/53,248 of `L0.pre.ffn_norm_out` there. A real-weights golden would
    /// > gate the count; the toy fixture these kernel tests run on cannot. Measurement in
    /// > `tests/v4_oracle_targeted.rs::sinkhorn_has_converged_long_before_iteration_20`.
    ///
    /// `hc` is checked against the kernel's `HC_MULT`, not merely passed: `mix_hc = (2+hc)·hc`
    /// is how the mHC weights are packed on disk, so a mismatch is a different checkpoint.
    ///
    /// # Safety
    /// `h` is `s · hc · dim` f32, `fnw` is `(2+hc)·hc` rows of `hc·dim`, `scale` is 3 and
    /// `base` is `(2+hc)·hc`. Outputs: `y` `s·dim`, `post` `s·hc`, `comb` `s·hc·hc`. All must
    /// outlive `stream`'s completion — await its
    /// [`Signal`](crate::gpustream::Signal) — and no output may alias `h`, which is
    /// `__restrict__` in the kernel.
    launch_hc_pre => rivoli_hc_pre(Rows(s as i32), hc as i32, HcPre { h, fnw, scale, base, y, post, comb, dim: dim as i32, iters: iters as i32, norm_eps, hc_eps }, stream), "hc_pre" (
        h: *const f32,
        fnw: *const f32,
        scale: *const f32,
        base: *const f32,
        s: usize,
        hc: usize,
        dim: usize,
        iters: usize,
        norm_eps: f32,
        hc_eps: f32,
        y: *mut f32,
        post: *mut f32,
        comb: *mut f32,
        stream: *mut c_void,
    );

    /// `model.py::Block.hc_post`: expand the sublayer output `x` back to `hc` residual copies,
    /// mixing the pre-sublayer `residual` through `comb`.
    ///
    /// `comb` is indexed `[source, dest]`. Transposing it leaves every output row a
    /// combination of the same vectors, so no magnitude or norm check can see it.
    ///
    /// # Safety
    /// `x` is `s·dim` f32, `residual` and `y` are `s·hc·dim`, `post` is `s·hc`, `comb` is
    /// `s·hc·hc`. All must outlive `stream`'s completion — await its
    /// [`Signal`](crate::gpustream::Signal).
    ///
    /// **`y` must not alias `residual`.** An in-place residual expansion is the obvious thing to
    /// want and it is wrong twice over: the two are `__restrict__`, and thread `i` writes
    /// `y[i]` while other threads are still reading every source copy of `residual`, with no
    /// barrier between them.
    launch_hc_post => rivoli_hc_post(hc as i32, HcPost { x, residual, post, comb, y, s: s as i32, dim: dim as i32 }, stream), "hc_post" (
        x: *const f32,
        residual: *const f32,
        post: *const f32,
        comb: *const f32,
        s: usize,
        hc: usize,
        dim: usize,
        y: *mut f32,
        stream: *mut c_void,
    );

    /// `Block.hc_head` (model.py:709-716): collapse `[s, hc, dim]` to `[s, dim]`, bf16-rounded.
    ///
    /// Two kernels on one stream, so no host sync sits between them. `pre` is `s * hc` f32 of
    /// SCRATCH — the gate vector — and is written before it is read.
    ///
    /// # Safety
    /// `h` is `s * hc * dim` live f32; `fnw` is `hc * hc * dim`; `base` is `hc`; `scale` is 1;
    /// `pre` is `s * hc` writable; `y` is `s * dim` writable. None aliases another (every kernel
    /// parameter is `__restrict__`) and all outlive `stream`'s completion. `stream` is a live
    /// `hipStream_t`, or null for the default stream.
    launch_hc_head_collapse => rivoli_hc_head_collapse(HcHeadGate { h, fnw, base, scale, pre, s: s as i32, hc: hc as i32, dim: dim as i32, eps, hc_eps }, y, stream), "hc_head_collapse" (
        h: *const f32,
        fnw: *const f32,
        base: *const f32,
        scale: *const f32,
        pre: *mut f32,
        y: *mut f32,
        s: usize as i32,
        hc: usize as i32,
        dim: usize as i32,
        eps: f32,
        hc_eps: f32,
        stream: *mut c_void,
    );

    // ── Gated Residual — Qwen3.8-Flash-Next's residual stream (S3) ──────────────────────────

    /// **The read half of one Gated Residual sublayer wrapper** — collapse an `n_r`-wide residual
    /// stream through a per-element gate and emit the `n_r` inject scales (TR Eq. 32-33 =
    /// MOD:941-969). `kernels/residual.hip`'s last section (tag `archive/hip-kernels`) carries the arithmetic and the four
    /// measured defects.
    ///
    /// `rhat` and `mix` are `[n_r][dim]`, `inject` is `[n_r]`, `x` is `[dim]` and `scale` is
    /// `[n_r]`.
    ///
    /// **NOT [`launch_hc_pre`], and the difference is structural rather than numeric.** V4 runs
    /// Sinkhorn-normalised mHC with an `n_r x n_r` branch-mixing comb and `hc_sinkhorn_iters`; TR
    /// §2.2 pp.10-11 derives GR by dropping that operator outright, and CKPT carries no `n_r x n_r`
    /// tensor to feed one (trap T9). `hc_pre` also emits a `comb` this model has nothing to do
    /// with.
    ///
    /// `rhat` is the NORMED stream and `mix` is `input_mix_weight_up`'s **pre-sigmoid** output;
    /// `inject` is `block_inject_weight`'s, pre-sigmoid AND pre-division. The gate wraps `mix`,
    /// the collapse is a MEAN over `n_r` (not a sum — 3.000e0 apart, and it compounds over 48
    /// layers), and the `1/n_r` in the scale goes INSIDE the sigmoid, which is measured from the
    /// reference's own capture rather than read off Eq. 33.
    ///
    /// `n_r` above 64 is refused (1003): it is `hc_count`, 4 here, and the scale row is written by
    /// one block's first threads — `hc_lowrank` (320) and `hc_width` (10240) are each one config
    /// field away and each larger.
    ///
    /// # Safety
    /// `rhat` and `mix` are `n_r · dim` f32, `inject` is `n_r`, `x` is `dim` writable and `scale`
    /// is `n_r` writable; all five are device buffers outliving `stream`'s completion and **none
    /// may alias another** — every parameter is `__restrict__` in the kernel, so that covers `x`
    /// against `rhat` as well as the two outputs against each other. `stream` is a live
    /// `hipStream_t`, or null for the default stream.
    launch_gated_residual_collapse_f32 => rivoli_gated_residual_collapse_f32(GatedResidual { rhat, mix, inject, x, scale, n_r: n_r as i32, dim: dim as i32 }, stream),
    "gated_residual_collapse_f32" (
        rhat: *const f32,
        mix: *const f32,
        inject: *const f32,
        n_r: usize,
        dim: usize,
        x: *mut f32,
        scale: *mut f32,
        stream: *mut c_void,
    );

    // ── Block Attention Residuals — Kimi-K3's residual mixer (M9) ───────────────────────────

    /// Kimi-K3's Block Attention Residual fold: `out = softmax(<RMSNorm(src_s), fold>) @ src`.
    /// Ported from `k3:src/backend/hip.rs` (M9).
    ///
    /// `src` is `[tokens][nsrc][n]` and `out` is `[tokens][n]`. The softmax mixes the sources
    /// **unnormalised** — `kernels/residual.hip` (at tag `archive/hip-kernels`) carries the argument and the defect that prices
    /// it.
    ///
    /// **`src_stride` is the element distance between tokens in `src`, and it is NOT `nsrc·n`.**
    /// `k3-architecture.md` §3 sizes the arena at `[T][9][hidden]` — nine slots per token whatever
    /// the current depth — so a caller with that layout passes `9·n` while the live stack is
    /// `nsrc·n`. A stride below `nsrc·n` is refused (1005): it would overlap consecutive tokens.
    ///
    /// `nsrc` outside `1..=16` is refused (1003) rather than clamped, because a stack larger than
    /// one snapshot per `attn_res_block_size` layers plus the prefix sum means the caller's block
    /// bookkeeping is wrong, and an EMPTY stack means §3's layer-level emptiness guard went
    /// missing. Neither is a case this kernel should quietly define.
    ///
    /// # Safety
    /// `src` is `tokens·nsrc·n` f32, `fold` is `n` f32 and `out` is `tokens·n` f32, all live until
    /// the next [`device_sync`]. `out` must NOT alias `src`: every thread reads all `nsrc` sources
    /// for its column after the block has already written scores, and a caller aliasing them would
    /// have the mixing loop read values it has itself overwritten.
    launch_attn_res => rivoli_attn_res(Rows(tokens as i32), AttnRes { src, fold, out, src_stride: src_stride as u64, nsrc: nsrc as i32, n: n as i32, eps }), "attn_res" (
        src: *const f32,
        fold: *const f32,
        tokens: usize,
        nsrc: usize,
        n: usize,
        src_stride: usize,
        eps: f32,
        out: *mut f32,
    );
}
// jscpd:ignore-end
