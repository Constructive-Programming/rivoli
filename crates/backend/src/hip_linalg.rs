//! The PRIMITIVE half of the HIP ABI wall: one launch per matvec, matmul, embedding row or
//! elementwise op — each one an operator the model graph names, taking buffers and extents
//! and nothing model-shaped. The activation family (gates, quantizers, norms, RoPE) is
//! `hip_activation.rs` since 2026-11-18, split by kernel family to match `src/launch/`.
//!
//! Split out of `hip.rs` 2026-08-15 under the 800-line file ceiling. It is a move: every
//! declaration below is byte-identical to the one it replaced, in the same `launchers!` DSL,
//! and `hip.rs` re-exports this module, so `rivoli_backend::hip::launch_gemv_fp8` and
//! `waist.rs`'s glob resolve exactly as before. The cut is by cohesion — the other half,
//! `hip_blocks.rs`, holds the launchers that fuse a whole model sub-block, which is a
//! different contract: those take a stream and own their own intermediate buffers, these
//! take one operator's operands.
//!
//! Read `hip.rs` first for the DSL, the descriptor structs and the return-code check; the
//! exemption argument for both invocation files is under this file's opening marker.

use crate::hip::{HashSpan, ensure_hip_status, launchers};
use crate::launch::{
    rivoli_argmax, rivoli_embed_bf16_row_bcast, rivoli_embed_i8_row, rivoli_flag_nonfinite,
    rivoli_fp8_rans_unpack, rivoli_gemm_bf16, rivoli_gemv_bf16, rivoli_gemv_bf16_r4,
    rivoli_gemv_bf16_r8, rivoli_gemv_f32, rivoli_gemv_fp8, rivoli_gemv_fp8_bf16,
    rivoli_gemv_fp8_r4, rivoli_gemv_fp8_r8, rivoli_gemv_fp8_rans_table_down,
    rivoli_gemv_fp8_rans_table_gateup, rivoli_gemv_i4, rivoli_gemv_i8, rivoli_gemv_vq,
    rivoli_hash_rows, rivoli_rans_decode, rivoli_vadd, rivoli_vq_encode,
};
use anyhow::Result;
use rivoli_abi::kernarg::{
    Argmax, EmbedBf16, EmbedI8, FlagNonfinite, Fp8RansTable, Fp8RansUnpack, GemmBf16, Gemv,
    GemvFp8, GemvFp8Bf16, InPlaceBinary, RansDecode, Scaled, Vq, VqEncode,
};
use std::ffi::c_void;

// Doc links only. An intra-doc link resolves in the module it is WRITTEN in, so the moment
// the wall became three files every `[`device_sync`]` in these `# Safety` blocks — sixteen of
// them — became an unresolved link, silently: rustdoc warns, and nothing in this workspace
// runs rustdoc. Importing the names is the one-line fix that leaves the prose byte-identical;
// spelling `crate::hip::` into sixteen comments is the same edit made twenty times, and it is
// the safety contract that would carry the noise.
//
// `NULL_STREAM` is in the list for a different reason: `launch_gemv_f32`'s doc has linked to
// it since before the split and the link has never resolved, because the constant lives above
// the backend in `waist.rs` and `hip.rs` had no reason to import it. Naming it here costs
// nothing and closes it. The five `crate::gpustream::Signal` links in `hip_blocks.rs` are the
// same vintage and are NOT closed this way — that path is simply wrong (`Signal` is defined in
// `waist.rs`), so fixing them means editing five `# Safety` blocks, which is a claim-touching
// edit and does not belong in a file move.
#[allow(unused_imports)]
use crate::{
    NULL_STREAM,
    hip::{device_sync, memcpy_dtod_async},
    hip_blocks::launch_moe_acc_drain,
};

// jscpd:ignore-start
//
// EXEMPT FROM THE DUPLICATION GATE — the declarations below, and nothing else in this file.
//
// > **SPLIT AGAIN 2026-11-18, by kernel family.** The activation family (gates, quantizers,
// > norms, RoPE) moved to `hip_activation.rs`, and with it most of the EXAMPLES below — the
// > `swiglu`/`rmsnorm_single` pairs, the `act_quant_f8`/`act_quant_f4_rotated` collision, the
// > `logit_softcap`/`sigmoid_gate` doc incident. The argument is unchanged and is the
// > argument for every invocation file; read its examples as being about the wall, wherever
// > they now sit. RE-MEASURED that day with this file's and `hip_activation.rs`'s markers
// > deleted (`npx jscpd -c .jscpd.json --exitCode 7 crates` over a scratch copy): **11
// > clones** — 5 inside this file, 5 inside `hip_activation.rs`, 1 across the two — every
// > one a parameter-list prefix run between two declarations, none of them logic. So both
// > markers are load-bearing; the counts below are the single file's, kept as history.
//
// > **SPLIT 2026-08-15, and the region count went from two to three.** The wall outgrew the
// > 800-line file ceiling, so its one macro invocation became two — the primitives here and
// > the fused blocks in `hip_blocks.rs` — and a marker pair cannot span files. Nothing about
// > the argument below changed: it is the argument for BOTH halves, and `hip_blocks.rs`'s
// > marker carries the collisions specific to that half rather than a second copy of this
// > text. The alternative was to partition the wall by which declarations jscpd happens to
// > see, keeping one half unexempted — that is a gate authoring the architecture, and it
// > would have split `swiglu`/`swiglu_clamped_bf16` and `rmsnorm_single`/`_centered_single`
// > across files precisely because they collide, which is the opposite of why they are
// > documented as pairs.
//
// This is the surviving half of an argument made before Track 2 and re-tested after it. The
// original note exempted two regions, the `extern` block and the wrappers, on two grounds. One
// of them is now obsolete: "every kernel is written out twice, once as a decl and once as a
// wrapper" was true and is what `launchers!` above removed — 1307 code lines to 685, with the
// comment count going UP.
//
// The other ground is unchanged and is why this marker is still here, though the number that
// came with it was wrong and is corrected below.
//
// > **MEASURED 2026-08-06, correcting the inherited claim.** The original note said "roughly 25
// > are DIFFERENT kernels that merely take the same shape — `gemv_fp8`/`i8`/`i4`/`vq` all take
// > `x, packed, scale, o_dim, i_dim, y`". Counted rather than asserted: the declarations below have
// > zero exact duplicates, and exactly ONE PAIR shares even a type sequence under different names
// > (`act_quant_f8` and `act_quant_f4_rotated`, both `*mut f32, i32, i32, *mut c_void`). The `gemv`
// > family does not actually agree: `gemv_vq` takes seven parameters (`indices`, `scales`,
// > `codebook`), `gemv_i4` takes six.
// >
// > **No count of the declarations here, deliberately** (it said "46, 41 when this was written").
// > It went four stale in silence, a fifth the day `launch_moe_acc_drain_to` landed, and a sixth
// > when that kernel's `gain` was deleted — while the argument this marker rests on, below, never
// > depended on it. A hand-maintained tally of the file it sits in bills a line of upkeep to every
// > commit that touches the file and catches nothing.
//
// What jscpd matches is a shared PREFIX, not a shared list. `moe_expert_range` and
// `moe_expert_range_i4` agree on `x, hidden, inter, e_start, e_count, descs` and then diverge.
// Re-measured with the markers deleted: **11 clones, every one a prefix run between two
// adjacent declarations**, none of them logic.
//
// > **RE-MEASURED 2026-08-15, because an inherited count is an unverified one.** Markers
// > deleted, jscpd at `minTokens 15`, twice: **19 clones** over the single file as it stood
// > (18 across these declarations, one inside the `extern` block region `hip.rs` keeps), and
// > **20** over the three files it became — the extra one is a run that was internal before
// > and now crosses the two halves, which is the split showing up in the measurement and
// > nothing else. The shape of the finding is unchanged and is the thing to carry forward:
// > every one is a parameter-list prefix run between two declarations, and not one is logic.
// > The count is the wall growing, not the argument weakening. That 20 → 0 with the markers
// > restored is what says all three regions are load-bearing rather than decorative.
//
// **A named-prefix DSL would work and is still refused.** `@moe_head, gate_cb: …` is a
// tt-muncher away and would save perhaps 40-60 lines across the ~10 launchers sharing a prefix.
// It costs the one property this wall exists for — you could no longer read the C signature off
// the Rust declaration, and "the mirroring IS the contract" is the whole argument for the file.
// The clearest candidate is also the worst one: `moe_expert_range` takes `*const ExpertDesc` and
// `_f4` takes `*const ExpertDescF4` plus an extra `n_desc`, and [`ExpertDescF4`]'s own note says
// dispatching an `.f4` block through the i4 path decodes e2m1 nibbles at the wrong group size
// with **no downstream check that could find it**. Factoring their common prefix behind one name
// moves those two toward each other, which is the opposite of what that separation is for.
//
// **The region is narrower than what it replaced, and deliberately so.** The old markers
// bracketed lines 67-524 and 602-2061 — nearly the whole file. Track 2 moved the code out from
// under them and they stayed where they were, silently exempting whatever had drifted into
// those line ranges. That is the "stale exemption is a hole in the gate" failure happening
// inside the change that was supposed to prevent it. This one is anchored to the macro
// invocation, so anything added outside it is gated.
//
// **What it costs, measured the hard way 2026-08-12.** A live exemption is a hole in the gate
// too, and the doc comments are inside this one. The Glimmer port added `logit_softcap` and
// `sigmoid_gate` here by inserting each item ABOVE an existing one, which detached that item's
// doc; clippy's `missing_safety_doc` caught the orphan both times, and both times it was
// "fixed" by pasting a fresh copy of the doc below rather than by noticing the old one was
// still sitting above the wrong item. Net result, until a review found it: **25 duplicated
// comment lines**, `launch_rope_split_half`'s doc present twice differing by one word, and
// `launch_logit_softcap` carrying THREE concatenated docs with THREE `# Safety` sections — the
// first two describing a `base`/`count`/`stride` buffer and a non-aliasing `g` operand that
// function does not have. A launcher whose stated safety contract belongs to two other kernels
// is worse than one with no comment, because it reads as authority.
//
// Neither gate could see it. jscpd is excluded by this marker; clippy only asks whether a
// `# Safety` section EXISTS. **So inside this region, review is the only duplication gate** —
// and when adding a launcher, put the item immediately under its own doc and re-read the
// launcher above it, because that is the one an insertion breaks.
//
// ── WHICH MODEL USES WHICH KERNEL ───────────────────────────────────────────────────────
//
// Kernels are named for what they DO, not for the model that introduced them. Until
// 2026-08-09 fifteen of them carried a `v4_` prefix and were renamed for their mechanism.
// The model affiliation those prefixes carried is now `tests/kernel_coverage.rs::OWNERS`,
// which maps every launcher to the engine source files that call it and is CHECKED.
//
// It is a test and not a comment here for a measured reason: the first draft of this change
// put the lists in this file as prose, and a review found SIX of them wrong on the day they
// were written — `swiglu` claimed GLM-only while `f4gpu.rs` calls it, `swiglu_clamped_bf16`
// claimed a V4 caller it does not have, and `act_quant_f8`/`vadd`/`flag_nonfinite` were each
// filed under the wrong engine. A hand-maintained ownership list is exactly the artefact
// `tests/kernel_coverage.rs` already refuses to carry ("an exemption asserts nothing and
// rots silently"), and trading a name that was inaccurate-but-self-maintaining for a comment
// that is inaccurate and hand-maintained would have made this refactor a net loss.
//
// The pairs worth knowing before reaching for either are documented AT the kernels, because
// that is where the arithmetic that separates them is: `rmsnorm_single`/`rmsnorm_batch` (one
// statistic vs one per row), `gemv_fp8`/`gemv_fp8_bf16` (input slicing and store dtype),
// `swiglu`/`swiglu_clamped_bf16` (not one parameter apart at any `L`), and
// `rope_interleave`/`rope_adjacent` (half-split vs adjacent pair convention).
launchers! {
    // ── matvec and matmul ───────────────────────────────────────────────────────────────────

    /// VQ-int3 GEMV `y = W·x` (group scales applied inside the decode).
    ///
    /// # Safety
    /// Device pointers live until the next [`device_sync`].
    launch_gemv_vq => rivoli_gemv_vq(Gemv { x, w: Vq { indices, scales, codebook }, y, o_dim: o_dim as i32, i_dim: i_dim as i32 }), "gemv_vq" (
        x: *const f32,
        indices: *const u8,
        scales: *const u16,
        codebook: *const u16,
        o_dim: usize as i32,
        i_dim: usize as i32,
        y: *mut f32,
    );

    /// fp8-e4m3 block-scaled GEMV `y = W·x` (attention/dense projections).
    ///
    /// `nrow` token rows share ONE read of the weights: `x[r·i_dim + i]` → `y[r·o_dim + o]`.
    /// That read is the cost — the attention projections are 165 MB of fp8 per layer against a
    /// 24 KB `x` — so a batched verify pass is where this earns its keep. At `nrow == 1` both
    /// indices are the single-row ones and nothing changes. `nrow` is `1..=4` on the row-grid
    /// route (`i_dim` below
    /// [`GEMV_SPLITK_MIN_IDIM`](crate::launch::GEMV_SPLITK_MIN_IDIM)) and `1..=2` on split-K,
    /// else 1004; each row of a `k`-row launch is bit-identical to an `nrow = 1` launch on that
    /// row (`kernel_rows_gemv.rs`).
    ///
    /// # Safety
    /// Async device pointers live until the next [`device_sync`]: `x` (`nrow·i_dim` f32),
    /// `packed` (`o_dim·i_dim` bytes), `scale` (block-scale f32), `y` (`nrow·o_dim` f32).
    launch_gemv_fp8 => rivoli_gemv_fp8(GemvFp8 { gemv: Gemv { x, w: Scaled { packed, scale }, y, o_dim: o_dim as i32, i_dim: i_dim as i32 }, block: block as i32 }, nrow as i32), "gemv_fp8" (
        x: *const f32,
        packed: *const u8,
        scale: *const f32,
        o_dim: usize as i32,
        i_dim: usize as i32,
        block: usize as i32,
        nrow: usize as i32,
        y: *mut f32,
    );

    /// fp8-e4m3 block-scaled GEMV at FOUR token rows through ONE read of the weights — the
    /// verify-block shape. `x` is `4·i_dim` f32 and `y` is `4·o_dim`; row `r` is bit-identical
    /// to [`launch_gemv_fp8`] on that row alone, on both the rowwise and split-K routes (the
    /// same `i_dim >= 4096` threshold picks between them).
    ///
    /// A caller with a remainder (`rows % 4 != 0`) runs this for each full group and
    /// [`launch_gemv_fp8`] for the tail rows; the kernels are the same arithmetic either way.
    ///
    /// # Safety
    /// Device pointers live until the next [`device_sync`]: `x` (`4·i_dim` f32), `packed`
    /// (`o_dim·i_dim` bytes), `scale` (block-scale f32), `y` (`4·o_dim` f32).
    launch_gemv_fp8_r4 => rivoli_gemv_fp8_r4(GemvFp8 { gemv: Gemv { x, w: Scaled { packed, scale }, y, o_dim: o_dim as i32, i_dim: i_dim as i32 }, block: block as i32 }), "gemv_fp8_r4" (
        x: *const f32,
        packed: *const u8,
        scale: *const f32,
        o_dim: usize as i32,
        i_dim: usize as i32,
        block: usize as i32,
        y: *mut f32,
    );

    /// fp8-e4m3 block-scaled GEMV at EIGHT token rows through ONE read of the weights — the
    /// DFlash2 verify-block width, so one step reads the target's 25.8 GB of projections once
    /// instead of twice (measured 2026-12-05 on gfx1151: ~185 ms for the 52 layers at `R = 8`
    /// against two `R = 4` passes). Row `r` is bit-identical to [`launch_gemv_fp8`] on that row,
    /// on both the rowwise and split-K routes (the same `i_dim >= 4096` threshold picks them).
    ///
    /// A caller with a remainder runs [`launch_gemv_fp8_r4`] then [`launch_gemv_fp8`] for the
    /// tail rows; the kernels are the same arithmetic either way.
    ///
    /// # Safety
    /// Device pointers live until the next [`device_sync`]: `x` (`8·i_dim` f32), `packed`
    /// (`o_dim·i_dim` bytes), `scale` (block-scale f32), `y` (`8·o_dim` f32).
    launch_gemv_fp8_r8 => rivoli_gemv_fp8_r8(GemvFp8 { gemv: Gemv { x, w: Scaled { packed, scale }, y, o_dim: o_dim as i32, i_dim: i_dim as i32 }, block: block as i32 }), "gemv_fp8_r8" (
        x: *const f32,
        packed: *const u8,
        scale: *const f32,
        o_dim: usize as i32,
        i_dim: usize as i32,
        block: usize as i32,
        y: *mut f32,
    );

    /// fp8-e4m3 GEMV with 128x128 block scales and a bf16-rounded output.
    ///
    /// `x` is `m` rows of `groups` consecutive `k`-wide slices; output row `j` reads slice
    /// `j / (n_out / groups)` of its row. `groups = 1` is a plain `Linear` (every output row
    /// sees the whole activation); `groups = o_groups` is the grouped `wo_a` einsum, whose
    /// input groups are contiguous runs of heads and so need no gather.
    ///
    /// Does NOT quantize the activation — [`launch_act_quant_f8_prefix`] is a separate launch where
    /// the reference performs one, and `wo_a` gets none at all.
    ///
    /// # Safety
    /// Device pointers must outlive `stream`'s completion: `x` (`m * groups * k` f32), `w`
    /// (`n_out * k` bytes), `wscale` (`ceil(n_out/block) * ceil(k/block)` f32), `out`
    /// (`m * n_out` f32). The `x` bound is exact and follows from the arguments; an earlier
    /// signature took the row and group strides separately, where the in-bounds relation was
    /// a three-way inequality nothing checked. `stream` is a live `hipStream_t`, or null for
    /// the default stream.
    launch_gemv_fp8_bf16 => rivoli_gemv_fp8_bf16(GemvFp8Bf16 { x, w, wscale, out, m: m as i32, n_out: n_out as i32, k: k as i32, block: block as i32, groups: groups as i32 }, stream), "gemv_fp8_bf16" (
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

    /// Group-scaled int4 GEMV `y[o] = Σ_i x·(nibble-8)·scale[o, i/I4_GROUP]` — the MoE
    /// `dot_i4_wave` wave-per-row, for the dot-throughput microbench. `scale` is
    /// `o_dim · i4_groups(i_dim)` f32.
    ///
    /// # Safety
    /// Device pointers live until the next [`device_sync`].
    launch_gemv_i4 => rivoli_gemv_i4(Gemv { x, w: Scaled { packed, scale }, y, o_dim: o_dim as i32, i_dim: i_dim as i32 }), "gemv_i4" (
        x: *const f32,
        packed: *const u8,
        scale: *const f32,
        o_dim: usize as i32,
        i_dim: usize as i32,
        y: *mut f32,
    );

    /// Per-row int8 GEMV `y = W·x` (lm_head → logits).
    ///
    /// # Safety
    /// Async device pointers live until the next [`device_sync`]: `x` (`i_dim` f32),
    /// `packed` (`o_dim·i_dim` bytes), `scale` (`o_dim` f32), `y` (`o_dim` f32).
    launch_gemv_i8 => rivoli_gemv_i8(Gemv { x, w: Scaled { packed, scale }, y, o_dim: o_dim as i32, i_dim: i_dim as i32 }, nrow as i32), "gemv_i8" (
        x: *const f32,
        packed: *const u8,
        scale: *const f32,
        o_dim: usize as i32,
        i_dim: usize as i32,
        nrow: usize as i32,
        y: *mut f32,
    );

    /// f32 GEMV `y = W·x` (the MoE router gate).
    ///
    /// Takes a `stream`, and it is the only one of GLM's GEMVs that does. The reason is V4: this
    /// is the launcher `Gate.forward` maps to (`linear(x.float(), weight.float())`), so on the V4
    /// layer path it sits between `launch_rmsnorm_batch` and `launch_moe_expert_range_f4`, which both
    /// take one. Left on the null stream it would read a norm that no stream had been waited on —
    /// rivoli's streams are `hipStreamNonBlocking` — giving wrong logits and therefore a wrong
    /// SELECTION, which is the one V4 defect class no downstream numeric comparison can attribute.
    ///
    /// Not a V4-only twin launcher: two spellings of one dispatch differing only in a stream
    /// handle have no justification.
    ///
    /// All seven existing call sites pass [`NULL_STREAM`] and are unchanged in behaviour, on both
    /// backends: `vk::launch_gemv_f32` routes the same argument through `Q::parse`, which maps 0
    /// and 1 alike to `Q::Main` for exactly this case.
    ///
    /// `nrow` is 1, 2 or 8 (else 1004). `8` has no C twin: it is the prefill router's batch,
    /// row-for-row equal to `nrow = 1` (`kernel_rows_gemv_f32.rs`).
    ///
    /// # Safety
    /// Device pointers must outlive `stream`'s completion. `stream` is a live `hipStream_t`, or
    /// null for the default stream.
    launch_gemv_f32 => rivoli_gemv_f32(Gemv { x, w, y, o_dim: o_dim as i32, i_dim: i_dim as i32 }, nrow as i32, stream), "gemv_f32" (
        x: *const f32,
        w: *const f32,
        o_dim: usize as i32,
        i_dim: usize as i32,
        nrow: usize as i32,
        y: *mut f32,
        stream: *mut c_void,
    );

    /// bf16 GEMV `y = W·x` — the decode projections' shape, and the only bf16 path in the
    /// tree that loads 16 bytes per lane.
    ///
    /// NOT a widening of [`launch_gemm_bf16`], which computes the same row at `m = 1`: that
    /// kernel is the scalar port `tests/bit-identity.sh` holds byte-for-byte to hipcc, so its
    /// inner loop cannot change. A caller with many rows (`rel_logits` at `m = num_heads`)
    /// keeps the GEMM.
    ///
    /// `nrow` token rows (1..=4, the k-row speculative verify) share ONE read of the weights:
    /// `x[r·i_dim + i]` → `y[r·o_dim + o]`. Row `r` is BIT-IDENTICAL to an `nrow = 1` launch on
    /// row `r` alone (`kernel_rows_gemv.rs`) **provided the rows keep serial decode's 16-byte
    /// alignment**: the kernel picks its 16-byte vector path or its scalar path for EVERY row
    /// from row 0's `x` address mod 16 (and `w`'s), and the two paths fold in different orders.
    /// So a verify buffer whose row 0 is 16-byte aligned where serial decode's `x` was not (or
    /// the reverse) computes different bits. Refuses extents (1001), then `nrow` outside
    /// `1..=4`, or `nrow > 1` at `i_dim % 4 != 0` (1004: row `r`'s alignment would differ from
    /// row 0's).
    ///
    /// # Safety
    /// Async device pointers live until `stream`'s completion: `x` (`nrow·i_dim` f32), `w`
    /// (`o_dim·i_dim` u16), `y` (`nrow·o_dim` f32), none aliasing another. `stream` is a live
    /// `hipStream_t`, or null for the default stream.
    launch_gemv_bf16 => rivoli_gemv_bf16(Gemv { x, w, y, o_dim: o_dim as i32, i_dim: i_dim as i32 }, nrow as i32, stream), "gemv_bf16" (
        x: *const f32,
        w: *const u16,
        o_dim: usize as i32,
        i_dim: usize as i32,
        nrow: usize as i32,
        y: *mut f32,
        stream: *mut c_void,
    );

    /// bf16 GEMV at FOUR token rows through ONE read of the weights — the verify-block shape,
    /// and the `lm_head` call that makes a 16-row verify read it four times instead of sixteen.
    /// Row `r` of `y` is bit-identical to [`launch_gemv_bf16`] on that row when `i_dim % 4 == 0`
    /// (the shared row-alignment condition; a caller with a remainder runs `launch_gemv_bf16`
    /// for the tail rows).
    ///
    /// # Safety
    /// Async device pointers live until `stream`'s completion: `x` (`4·i_dim` f32), `w`
    /// (`o_dim·i_dim` u16), `y` (`4·o_dim` f32), none aliasing another. `stream` is a live
    /// `hipStream_t`, or null for the default stream.
    launch_gemv_bf16_r4 => rivoli_gemv_bf16_r4(Gemv { x, w, y, o_dim: o_dim as i32, i_dim: i_dim as i32 }, stream), "gemv_bf16_r4" (
        x: *const f32,
        w: *const u16,
        o_dim: usize as i32,
        i_dim: usize as i32,
        y: *mut f32,
        stream: *mut c_void,
    );

    /// bf16 GEMV at EIGHT token rows through ONE read of the weights — the DFlash2 verify
    /// block's `lm_head` call, which reads the 2.68 GB head once per step instead of twice. Row
    /// `r` of `y` is bit-identical to [`launch_gemv_bf16`] on that row when `i_dim % 4 == 0` (the
    /// shared row-alignment condition; a remainder runs [`launch_gemv_bf16_r4`] then
    /// [`launch_gemv_bf16`] for the tail rows).
    ///
    /// # Safety
    /// Async device pointers live until `stream`'s completion: `x` (`8·i_dim` f32), `w`
    /// (`o_dim·i_dim` u16), `y` (`8·o_dim` f32), none aliasing another. `stream` is a live
    /// `hipStream_t`, or null for the default stream.
    launch_gemv_bf16_r8 => rivoli_gemv_bf16_r8(Gemv { x, w, y, o_dim: o_dim as i32, i_dim: i_dim as i32 }, stream), "gemv_bf16_r8" (
        x: *const f32,
        w: *const u16,
        o_dim: usize as i32,
        i_dim: usize as i32,
        y: *mut f32,
        stream: *mut c_void,
    );

    /// `out[m, n] = x[m, k] · w[n, k]^T` with `w` in **bf16** — the un-quantized `F.linear`
    /// path, which is the one `Compressor.wkv`/`wgate` take (`Linear(..., dtype=float32)`,
    /// model.py:302).
    ///
    /// Deliberately NOT [`launch_gemv_fp8_bf16`]: that one quantizes the activation to fp8 at
    /// block 128 in front of the GEMM, which the reference does only for quantized `Linear`s.
    /// Sending the compressor through it would introduce a quantization the reference never
    /// applies, and the resulting error would be indistinguishable from a pooling bug.
    ///
    /// # Safety
    /// `x` is `m · k` live f32, `w` is `n · k` live u16, `out` is `m · n` writable f32, none
    /// aliasing another (every kernel parameter is `__restrict__`), all live until `stream`
    /// completes. `stream` is a live `hipStream_t`, or null for the default stream.
    launch_gemm_bf16 => rivoli_gemm_bf16(GemmBf16 { x, w, out, m: m as i32, n: n as i32, k: k as i32 }, stream), "gemm_bf16" (
        x: *const f32,
        w: *const u16,
        out: *mut f32,
        m: usize as i32,
        n: usize as i32,
        k: usize as i32,
        stream: *mut c_void,
    );

    // ── embedding rows ──────────────────────────────────────────────────────────────────────

    /// int8 embedding row lookup: `x[i] = embed[token][i]·scale[token]`.
    ///
    /// # Safety
    /// Device pointers live until the next [`device_sync`]: `packed` (`≥(token+1)·hidden`
    /// bytes), `scale` (`≥token+1` f32), `x` (`hidden` f32).
    launch_embed_i8_row => rivoli_embed_i8_row(EmbedI8 { packed, scale, x, token: token as i32, hidden: hidden as i32 }), "embed_i8_row" (
        packed: *const u8,
        scale: *const f32,
        token: usize as i32,
        hidden: usize as i32,
        x: *mut f32,
    );

    /// `Transformer.forward` 914-916: gather token `token`'s bf16 embedding row and broadcast it
    /// into `hc` copies. `x` receives `hc * hidden` f32.
    ///
    /// # Safety
    /// `w` is `>= (token + 1) * hidden` live u16, `x` is `hc * hidden` writable f32, they do not
    /// alias (both are `__restrict__`), and both outlive `stream`'s completion. `stream` is a
    /// live `hipStream_t`, or null for the default stream.
    launch_embed_bf16_row_bcast => rivoli_embed_bf16_row_bcast(EmbedBf16 { w, x, token: token as i32, hidden: hidden as i32, hc: hc as i32 }, stream), "embed_bf16_row_bcast" (
        w: *const u16,
        token: usize as i32,
        hidden: usize as i32,
        hc: usize as i32,
        x: *mut f32,
        stream: *mut c_void,
    );

    // ── elementwise and reductions ──────────────────────────────────────────────────────────

    /// `x += y` — the residual add on a dense-MLP layer.
    ///
    /// It said "`--moe-gain != 1` takes `launch_vaxpy` instead" until 2026-08-06, and that had
    /// been false for some time: `--moe-gain` folds into [`launch_moe_acc_drain`]'s `gain`
    /// multiply, which is the MoE layer's residual add, and the 3 dense layers must NOT be
    /// attenuated with it. `vaxpy` was deleted — this comment is why it survived, since a
    /// launcher that a doc comment says is on a live path reads as reachable to every grep.
    ///
    /// # Safety
    /// `x` and `y` must be device pointers to at least `n` f32.
    launch_vadd => rivoli_vadd(InPlaceBinary { x, y, n: n as i32 }), "vadd" (
        x: *mut f32,
        y: *const f32,
        n: usize as i32,
    );

    /// Greedy argmax over `logits[0..n]` → (`out_idx`, `out_val`); lowest index on a
    /// tie, NaN never wins (matches the host fold).
    ///
    /// # Safety
    /// Device pointers live until the next [`device_sync`]: `logits` (`n` f32),
    /// `out_idx` (one i32), `out_val` (one f32).
    launch_argmax => rivoli_argmax(Argmax { logits, out_idx, out_val, n: n as i32 }), "argmax" (
        logits: *const f32,
        n: usize as i32,
        out_idx: *mut i32,
        out_val: *mut f32,
    );

    /// Record `tag` in `*flag` if any of `x[0..n]` is non-finite (first writer wins).
    ///
    /// The localiser for the intermittent non-finite-logits bug. Adds no sync — the caller
    /// reads `flag` on the argmax D2H the tail already pays — because the host-copy
    /// alternative (`--checksum-x`) perturbs timing enough to hide the fault entirely.
    ///
    /// # Safety
    /// `x` must be `n` device f32; `flag` one device u32, zeroed before the run.
    launch_flag_nonfinite => rivoli_flag_nonfinite(FlagNonfinite { x, flag, n: n as i32, tag }), "flag_nonfinite" (
        x: *const f32,
        n: usize as i32,
        tag: u32,
        flag: *mut u32,
    );

    /// XOR-fold the exact bits of `x[0..n]` into `*out` — the `--divergence-log` probe.
    ///
    /// The device twin of `rivoli_core::hash::xor_fold`, which carries the argument for why the
    /// fold is an XOR and adds no sync; `crates/engine/tests/fwd_kernel.rs::
    /// hash_rows_matches_the_host_fold` scores the two against each other. The walk — count,
    /// stride, index offset — rides in [`HashSpan`], whose field docs carry what `stride` and
    /// `i_base` mean. A walk past `i32` is refused (1002): wrapped, `n` would fold a NEGATIVE
    /// length, which the kernel's guard turns into a no-op and the probe into two runs agreeing
    /// about a quantity it never hashed. (Hand-written in `hip.rs` until 2026-11-19.)
    ///
    /// `stream` is trailing and null is the null stream. On the fetch path it MUST be the fetch
    /// stream: the folds bracket the bounce->slot copy, and rivoli's streams are
    /// `hipStreamNonBlocking`, so a null-stream launch would race the copy it is meant to
    /// bracket.
    ///
    /// # Safety
    /// `x` must be `n` device f32; `out` one device u64, ZEROED before the first fold into it —
    /// XOR against uninitialised memory is silently wrong, and `hipMalloc` does not zero.
    /// `stream` must be a live `hipStream_t`, or null.
    launch_hash_rows => rivoli_hash_rows(x, span, out, stream), "hash_rows" (
        x: *const f32,
        span: HashSpan,
        out: *mut u64,
        stream: *mut c_void,
    );

    /// Batched VQ encode (offline converter accelerator): `idx[i] = argmin_k …`.
    ///
    /// # Safety
    /// Device pointers live until the next [`device_sync`].
    launch_vq_encode => rivoli_vq_encode(VqEncode { sub, codebook, cbnorm, idx, n: n as i32 }), "vq_encode" (
        sub: *const f32,
        codebook: *const f32,
        cbnorm: *const f32,
        n: usize as i32,
        idx: *mut u16,
    );

    /// Wave32 11-bit 4×-ILP tiled rANS decode: one workgroup per
    /// [`RANS_TILE_BYTES`](rivoli_abi::geom::RANS_TILE_BYTES) tile,
    /// [`RANS_WAVES_PER_TILE`](rivoli_abi::geom::RANS_WAVES_PER_TILE) waves of 32 lanes per
    /// block, the decode table built in LDS from the tile's frequency table.
    ///
    /// # Safety
    /// `src` is a complete `RAN4` record (`raw_len` uncompressed bytes, a non-zero multiple of
    /// 128); `dst` is `raw_len` writable bytes and does not overlap `src`; both outlive
    /// `stream`'s completion. `stream` is a live `hipStream_t`, or null.
    launch_rans_decode => rivoli_rans_decode(RansDecode { src, dst, raw_len: raw_len as u32, n_tiles: n_tiles as u32 }, stream), "rans_decode" (
        src: *const u8,
        dst: *mut u8,
        raw_len: usize,
        n_tiles: usize,
        stream: *mut c_void,
    );

    /// The gate and up projections of `table.count` experts straight from their `FFP8` records:
    /// `out[t][j] = bf16(x_t · gate_t[j])`, `out[count + t][j] = bf16(x_t · up_t[j])`, bit for bit
    /// `launch_gemv_fp8_bf16_table` over the raw matrices, gates first.
    ///
    /// # Safety
    /// For every `t < count`: `record[t]` is a complete 16-byte-aligned `FFP8` record of an
    /// `(hidden, inter)` expert without an e4m3 NaN weight (it would read as `±480`), and `x[t]`
    /// is `hidden` live f32; `out` is `2 · count · inter` writable f32 that alias none of them. All
    /// live until `stream` completes; `stream` is live, or null for the default.
    launch_gemv_fp8_rans_table_gateup => rivoli_gemv_fp8_rans_table_gateup(table, stream), "gemv_fp8_rans_table_gateup" (
        table: Fp8RansTable,
        stream: *mut c_void,
    );

    /// The down projections of `table.count` experts straight from their `FFP8` records:
    /// `out[t][o] = bf16(x_t · down_t[o])`, bit for bit `launch_gemv_fp8_bf16_table`'s.
    ///
    /// # Safety
    /// As [`launch_gemv_fp8_rans_table_gateup`], with `x[t]` `inter` live f32 and `out`
    /// `count · hidden` writable f32.
    launch_gemv_fp8_rans_table_down => rivoli_gemv_fp8_rans_table_down(table, stream), "gemv_fp8_rans_table_down" (
        table: Fp8RansTable,
        stream: *mut c_void,
    );

    /// Decode one `FFP8` record into the six runs of a raw expert slot; the bytes between the runs
    /// are left as they are.
    ///
    /// # Safety
    /// `unpack.record` is a complete 16-byte-aligned `FFP8` record of an `(hidden, inter)` expert;
    /// `unpack.slot` is writable over the six runs (three of `hidden · inter` bytes, three of one
    /// f32 per 128-square tile), dword-aligned, disjoint, and apart from the record. All live
    /// until `stream` completes; `stream` is live, or null for the default.
    launch_fp8_rans_unpack => rivoli_fp8_rans_unpack(unpack, stream), "fp8_rans_unpack" (
        unpack: Fp8RansUnpack,
        stream: *mut c_void,
    );
}
// jscpd:ignore-end
