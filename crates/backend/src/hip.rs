//! > **2026-11-19 (Phase 1 integration): no hipcc-built launcher remains** — every one is Rust,
//! > through `launch/` and a `=>` row. **2026-11-20 (Phase 2):** hipcc left the build too; the
//! > notes below that speak of an `extern "C"` half, or of `kernels/*.hip` entry points, are the
//! > record of the hipcc era and name those files at tag `archive/hip-kernels`.
//!
//! Minimal HIP surface: under `rocm` this binds the kernel launchers — every one a Rust
//! kernel (`crates/kernels`) launched through `launch/`. Without the feature the whole
//! module compiles away.
//!
//! # The wall is five files, and this one is its shared fifth
//!
//! Split 2026-08-15 under the 800-line file ceiling (again 2026-08-16, when M9's launchers
//! pushed the fused-block half past it, and 2026-11-18 by kernel family), by cohesion rather
//! than by line count:
//! this file keeps what every launcher needs — the descriptor structs, the `launchers!` DSL
//! that emits both halves of the ABI wall from one declaration, and the return-code check —
//! plus the handful of entry points that are not launchers at all (the device sync, the two
//! device-to-device copies, the fill, the scratch sizing). The macro invocations moved
//! out whole:
//!
//! - `hip_linalg.rs` — the PRIMITIVE wall: one launch per matvec, matmul, embedding row or
//!   elementwise op.
//! - `hip_activation.rs` — the primitive wall's activation family: gates, activation
//!   quantizers, normalizations, RoPE (split from `hip_linalg.rs` 2026-11-18, by family).
//! - `hip_blocks.rs` — the RESIDUAL-STREAM blocks: streaming MoE ranges and their
//!   accumulator, and the residual mixers (mHC, K3's attn_res).
//! - `hip_attn.rs` — the ATTENTION blocks: MLA/GQA/MHA attention, the KV slabs, the sparse
//!   indexer, the KV compressor, and the KDA recurrent-state family.
//!
//! All four are re-exported here, so `rivoli_backend::hip::launch_*` and `waist.rs`'s
//! `pub use crate::hip::*` resolve exactly as they did when this was one file — which module
//! a launcher is declared in is an authoring convenience and deliberately not part of any
//! path. `crates/cli/tests/kernel_coverage.rs` scans `crates/backend/src` recursively for
//! both declaration forms, so the census is unaffected by where they live.

#![cfg(feature = "rocm")]

use crate::abi::ScoreDims;
use crate::hiprt::{
    rivoli_device_arch, rivoli_device_count, rivoli_device_mem_info, rivoli_device_name,
    rivoli_device_sync, rivoli_fill_u32, rivoli_get_device, rivoli_memcpy_d2h,
    rivoli_memcpy_d2h_async, rivoli_memcpy_dtod, rivoli_memcpy_dtod_async, rivoli_memcpy_h2d,
    rivoli_memcpy_h2d_async, rivoli_memcpy_peer, rivoli_pinned_alloc, rivoli_pinned_free,
    rivoli_set_device,
};
use crate::launch::{rivoli_index_score_blocks, rivoli_index_score_blocks_f32};
use anyhow::{Result, anyhow, bail, ensure};
use rivoli_abi::kernarg::ScoreBlocks;
use std::ffi::c_void;

// Glob, not a curated list: a curated one is a third place a launcher has to be spelled, and
// the two that already exist (the declaration and `kernel_coverage.rs`'s census) are both
// checked. This one would not be — a launcher left out of it would simply be invisible to
// every consumer, which is the failure mode a wall like this cannot afford.
pub use crate::hip_activation::*;
pub use crate::hip_attn::*;
pub use crate::hip_blocks::*;
pub use crate::hip_linalg::*;
pub use crate::hip_prefill_gemm::*;
pub use crate::hip_prefill_gr::*;
pub use crate::hip_prefill_ops::*;
pub use crate::hip_prefill_qsa::*;

// The two expert descriptors live in `rivoli-abi` since the L2 port (the kernels read the same
// definition the engine writes); re-exported here so `rivoli_backend::hip::ExpertDesc` resolves
// as it always has.
pub use rivoli_abi::{ExpertDesc, ExpertDescF4};

/// **How many attention heads.** A newtype because `(heads, head_dim)` is two bare `usize` in a
/// row at three launcher boundaries, and a transposed pair addresses real memory and returns a
/// finite wrong answer.
///
/// > **It exists because a RUNTIME guard that caught that transposition by COINCIDENCE was removed,
/// > 2026-09-01.** `rivoli_rmsnorm_gate_heads_f32` used to refuse a non-power-of-two `head_dim`
/// > (1003) so `block_sum_lds`'s halving ladder could not drop elements, and
/// > `kernel_k3_conv_norm.rs` exploited it: *"96 is K3's HEAD COUNT, so a transposed argument pair
/// > lands exactly here."* Padding the reduction for qwen's `head_dim` 20 deleted 1003 and took
/// > that defence with it. The defence was never about 96 — so it is restored as a TYPE rather
/// > than reinstated as a bound: `launch_x(.., HeadDim(96), HeadCount(2), ..)` is an
/// > `error[E0308]`, which no arm has to think to try and no width can make legal by accident.
///
/// The rule followed is CLAUDE.md's, not this incident's — *newtypes for units, never bare
/// `usize`*; head counts and widths were the pair not yet done.
///
/// **What it does NOT make unrepresentable:** two counts, or two widths, swapped with each other.
/// [`launch_gdn_recurrent_f32`] takes each twice, so `qk_heads`<->`v_heads` and `dk`<->`dv` still
/// compile; those are checked at run time (1003) instead of becoming four types for one call site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadCount(pub usize);

/// **How wide one head is.** See [`HeadCount`] for why the pair is typed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadDim(pub usize);

/// The four device buffers the block scorers read and write. ONE definition since the scorers moved
/// to Rust (2026-11-19): it is `rivoli_abi`'s, embedded in the kernel's argument block, where it
/// was a host-only group the hand-written launcher destructured back into four positionals.
/// [`launch_index_score_blocks`]' `# Safety` section remains the home of the sizing contract.
pub use rivoli_abi::kernarg::ScoreBufs;

/// Declare a HIP entry point ONCE and get both halves of the ABI wall from it: the
/// `extern "C"` declaration and the `pub unsafe fn launch_*` wrapper that casts, calls and
/// maps the status through [`check`].
///
/// # Why this is not the macro the exemption below argued against
///
/// The note under the ignore-start marker rejected "a macro that declares each signature
/// once" — it sits with the invocation in `hip_linalg.rs` since the 2026-08-15 split, not
/// below this definition —
/// on two grounds, and it was right about one of them. It observed that ~25 launchers are
/// **different kernels that merely take the same shape** (`gemv_fp8`/`i8`/`i4`/`vq` all take
/// `x, packed, scale, o_dim, i_dim, y`) — "there is one copy of each already and nothing to
/// merge". That is correct and this macro does not merge them: each still has its own
/// declaration below, in full.
///
/// What it removes is the OTHER duplication, on an axis that note did not consider: every
/// kernel was written out **twice**, once as an `extern` decl in `i32` and once as a wrapper
/// in `usize` that restates the same parameters to cast them. Measured 2026-08-06 before this
/// change: 408 code lines of `extern` decls carrying **one** comment line between them, and
/// 795 code lines of wrappers of which 342 were the call re-listing its own parameters. The
/// two halves had to agree and nothing checked that they did.
///
/// **The other objection stands and is why the DSL is shaped like this.** "Breaking
/// goto-definition on every launcher" is a real cost in a repo whose orientation doc says
/// *"everything else: grep it"*. So the invocation spells `launch_gemv_vq` and
/// `rivoli_gemv_vq` **literally** rather than pasting them together from a stem — grep finds
/// both names at the declaration site exactly as before, and `tests/kernel_coverage.rs` can
/// still key its census on the text. Deriving them from one short ident would have saved
/// nothing (the names share a line either way) and cost every search in the file.
///
/// Doc comments and attributes ride at the invocation site: **the macro emits the
/// boilerplate, the declaration keeps the prose.** The `# Safety` blocks, the measurements
/// and the per-launcher notes are the reason this file is 752 comment lines, and none of
/// them are generated.
///
/// # Verified by expansion, not by ISA
///
/// G3 hashes the AMDGCN in `kernels/*.hip` and is structurally blind to this change — the
/// Rust wrapper is not in those objects. The gate that applies is
/// `RUSTC_BOOTSTRAP=1 cargo rustc --lib --features rocm -- -Zunpretty=expanded`, diffed
/// against the same output before the change. Seen red 2026-08-06 by transposing
/// `o_dim`/`i_dim` in `launch_gemv_vq`'s call — same types, compiles clean, and the
/// expansion diff caught it in 6 lines. That is the defect class a macro can introduce.
///
/// > **2026-11-19 (Rust-kernel Phase 1 integration): every row is a `=>` row.** The last hipcc
/// > kernel left with L2, so the `->` form, the `extern "C"` half it declared and the `abi_ty!`
/// > helper that typed it were deleted; a `->` row no longer parses. What is said above about
/// > the extern half is the record of the hipcc era.
macro_rules! launchers {
    ($(
        $(#[$m:meta])*
        $rust:ident $kind:tt $sym:ident $( ( $($call:tt)* ) )?, $tag:literal (
            $($arg:ident : $rt:ty $(as $ct:ty)? $(=> $nt:ty)? ,)*
        );
    )*) => {
        $(
            $(#[$m])*
            #[allow(clippy::too_many_arguments)]
            pub unsafe fn $rust($($arg: $rt),*) -> Result<()> {
                // SAFETY: caller's pointer contract.
                let r = unsafe {
                    launchers!(@call $kind $sym ($($arg $(as $ct)? $(.0 as $nt)?),*) $( ( $($call)* ) )?)
                };
                ensure_hip_status(r, $tag)
            }
        )*
    };
    // `launch_x => rivoli_x(KernArg { .. }, ..)`: a RUST launcher (`src/launch/`,
    // imported by the invocation file). Nothing to declare; the row's own call expression
    // builds the `rivoli_abi::kernarg` block from the wrapper's parameters, so the kernel's
    // parameter list is spelled once — in that struct — instead of in a C signature, a
    // launch call and an extern mirror. The wrapper keeps its name, signature and status
    // mapping, so no caller sees the migration.
    (@call => $sym:ident $positional:tt $named:tt) => {
        $sym $named
    };
}

// The macro is a `pub(crate)` item rather than `#[macro_export]`ed: the invocation files are
// siblings in this crate and nothing outside it may declare a launcher, so exporting it at
// the crate root would widen the ABI wall's authoring surface to every consumer of the waist.
pub(crate) use launchers;

//
// EXEMPT FROM THE DUPLICATION GATE, and this is the only kind of thing that is.
//
// > **2026-11-20 (Rust-kernel Phase 2):** the C entry points this paragraph names exist only at
// > tag `archive/hip-kernels`. What the region still exempts (re-measured 2026-11-19: the scorer
// > rows' parameter lists and `memcpy_dtod_async` against its `hiprt.rs` extern) is argued at
// > its own marker below.
//
// What follows is not code, it is an ABI: the argument lists of the C entry points in
// `kernels/*.hip`. Every item mirrors one of those entry points, and the mirroring IS the
// contract — identical signatures, not copy-paste. Until 2026-08-06 they also had to match
// the Vulkan launchers in `backend/vk.rs`, because `backend.rs` cfg-selected one glob of the
// SAME names; that second obligation is gone with the backend, but the first is unchanged
// and is the whole reason for the exemption.
//
// It cannot be deduplicated without making the code worse. The retired `vk.rs` stated the
// reason above its own `launch_gemv_fp8`, and it generalises: "the two must stay readable
// side by side for the bit-exactness comparison to be checkable by eye. Bundling them into a
// struct here and not there would put a translation step between the two signatures, which is the one
// place this port cannot afford one." A macro that declares each signature once would
// remove ~15 of these while breaking goto-definition on every launcher, and roughly 25 of
// the rest are DIFFERENT kernels that merely take the same shape (`gemv_fp8`/`i8`/`i4`/`vq`
// all take `x, packed, scale, o_dim, i_dim, y`) — there is one copy of each already and
// nothing to merge.
//
// The real instrument for "do the two backends agree" was behavioural, not syntactic:
// `tests/xbackend.rs` ran each arm under its own feature and compared raw output bytes. It
// was deleted 2026-08-06 with the second backend — a comparison needs two — and is preserved
// at `archive/vulkan-backend-hb16`. What it found is recorded in
// docs/investigations/vulkan-port.md §"1463 of 4096".
//
// The gate stays live over everything else in this file — it found four genuine
// duplicated-logic clones here on 2026-08-01 (`record_barrier`, `Stream::live`,
// `refill_from_mapping`, `dispatch_on`), all outside this block.
//
// jscpd:ignore-start
//
// EXEMPT FROM THE DUPLICATION GATE — the scorer rows' parameter lists and the wrappers whose
// signatures mirror the C they call (retitled 2026-11-19; it read "the residual hand-written half
// of the ABI wall").
//
// > **UPDATED 2026-11-19 (Rust-kernel migration, Phase 1 L3): no launcher here is hand-written
// > any more.** This region existed for ONE: `launch_index_score_blocks`, which destructured
// > `ScoreBufs`/`ScoreDims` into four pointers and four i32s because a positional 1:1 DSL could
// > not express one parameter becoming four arguments. A Rust `=>` row can — its call
// > expression builds the kernel's argument block (`score_blocks` below) — so both block
// > scorers are `launchers!` rows now, and `ScoreBufs` is `rivoli_abi`'s, one definition
// > embedded in the kernel's argument block. **The region did NOT retire with them, measured:**
// > with both markers deleted, jscpd found 2 clones in it — the two scorer rows' identical
// > `bufs, dims, stream` lists (30 tokens; the class every invocation file's marker exempts) and
// > `memcpy_dtod_async`'s signature against `hiprt.rs`'s extern for it (43 tokens, hidden here
// > since before the migration). What it exempts now is those: an invocation's parameter lists,
// > and the wrappers whose signatures mirror the C they call.
//
// > **FIVE MORE WERE CONVERTED 2026-08-06, and how says more than what.** This list read six.
// > `launch_attend` was never a real exception: the extern scanner terminated on `-> i32;`, and
// > `rivoli_mla_attend_scratch_floats` returns `usize`, so it swallowed the following
// > declaration whole and `rivoli_mla_attend` looked absent. The other four — one
// > `i32::from(bool)` and three `&T` arguments passed to `*const T` by coercion — were declined
// > on the argument that converting them would move the text the expansion gate compares.
// >
// > That argument was backwards, and correcting it is the useful part. The gate is not the
// > thing being protected; the CODE is. So the gate was re-baselined to the intended text
// > FIRST, run to confirm it went red against the tree as it stood, and only then were the five
// > moved — turning it green again. A gate you may never re-baseline is not a safety net, it is
// > a freeze, and the way to keep it honest is to state the new expectation before writing the
// > code that meets it, not to leave code unconverted because the snapshot would move.
//
// The exemption itself is the same argument as the block above — these are same-shaped
// parameter lists for different kernels. Re-measured 2026-08-06 with the markers deleted: 6
// clones, all of them parameter lists, none logic.
//
// > **2026-11-19 (Phase 1 integration): the `extern "C"` block this note described is gone.**
// > L3 and L4 took the scorers and the scratch-size function, and L1 the last entry
// > (`rivoli_hash_rows`, a `launchers!` row now); what the region still exempts is the two clones
// > the region's opening note lists (the scorer rows' parameter lists, `memcpy_dtod_async`).

/// Launcher return-code check: 0 = ok, POSITIVE = arg guard, NEGATIVE = -(hipError_t).
// `pub(crate)` since the 2026-08-15 split: every `launchers!` invocation file expands into
// wrappers that end in this call.
pub(crate) fn ensure_hip_status(r: i32, name: &str) -> Result<()> {
    if r == 0 {
        Ok(())
    } else if r > 0 {
        bail!("{name}: argument guard rejected ({r})")
    } else {
        Err(hip_error(name, r))
    }
}

/// The one spelling of a `hiprt` failure: `-(hipError_t)` → `"<name>: HIP error <code>"`.
/// Shared with [`device_result`] so a `Result`-returning FFI call and a status-returning one
/// report a failure the same way.
fn hip_error(name: &str, r: i32) -> anyhow::Error {
    anyhow!("{name}: HIP error {}", -r)
}

/// The block scorers' kernel argument block from the host's two groups: the four extents narrowed
/// to the kernel's `int`s once, all together, so no row spells the `as i32` soup beside the
/// pointers.
fn score_blocks(bufs: ScoreBufs, d: ScoreDims) -> ScoreBlocks {
    ScoreBlocks {
        bufs,
        s: d.s as i32,
        n_comp: d.n_comp as i32,
        heads: d.heads as i32,
        hd: d.hd as i32,
    }
}

// The block scorers' rows, INSIDE this exemption: their identical `bufs, dims, stream` lists are
// exactly what every invocation file's marker exempts (measured, in the note at the region's top).
// Each row narrows the host's `ScoreDims` into the kernel's `ScoreBlocks` once, in
// [`score_blocks`].
launchers! {
    /// `Indexer.forward`'s scoring (model.py:425-427): `einsum("bshd,btd->bsht")`, `relu_()`,
    /// the per-head `weights` multiply, and the sum over heads — into `[s, n_comp]`.
    ///
    /// Writes the FULL pre-top-k score matrix, not a selection. That is deliberate and it is
    /// what makes this scoreable: the shipped goldens' selected sets are invariant at
    /// `index_topk = 512` (`docs/investigations/v4-flash-port.md`, "A hole S3 inherits"), so a
    /// set comparison accepts an arbitrarily wrong ranking, while the score matrix cannot hide
    /// one. The causal mask and the top-k are the caller's, exactly as `Oracle::indexer` splits
    /// them.
    ///
    /// Bit-exact against a faithful host reference by construction rather than by tolerance —
    /// the kernel's note says why the reduction is not parallelised, and why it accumulates in
    /// f32 and rounds once, which is what `torch.sum` over a bf16 tensor measurably does.
    /// `Oracle::indexer` still folds per term; until that is fixed the two disagree, and the
    /// disagreement is the oracle's.
    ///
    /// # Safety
    /// `q` is `s · heads · hd` f32; `kv` is `n_comp · hd` f32; `w` is `s · heads` f32; `score`
    /// is `s · n_comp` writable f32. **None may alias another** — every kernel parameter is
    /// `__restrict__`, so that covers the three inputs against each other and not only `score`
    /// against them. All 4-byte aligned, device-resident, and outliving `stream`'s completion;
    /// `stream` is a live `hipStream_t`, or null for the default stream.
    launch_index_score_blocks => rivoli_index_score_blocks(score_blocks(bufs, dims), stream), "index_score_blocks" (
        bufs: ScoreBufs,
        dims: ScoreDims,
        stream: *mut c_void,
    );

    /// **Qwen3.8-Flash-Next's indexer block scoring, in fp32** —
    /// `score[t][b] = Σ_h w[t][h] · ReLU(⟨q_t^h, k̄_b⟩)` (MOD:690-693). `kernels/indexer.hip` at
    /// tag `archive/hip-kernels` carries the arithmetic and the full record.
    ///
    /// > **NOT [`launch_index_score_blocks`], and the difference is a PRECISION CONTRACT that no
    /// > host oracle can see.** That kernel rounds to bf16 three times because DeepSeek-V4's
    /// > indexer does; qwen's runs fp32. The reuse was scored deviceless, argued correctly from the
    /// > algebra, and refuted by the first device arm at **2.8701737e-3** against a 1.14e-4
    /// > tolerance — bf16's resolution. **The deviceless fixture could not have caught it: its
    /// > oracle is f64 and the roundings live only inside the kernel, so every host comparison
    /// > agreed.** Read the next reuse claim for its precision contract and not only for its
    /// > algebra.
    ///
    /// Separate entry point rather than a flag, for the reason `swiglu` and `swiglu_clamped_bf16`
    /// are separate. `w` carries the `1/sqrt(hd)` MOD:693 applies after the sum; there are no
    /// learned per-head weights (trap T6). Mask and top-k are the caller's.
    ///
    /// # Safety
    /// Sizes, alignment and non-aliasing are [`launch_index_score_blocks`]'.
    launch_index_score_blocks_f32 => rivoli_index_score_blocks_f32(score_blocks(bufs, dims), stream), "index_score_blocks_f32" (
        bufs: ScoreBufs,
        dims: ScoreDims,
        stream: *mut c_void,
    );
}

/// Block until all launched kernels retire — one join per token.
pub fn device_sync() -> Result<()> {
    ensure_hip_status(rivoli_device_sync(), "device_sync")
}

/// Synchronous device-to-device copy of `bytes` from `src` to `dst` — the routed
/// arena's slot relocation (compaction). BLOCKS, so the moved expert is in place before
/// any later kernel reads the new slot.
///
/// # Safety
/// `dst` and `src` must be valid, `bytes`-sized, NON-OVERLAPPING device regions (the
/// arena guarantees distinct slots).
pub unsafe fn memcpy_dtod(dst: *mut u8, src: *const u8, bytes: usize) -> Result<()> {
    ensure_hip_status(
        unsafe { rivoli_memcpy_dtod(dst, src, bytes) },
        "memcpy_dtod",
    )
}

/// STREAM-ORDERED device-to-device copy — for a pipeline whose kernels are on a stream.
///
/// A second entry point rather than a `stream` argument on [`memcpy_dtod`], because the two
/// are not one operation with a knob: that one **blocks the host**, and the arena relocation
/// it serves needs exactly that. `memory/routed.rs` compacts a slot while later reads may
/// still resolve to the old address, and this repo carries a measured defect from a read
/// outliving its layer and having its slot copied out from under it — 9 of 8452 reads at
/// `--max-mem 30`, non-deterministic output, and pins do not stop compaction. Replacing that
/// host barrier with a per-stream one would reopen it.
///
/// Added 2026-08-05 for `attn::v4::attention`, which interleaves six device-to-device copies
/// with sixteen launches. Those launches now take a stream, and a blocking `hipMemcpy`
/// between two of them does NOT wait on it: rivoli's streams are `hipStreamNonBlocking`, so
/// the null stream has no implicit ordering against them, and the copy would read `s.qr`
/// before `rmsnorm_batch` wrote it. See the banner above the V4 attention launchers.
///
/// # Safety
/// `dst` and `src` must be valid, `bytes`-sized, NON-OVERLAPPING device regions, and must
/// outlive `stream`'s completion — this returns as soon as the copy is *enqueued*, which is
/// the whole difference from [`memcpy_dtod`] and the whole hazard. `stream` is a live
/// `hipStream_t`, or null for the default stream.
pub unsafe fn memcpy_dtod_async(
    dst: *mut u8,
    src: *const u8,
    bytes: usize,
    stream: *mut c_void,
) -> Result<()> {
    // SAFETY: caller's pointer contract; stream is a live HipStream handle.
    ensure_hip_status(
        unsafe { rivoli_memcpy_dtod_async(dst, src, bytes, stream) },
        "memcpy_dtod_async",
    )
}

/// Fill `bytes` at `dst` with the 32-bit pattern `pat` (`bytes` must be a multiple of 4).
///
/// Poisons a freshly admitted slot so a read-before-write is DETERMINISTIC rather than
/// dependent on what happened to be in memory. `hiprt::rivoli_fill_u32` carries the
/// mechanism (`hipMemsetD32Async` on the null stream since 2026-11-18; a kernel before).
///
/// # Safety
/// `dst` must be a device pointer owning at least `bytes`.
pub unsafe fn fill_u32(dst: *mut u8, pat: u32, bytes: usize) -> Result<()> {
    ensure_hip_status(unsafe { rivoli_fill_u32(dst, pat, bytes) }, "fill_u32")
}

// jscpd:ignore-end

//
// THE LAUNCHER WALL — same exemption, and for the same reason, as the `extern "C"` block
// above: from here to the end of the file every item is a signature mirroring a
// `kernels/*.hip` entry point, and the mirroring is the contract. (It mirrored the Vulkan
// launcher of the same name too, until that backend was retired 2026-08-06.) See the note
// above the extern block for the full argument, and for why a signature-declaring macro
// would not pay.
//
// The gate stays live over everything above — `check`, `device_sync` and the memcpy/fill
// helpers, which is where this file has logic rather than declarations.
//
// > **FALSE, and measured false 2026-08-15.** The marker opens ABOVE the `extern` block, so
// > every one of those helpers is inside the region, not above it — and the exemption is not
// > idle over them: deleting the marker fires a 5-line clone between `rivoli_memcpy_dtod_async`'s
// > `extern` declaration and `memcpy_dtod_async`'s wrapper, which is the one place in this
// > region where a wrapper still restates its own parameters. That is the ONE launcher
// > `launchers!` could not absorb plus its one uncollapsed pair, so the region is doing exactly
// > the job the sentence above says it is not. Left in place rather than deleted because a
// > reader who believes it will look for a gate that is not there; the honest boundary is
// > "everything in the two invocation files and this block is exempt, and `gpustream.rs` and
// > `waist.rs` are where this crate's logic is gated".
// >
// > **2026-11-18:** the clone that sentence cites is gone — `rivoli_device_sync`, the two
// > device-to-device copies and `rivoli_fill_u32` left this `extern` block for direct FFI
// > (`hiprt.rs`), and their wrappers here call those Rust functions. Re-measured the same
// > day with both markers deleted: FOUR clones, so the region is still load-bearing — the
// > two `rivoli_index_score_blocks{,_f32}` extern lists (88 tokens), their two wrappers'
// > destructure-and-call bodies (87 and 39 tokens), and `memcpy_dtod_async`'s wrapper
// > against the signature it now forwards to in `hiprt.rs` (43 tokens).
// >
// > **SUPERSEDED 2026-11-19:** the extern lists and the destructure bodies are gone (the scorers
// > are `=>` rows); re-measured, TWO clones remain — the region's top note has them.
// >
// > **2026-11-19 (Phase 1 integration):** nothing below this note mirrors a C entry point any
// > more (`attend_scratch_floats` is Rust logic, the rest is prose), so the region now ENDS above
// > it, after the memcpy/fill wrappers, and the gate is live from here down.

/// f32 count for the split-KV partial scratch — allocate once per session (never
/// per token). Mirrors the kernel's worst-case (MLA_MAX_SPLITS) sizing.
pub fn attend_scratch_floats(h: usize, kvl: usize) -> usize {
    // `[MLA_MAX_SPLITS·h·kvl]` accumulators, then `[MLA_MAX_SPLITS·h·2]` `(m, l)` pairs; an
    // empty extent is 0, as the C's `H <= 0 || kvl <= 0` was.
    let splits = rivoli_abi::geom::MLA_MAX_SPLITS as usize;
    if h == 0 || kvl == 0 {
        0
    } else {
        splits * h * (kvl + 2)
    }
}

// ── DSA lightning indexer ───────────────────────────────────────────────────────

// ── DeepSeek-V4-Flash attention (S2b) ───────────────────────────────────────────────
//
// **All six take a `stream`, and none did before 2026-08-05.** They are the whole of
// `attn::v4::attention`, and a stream was declined here once on the grounds that "there is
// nothing to overlap with". That premise died when the `.f4` routed streaming pool landed
// and was measured at 1.082 ms/miss, 12.36 GB/s, `slot_stalls` 0 over the real 137.06 GiB
// expert set — the layer's routed fetch is now real work to hide compute behind.
//
// The set converts together or not at all, and that is correctness, not neatness. rivoli's
// streams are `hipStreamNonBlocking` (`hiprt::rivoli_stream_create`), so the null stream carries NO implicit
// ordering against them: one stream-capable launcher beside a null-stream neighbour over the
// same buffer is an unordered read, which is silently wrong, where leaving the whole block
// on the null stream is merely slow. A half-converted set is worse than either end.
//
// The seventh member of the set is not a launcher: [`memcpy_dtod`] is a BLOCKING
// `hipMemcpy` and `attn::v4::attention` interleaves six of them with these launches, so it
// needed [`memcpy_dtod_async`]. Counting six LAUNCHERS and paying six would have reproduced
// the very race the earlier decline predicted. `docs/investigations/v4-flash-port.md` requirement 9.
//
// A GATE NOW SAYS THESE ARE EXERCISED. None did until 2026-08-06: this block used to read
// "NO AUTOMATIC GATE SAYS THESE ARE EXERCISED, and that is now true of every launcher in
// this file" — `tests/kernel_coverage.rs::every_launcher_has_an_oracle` was keyed on
// `backend/vk.rs` and was deleted with that backend rather than re-keyed. It has been
// restored, keyed on `src/backend/` as a whole so the next file move does not repeat the
// deletion. On arrival it found 18 of this file's 48 launchers with no oracle at all.
//
// Read what it does and does not claim before trusting it: it counts a NAME in `tests/`,
// not an assertion, and it is not feature-gated, so it passes under a featureless build
// where none of the oracles it counts can even compile. Its original motivation is worth
// keeping in view: a tranche once shipped two of its hardest kernels unexercised while the
// suite's test COUNT rose, which is exactly what a census catches and a green suite does
// not.
//
// The substance behind the count, for these six: `tests/f4_attn.rs` scores four of them
// inside the whole attention block, and `tests/headtail.rs` scores `rmsnorm_batch` and
// `qk_norm` on their own. An earlier version of this line said `f4_attn.rs` covered all
// six and was wrong about two.

/// The sampled index space one hash fold walks — the scalar half of [`launch_hash_rows`],
/// grouped because `n` and `stride` are two bare counts side by side, so no type check tells one from the other, and a transposed pair
/// still launches a fold that runs and reports — finite, plausible, wrong. Named fields
/// move that mistake to the construction site, where it has a name.
///
/// NOT an ABI type and deliberately not `repr(C)`: nothing here
/// crosses the wall; the Rust launcher (`launch/fwd.rs`) destructures it. Its wrapper is a
/// `launchers!` row in `hip_linalg.rs` since 2026-11-19, when the kernel became Rust, so it
/// sits below the exemption markers as ordinary code (an over-broad exemption is a hole in
/// the gate — review, 2026-08-17).
#[derive(Clone, Copy)]
pub struct HashSpan {
    /// Element count — the fold visits indices `0, stride, 2*stride, … < n`.
    pub n: usize,
    /// SAMPLES the buffer; pass 1 for every element. It exists so one probe arm can touch
    /// every CACHE LINE of a slot while reading a small fraction of its bytes; the mixed-in
    /// index is the element index, so folds at different strides stay sensitive to WHERE a
    /// difference is.
    pub stride: usize,
    /// Offsets the index space so several disjoint buffers can fold into ONE accumulator
    /// and still be sensitive to which buffer each element came from; pass 0 for a single
    /// buffer. The reference is `rivoli_core::hash::xor_fold_from`.
    pub i_base: u64,
}

// ── multi-device: ids, discovery, guards, peer copies ───────────────────────────────────
//
// Phase 1 (2026-12-04). Everything above acts on whatever device the thread has current; what
// follows NAMES a device, so the engine never carries a bare `i32` beside a pointer, a size and
// a stream — the fourth `i32` in a row, which no type check would catch.

/// Whether this build embedded a code object for `arch` — a `false` is a refusal: that device
/// can be enumerated and reported, but not launched on. [`MAX_DEVICES`] is the other half.
pub use crate::module::{MAX_DEVICES, has_embedded_arch};

/// A HIP device index. Newtyped like [`HeadDim`]/[`HeadCount`]: a bare `i32` is transposable
/// with every other `i32` beside it, and a transposed id addresses memory on the wrong GPU.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DeviceId(pub i32);

impl DeviceId {
    /// The device the engine decodes on unless a plan says otherwise.
    pub const PRIMARY: DeviceId = DeviceId(0);
}

/// What [`discover_devices`] learned about one device. `supported` answers "can this BUILD
/// launch a kernel there" — an embedded code object AND a cache slot for the index.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub id: DeviceId,
    pub name: String,
    pub arch: String,
    pub free_bytes: usize,
    pub total_bytes: usize,
    pub supported: bool,
}

/// `hiprt`'s `Result<T, -(hipError_t)>` → this module's `Result<T>`, through the same
/// [`hip_error`] spelling the launchers' status check uses, so a caller cannot tell which form
/// a failure came through.
fn device_result<T>(r: std::result::Result<T, i32>, name: &str) -> Result<T> {
    r.map_err(|code| hip_error(name, code))
}

/// Whether this build can drive the device at `index`: an embedded code object for its arch
/// AND a cache slot to hold it. The second half is `module`'s array bound, and a device this
/// reports as supported must not fail there at launch time.
fn launchable(index: i32, arch: &str) -> bool {
    has_embedded_arch(arch) && usize::try_from(index).is_ok_and(|i| i < MAX_DEVICES)
}

/// Enumerate every device this process can see, in HIP's index order — device 0 first. A device
/// of an unsupported arch is LISTED with `supported: false` rather than hidden, so the engine's
/// placement decision is visible instead of a device count that quietly shrank.
pub fn discover_devices() -> Result<Vec<DeviceInfo>> {
    let count = device_result(rivoli_device_count(), "device_count")?;
    let mut devices = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
    for index in 0..count {
        let arch = device_result(rivoli_device_arch(index), "device_arch")?;
        let name = device_result(rivoli_device_name(index), "device_name")?;
        let (free_bytes, total_bytes) =
            device_result(rivoli_device_mem_info(index), "device_mem_info")?;
        let supported = launchable(index, &arch);
        devices.push(DeviceInfo {
            id: DeviceId(index),
            name,
            arch,
            free_bytes,
            total_bytes,
            supported,
        });
    }
    Ok(devices)
}

/// Make `dev` current for the calling thread.
pub fn set_device(dev: DeviceId) -> Result<()> {
    ensure_hip_status(rivoli_set_device(dev.0), "set_device")
}

/// The calling thread's current device.
pub fn current_device() -> Result<DeviceId> {
    device_result(rivoli_get_device(), "current_device").map(DeviceId)
}

/// A device that is current only for this scope: the previous device is restored on drop.
/// [`enter`](Self::enter) issues NO `hipSetDevice` when already on `dev` — the single-GPU
/// decode re-enters the primary guard around every device-scoped call — so `NO_RESTORE` is
/// the common path, not a rare optimisation.
pub struct DeviceGuard {
    /// The device to restore, or `NO_RESTORE` when `enter` found `dev` already current and
    /// there is nothing to undo.
    prev: i32,
}

/// "This guard did not switch devices" — a valid HIP index is `>= 0`.
const NO_RESTORE: i32 = -1;

impl DeviceGuard {
    /// Enter `dev`'s scope, switching only if it is not already current.
    pub fn enter(dev: DeviceId) -> Result<Self> {
        let prev = device_result(rivoli_get_device(), "current_device")?;
        if prev == dev.0 {
            return Ok(Self { prev: NO_RESTORE });
        }
        ensure_hip_status(rivoli_set_device(dev.0), "set_device")?;
        Ok(Self { prev })
    }
}

impl Drop for DeviceGuard {
    fn drop(&mut self) {
        // Teardown has no one to report to, and a `Drop` that panicked would abort. A failed
        // restore leaves the thread on the device it entered, which the next `enter` corrects
        // from the runtime's own answer — never from a cached one.
        if self.prev != NO_RESTORE {
            let _ = rivoli_set_device(self.prev);
        }
    }
}

/// Block until every kernel on `dev` retires — [`device_sync`] for a device that is not
/// necessarily current.
pub fn device_sync_on(dev: DeviceId) -> Result<()> {
    let _guard = DeviceGuard::enter(dev)?;
    device_sync()
}

/// A peer copy's destination: device and pointer welded, so no call can transpose the ends.
#[derive(Clone, Copy, Debug)]
pub struct PeerDst {
    pub dev: DeviceId,
    pub ptr: *mut u8,
}

/// A peer copy's source. See [`PeerDst`] for why the pair is one argument.
#[derive(Clone, Copy, Debug)]
pub struct PeerSrc {
    pub dev: DeviceId,
    pub ptr: *const u8,
}

/// Copy `bytes` from `src`'s device to `dst`'s device, blocking until the copy completes.
///
/// # Safety
/// `dst.ptr` owns `bytes` bytes of `dst.dev`'s memory, `src.ptr` is `bytes` bytes of
/// `src.dev`'s, and both regions are live for the call.
pub unsafe fn memcpy_peer(dst: PeerDst, src: PeerSrc, bytes: usize) -> Result<()> {
    // SAFETY: the caller's contract, restated by the typed pairs.
    let r = unsafe { rivoli_memcpy_peer((dst.ptr, dst.dev.0), (src.ptr, src.dev.0), bytes) };
    ensure_hip_status(r, "memcpy_peer")
}

// ── host staging: pinned memory and the copy directions ────────────────────────────────
//
// Option 2's primary↔secondary leg moves one hidden row in and one token out per token.
// `hipMemcpyPeer` on a cold pair costs 1.5–10 ms (the driver's peer path wakes a copy engine);
// host-pinned bouncing costs tens of microseconds, and `hipMemcpy` on the null stream drains
// it, so the BLOCKING forms need no separate `device_sync_on` (`secondary.rs`'s `PeerStage`).

/// A copy's two ends, welded so a call cannot transpose them (as [`PeerDst`]/[`PeerSrc`]).
#[derive(Clone, Copy)]
pub struct CopyEnds {
    pub dst: *mut u8,
    pub src: *const u8,
}

/// A HIP-pinned host buffer (`hipHostMallocDefault`): host RAM the driver locked, so the
/// copies below are DMA; it is not device memory, nor device scratch accounting.
pub struct PinnedHostBuf {
    ptr: *mut u8,
    len: usize,
}

impl PinnedHostBuf {
    /// Allocate `bytes` of page-locked host memory, zeroed (`hipHostMalloc` hands back
    /// uninitialised bytes, and [`Self::as_slice`] must not read them).
    pub fn new(bytes: usize) -> Result<Self> {
        ensure!(bytes > 0, "pinned host buffer must have a non-zero extent");
        let ptr = rivoli_pinned_alloc(bytes as u64).cast::<u8>();
        ensure!(!ptr.is_null(), "hipHostMalloc({bytes}) failed");
        // SAFETY: `ptr` owns `bytes` writable bytes until `Drop` frees it.
        unsafe { std::ptr::write_bytes(ptr, 0, bytes) };
        Ok(Self { ptr, len: bytes })
    }

    /// The buffer's start, for a copy that writes it.
    pub fn ptr(&self) -> *const u8 {
        self.ptr
    }

    /// The buffer's start, for a copy that fills it.
    pub fn ptr_mut(&mut self) -> *mut u8 {
        self.ptr
    }

    /// The buffer's extent in bytes — the most one copy can carry.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Always false: [`Self::new`] refuses a zero extent, and `len` without this is a lint.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The buffer's bytes. Initialised by [`Self::new`]'s zero fill and by any copy since.
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` owns `len` initialised bytes for this borrow's lifetime.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// The buffer's bytes, writable.
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` owns `len` initialised bytes; `&mut self` makes the borrow unique.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl Drop for PinnedHostBuf {
    fn drop(&mut self) {
        // SAFETY: this pointer came from `rivoli_pinned_alloc` and is freed once here.
        unsafe { rivoli_pinned_free(self.ptr.cast()) };
    }
}

/// Blocking device-to-host copy of `bytes` from `src` into `dst`: drains the current device's
/// null stream, so it joins ENQUEUED work.
///
/// # Safety
/// `dst` is `bytes` writable host bytes, `src` `bytes` readable device bytes; no overlap.
pub unsafe fn memcpy_d2h(dst: *mut u8, src: *const u8, bytes: usize) -> Result<()> {
    // SAFETY: the caller's contract.
    unsafe { ensure_hip_status(rivoli_memcpy_d2h(dst, src, bytes), "memcpy_d2h") }
}

/// Blocking host-to-device copy of `bytes` from `src` into `dst`: completed before it returns,
/// so a later launch on the same stream reads the bytes.
///
/// # Safety
/// `dst` is `bytes` writable device bytes, `src` `bytes` readable host bytes; no overlap.
pub unsafe fn memcpy_h2d(dst: *mut u8, src: *const u8, bytes: usize) -> Result<()> {
    // SAFETY: the caller's contract.
    unsafe { ensure_hip_status(rivoli_memcpy_h2d(dst, src, bytes), "memcpy_h2d") }
}

/// STREAM-ORDERED device-to-host copy — returns once enqueued, so `dst` must outlive
/// `stream`'s completion.
/// # Safety
/// As [`memcpy_d2h`], plus both regions outlive `stream`'s completion.
pub unsafe fn memcpy_d2h_async(ends: CopyEnds, n: usize, stream: *mut c_void) -> Result<()> {
    // SAFETY: the caller's contract.
    let r = unsafe { rivoli_memcpy_d2h_async(ends.dst, ends.src, n, stream) };
    ensure_hip_status(r, "memcpy_d2h_async")
}

/// STREAM-ORDERED host-to-device copy — returns once enqueued. The count is async.hip's
/// `u64`, forwarded verbatim; [`staging_status`] translates its error fold.
/// # Safety
/// As [`memcpy_h2d`], plus both regions outlive `stream`'s completion.
pub unsafe fn memcpy_h2d_async(ends: CopyEnds, n: u64, stream: *mut c_void) -> Result<()> {
    // SAFETY: the caller's contract.
    let r = unsafe { rivoli_memcpy_h2d_async(ends.dst.cast(), ends.src.cast(), n, stream) };
    staging_status(r, "memcpy_h2d_async")
}

/// async.hip's `HIP_ERR_BASE - hipError_t` fold as a [`Result`], in [`hip_error`]'s spelling.
fn staging_status(r: i32, name: &str) -> Result<()> {
    if r == 0 {
        Ok(())
    } else {
        Err(hip_error(name, r - crate::hiprt::HIP_ERR_BASE))
    }
}
