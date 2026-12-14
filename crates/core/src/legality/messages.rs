//! The refusal and fallback wording of the legality table, one named const per message.

pub(super) const DENSE_HAS_NO_ROUTED_FORMAT: &str = "--mode names how ROUTED EXPERTS are stored, and \
     this architecture is DENSE — it has no experts and no routing, and its weights are \
     bf16 throughout. The flag is ignored, and nothing in the run is stored in the format \
     you named. Residency here is a partition of whole LAYERS (--max-mem decides how many \
     are pinned), never a choice of arithmetic";

pub(super) const DENSE_CACHE_POLICY_IS_ONE_ANSWER: &str = "a dense model reads its layers in fixed \
     cyclic order, which is LRU's pathological case: at any deficit LRU evicts exactly the \
     layer needed next and the hit rate is 0, not pinned/n_layers. Belady on a cyclic scan \
     degenerates to holding a fixed subset, and every fixed subset of size k has the same \
     hit rate k/n — so all three policies are the same answer here and the pin is a static \
     prefix. Use --max-mem, which is the knob that actually moves it";

pub(super) const DENSE_HAS_NO_EXPERT_TRACE: &str = "--trace captures the ROUTED-EXPERT access stream \
     for the offline residency sim, and a dense model makes no routing decisions to record \
     — every layer is read every token, so the trace is derivable from the layer count and \
     carries no information. Accepting it would write a file whose emptiness reads as a \
     measurement";

pub(super) const HYBRID_IS_A_PLAN: &str = "int4 for hot experts and vq3 for cold ones returns as an \
     explicit FormatPlan, not as a pool property. In the old tree the cache picked each \
     expert's FORMAT, so --max-mem and --cache-policy changed the output TEXT; this tree \
     makes that unwriteable (rivoli-core cannot name a weight format) and the mixed-format \
     run comes back once the plan is the thing being chosen. Use int3-vq or int4";

pub(super) const SPARSE_ATTN_DEFERRED: &str = "only --attn dense decodes today. Sparse row selection \
     (streaming sinks+window, the trained-in DSA indexer, MISA) is the first post-dense \
     increment — the indexer weights are not even placed in the resident pin yet";

pub(super) const MTP_DEFERRED: &str = "speculative decode is deferred past parity: the draft head is \
     not loaded and the verify pass is not built. The 2-row batch shape it rides is \
     already designed in (MAXROW), so this is a decode-loop increment, not a re-architecture";

pub(super) const TRACE_IS_TOKEN_MAJOR: &str = "--trace forces the prefill back to TOKEN-MAJOR. A v2 \
     trace carries no token delimiter and recovers one from the layer id descending, which \
     a layer-major prefill never does — a capture under it is silently mis-segmented, the \
     worst outcome for a file that costs a sole-tenant GPU tens of minutes. So this run's \
     prefill wall and reads/token are NOT comparable to an untraced arm (the reference \
     engine measured layer-major prefill at 2.15x token-major, and 28.20 reads/token \
     against 159.56; both are that engine's numbers, not this one's)";

pub(super) const EXPERT_FORMAT_IS_THE_SNAPSHOTS: &str = "--mode names how ROUTED EXPERTS are stored, and \
     on this architecture the checkpoint decides: the experts are read in place from the \
     snapshot in its own FP4 format (e2m1 nibbles, one e8m0 scale per 32 weights), and there is \
     no second container to choose between. The flag is ignored, and nothing in the run is \
     stored in the format you named. What DOES move residency here is --max-mem, which decides \
     how many of the routed experts are pinned";

pub(super) const WINDOW_PLUS_BLOCKS_HAS_NO_DENSE_PATH: &str = "--attn names how attention SELECTS the rows \
     it reads, and this architecture does not offer the choice: every layer attends a \
     sliding_window ring PLUS, on every compressed layer, the pooled blocks the shared KV \
     compressors emitted — neither the dense causal prefix nor any of the three sparse \
     selections. `dense` is ignored rather than honoured — there is no dense path here to fall \
     back to";

pub(super) const BLOCK_INDEXER_SELECTS_NATIVELY: &str = "--attn names how attention SELECTS the rows \
     it reads, and this architecture does not offer the choice: streaming sinks, the DSA \
     token indexer and MISA are all row selections over a DENSE cache, and this cache is a \
     sliding-window ring plus pooled blocks from shared compressors. Its own trained-in \
     indexer ranks COMPRESSED BLOCKS — a different object from GLM's — and decides the set \
     natively wherever the causally-legal set outgrows index_topk. Below that the set already \
     fits and both rules name it, so there is no context ceiling and nothing here to pick. The \
     flag toggles nothing; the run proceeds with the checkpoint's own selection";

pub(super) const MTP_NEEDS_A_MULTI_ROW_EXPERT_KERNEL: &str = "--mtp speculation on this architecture is \
     blocked by a missing KERNEL, not a missing head. The FP4 expert-range kernel is \
     instantiated at R=1 only and its guard refuses anything else, so the greedy decode is \
     structurally single-row: there is no verify pass to batch a draft head's tokens. \
     Speculative decode here is DSpark: pass --dspark with the snapshot directory instead";

pub(super) const TRACE_PREFILL_IS_ONE_PASS: &str = "--trace still captures the routed-expert access \
     stream, but this architecture's prefill is ONE whole-prompt pass — attention is its only \
     cross-token operation, so the ring seeding and the block pooling both take every row at \
     once. A v2 trace recovers its token delimiter from the layer id descending, so the whole \
     prefill lands as a single pseudo-token however long the prompt was. The DECODE half is \
     faithful; prefill reads/token derived from this file are not comparable with GLM's";

pub(super) const K3_FORMAT_IS_THE_CHECKPOINTS: &str = "--mode names how ROUTED EXPERTS are stored, and \
     on this architecture the checkpoint decides: Kimi-K3 SHIPS its 896 experts per layer as \
     MXFP4 (e2m1 nibbles, one e8m0 scale per 32 weights), repacked byte-for-byte into `.f4` \
     with nothing quantized. The flag is ignored, and nothing in the run is stored in the \
     format you named. What moves residency here is --max-mem, which decides how much of the \
     ~1.3 TiB routed set is pinned";

pub(super) const K3_SPARSE_ATTN_HAS_NO_SUBSTRATE: &str = "streaming sinks, the DSA lightning indexer \
     and MISA are all row selections over a dense KV cache, and 69 of this architecture's 93 \
     layers keep NO rows at all — the KDA recurrence folds every position into a fixed \
     [heads][128][128] state, so there is nothing for a selection to select from. The 24 \
     gated MLA layers do keep rows, but this checkpoint ships no indexer to rank them, so \
     `dsa` names weights that do not exist and the other two name an increment nobody has \
     measured on a quarter of a model";

pub(super) const K3_MTP_NEEDS_TWO_KERNELS: &str = "speculative decode on this architecture is blocked \
     by TWO missing kernels, which is more than either other refusal: the MXFP4 situ expert \
     range is instantiated at one row only (its guard refuses nrow != 1), and a verify pass \
     would also need a MULTI-TOKEN KDA recurrence — the chunked kernel whose port must \
     reinstate the UT-transform inverse and the A_qk-diagonal retention together with gating \
     fixtures. There is no draft head loaded either, but the kernels are what would have to \
     arrive first";

/// `--mode` on either Qwen member. The four `QWEN_*` texts are the SHARED row's, so they name no
/// member, no count and no census path: each must stay true of both checkpoints.
///
/// > **CORRECTED 2026-12-14 (qwen4-35b-a3b Q1).** The four texts named Qwen3.8-Flash-Next, its
/// > 512 experts, 36-of-48 layer split, draft-layer parameter figure and census path, and called
/// > its scale grids "widened" — false of Qwen4-35B-A3B, whose grids are F32 at the source.
/// > `QWEN_MTP_NOT_LOADED` also lost two clauses already false of the sibling ("no converter
/// > exists yet", "no decode arm at all").
pub(super) const QWEN_FORMAT_IS_FP8: &str = "--mode names how ROUTED EXPERTS are stored, and on \
     this architecture the checkpoint decides: every routed expert ships as fine-grained \
     block-128 FP8 (F8_E4M3 weights, one weight_scale_inv per 128x128 block) and there is no \
     second container to choose between. The flag is ignored, and nothing in the run is stored \
     in the format you named. What moves residency here is --max-mem, which decides how many \
     FP8 experts stay pinned";

pub(super) const QWEN_ATTN_IS_GDN_PLUS_QSA: &str = "--attn names how attention SELECTS the rows it reads, \
     and this architecture does not offer the choice: three of every four layers are \
     GatedDeltaNet recurrences with no KV rows, and the QSA layer that closes each group runs its \
     trained-in lightning indexer natively (provably dense while the causal prefix fits the \
     indexer's block budget, a top-k block selection beyond it). The flag toggles nothing; the \
     run proceeds with the checkpoint's native selection";

pub(super) const QWEN_TRACE_NOT_AVAILABLE: &str = "--trace captures the v2 binary routed-expert pool stream, \
     and this architecture streams its FP8 experts directly from safetensors shards rather than \
     through the v2 binary pool. Accepting it would write an empty file whose emptiness reads as \
     a measurement";

/// Qwen's `--mtp` wording — the FIRST refusal a `--mtp` run prints since S6.
///
/// `main`'s `requested_flags` puts [`Flag::Mode`] first, and Qwen's `--mode` cell falls back
/// loudly rather than refusing, so `check_legality` reaches this cell: `rivoli DIR --mtp …`
/// prints this text, and `tests/smoke-qwen.sh`'s `--mtp` cell quotes its fragment. Collecting
/// every refusal and reporting the most specific one was CONSIDERED and declined — it would
/// change the refusal contract for four shipped architectures to improve one message, and the
/// ordering is honest: the draft layer's absence is what blocks the run.
pub(super) const QWEN_MTP_NOT_LOADED: &str = "speculative decode on this architecture is blocked THREE \
     deep, and which blocker arrives first is the useful half: the DRAFT LAYER IS NOT IN THE \
     ARTIFACT at all — the `mtp.*` tensors (a draft layer carrying its own full routed-expert MoE \
     block, the EXCLUDED-v1-MTP rows of the checkpoint's tensor census) are excluded BY NAME \
     from the conversion under the v1 scope decision. There is no head to load, rather than a \
     head loaded and left unspent, which is what every other arm's --mtp refusal describes. \
     Behind that, a verify pass needs a MULTI-TOKEN gated-delta step: three of every four layers \
     fold their history into a recurrent state, and pushing two rows through a single-token \
     recurrence is not a batched decode, it is two different states. Behind THAT, a \
     routed-expert range would be instantiated at one row only, as on every arm here";

/// `--mode` on Small: a loud fallback on [`INKLING_MINI_FORMAT_IS_BF16`]'s argument — the
/// checkpoint ships MXFP8, repacked byte for byte into `.mxfp8`, and `Refuse` would kill the
/// no-flags invocation on a clap default. Residency moves with `--max-mem`.
pub(super) const INKLING_SMALL_FORMAT_IS_MXFP8: &str = "--mode names how ROUTED EXPERTS are stored, and \
     this artifact has no such container to choose: Inkling 2 Small ships its 384 experts per \
     layer as native MXFP8 (one e4m3 value per byte, one ue8m0 exponent per 32 weights), \
     repacked byte-for-byte into .mxfp8 with nothing quantized. The flag is ignored, and \
     nothing in the run is stored in the format you named. What moves residency here is \
     --max-mem, which decides how much of the ~600 GB routed set is pinned";

/// `--mtp` on Inkling 2: refused for TWO facts, and the wording carries both. (1) The draft
/// stack is not in the artifact: `mtp.safetensors` (635,801,416 B, sha256-verified beside the Mini
/// shard) is EXCLUDED BY NAME from the text conversion, and Small's MTP weights are likewise
/// unconverted. (2) Mini's loop is not a batch shape a verify pass can step: each pass re-reads
/// the previous pass's block states, so verifying several drafted tokens would replay the loop
/// per token, not widen a batch. Deferred by owner scope (2026-11-23), not planned for v1.
///
/// > **REACHABLE FROM THE CLI SINCE S5 (2026-11-24).** Test-only until Mini's arm landed: Mini's
/// > row answers `--mode` with [`Outcome::FallbackLoudly`] and `--attn` with `Support`, so this
/// > cell IS the first refusal `check_legality` meets and `rivoli MINI_DIR --mtp --bench 1`
/// > prints this text.
///
/// CORRECTED 2026-12-01 (text owed to D5): claim (2) is argued WRONG from the code, unmeasured —
/// `docs/investigations/inkling-drafting.md` D1.
pub(super) const INKLING_MTP_NOT_LOADED: &str = "--mtp refused: the DRAFT STACK IS NOT IN THE ARTIFACT. mtp.safetensors is downloaded and \
     hash-verified beside the checkpoint but EXCLUDED BY NAME from the text conversion. And \
     Mini's looped recurrence is not a batch shape a verify pass can step — each pass re-reads \
     the previous pass's block states, so a multi-token verify would replay the loop, not widen \
     a batch. Deferred, not planned for v1.";

/// `--trace` on a pool-less Inkling artifact (`Engine::open`, from the manifest, before the
/// device): nothing writes it, and a header-only file would read as a capture.
pub const INKLING_TRACE_NEEDS_POOL: &str = "--trace refused: this artifact's routed experts are \
     bf16 with NO EXPERT POOL, and only the pool writes the v2 trace — use a pool-backed (.f4 or \
     .mxfp8) artifact";

/// `--mode` on Inkling 2 Mini: a loud fallback, not a refusal, because the ARTIFACT has no
/// format to choose — Mini's expert blocks are converted DEQUANTIZED to bf16, one container and
/// no second one, so `int3-vq`, `int4` and `hybrid` all name something the run does not store.
/// `Refuse` would kill `rivoli MINI_DIR --bench 4`, the no-flags invocation, on a flag carrying a
/// clap default ([`muse_glimmer`]'s doc carries the argument). `--max-mem` moves residency.
pub(super) const INKLING_MINI_FORMAT_IS_BF16: &str = "--mode names how ROUTED EXPERTS are stored, and this \
     artifact has no such container to choose: Mini's 24 expert blocks are converted \
     DEQUANTIZED to bf16, so every mode names a format the run does not store. The flag is \
     ignored, and nothing in the run is stored in the format you named. What moves residency \
     here is --max-mem, which decides how many of the 24 blocks are pinned";

/// The three sparse selections on Inkling 2 — BOTH members, hence the architecture's name: the
/// attention is a HYBRID of sliding-window and full layers with bias and sinks — a mask over the
/// causal prefix, not a row selection. `dense` is what the full layers genuinely do.
pub(super) const INKLING_SPARSE_ATTN_UNSUPPORTED: &str = "--attn names how attention SELECTS the rows it \
     reads, and Inkling 2 does not offer the choice: its attention is a HYBRID of \
     sliding-window layers and full layers, with relative bias and per-head sinks — a mask over \
     the causal prefix, not a row selection. streaming, dsa and misa all name selections this \
     model does not perform. --attn dense is what the full layers genuinely do";

/// `--cache-policy` on Mini: the 24 expert blocks are partitioned by a FIXED LAYER PREFIX, so
/// all three policies name the same static subset — Glimmer's dense-scan argument, one level up:
/// at any deficit LRU evicts exactly the block needed next. `--max-mem` moves the partition.
pub(super) const INKLING_MINI_CACHE_POLICY_IS_PREFIX: &str = "--cache-policy has one answer here: Mini \
     partitions its 24 expert blocks into a fixed LAYER PREFIX, the same static subset every \
     token, so lru, 2q and arc all name it. Accepting the flag as a choice would record a knob \
     nothing spends. Use --max-mem, which decides how many of the 24 blocks are pinned";
