---
status: live
scope: engine
verdict: Every GPU kernel launcher in the tree as a row — the same population `crates/cli/tests/kernel_coverage.rs` censuses, which prints its launcher, oracle, deferred, production-caller and uncalled counts on every run and holds this table to its launcher population at both ends — with the models that call it, the production site that calls it, and the mode that reaches it, all derived from the `launchers!` DSL and from the engine's own call sites rather than from memory. It also carries the launchers that NO production code calls, each classified with the evidence that puts it in a category: superseded by a shipped sibling (among them `qk_norm` and `act_quant_f8`, whose callers went with V4-Flash-0731), wired ahead of the commit that calls it, ahead of an arm that has not chosen on-device decode (inkling S4), or pending a deferred milestone (M13's GLM DSA). Reuse is measured, not hoped for: `argmax` serves all five architectures through one implementation. The uncalled table is enforced, not remembered — `kernel_coverage.rs`'s liveness census refuses an uncalled launcher absent from it, a stale row, and a row naming a launcher that no longer exists, and derives its heading's count from the table itself.
---

# The kernel inventory

Derived 2026-09-08 on rh-anine / this worktree. Read the derivation before the table: every
column is a query, and a query can be wrong.

## How each column was built, and what would make it lie

* **Rows.** The `launchers!` DSL rows in `crates/backend/src/{hip_linalg,hip_activation,hip_blocks,hip_attn}.rs`
  (`hip_activation` split out of `hip_linalg` 2026-11-18)
  (grammar `rust_fn => rivoli_x(..), "tag" (args)`; the `rust_fn -> c_symbol, "tag" (args)` form
  for a hipcc launcher stopped parsing 2026-11-19 with the last C kernel, and hipcc left the
  build 2026-11-20); no launcher is hand-written any more. (CORRECTED 2026-11-19:
  four were, until `hash_rows` (L1), the two block scorers (L3) and `gdn_recurrent_f32` (L2)
  became `launchers!` rows when their kernels moved to Rust — the scorers' rows live in
  `hip.rs`. The TU column names the Rust file for every launcher, every kernel being Rust after
  the Phase 1 integration.) The count is not stated here: `kernel_coverage.rs` prints it on
  every run (`N launchers: N with oracles, 0 deferred`) and holds this table to the same
  population at both ends, so a stated copy could only drift. (CORRECTED 2026-12-16, with
  `act_quant_f8_amax_prefix`'s row: the sentence stated 107 and is deleted rather than bumped;
  the corrections below record what it read before.) (CORRECTED 2026-11-25: the sentence read 66, the
  population before the inkling rows and S6's MXFP8 expert range landed — the census figure is
  is the one to trust when the two disagree, which is what it is for. CORRECTED 2026-12-01:
  97 — S7's fourteen layer-major prefill launchers, the batched QSA top-k, and indexed attention landed with differential oracles.
  CORRECTED 2026-12-08: 107 — merge of main's Qwen S6/S7 rows with the V4.1/DSpark branch,
  whose ten rows main's table lacked: `engram_gate_f32`, `bf16_scale_inplace_f32`,
  `row_topk16_f32`, `grouped_dyn_conv_f32`, `gemv_bf16_r4`/`_r8`, `gemv_fp8_r4`/`_r8`,
  `moe_expert_range_f4_batch` and `moe_expert_range_nvfp4_situ`. The union was taken row by row;
  the census re-derived the count, `--nocapture`, deviceless. CORRECTED 2026-12-19: 111 — merge
  of main's lossless-compression launchers (`rans_decode`, `moe_expert_range_mxfp8_rans_situ`)
  into the standard-formats branch; the census counts the merged table at 111, re-derived
  `--nocapture`, deviceless.)
* **Model columns.** A cell is lit only by a **production** reference: an import from or a call
  through the ABI wall inside `crates/engine/src/**` or `crates/cli/src/**`. Test files never
  light a cell. That distinction is the table's whole point: `kernel_coverage.rs` asks *"does an
  oracle exercise this launcher?"* and answers yes for every one, while the uncalled table below
  lists those with no caller in any binary anyone ships (CORRECTED 2026-12-16: the bullet stated
  "all 107" and "11"; both counts are the census's and the table's, so they are deleted, not
  bumped). Coverage and liveness are different questions, and only this table
  asks the second one. (CORRECTED 2026-11-25: 66/13, from the same stale pair the Rows bullet
  records. CORRECTED 2026-11-30: 70/11 — S6's Qwen engine shipped, its forward pass calls 18
  launchers, and the four rows still classified "qwen S3 ahead of S6" moved to the Qwen column;
  the uncalled heading below is derived from its own table, so 12 there is checked. CORRECTED
  2026-12-01: 85/12 — S7's fourteen prefill launchers have production callers, and QSA's tile
  selection moved `index_topk`/`index_topk_rows` to Qwen. CORRECTED 2026-12-08: 96/11 — merge of
  main's Qwen S6/S7 rows with the V4.1/DSpark branch: the branch's ten launchers all have
  production callers, and the merged uncalled table holds eleven rows, which the heading had
  stated as 12 until the liveness census refused the disagreement. CORRECTED 2026-12-19: 94/13 —
  the V4-0731 arm's deletion left `qk_norm` with no production caller, and the shared expert's
  block-128 branch it alone took left `act_quant_f8` with none. CORRECTED 2026-12-19: 98/13 —
  the merge with main's compression rows, every one of which has a production caller.)
* **`Activated at`.** The module and the enclosing function of the production reference, so a row
  can be re-checked by opening one file. Where the mode is decided by a dispatch rather than a
  location, the dispatch is named (e.g. `RoutedFmt::{I4,Vq3}` in `glm/mlp.rs`).
* **The `Qwen` column is lit by the S6 engine.** `crates/engine/src/qwen/` builds and runs
  (`QwenEngine` through the shared synchronous arm driver), so the column's lit rows have a
  production Qwen caller (CORRECTED 2026-12-16: no count, since no check derives one): S7's
  row-batched prefill kernels, `index_topk`/`index_topk_rows` from QSA tile selection, the S6
  callers — the four kernels that landed with their oracles ahead of the engine
  (`gdn_recurrent_f32`, `gated_residual_collapse_f32`, `index_pool_norm_f32`,
  `index_score_blocks_f32`) and the shared kernels the GDN/QSA/MoE forward pass reaches — and
  the two W8A8 kernels of `moe_table/arith.rs`.
  `argmax` is reached through `seam/helpers::device_argmax` from that shared decode arm, which
  is why its cell names `qwen/decode` rather than a call inside `qwen/`.
* **What would make it lie.** A launcher reached only through a `dyn`/fn-pointer table or a macro
  that synthesises the name would read as uncalled; a `#[cfg]`-compiled-out call site would read
  as live. Both were checked by hand for the eleven rows of 2026-12-08 (each is cited below), and
  neither was found — every one of them is referenced by a test file and by nothing that ships.
  `qk_norm` and `act_quant_f8` were checked the same way on 2026-12-19, when their callers went.
  (CORRECTED 2026-12-16: `act_quant_f8_amax_prefix` and `silu_mul_bf16` are called by the
  `ExpertArith::AmaxDivBf16` arms of `moe_table/arith.rs::expert_quantise_on_grid` and
  `expert_swiglu`, and `bf16_scale_inplace_f32` gains a Qwen caller there, `expert_quantise`, which
  rounds the member's first quantise input to bf16.) The first two's lit Qwen cells are what the census reads: the text of a call under `crates/engine/src`,
  not a reachable path. (CORRECTED 2026-12-22: the CLI refused the member that selects that arm
  until plan Q6; `main.rs::dispatch` now opens it, so the shipped binary reaches these calls.)

## The table

> **2026-12-19 (DeepSeek-V4-0731 deleted):** the V4-0731 engine arm went with its checkpoint
> (`v4/attn.rs`, `v4/blocksel.rs`, `v4/moe.rs`, `v4/pin.rs`), and the `V4` column now means the
> V4 family's one live arm, V4.1. Every row whose `activated at` cell named a deleted module was
> re-derived from the V4.1 call sites (`crates/engine/src/{v41,moe_shared,resident,v4}` — the
> last is now the shared helpers V4.1 instantiates); cells for other architectures are untouched.
> Two launchers lost their only callers: `qk_norm` (`v4/attn.rs::qkv_project`) and
> `act_quant_f8` (the shared expert's block-128 branch, which only V4-0731 took), both rows of
> the uncalled table as superseded. No kernel was deleted. The `activated at` cells whose
> FUNCTION was deleted (`hc_pre`, `hc_post`, `embed_bf16_row_bcast`) were re-derived from the
> launch sites, and `argmax`'s arm list lost `v4`.

> **2026-12-03 (Inkling k-row speculative verify):** three rows below gained `R > 1`
> instantiations with NO C twin — `gemv_fp8` (`_r3`, `_r4`, row-grid route only), `gemv_bf16`
> (an `nrow` parameter; `_r2`..`_r4`) and `moe_expert_range_f4_situ_f32` (`_r2`..`_r4` pairs).
> Each is scored row-for-row, bit-for-bit, against its `R = 1` kernel by
> `crates/engine/tests/kernel_rows_{gemv,moe_f4}.rs`, held there by `kernel_coverage`'s
> `ROW_SUITES` census. The `R = 1` kernels' code: `gemv_bf16` is NOT byte-identical to its
> pre-change build (schedule, SGPR allocation and `s_nop` padding moved; all 45 floating-point
> instructions identical in order, operands and registers — the note at
> `crates/kernels/src/linalg.rs::gemv_bf16_rows`), and the other R = 1 kernels touched
> (`gemv_fp8`, `_r2`, both split-K, the six fp4 range kernels) are byte-identical. `gemv_bf16`'s
> per-row identity also needs the verify buffer's row 0 to keep serial decode's `x` alignment
> mod 16 (`launch_gemv_bf16`'s doc).

> **2026-12-05 (merge of `kryptt/inkling-multirow-models`):** the four- and eight-row GEMVs now
> have dedicated launchers (`rivoli_gemv_{fp8,bf16}_r4`/`_r8`, rows above), so
> `gemv_fp8_r4`/`gemv_bf16_r4`/`gemv_fp8_r8`/`gemv_bf16_r8` are `ORACLE_VALIDATED` through
> `kernel_gemv_r4.rs` rather than `ROW_SUITES` rows; those hold `gemv_fp8`'s and `gemv_bf16`'s
> `R = 2/3` instantiations plus the f4 `_r2..r4` pairs. The split-K phases ride the dedicated
> launchers (`LAUNCHED_BY`), and the `ROW_SUITES` population excludes them because the
> launcher's own suite already scores every row it runs.
>
> **2026-12-10:** `kernel_gemv_r4.rs` was folded into `kernel_rows_gemv.rs` (its four
> launchers, every shape it ran, the ragged-bf16 relative case and the fixed-width guards), so
> the four/eight-row GEMVs are `ORACLE_VALIDATED` through `kernel_rows_gemv.rs` now.

> **2026-12-07 (V4 k-row speculative verify):** `moe_expert_range_f4_batch` (row above) is
> `launch_moe_expert_range_f4`'s ABI with `nrow` 1..=4, launching six new `_r{2,3,4}` kernels
> in `crates/kernels/src/moe_f4.rs` — no C twin above R = 1. `launch_moe_expert_range_f4` itself
> is unchanged and still refuses `nrow = 2` (1003, the bit-identity gate's row for it). The
> batch's per-token identity against that R = 1 launch is scored bit-for-bit by
> `crates/engine/tests/kernel_rows_moe_f4.rs` and held by `kernel_coverage`'s `ROW_SUITES`;
> `LAUNCHED_BY` rows the six kernels under the batch launcher and `ORACLE_VALIDATED` waives
> their missing C-twin rows.

> **2026-11-19 (Rust-kernel Phase 1 L4):** the five rows whose TU read `attn.hip` are Rust now,
> in `crates/kernels/src/attn/` (`mla.rs`, `dense.rs`, `gqa.rs`), launched through `=>` rows and
> `crates/backend/src/launch/attn.rs`; `attn.hip` is deleted and each launcher is scored by
> `tests/bit-identity.sh` against the tagged hipcc twin (all five BIT-IDENTICAL in arm A,
> 18/18 rows, 2026-11-19; `rust-kernels.md` §5, Phase 1 L4 — device lease). `mla_attend` is two kernels (the attend
> and its split combine) behind one launcher, rowed under it by `kernel_coverage.rs`'s
> `LAUNCHED_BY`. Names are unchanged in both columns.

> **2026-11-18 (Rust-kernel Phase 0a):** the 13 rows whose TU reads `activation.rs` /
> `residual.rs` are Rust now (`act_quant_f8`'s cell read `moe_f4.hip`, the TU that CALLS it
> C-to-C — wrong before this move too; it still does, through the Rust export; *2026-11-19: that
> export went with L2, whose Rust `moe_f4` launcher calls the Rust function directly*) — `crates/kernels/src/`, launched through `launchers!`'s `=>`
> rows and `crates/backend/src/rk_launchers.rs` (split by family into `src/launch/` at the
> Phase 0 merge review, 2026-11-18); `activation.hip` and `residual.hip` are
> deleted, and each kernel is scored byte-for-byte against its tagged hipcc twin by
> `tests/bit-identity.sh`. Names are unchanged in both columns.
>
> **2026-11-19 (Rust-kernel Phase 1 L3):** the rows reading `indexer.rs` / `blockindex.rs` are
> Rust likewise (`indexer.hip`, `blockindex.hip` deleted). The two block scorers were the
> `hip.rs` hand-written pair; they are `=>` rows now, so their declaration cells name the kernel.
>
> **2026-11-19 (Phase 1 L3, same day):** the `kvcompress.rs` and `mla.rs` rows likewise
> (`kvcompress.hip`, `mla.hip` deleted). `mla_absorb_fp8`/`mla_value_fp8` each launch one of two
> kernels (`_r2` at two token rows), as they did in C.
>
> **2026-11-19 (Rust-kernel Phase 1, L2):** the four `recurrent.rs` rows and the six `moe.rs` /
> `moe_f4.rs` rows likewise — `recurrent.hip`, `moe.hip` and `moe_f4.hip` are deleted. The C
> entry column keeps the tag's launcher names (`moe_acc_drain_s`): the Rust launchers kept
> them. `gdn_recurrent_f32` was a hand-written launcher (`GdnBufs`); its launcher is Rust now
> and a `=>` row's call expression is free-form, so it is a DSL row again and its row moved up
> beside its family.

| kernel (`launch_…`) | C entry | TU | GLM | V4 | K3 | Glimmer | Qwen | activated at (module :: fn) |
|---|---|---|---|---|---|---|---|
| `rmsnorm_centered_single` | `rmsnorm_centered_single` | activation.rs | · | · | · | **✓** | **✓** | glimmer/forward :: branch_add, pre_norm; qwen/qsa/device :: rmsnorm_device_heads |
| `rmsnorm_single` | `rmsnorm_single` | activation.rs | **✓** | · | **✓** | **✓** | · | glimmer/forward; glm/attn; glm/forward; k3/forward :: cache_and_absorb, embed_rows, qkv_project, rms_vec |
| `rmsnorm_weightless_batch` | `rmsnorm_weightless_batch` | activation.rs | · | · | · | **✓** | · | glimmer/forward :: attention, embed |
| `l2_clip` | *(no C twin)* | activation.rs | · | · | · | · | · | inkling/forward :: k_norm |
| `scaled_l2_clip` | *(no C twin)* | activation.rs | · | · | · | · | · | inkling/forward :: q_norm |
| `log_scaled_l2_clip` | *(no C twin)* | activation.rs | · | · | · | · | · | inkling/forward :: q_norm / rel_bias_path |
| `mxfp8_dequant` | *(no C twin)* | activation.rs | · | · | · | · | · | *(inkling S6; oracle-validated, no C twin)* |
| `nvfp4_dequant` | *(no C twin)* | activation.rs | · | · | · | · | · | *(inkling on-device NVFP4 decode, ahead of its arm; oracle-validated, no C twin)* |
| `sconv` | *(no C twin)* | activation.rs | · | · | · | · | · | inkling/forward :: kv_path; inkling/decode :: post_sconv |
| `sconv_dynamic` | *(no C twin)* | activation.rs | · | · | · | · | · | inkling/forward :: kv_path |
| `sink_attend` | *(no C twin)* | activation.rs | · | · | · | · | · | inkling/forward :: attend_gqa, block_res_attend |
| `message_gate` | *(no C twin)* | activation.rs | · | · | · | · | · | inkling/forward :: message_gate |
| `vaxpy` | *(no C twin)* | activation.rs | · | · | · | · | · | inkling/decode :: moe |
| `kv_scatter` | *(no C twin)* | activation.rs | · | · | · | · | · | inkling/forward :: kv_path |
| `rel_bias_gather` | *(no C twin)* | activation.rs | · | · | · | · | · | inkling/forward :: rel_bias_path |
| `grouped_dyn_conv_f32` | *(no C twin)* | dflash2.rs | · | · | · | **✓** | · | glimmer/drafter :: conv_prepare, conv_finish |
| `row_topk16_f32` | *(no C twin)* | dflash2.rs | · | · | · | **✓** | · | glimmer/drafter :: select |
| `rope_interleave` | `rope_interleave` | activation.rs | **✓** | · | · | · | · | glm/attn :: cache_and_absorb |
| `rope_split_half` | `rope_split_half` | activation.rs | · | · | · | **✓** | **✓** | glimmer/forward :: attention; qwen/indexer/rope :: apply_device_heads_at |
| `situ_glu_f32` | `situ_glu_f32` | activation.rs | · | · | **✓** | · | · | k3/forward :: situ_mlp |
| `swiglu` | `swiglu` | activation.rs | **✓** | · | · | **✓** | **✓** | glimmer/forward; glm/mlp :: desc_of, mlp; moe_table/arith :: expert_swiglu; qwen/decode_moe :: moe_shared_and_router; qwen/forward :: moe_shared_tile |
| `swiglu_clamped_bf16` | `swiglu_clamped_bf16` | activation.rs | · | **✓** | · | · | · | moe_table/arith :: expert_swiglu (from moe_shared/dense :: run) |
| `silu_mul_bf16` | *(no C twin)* | activation.rs | · | · | · | · | **✓** | moe_table/arith :: expert_swiglu |
| `silu_mul_clamped_bf16` | *(no C twin)* | activation.rs | · | · | · | · | · | moe_table/arith :: expert_swiglu |
| `attend` | `mla_attend` | attn/mla.rs | **✓** | · | · | · | · | glm/attn :: attend_rows |
| `gather_attn_shared_kv` | `gather_attn_shared_kv` | attn/dense.rs | · | **✓** | · | · | · | v41/attn; v41/dspark/forward :: attend_launch, attend_project |
| `gqa_attend` | `gqa_attend` | attn/gqa.rs | · | · | · | **✓** | **✓** | glimmer/forward :: attention; qwen/qsa/device :: attend_and_project_out |
| `gqa_selected_attend` | *(no C twin)* | attn/gqa.rs | · | · | · | · | **✓** | qwen/qsa/device :: step_token, attend_tile |
| `latent_selected_attend` | *(no C twin)* | attn/selected.rs | · | · | · | · | · | glm53/sparse :: attend |
| `gqa_block_attend` | `gqa_block_attend` | attn/gqa.rs | · | · | · | **✓** | · | glimmer/drafter/step :: attend |
| `mha_attend` | `mha_attend` | attn/dense.rs | · | · | **✓** | · | · | k3/forward :: mla_attention |
| `act_quant_f4_rotated` | `act_quant_f4_rotated` | blockindex.rs | · | **✓** | · | · | · | v41/attn :: index_ingest, index_query |
| `append_kv` | `append_kv` | fwd.rs | **✓** | · | · | · | · | glm/attn :: cache_and_absorb |
| `argmax` | `argmax` | fwd.rs | **✓** | **✓** | **✓** | **✓** | **✓** | greedy :: launch_pick, launch_picks (every arm's head pick: glimmer, glm, inkling, k3, qwen, v41) |
| `embed_i8_row` | `embed_i8_row` | fwd.rs | **✓** | · | · | · | · | glm/forward :: embed_rows |
| `flag_nonfinite` | `flag_nonfinite` | fwd.rs | **✓** | · | · | · | · | glm/forward :: embed_rows |
| `gather_rope` | `gather_rope` | fwd.rs | **✓** | · | · | · | · | glm/attn :: cache_and_absorb |
| `logit_softcap` | `logit_softcap` | fwd.rs | · | · | · | **✓** | · | glimmer/forward :: sample |
| `sigmoid_gate` | `sigmoid_gate` | fwd.rs | · | · | **✓** | **✓** | **✓** | glimmer/forward; k3/forward :: attention, mla_attention; qwen/qsa/device :: attend_and_project_out |
| `vadd` | `vadd` | fwd.rs | **✓** | · | **✓** | **✓** | **✓** | glimmer/forward; glm/attn; glm/mlp; k3/forward :: add_sub_to_pref, branch_add, desc_of, moe_ffn; qwen/ple :: ple_conv_tile |
| `embed_bf16_row_bcast` | `embed_bf16_row_bcast` | headtail.rs | · | **✓** | **✓** | **✓** | **✓** | glimmer/forward; k3/forward; qwen/forward; v4/forward; v41/dspark/forward :: embed, forward, launch_markov_bias_primary, one, rms_vec |
| `hc_head_collapse` | `hc_head_collapse` | headtail.rs | · | **✓** | · | · | · | v41/forward; v41/dspark/forward :: hc_tables, sublayer |
| `index_append` | `index_append` | indexer.rs | · | · | · | · | · | glm53/sparse :: cache_rows |
| `index_head_route` | `index_head_route` | indexer.rs | · | · | · | · | · | *(no production reference)* |
| `index_pool_norm_f32` | `index_pool_norm_f32` | indexer.rs | · | · | · | · | **✓** | qwen/indexer/device :: pool_block |
| `index_pool_push` | `index_pool_push` | indexer.rs | · | · | · | · | · | *(no production reference)* |
| `index_score` | `index_score` | indexer.rs | · | · | · | · | · | *(no production reference)* |
| `index_topk` | `index_topk` | indexer.rs | · | · | · | · | **✓** | qwen/indexer/device :: topk_row |
| `index_topk_rows` | *(no C twin)* | indexer.rs | · | · | · | · | **✓** | block_index/device :: select_tile |
| `layernorm` | `layernorm` | indexer.rs | · | · | · | · | · | *(no production reference)* |
| `layernorm_rows_bf16` | *(no C twin)* | indexer.rs | · | · | · | · | · | glm53/sparse :: index_rows |
| `gemm_bf16` | `gemm_bf16` | kvcompress.rs | · | **✓** | **✓** | **✓** | **✓** | glimmer/forward; k3/forward; resident; v41/attn; v41/compress :: bproj, deposit, index_ingest, index_query, proj, run_ratio_one; qwen/qsa/device :: project_tile, attend_tile, project_and_split_qkv, attend_and_project_out |
| `gemm_bf16_grouped` | *(no C twin)* | prefill_gemm.rs | · | · | · | · | · | glm53/sparse/project :: project_heads |
| `softmax_pool4_bf16` | *(no C twin)* | kvcompress.rs | · | · | · | · | · | glm53/sparse :: index_rows |
| `kv_compress_decode` | `kv_compress_decode` | kvcompress.rs | · | **✓** | · | · | · | v41/compress :: finish_row |
| `kv_compress_deposit` | `kv_compress_deposit` | kvcompress.rs | · | **✓** | · | · | · | v41/compress :: deposit |
| `kv_compress_prefill` | `kv_compress_prefill` | kvcompress.rs | · | **✓** | · | · | · | v41/compress :: finish_prefill |
| `gemv_bf16` | *(no C twin)* | linalg.rs | · | · | · | · | · | inkling/forward :: proj |
| `gemv_fp8_bf16_table` | *(no C twin)* | decode_ops.rs | · | · | · | · | **✓** | moe_table/decode :: launch |
| `sigmoid_scale_f32` | *(no C twin)* | decode_ops.rs | · | · | · | · | **✓** | qwen/decode_moe :: moe_shared_and_router; qwen/forward :: moe_tail |
| `silu_scaled_f32` | *(no C twin)* | decode_ops.rs | · | · | · | · | **✓** | qwen/step :: hc_collapse; qwen/forward :: gr_read |
| `gemm_fp8_bf16_rows` | *(no C twin)* | prefill_gemm.rs | · | · | · | · | **✓** | moe_table/tile :: project |
| `gemm_fp8_bf16_w16` | *(no C twin)* | gemm_fp8_wmma.rs | · | **✓** | · | · | · | v4/engine :: grouped |
| `moe_combine_rows` | *(no C twin)* | prefill_gemm.rs | · | · | · | · | **✓** | moe_table/decode :: launch |
| `moe_gather_rows` | *(no C twin)* | prefill_ops.rs | · | · | · | · | **✓** | moe_table/tile :: gather |
| `moe_scatter_rows` | *(no C twin)* | prefill_ops.rs | · | · | · | · | **✓** | moe_table/tile :: run |
| `gated_residual_collapse_rows_f32` | *(no C twin)* | prefill_ops.rs | · | · | · | · | **✓** | qwen/forward :: gr_collapse; qwen/step :: hc_collapse |
| `gated_residual_write_rows` | *(no C twin)* | prefill_gr.rs | · | · | · | · | **✓** | qwen/forward :: gr_write; qwen/step :: hc_write; qwen/mtp :: fuse |
| `rmsnorm_centered_cycle_rows` | *(no C twin)* | prefill_gr.rs | · | · | · | · | **✓** | qwen/forward :: cycle_norm |
| `rmsnorm_centered_rows_f32` | *(no C twin)* | prefill_ops.rs | · | · | · | · | · | *(no production reference)* |
| `rope_split_half_rows` | *(no C twin)* | prefill_ops.rs | · | · | · | · | · | *(no production reference)* |
| `rope_split_half_tile` | *(no C twin)* | prefill_qsa.rs | · | · | · | · | **✓** | qwen/qsa/device :: rope_tile |
| `split_q_gate_rows` | *(no C twin)* | prefill_ops.rs | · | · | · | · | **✓** | qwen/qsa/device :: split_norm_tile |
| `topk_rows_i32` | *(no C twin)* | prefill_ops.rs | · | · | · | · | **✓** | qwen/engine :: route_chunk |
| `vaxpy_rows` | *(no C twin)* | prefill_ops.rs | · | · | · | · | · | *(uncalled — see the uncalled table)* |
| `gemv_bf16_r4` | *(no C twin)* | linalg.rs | · | · | · | **✓** | · | glimmer/layer :: proj_rows |
| `gemv_bf16_r8` | *(no C twin)* | linalg.rs | · | · | · | **✓** | · | glimmer/layer :: proj_rows |
| `gemv_f32` | `gemv_f32` | linalg.rs | **✓** | **✓** | · | · | · | glm/mlp; moe_shared/dense :: route_layer, rows |
| `gemv_fp8` | `gemv_fp8` | linalg.rs | **✓** | · | · | **✓** | · | glimmer/forward; glm/attn; glm/mlp :: desc_of, output_project, proj, qkv_project |
| `gemv_fp8_r4` | *(no C twin)* | linalg.rs | · | · | · | **✓** | · | glimmer/layer :: proj_rows |
| `gemv_fp8_r8` | *(no C twin)* | linalg.rs | · | · | · | **✓** | · | glimmer/layer :: proj_rows |
| `gemv_i4` | `gemv_i4` | linalg.rs | · | · | · | · | · | *(no production reference)* |
| `gemv_i8` | `gemv_i8` | linalg.rs | **✓** | · | · | · | · | glm/forward :: tail |
| `gemv_vq` | `gemv_vq` | linalg.rs | · | · | · | · | · | *(no production reference)* |
| `vq_encode` | `vq_encode` | linalg.rs | · | · | · | · | · | *(no production reference)* |
| `act_quant_f8_prefix` | `act_quant_f8_prefix` | mla.rs | · | **✓** | · | · | **✓** | moe_shared; v41/attn; v41/compress; v41/dspark/forward; v41/dspark/prefill; v41/forward :: apply_engram, attend_project, finish_prefill, finish_row, gate, kv_rows, main_embed_chain, moe, output_project, qkv_chain, qkv_project, run, run_ratio_one; moe_table/arith :: expert_quantise_on_grid |
| `gemv_fp8_bf16` | `gemv_fp8_bf16` | mla.rs | · | **✓** | · | · | · | v4/engine; v41/dspark/forward; v41/dspark/prefill :: attend_project, grouped, main_embed_chain |
| `act_quant_f8_amax_prefix` | *(no C twin)* | mla.rs | · | · | · | · | **✓** | moe_table/arith :: expert_quantise_on_grid |
| `mla_absorb_fp8` | `mla_absorb_fp8` | mla.rs | **✓** | · | · | · | · | glm/attn :: cache_and_absorb |
| `mla_value_fp8` | `mla_value_fp8` | mla.rs | **✓** | · | · | · | · | glm/attn :: output_project |
| `qk_norm` | `qk_norm` | mla.rs | · | · | · | · | · | *(uncalled — see the uncalled table)* |
| `rmsnorm_batch` | `rmsnorm_batch` | mla.rs | · | **✓** | · | · | · | v4/forward; v41/attn; v41/compress; v41/dspark/forward; v41/dspark/prefill; v41/forward; v41/route_probe :: collapse_and_norm, collapse_with_pre_mix, head_finish, index_ingest, kv_rows, main_embed_chain, match_head_chunk, predict, qkv_chain, qkv_project, run_ratio_one, sublayer |
| `rope_adjacent` | `rope_adjacent` | mla.rs | · | **✓** | · | · | · | v41/attn; v41/compress; v41/dspark/forward :: attend_project, kv_rows, qkv_chain, rope, run_ratio_one |
| `moe_acc_drain` | `moe_acc_drain_s` | moe.rs | **✓** | **✓** | · | · | · | glm/mlp; moe_shared; moe_shared/prefill; v41/dspark/forward :: desc_of, drain_into, drain_rows, launch_routed, routed_experts |
| `moe_acc_drain_to` | `moe_acc_drain_to_s` | moe.rs | · | · | **✓** | · | · | k3/forward :: moe_ffn |
| `moe_expert_range` | `moe_expert_range` | moe.rs | **✓** | · | · | · | · | glm/mlp :: expert_range |
| `moe_expert_range_i4` | `moe_expert_range_i4` | moe.rs | **✓** | · | · | · | · | glm/mlp :: expert_range |
| `act_quant_f8` | `act_quant_f8` | activation.rs | · | · | · | · | · | *(uncalled — see the uncalled table)* |
| `moe_expert_range_f4` | `moe_expert_range_f4` | moe_f4.rs | **✓** | **✓** | · | · | · | glm/mlp; moe_shared :: expert_range, range_single |
| `moe_expert_range_f4_batch` | *(no C twin)* | moe_f4.rs | · | **✓** | · | · | · | moe_shared :: batch_launch |
| `moe_expert_range_f4_gather` | *(no C twin)* | moe_f4.rs | · | **✓** | · | · | · | moe_shared :: grouped_layer |
| `moe_expert_range_f4_situ` | `moe_expert_range_f4_situ` | moe_f4.rs | · | · | **✓** | · | · | k3/forward :: expert_range |
| `moe_expert_range_f4_situ_f32` | *(no C twin)* | moe_mxfp8.rs | · | · | · | · | · | inkling/moe_mxfp8 :: range |
| `moe_expert_range_mxfp8_situ` | *(no C twin)* | moe_mxfp8.rs | · | · | · | · | · | inkling/decode :: expert_range |
| `moe_expert_range_mxfp8_rans_situ` | *(no C twin)* | rans.rs | · | · | · | · | · | inkling/moe_mxfp8 :: range |
| `moe_expert_range_nvfp4_situ` | *(no C twin)* | moe_mxfp8.rs | · | · | · | · | · | inkling/moe_mxfp8 :: range |
| `gated_delta_recurrent_f32` | `gated_delta_recurrent_f32` | recurrent.rs | · | · | **✓** | · | · | kda/device :: Pass::recur (from k3/forward :: kda_attention) |
| `gated_delta_recurrent_rows_f32` | *(no C twin)* | recurrent.rs | · | · | · | · | · | kda/device :: Pass::recur, steps of several rows (no arm runs one yet; GLM-5.3-Flash's prefill and draft verify are its users) |
| `rmsnorm_gate_heads_f32` | `rmsnorm_gate_heads_f32` | recurrent.rs | · | · | **✓** | · | **✓** | kda/device :: gated_norm (from k3/forward :: kda_attention); qwen/forward :: row; qwen/gdn :: step_rows |
| `short_conv_silu_f32` | `short_conv_silu_f32` | recurrent.rs | · | · | **✓** | · | **✓** | kda/device :: Pass::convolve (from k3/forward :: kda_attention); qwen/gdn :: advance_carry |
| `short_conv_silu_rows_f32` | *(no C twin)* | recurrent.rs | · | · | · | · | · | kda/device :: Pass::convolve, steps of several rows (as `gated_delta_recurrent_rows_f32`) |
| `gdn_recurrent_f32` | `gdn_recurrent_f32` | recurrent.rs | · | · | · | · | **✓** | qwen/gdn :: advance_carry |
| `attn_res` | `attn_res` | residual.rs | · | · | **✓** | · | · | k3/forward :: fold_into_h |
| `gated_residual_collapse_f32` | `gated_residual_collapse_f32` | residual.rs | · | · | · | · | · | *(uncalled — see the uncalled table)* |
| `hc_post` | `hc_post` | residual.rs | · | **✓** | · | · | · | v4/forward :: hc_post (from `Hc::expand` in v41/forward :: sublayer, and v41/dspark/forward :: sublayer) |
| `hc_pre` | `hc_pre` | residual.rs | · | **✓** | · | · | · | v4/forward :: hc_pre (from v41/forward :: sublayer and v41/dspark/forward :: hc_tables) |
| `hash_rows` | `hash_rows` | fwd.rs | · | · | · | · | · | *(no production reference)* |
| `index_score_blocks` | `index_score_blocks` | blockindex.rs | · | **✓** | · | · | · | v41/attn :: index_scores |
| `index_score_blocks_f32` | `index_score_blocks_f32` | indexer.rs | · | · | · | · | **✓** | block_index/device :: score |
| `engram_gate_f32` | *(no C twin)* | headtail.rs | · | **✓** | · | · | · | v41/forward :: apply_engram |
| `bf16_scale_inplace_f32` | *(no C twin)* | headtail.rs | · | **✓** | · | · | **✓** | v41/attn :: fold_weight_scale; moe_table/arith :: expert_quantise; glm53/project :: project |
| `rans_decode` | *(no C twin)* | rans.rs | · | · | · | · | · | engine/fetch/stream :: decode_rans_to_slot |
| `gemv_fp8_rans_table_gateup` | *(no C twin)* | rans_fp8.rs | · | · | · | · | · | *(uncalled — see the uncalled table)* |
| `gemv_fp8_rans_table_down` | *(no C twin)* | rans_fp8.rs | · | · | · | · | · | *(uncalled — see the uncalled table)* |
| `fp8_rans_unpack` | *(no C twin)* | rans_fp8.rs | · | · | · | · | · | *(uncalled — see the uncalled table)* |

## The 17 that no production code calls

Classified with primary evidence. A launcher here is either **wired** (name the milestone),
**superseded** (delete it and its kernel body), or **pending a deferred chain** — the fourth
option, "kept because a test covers it", is the one this table exists to refuse, because
`kernel_coverage.rs` already counts those as covered.

Since 2026-09-10 this table is load-bearing, not prose: `kernel_coverage.rs`'s second census
(`every_launcher_is_shipped_or_classified_uncalled`) re-derives the uncalled set from the
production sources on every run and refuses an uncalled launcher missing from this table, a
row whose launcher no longer exists, and a row whose launcher has gained a production caller
— and the heading's count above is asserted against the table's own row count, so it cannot
drift the way prose counts do. The four refusals are red-proofed — plants cmp-verified to
have changed the tree, each reddening with its own message, the doc restored byte-identical —
in `gate-red-proofs.md` §17 (2026-09-10).

| launcher | TU | category | the evidence |
|---|---|---|---|
| `gemv_vq` | linalg.rs | **superseded** | GLM's int3-vq experts run through `moe_expert_range` + `gemv_f32`/`gemv_fp8` (`glm/mlp.rs:558`, `RoutedFmt::Vq3`) |
| `gemv_i4` | linalg.rs | **superseded** | same shape: `RoutedFmt::I4 => launch_moe_expert_range_i4` (`glm/mlp.rs:555`) |
| `index_score` | indexer.rs | **pending M13** | `indexer.hip`'s header (tag `archive/hip-kernels`): "device port of the old int4 tree's indexer, adapted to the fp8 checkpoint… fed straight into the sparse `mla_attend` gather" — and sparse is refused: `SPARSE_ATTN_DEFERRED` at `core/src/legality/messages.rs:28` ("only `--attn dense` decodes today"), with M13's chain deferred wholesale (`wave/m12-glm-chain`, §4) |
| `index_head_route` | indexer.rs | **pending M13** | as above |
| `index_pool_push` | indexer.rs | **pending M13** | as above |
| `layernorm` | indexer.rs | **pending M13** | used only by that pipeline ("`k_norm` … feeds `layernorm` below"); no other module imports it |
| `rmsnorm_centered_rows_f32` | prefill_ops.rs | **superseded** | QSA's tile path now calls `rmsnorm_centered_cycle_rows` (through `qwen/forward.rs::cycle_norm`, from `branch_norm` and `qwen/qsa/device.rs::norm_tile_rows`), which applies the cycle weight without materialising the repeated table |
| `rope_split_half_rows` | prefill_ops.rs | **superseded** | QSA's tile path calls `rope_split_half_tile` (`qwen/qsa/device.rs::rope_tile`), the row-batched successor with the same split-half arithmetic and no per-row launch loop |
| `mxfp8_dequant` | activation.rs | **inkling S4, ahead of an arm that has not chosen on-device decode** | MXFP8 expert decode (row-wise `[1,32]` raw-exponent scale, T1); oracle-validated via `kernel_inkling_dequant.rs` against `rivoli_artifact::inkling_dequant::Mxfp8`. The same offline route covers it: `convert_inkling` dequantizes MXFP8 experts to bf16 with the NVFP4 ones, so a bf16 Small artifact would never call this kernel either — it stays oracle-validated for an on-device MXFP8 decode (S6) rather than being the one S6 is assumed to take |
| `qk_norm` | mla.rs | **superseded** | its one production caller was V4-Flash-0731's `v4/attn.rs::qkv_project` (QK-norm before the rotary); V4.1's `v41/attn.rs::qkv_project` normalizes the q-lora and kv rows with `rmsnorm_batch` and never launches it. Oracle-validated (`engine/tests/headtail.rs::qk_norm_matches_the_oracle_bit_for_bit`, `bit_identity/mla.rs`) until it is deleted |
| `act_quant_f8` | activation.rs | **superseded** | `act_quant_f8_prefix` computes the same block quantization at any block and prefix width; the shared expert (`moe_shared/dense.rs::SharedMlp::run`) calls it at block 32, the one block every V4.1 caller uses. Its one other caller branch ran at block 128, V4-Flash-0731's |
| `gated_residual_collapse_f32` | residual.rs | **superseded** | decode collapses its one to four rows with `gated_residual_collapse_rows_f32` (`qwen/step.rs::hc_collapse`), the kernel prefill already used; this one has the C twin, and `kernel_qwen_prefill_ops.rs` compares the row kernel with it bit for bit |
| `vaxpy_rows` | prefill_ops.rs | **superseded** | the prefill residual write is `gated_residual_write_rows` (`qwen/forward.rs::gr_write`) and the MoE tail `moe_combine_rows`; `kernel_qwen_prefill_gr.rs` compares the first with this kernel bit for bit |
| `nvfp4_dequant` | activation.rs | **inkling S4, ahead of an arm that is not S5** | NVFP4 expert decode (two E2M1 codes/byte, low nibble first, e4m3 block-16 scale + per-expert amax/denominator, T2/T3); oracle-validated via `kernel_inkling_dequant.rs` against `rivoli_artifact::inkling_dequant::Nvfp4`. It is NOT on Mini's S5 path: `cli/src/bin/convert_inkling.rs` DEQUANTIZES the NVFP4 experts offline to bf16 (the reference's own `Inkling2LoopDequantizeExperts` on-load op, LOAD:772), so the artifact the Mini engine streams carries no NVFP4 and the decode path never calls this kernel. It is kept oracle-validated for a future ON-DEVICE NVFP4 decode, where the packed experts would ship instead of the widened ones |
| `gemv_fp8_rans_table_gateup` | rans_fp8.rs | **wired, ahead of GLM-5.3-Flash's compressed pool** | gate and up of up to 40 routed experts straight from their `FFP8` records; replaces `moe_table/decode.rs::TableRun`'s first launch once the pool holds records. Scored bit for bit against `gemv_fp8_bf16_table` (`kernel_fp8_rans.rs`) |
| `gemv_fp8_rans_table_down` | rans_fp8.rs | **wired, ahead of GLM-5.3-Flash's compressed pool** | as above, `TableRun`'s down launch |
| `fp8_rans_unpack` | rans_fp8.rs | **wired, ahead of GLM-5.3-Flash's compressed pool** | one record into a raw slot, for the prefill tiles whose WMMA kernel reads raw weights (`moe_table/tile.rs`); scored against the slot's bytes (`kernel_fp8_rans.rs`) |

**Two near-misses worth recording, because they were classified wrong before being checked.**
`hash_rows` and `vq_encode` both look uncalled to a scan that only looks at `crates/engine/src`:
`hash_rows` is called from `engine/src/fetch/stream.rs`, `engine/src/probe.rs` and
`engine/src/routed.rs` (shared streaming infrastructure, not an arch directory), and
`vq_encode` is called by `cli/src/bin/convert/gpu.rs` — the converter. A model-column scan
that keys on architecture directories silently invents dead code, which is the direction of
error that gets kernels deleted. Both are live.

## Reuse, measured

| | launchers with a production caller |
|---|---|
| V4 | 25 |
| GLM | 19 |
| Qwen | **33** |
| K3 | 14 |
| Glimmer | 20 |

(CORRECTED 2026-12-08: merge of main's Qwen S6/S7 rows with the V4.1/DSpark branch. The table
read V4 23, Glimmer 15 — the branch's figures, beside main's Qwen 33 — and is now counted from
the model columns above: V4 gains the V4.1 rows its column carries, Glimmer the drafter's. V4.1
and Inkling have no column of their own, so their callers light V4's or none. CORRECTED
2026-12-19: V4 26, recounted from the column after the V4-0731 deletion unlit `qk_norm`; the
column had held 27 lit cells beside the 25 stated here, so the recount also retires a stale
figure. CORRECTED again 2026-12-19: V4 25 — `act_quant_f8` lost its one caller too.)

The most-shared implementations — one kernel body, several architectures, which is the reuse the
inventory is meant to protect:

- **`argmax`** — GLM+Glimmer+K3+Qwen+V4
- **`vadd`** — GLM+Glimmer+K3+Qwen
- **`rmsnorm_single`** — GLM+Glimmer+K3
- **`sigmoid_gate`** — Glimmer+K3+Qwen
- **`gemm_bf16`** — Glimmer+K3+Qwen+V4
- **`embed_bf16_row_bcast`** — Glimmer+K3+Qwen+V4
- **`swiglu`** — GLM+Glimmer+Qwen

The reading: `argmax` (five architectures) and `gemm_bf16`, `embed_bf16_row_bcast` and `vadd`
(four each) are the trunk every arch leans on, so any change to them is a multi-model change and
belongs behind the parity gate, not in a drive-by refactor. `moe_expert_range_f4` serving both GLM
and V4 while `moe_expert_range_f4_situ` serves K3 alone is the same fact at the fused-activation
boundary — the difference is the epilogue, not the memory layout.
