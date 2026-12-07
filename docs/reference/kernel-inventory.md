---
status: live
scope: engine
verdict: Every GPU kernel launcher in the tree as a row — 91 of them, the same population `crates/cli/tests/kernel_coverage.rs` censuses at 91/91/0 (91 launchers, 91 with oracles, 0 deferred; its liveness census reads 77 with production callers, 14 classified uncalled, 25 oracle-validated) — with the models that call it, the production site that calls it, and the mode that reaches it, all derived from the `launchers!` DSL and from the engine's own call sites rather than from memory. It also carries the 14 launchers that NO production code calls, each classified with the evidence that puts it in a category: superseded by a shipped sibling, implemented ahead of the arm that will call it (qwen S3 vs S6), or pending a deferred milestone (M13's GLM DSA). Reuse is measured, not hoped for: V4 is the most-shared kernel consumer (23 launchers) and `gemv_fp8`, `argmax`, `vadd` and `sigmoid_gate` each serve three or four architectures through one implementation. The uncalled table is enforced, not remembered — `kernel_coverage.rs`'s liveness census refuses an uncalled launcher absent from it, a stale row, and a row naming a launcher that no longer exists.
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
  the Phase 1 integration.) **89** in total, which is the same population
  `kernel_coverage.rs` prints (`89 launchers: 89 with oracles, 0 deferred`, measured by
  `--nocapture` on a deviceless run) — two independent derivations agreeing is the only reason
  the count is stated rather than counted. (CORRECTED 2026-11-25: the sentence read 66, the
  population before the inkling rows and S6's MXFP8 expert range landed — the census figure is
  the one to trust when the two disagree, which is what it is for. CORRECTED 2026-12-05: it
  read 81 until the DFlash2 arm added six rows (`gemv_{bf16,fp8}_r{4,8}`, `grouped_dyn_conv_f32`,
  `row_topk16_f32`) and the inkling branch added `moe_expert_range_nvfp4_situ`; the merged
  census re-derives at 88 from the DSL rows and this table's own 88 rows. CORRECTED
  2026-12-07: it read 88 until `moe_expert_range_f4_batch` (V4's k-row verify) added its row;
  the census re-derives at 89.)
* **Model columns.** A cell is lit only by a **production** reference: an import from or a call
  through the ABI wall inside `crates/engine/src/**` or `crates/cli/src/**`. Test files never
  light a cell. That distinction is the table's whole point: `kernel_coverage.rs` asks *"does an
  oracle exercise this launcher?"* and answers yes for all 88, while 14 of them have no caller in
  any binary anyone ships. Coverage and liveness are different questions, and only this table
  asks the second one. (CORRECTED 2026-11-25: 66/13, from the same stale pair the Rows bullet
  records; the uncalled heading below is derived from its own table, so its count is checked.
  CORRECTED 2026-12-05: this sentence read 15 beside a 14-row table — a prose count is exactly
  what the derived heading exists to replace.)
* **`Activated at`.** The module and the enclosing function of the production reference, so a row
  can be re-checked by opening one file. Where the mode is decided by a dispatch rather than a
  location, the dispatch is named (e.g. `RoutedFmt::{I4,Vq3}` in `glm/mlp.rs`).
* **The `Qwen` column is empty, and that is a result.** `Arch::QwenFlashNext` refuses at every
  door and `crates/engine/src/qwen/` does not exist (S6), so no qwen kernel can have a production
  caller yet. Four of the 14 uncalled launchers are exactly the qwen S3 set named in
  `kernel_coverage.rs`'s FOURTH TURN.
* **What would make it lie.** A launcher reached only through a `dyn`/fn-pointer table or a macro
  that synthesises the name would read as uncalled; a `#[cfg]`-compiled-out call site would read
  as live. Both were checked by hand for the 14 (each is cited below), and neither was found —
  every one of them is referenced by a test file and by nothing that ships.

## The table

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
| `rmsnorm_centered_single` | `rmsnorm_centered_single` | activation.rs | · | · | · | **✓** | · | glimmer/forward :: branch_add, pre_norm |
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
| `rope_split_half` | `rope_split_half` | activation.rs | · | · | · | **✓** | · | glimmer/forward :: attention |
| `situ_glu_f32` | `situ_glu_f32` | activation.rs | · | · | **✓** | · | · | k3/forward :: situ_mlp |
| `swiglu` | `swiglu` | activation.rs | **✓** | · | · | **✓** | · | glimmer/forward; glm/mlp :: desc_of, mlp |
| `swiglu_clamped_bf16` | `swiglu_clamped_bf16` | activation.rs | · | **✓** | · | · | · | v4/moe :: shared_expert |
| `attend` | `mla_attend` | attn/mla.rs | **✓** | · | · | · | · | glm/attn :: attend_rows |
| `gather_attn_shared_kv` | `gather_attn_shared_kv` | attn/dense.rs | · | **✓** | · | · | · | v4/attn :: attend_rows |
| `gqa_attend` | `gqa_attend` | attn/gqa.rs | · | · | · | **✓** | · | glimmer/forward :: attention |
| `gqa_block_attend` | `gqa_block_attend` | attn/gqa.rs | · | · | · | **✓** | · | glimmer/drafter/step :: attend |
| `mha_attend` | `mha_attend` | attn/dense.rs | · | · | **✓** | · | · | k3/forward :: mla_attention |
| `act_quant_f4_rotated` | `act_quant_f4_rotated` | blockindex.rs | · | **✓** | · | · | · | v4/blocksel; v4/kvcompress :: emit, raw_scores |
| `append_kv` | `append_kv` | fwd.rs | **✓** | · | · | · | · | glm/attn :: cache_and_absorb |
| `argmax` | `argmax` | fwd.rs | **✓** | **✓** | **✓** | **✓** | · | glimmer/forward; glm/decode; k3/decode; v4/decode :: argmax, argmax_rows, sample |
| `embed_i8_row` | `embed_i8_row` | fwd.rs | **✓** | · | · | · | · | glm/forward :: embed_rows |
| `flag_nonfinite` | `flag_nonfinite` | fwd.rs | **✓** | · | · | · | · | glm/forward :: embed_rows |
| `gather_rope` | `gather_rope` | fwd.rs | **✓** | · | · | · | · | glm/attn :: cache_and_absorb |
| `logit_softcap` | `logit_softcap` | fwd.rs | · | · | · | **✓** | · | glimmer/forward :: sample |
| `sigmoid_gate` | `sigmoid_gate` | fwd.rs | · | · | **✓** | **✓** | · | glimmer/forward; k3/forward :: attention, mla_attention |
| `vadd` | `vadd` | fwd.rs | **✓** | · | **✓** | **✓** | · | glimmer/forward; glm/attn; glm/mlp; k3/forward :: add_sub_to_pref, branch_add, desc_of, moe_ffn |
| `embed_bf16_row_bcast` | `embed_bf16_row_bcast` | headtail.rs | · | **✓** | **✓** | **✓** | · | glimmer/forward; k3/forward; v4/forward :: begin_step, embed, rms_vec |
| `hc_head_collapse` | `hc_head_collapse` | headtail.rs | · | **✓** | · | · | · | v4/forward :: head_tail |
| `index_append` | `index_append` | indexer.rs | · | · | · | · | · | *(no production reference)* |
| `index_head_route` | `index_head_route` | indexer.rs | · | · | · | · | · | *(no production reference)* |
| `index_pool_norm_f32` | `index_pool_norm_f32` | indexer.rs | · | · | · | · | · | *(no production reference)* |
| `index_pool_push` | `index_pool_push` | indexer.rs | · | · | · | · | · | *(no production reference)* |
| `index_score` | `index_score` | indexer.rs | · | · | · | · | · | *(no production reference)* |
| `index_topk` | `index_topk` | indexer.rs | · | · | · | · | · | *(no production reference)* |
| `layernorm` | `layernorm` | indexer.rs | · | · | · | · | · | *(no production reference)* |
| `gemm_bf16` | `gemm_bf16` | kvcompress.rs | · | **✓** | **✓** | **✓** | · | glimmer/forward; k3/forward; v4/blocksel; v4/forward; v4/kvcompress :: bproj, deposit, head_tail, proj |
| `kv_compress_decode` | `kv_compress_decode` | kvcompress.rs | · | **✓** | · | · | · | v4/kvcompress :: emit |
| `kv_compress_deposit` | `kv_compress_deposit` | kvcompress.rs | · | **✓** | · | · | · | v4/kvcompress :: deposit |
| `kv_compress_prefill` | `kv_compress_prefill` | kvcompress.rs | · | **✓** | · | · | · | v4/kvcompress :: emit |
| `gemv_bf16` | *(no C twin)* | linalg.rs | · | · | · | · | · | inkling/forward :: proj |
| `gemv_bf16_r4` | *(no C twin)* | linalg.rs | · | · | · | **✓** | · | glimmer/layer :: proj_rows |
| `gemv_bf16_r8` | *(no C twin)* | linalg.rs | · | · | · | **✓** | · | glimmer/layer :: proj_rows |
| `gemv_f32` | `gemv_f32` | linalg.rs | **✓** | **✓** | · | · | · | glm/mlp; v4/moe :: gate, route_layer |
| `gemv_fp8` | `gemv_fp8` | linalg.rs | **✓** | · | · | **✓** | · | glimmer/forward; glm/attn; glm/mlp :: desc_of, output_project, proj, qkv_project |
| `gemv_fp8_r4` | *(no C twin)* | linalg.rs | · | · | · | **✓** | · | glimmer/layer :: proj_rows |
| `gemv_fp8_r8` | *(no C twin)* | linalg.rs | · | · | · | **✓** | · | glimmer/layer :: proj_rows |
| `gemv_i4` | `gemv_i4` | linalg.rs | · | · | · | · | · | *(no production reference)* |
| `gemv_i8` | `gemv_i8` | linalg.rs | **✓** | · | · | · | · | glm/forward :: tail |
| `gemv_vq` | `gemv_vq` | linalg.rs | · | · | · | · | · | *(no production reference)* |
| `vq_encode` | `vq_encode` | linalg.rs | · | · | · | · | · | *(no production reference)* |
| `act_quant_f8_prefix` | `act_quant_f8_prefix` | mla.rs | · | **✓** | · | · | · | v4/attn; v4/kvcompress; v4/moe :: emit, output_project, qkv_project, quantize_activation |
| `gemv_fp8_bf16` | `gemv_fp8_bf16` | mla.rs | · | **✓** | · | · | · | v4/attn; v4/engine :: max_ctx, output_project |
| `mla_absorb_fp8` | `mla_absorb_fp8` | mla.rs | **✓** | · | · | · | · | glm/attn :: cache_and_absorb |
| `mla_value_fp8` | `mla_value_fp8` | mla.rs | **✓** | · | · | · | · | glm/attn :: output_project |
| `qk_norm` | `qk_norm` | mla.rs | · | **✓** | · | · | · | v4/attn :: qkv_project |
| `rmsnorm_batch` | `rmsnorm_batch` | mla.rs | · | **✓** | · | · | · | v4/attn; v4/forward :: head_tail, pre_norm, qkv_project |
| `rope_adjacent` | `rope_adjacent` | mla.rs | · | **✓** | · | · | · | v4/attn; v4/blocksel :: output_project, qkv_project, raw_scores |
| `moe_acc_drain` | `moe_acc_drain_s` | moe.rs | **✓** | **✓** | · | · | · | glm/mlp; v4/moe :: desc_of, routed_experts |
| `moe_acc_drain_to` | `moe_acc_drain_to_s` | moe.rs | · | · | **✓** | · | · | k3/forward :: moe_ffn |
| `moe_expert_range` | `moe_expert_range` | moe.rs | **✓** | · | · | · | · | glm/mlp :: expert_range |
| `moe_expert_range_i4` | `moe_expert_range_i4` | moe.rs | **✓** | · | · | · | · | glm/mlp :: expert_range |
| `act_quant_f8` | `act_quant_f8` | activation.rs | · | **✓** | · | · | · | v4/moe :: shared_expert |
| `moe_expert_range_f4` | `moe_expert_range_f4` | moe_f4.rs | **✓** | **✓** | · | · | · | glm/mlp; v4/moe :: expert_range |
| `moe_expert_range_f4_batch` | *(no C twin)* | moe_f4.rs | · | **✓** | · | · | · | moe_shared :: batch_launch |
| `moe_expert_range_f4_situ` | `moe_expert_range_f4_situ` | moe_f4.rs | · | · | **✓** | · | · | k3/forward :: expert_range |
| `moe_expert_range_f4_situ_f32` | *(no C twin)* | moe_mxfp8.rs | · | · | · | · | · | inkling/moe_mxfp8 :: range |
| `moe_expert_range_mxfp8_situ` | *(no C twin)* | moe_mxfp8.rs | · | · | · | · | · | inkling/decode :: expert_range |
| `moe_expert_range_nvfp4_situ` | *(no C twin)* | moe_mxfp8.rs | · | · | · | · | · | inkling/moe_mxfp8 :: range |
| `gated_delta_recurrent_f32` | `gated_delta_recurrent_f32` | recurrent.rs | · | · | **✓** | · | · | k3/forward :: kda_attention |
| `rmsnorm_gate_heads_f32` | `rmsnorm_gate_heads_f32` | recurrent.rs | · | · | **✓** | · | · | k3/forward :: kda_attention |
| `short_conv_silu_f32` | `short_conv_silu_f32` | recurrent.rs | · | · | **✓** | · | · | k3/forward :: kda_attention |
| `gdn_recurrent_f32` | `gdn_recurrent_f32` | recurrent.rs | · | · | · | · | · | *(no production reference)* |
| `attn_res` | `attn_res` | residual.rs | · | · | **✓** | · | · | k3/forward :: fold_into_h |
| `gated_residual_collapse_f32` | `gated_residual_collapse_f32` | residual.rs | · | · | · | · | · | *(no production reference)* |
| `hc_post` | `hc_post` | residual.rs | · | **✓** | · | · | · | v4/forward :: layer |
| `hc_pre` | `hc_pre` | residual.rs | · | **✓** | · | · | · | v4/forward :: pre_norm |
| `hash_rows` | `hash_rows` | fwd.rs | · | · | · | · | · | *(no production reference)* |
| `index_score_blocks` | `index_score_blocks` | blockindex.rs | · | **✓** | · | · | · | v4/blocksel :: raw_scores |
| `index_score_blocks_f32` | `index_score_blocks_f32` | indexer.rs | · | · | · | · | · | *(no production reference)* |
| `engram_gate_f32` | *(no C twin)* | headtail.rs | · | **✓** | · | · | · | v41/forward :: apply_engram |
| `bf16_scale_inplace_f32` | *(no C twin)* | headtail.rs | · | **✓** | · | · | · | v41/attn :: fold_weight_scale |

## The 14 that no production code calls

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
| `index_score` | indexer.rs | **pending M13** | `indexer.hip`'s header (tag `archive/hip-kernels`): "device port of the old int4 tree's indexer, adapted to the fp8 checkpoint… fed straight into the sparse `mla_attend` gather" — and sparse is refused: `SPARSE_ATTN_DEFERRED` at `core/src/legality.rs:360` ("only `--attn dense` decodes today"), with M13's chain deferred wholesale (`wave/m12-glm-chain`, §4) |
| `index_append` | indexer.rs | **pending M13** | as above |
| `index_topk` | indexer.rs | **pending M13, and the header argues against itself** | it says "the top-`index_topk` scores are picked host-side", so even the ported flow may not need the kernel form; M13 must answer that, not inherit it |
| `index_head_route` | indexer.rs | **pending M13** | as above |
| `index_pool_push` | indexer.rs | **pending M13** | as above |
| `layernorm` | indexer.rs | **pending M13** | used only by that pipeline ("`k_norm` … feeds `layernorm` below"); no other module imports it |
| `gdn_recurrent_f32` | recurrent.rs | **qwen S3 ahead of S6** | named in `kernel_coverage.rs`'s FOURTH TURN as one of three launchers that landed with their oracles; the arm that would call them is S6 |
| `index_pool_norm_f32` | indexer.rs | **qwen S3 ahead of S6** | same |
| `gated_residual_collapse_f32` | residual.rs | **qwen S3 ahead of S6** | same |
| `index_score_blocks_f32` | indexer.rs | **qwen S3 ahead of S6** | the f32 sibling of V4's live `index_score_blocks`; `v4/blocksel.rs` calls the f4 pair, not this one |
| `mxfp8_dequant` | activation.rs | **inkling S4, ahead of an arm that has not chosen on-device decode** | MXFP8 expert decode (row-wise `[1,32]` raw-exponent scale, T1); oracle-validated via `kernel_inkling_dequant.rs` against `rivoli_artifact::inkling_dequant::Mxfp8`. The same offline route covers it: `convert_inkling` dequantizes MXFP8 experts to bf16 with the NVFP4 ones, so a bf16 Small artifact would never call this kernel either — it stays oracle-validated for an on-device MXFP8 decode (S6) rather than being the one S6 is assumed to take |
| `nvfp4_dequant` | activation.rs | **inkling S4, ahead of an arm that is not S5** | NVFP4 expert decode (two E2M1 codes/byte, low nibble first, e4m3 block-16 scale + per-expert amax/denominator, T2/T3); oracle-validated via `kernel_inkling_dequant.rs` against `rivoli_artifact::inkling_dequant::Nvfp4`. It is NOT on Mini's S5 path: `cli/src/bin/convert_inkling.rs` DEQUANTIZES the NVFP4 experts offline to bf16 (the reference's own `Inkling2LoopDequantizeExperts` on-load op, LOAD:772), so the artifact the Mini engine streams carries no NVFP4 and the decode path never calls this kernel. It is kept oracle-validated for a future ON-DEVICE NVFP4 decode, where the packed experts would ship instead of the widened ones |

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
| V4 | **23** |
| GLM | 19 |
| K3 | 14 |
| Glimmer | 15 |
| Qwen | 0 (S6 not built) |

The most-shared implementations — one kernel body, several architectures, which is the reuse the
inventory is meant to protect:

- **`argmax`** — GLM+Glimmer+K3+V4
- **`vadd`** — GLM+Glimmer+K3
- **`rmsnorm_single`** — GLM+Glimmer+K3
- **`gemm_bf16`** — Glimmer+K3+V4
- **`embed_bf16_row_bcast`** — Glimmer+K3+V4
- **`swiglu`** — GLM+Glimmer

The reading: `gemv_fp8`, `argmax`, `vadd`, `embed_bf16_row_bcast`, `sigmoid_gate` and
`gemm_bf16` are the trunk every arch leans on, so any change to them is a four-model change and
belongs behind the parity gate, not in a drive-by refactor. `moe_expert_range_f4` serving both GLM
and V4 while `moe_expert_range_f4_situ` serves K3 alone is the same fact at the fused-activation
boundary — the difference is the epilogue, not the memory layout.
