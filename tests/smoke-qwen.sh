#!/usr/bin/env bash
# S6/S7 exit gate: Qwen3.8-Flash-Next (`qwen4_exp`) end to end, on the SAME contract shape as
# tests/smoke-glm.sh and tests/smoke-inkling.sh — every legality refusal fires with the table's own
# wording, the bench decode matches `tests/qwen-bench32.ids`, `--attn` is inert ON THE SPARSE QSA
# PATH (a >2051-token A/B pair: warn + identical ids), a prompt crossing the layer-1 n-gram
# injection matches `tests/qwen-ngram.ids` exactly, and the server answers /health, /v1/models,
# non-stream, and ordered SSE frames (content + terminal finish_reason + [DONE] last) with clean
# shutdown.
#
#   tests/smoke-qwen.sh [--expect-red[=FRAGMENT]] <artifact-dir> [max-mem-GiB]
#
# Red-proofing a refusal fragment: tests/smoke-lib.sh's contract (4).
#
# **Missing reference is RED, never a skip.** `tests/qwen-bench32.ids` and `tests/qwen-ngram.ids`
# are produced by the checkpoint/reference lane (S7). While absent, those cells MUST fail loudly
# so this script cannot pass vacuously.
# **Cell ordering is load-bearing.** Refusals run first (no GPU), then the layer-1 n-gram finite
# decode cell, then the pinned bench32 cell and the paired sparse `--attn` A/B cell, then serve.
# Refusals exercise the legality door immediately without touching device memory;
# `--expect-red` red-proofs on refusal fragments therefore complete in seconds.
#
# **Expected legality contract after S6 flips Qwen's row in `crates/core/src/legality.rs`:**
#   - `--mtp`: Refuse quoting `QWEN_MTP_NOT_LOADED` ("DRAFT LAYER IS NOT IN THE ARTIFACT")
#   - `--trace`: Refuse quoting `QWEN_TRACE_NOT_AVAILABLE` ("directly from safetensors shards")
#   - `--mode` (`int3-vq | int4 | hybrid`): FallbackLoudly (checkpoint owns FP8 expert format)
#   - `--attn` (`dense | streaming | dsa | misa`): FallbackLoudly (QSA indexer is native; flag
#     toggles nothing)
#   - `--cache-policy`, `--max-mem`, `--ctx`: Support (routed FP8 pool)
#   - clap exclusivity: `--bench 1 --port $PORT` and `--bench 1 --think` refuse with
#     `"cannot be used with"`.
#
# GPU cells run under flock, serially, dev profile (correctness, not timing).
# Exit codes: tests/smoke-lib.sh's contract (3) — 0 green (or confirmed red under --expect-red),
# 1 red (or a missing binary), 2 usage or an unarmed GTT/KFD witness, 3 arm discarded (foreign GPU
# tenant witnessed, or >1 GiB GTT held before the arm) — rerun, 4 a wrong red, 66 no lock file.
set -euo pipefail

source "$(dirname "$0")/smoke-lib.sh"
source "$(dirname "$0")/smoke-qwen-lib.sh"
# 18177: smoke-v41.sh owns 18176 and smoke-inkling-small.sh 18175 (this defaulted to 18176 too).
smoke_setup smoke-qwen 18177 "$@"
[ -d "$ARTIFACT" ] || { echo "FAIL: artifact dir missing: $ARTIFACT" >&2; exit 2; }
HERE=$(cd "$(dirname "$0")" && pwd)

# Recorded reference decode ids (produced by the checkpoint/reference lane, never hand-crafted).
# Missing file is RED, never a skip.
IDS_REF=${QWEN_BENCH32_IDS:-$HERE/qwen-bench32.ids}
NGRAM_IDS_REF=${QWEN_NGRAM_IDS:-$HERE/qwen-ngram.ids}

# Expected stderr fragments from `crates/core/src/legality/messages.rs` for Qwen's post-S6 row.
# Default quotes `QWEN_MTP_NOT_LOADED`, `QWEN_TRACE_NOT_AVAILABLE`, and `QWEN_ATTN_IS_GDN_PLUS_QSA`
# ("toggles nothing"). Override via env only if testing a pre-flip or reworded const; a wrong
# fragment MUST redden the gate.
MTP_FRAG=${QWEN_MTP_FRAG:-"DRAFT LAYER IS NOT IN THE ARTIFACT"}
TRACE_FRAG=${QWEN_TRACE_FRAG:-"directly from safetensors shards"}
ATTN_INERT_FRAG=${QWEN_ATTN_INERT_FRAG:-"toggles nothing"}

# --- refusal cells: the fragments quote `core/src/legality/messages.rs`'s message consts, so a
# pre-S6 `QWEN_ARM_NOT_BUILT` refusal will NOT match `DRAFT LAYER IS NOT IN THE ARTIFACT`.
# Qwen's draft layer (`mtp.*`, 2.607 B params) is excluded by name in `tensor-families.tsv` and
# `convert_qwen`. Post-S6 `--mode` falls back loudly so `--mtp` and `--trace` are reached directly.
# Qwen streams FP8 experts directly from safetensors shards rather than through the v2 binary pool,
# so `--trace` refuses quoting `QWEN_TRACE_NOT_AVAILABLE`.
qwen_refusal_cells "$MTP_FRAG" "$TRACE_FRAG"
# --- layer-1 n-gram injection cell: crosses bigram + trigram + dilated conv taps -----
# Qwen's PLE hashed n-gram table is hosted at `layer_idx = 1` (`ple_layer_ids: [2]`, one-indexed).
# Its dilated depthwise conv has kernel_size=4, dilation=3 -> state width (4-1)*3 = 9, reading
# taps {t-9, t-6, t-3, t} across both bigram (heads 0..8) and trigram (heads 8..16) hashes.
# A prompt >= 16 tokens guarantees every bigram, trigram, and all 4 dilated conv taps are non-pad
# on layer 1 before decode begins, and asserts finite decoded tokens (no NaN/Inf/abort).
cell "ngram layer-1 injection against tests/qwen-ngram.ids"
NGRAM_PROMPT="Explain why hashed bigram and trigram tables placed at layer one overlap host memory prefetching with layer zero compute, and verify all four dilated convolution taps."
pinned_ids_cell ngram "$NGRAM_IDS_REF" 8 --max-mem "$MEM" --ctx 512 --prompt "$NGRAM_PROMPT" --bench 8
if grep -qiE '\b(nan|inf|-inf)\b' "$SCRATCH/ngram.err"; then
    red ngram "non-finite value logged during layer-1 n-gram decode — see ngram.err"
fi
ok "8/8 layer-1 n-gram ids match $NGRAM_IDS_REF"

# --- bench32 cell: exact token-id pin against tests/qwen-bench32.ids -----------------
cell "bench 32 against tests/qwen-bench32.ids"
pinned_ids_cell bench32 "$IDS_REF" 32 --max-mem "$MEM" --ctx 2048 --bench 32
ok "32/32 ids match $IDS_REF"

# --- `--attn` inertness on the sparse path (tests/smoke-qwen-lib.sh) ------------------------
attn_sparse_ab_cell "$ATTN_INERT_FRAG"

# --- serve cell: readiness, /v1/models, non-stream, SSE + [DONE], clean shutdown -----
# Witnessed (tests/smoke-lib.sh's smoke_serve_up): the GTT ghost-tenant baseline and the KFD
# contention witness, sampled against the server for its whole life.
SMOKE_SERVE_WITNESSED=1 smoke_serve_up --max-mem "$MEM" --ctx 512 --port "$PORT"
smoke_models_list

# Non-stream: the request says `enable_thinking: false`, which `thinking_mode` in
# `crates/cli/src/serve/mod.rs` lets outrank the server default, so the reply must arrive as
# NON-EMPTY `content` — not `reasoning_content`. That is the contract this cell pins. A
# thinking-on request is deliberately not made here: a 4-token budget would be spent inside
# ` thinking` and the assertion would then be about the channel split rather than the template.
smoke_chat chat '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"enable_thinking":false}' "
text = msg.get('content')
assert isinstance(text, str) and len(text) > 0, f'expected non-empty content, got {msg!r}'
print('   non-stream content:', repr(text))" "non-stream completion returned content"

smoke_stream_ordered
smoke_serve_down
# Verify the port is actually closed after shutdown.
if curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    red serve "server still answering /health after SIGTERM"
fi

smoke_done
