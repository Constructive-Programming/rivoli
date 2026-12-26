#!/usr/bin/env bash
# The smoke gate for GLM-5.3-Flash (`glm5_next`): every refusal fires with its own message, a short
# reply stops before its budget, the server answers, a prefill of more than one pass decodes, and
# one prompt matches its recorded reference ids. Cells run cheapest first.
#
#   tests/smoke-glm53.sh [--refusals] [--expect-red[=FRAGMENT]] [snapshot-dir] [max-mem-GiB]
#
# `--refusals` stops after the rows that load no weights and take no GPU lock. Every reply starts
# inside `<think>` and no request can turn that off (crates/cli/src/serve/glm53.rs), so no cell
# asks for an empty reasoning channel. Red-proofing and exit codes: tests/smoke-lib.sh's contract.
set -euo pipefail

source "$(dirname "$0")/smoke-lib.sh"
REFUSALS_ONLY=""
if [ "${1:-}" = --refusals ]; then REFUSALS_ONLY=1; shift; fi
ARTIFACT_DEFAULT=/var/db/rivoli/glm-5.3-flash
smoke_setup smoke-glm53 18179 "$@"
[ -d "$ARTIFACT" ] || { echo "FAIL: snapshot dir missing: $ARTIFACT" >&2; exit 2; }

# --- refusals that run before any weight is placed ---
refuse scales-in-ram "streams no V4.1 snapshot" --scales-in-ram --bench 1
refuse fetch-ring "wired into the DeepSeek V4.1 pin only" --fetch-ring 8 --bench 1
refuse dspark "3-layer drafter" --dspark "$SCRATCH" --bench 1
refuse scales-vs-copy "cannot be used with" --scales-in-ram --expert-copy "$SCRATCH" --bench 1
refuse_clap_exclusivity
refuse bench-zero "not in 1.." --bench 0
[ -z "$REFUSALS_ONLY" ] || { smoke_done; exit 0; }

# --- refusals the engine gives past its doors (the stub build stops before them) ---
# The URL names no server on purpose: an unreachable store is a warning, not the refusal.
echo 'postgresql://127.0.0.1:1/none' >"$SCRATCH/store.url"
refuse_open ctx-ceiling "exceeds 1048576" --ctx 1048577 --bench 1
refuse_other_copy
refuse_open prompt-store "needs a V4.1 run with --dspark" --ctx 512 --port "$PORT" --prompt-store "$SCRATCH/store.url"

end_of_reply_cell

# --- serve: model list, a reply split in two channels, ordered stream, a refusal ---
SMOKE_SERVE_WITNESSED=1 smoke_serve_up --max-mem "$MEM" --ctx 4096 --port "$PORT"
smoke_models_list
ASK='"messages":[{"role":"user","content":"What is 17 times 3?"}],"max_tokens":2048'
SPLIT="
r, c = msg.get('reasoning_content'), msg.get('content') or ''
assert '<think>' not in (r or '') + c and '</think>' not in (r or '') + c, f'think markup leaked: {msg!r}'"
RIGHT="$SPLIT
assert '51' in c, f'17 times 3 is 51, got {msg!r}'"
# The prompt of the end-of-reply cell, which the model thinks about. The sum it answers at once at any
# effort, its think block empty (8 tokens, 2026-12-26).
smoke_chat chat-think '{"messages":[{"role":"user","content":"Reply with the single word: hi"}],"max_tokens":2048}' "$SPLIT
assert r and c.strip(' .!').lower() == 'hi', f'expected reasoning beside the word asked for, got {msg!r}'" \
    "reasoning returned apart from the right answer"
# Thinking cannot be turned off: the request gets the lowest effort, and may still carry reasoning.
smoke_chat chat-nothink "{$ASK,\"enable_thinking\":false}" "$RIGHT" \
    "enable_thinking=false answers, its thought kept out of content"
smoke_stream_ordered "{$ASK,\"reasoning_effort\":\"low\",\"stream\":true}"
smoke_bad_effort extreme "is not one GLM-5.3-Flash takes"
smoke_serve_down

# --- a pass is 2,048 rows; that the text is right is tests/glm53-longctx.sh's claim ---
long_prefill_cell 2048

# --- 32 recorded reference ids. A missing file is red, never a skip ---
load32_cell load32 "$(dirname "$0")/glm53-reference-load32.ids" \
    "Write a Python function to merge two sorted linked lists."

smoke_done
