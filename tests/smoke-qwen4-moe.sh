#!/usr/bin/env bash
# The smoke gate for Qwen4-35B-A3B (`qwen4_moe`): every refusal fires with its own message, a short
# reply stops before its budget, the server answers, `--attn` is inert, a prefill of more than one
# chunk decodes, and one prompt matches its first-party ids. Cells run cheapest first.
#
#   tests/smoke-qwen4-moe.sh [--refusals] [--expect-red[=FRAGMENT]] [artifact-dir] [max-mem-GiB]
#
# `--refusals` stops after the rows that load no weights and take no GPU lock. Red-proofing a
# fragment and the exit codes: tests/smoke-lib.sh's contract.
set -euo pipefail

source "$(dirname "$0")/smoke-lib.sh"
source "$(dirname "$0")/smoke-qwen-lib.sh"
REFUSALS_ONLY=""
if [ "${1:-}" = --refusals ]; then REFUSALS_ONLY=1; shift; fi
ARTIFACT_DEFAULT=/var/db/rivoli/qwen4-35b-a3b-fp8-art
smoke_setup smoke-qwen4-moe 18178 "$@"
[ -d "$ARTIFACT" ] || { echo "FAIL: artifact dir missing: $ARTIFACT" >&2; exit 2; }

# --- refusals that run before any weight is placed ---
qwen_refusal_cells "directly from safetensors shards"
[ -z "$REFUSALS_ONLY" ] || { smoke_done; exit 0; }

# --- refusals the engine gives with the device open (tests/smoke-lib.sh) ---
refuse_open ctx-ceiling "exceeds 1048576" --ctx 1048577 --bench 1
# The URL names no server on purpose: an unreachable store is a warning, not the refusal.
echo 'postgresql://127.0.0.1:1/none' >"$SCRATCH/store.url"
refuse_open prompt-store "needs a V4.1 run with --dspark" --ctx 512 --port "$PORT" --prompt-store "$SCRATCH/store.url"

# --- the reply ends on a stop id (tests/smoke-lib.sh) ---
end_of_reply_cell

# --- serve: model list, both thinking modes, ordered stream, a tool round trip, a refusal ---
SMOKE_SERVE_WITNESSED=1 smoke_serve_up --max-mem "$MEM" --ctx 4096 --port "$PORT"
smoke_models_list
smoke_chat chat '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":16,"enable_thinking":false}' "
assert msg.get('content'), f'expected non-empty content, got {msg!r}'
assert not msg.get('reasoning_content'), f'thinking is off, got reasoning: {msg!r}'" \
    "thinking off: content only"
smoke_chat chat-think '{"messages":[{"role":"user","content":"What is 17 times 3?"}],"max_tokens":2048,"reasoning_effort":"low"}' "
r, c = msg.get('reasoning_content'), msg.get('content')
assert r and c, f'expected reasoning and content, got {msg!r}'
assert '51' in c, f'17 times 3 is 51, got {msg!r}'
assert '</think>' not in r + c, f'think markup leaked: {msg!r}'" "thinking on: reasoning returned apart from the right answer"
smoke_stream_ordered

TOOL_ASK='{"messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],"max_tokens":512,"enable_thinking":false,"tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}'
smoke_chat tool-call "$TOOL_ASK" "
calls = msg.get('tool_calls') or []
assert calls and calls[0]['function']['name'] == 'get_weather', f'expected a get_weather call, got {msg!r}'
assert 'Paris' in calls[0]['function']['arguments'], f'the call names another city: {msg!r}'" \
    "tool call returned"
# The same request again, with the call and its result appended.
TOOL_ANSWER=$(python3 -c '
import json, sys

body = json.loads(sys.argv[1])
msg = json.load(open(sys.argv[2]))["choices"][0]["message"]
results = [{"role": "tool", "tool_call_id": c["id"], "content": "18 degrees and sunny"} for c in msg["tool_calls"]]
body["messages"] += [msg, *results]
print(json.dumps(body))
' "$TOOL_ASK" "$SCRATCH/tool-call.json") || red serve "the tool call could not be answered — see tool-call.json"
smoke_chat tool-answer "$TOOL_ANSWER" "
assert '18' in (msg.get('content') or ''), f'the reply does not use the tool result: {msg!r}'" \
    "tool result read back into the reply"

smoke_bad_effort medium "unsupported reasoning_effort value"
smoke_serve_down

# --- `--attn` inertness above the indexer's dense regime (tests/smoke-qwen-lib.sh) ---
attn_sparse_ab_cell "toggles nothing"

# --- a prefill of more than one chunk (4096 tokens); that its text is right is
# tests/qwen4-moe-longctx.sh's claim ---
long_prefill_cell 4096

# --- 32 first-party reference ids (tests/smoke-lib.sh). Longer text is tests/qwen4-moe-parity.sh's:
# past a near-tie in the reference's own logits, equal ids are no predicate ---
# The README conversation's user text; `<think>` in it is text, not a control token.
REF="$(dirname "$0")/qwen4-moe-reference-load32.ids"
PROMPT="Write a Python function to merge two sorted linked lists. <think>"
load32_cell load32 "$REF" "$PROMPT"
# Speculative decode with the artifact's drafter/ changes no id.
load32_cell load32-mtp "$REF" "$PROMPT" --mtp
# A run that never drafted has the plain ids and proves nothing.
grep -q 'SPECULATIVE (MTP): .* [1-9][0-9]* of ' "$SCRATCH/load32-mtp.err" || red load32-mtp "no draft was accepted"

smoke_done
