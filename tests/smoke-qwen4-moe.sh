#!/usr/bin/env bash
# The smoke gate for Qwen4-35B-A3B (`qwen4_moe`): every refusal fires with its own message, a short
# reply stops before its budget, the server answers, `--attn` is inert, a prefill of more than one
# chunk decodes, and two prompts match their first-party ids. Cells run cheapest first, except
# that the two that need a reference file come last: while a file is owed it is RED, and the
# cells before it still report.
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
qwen_refusal_cells "DRAFT LAYER IS NOT IN THE ARTIFACT" "directly from safetensors shards"
[ -z "$REFUSALS_ONLY" ] || { smoke_done; exit 0; }

# --- refusals the engine gives with the device open, so each is a witnessed GPU arm ---
refuse_open() { # $1 cell, $2 stderr fragment, rest = rivoli args
    local name=$1 frag=$2 rc=0
    shift 2
    cell "refuse: $name"
    # The timeout ends a run that wrongly starts serving.
    run_arm "$name" "$SCRATCH/$name.out" "$SCRATCH/$name.err" \
        timeout 1200 "$BIN" "$ARTIFACT" --max-mem "$MEM" "$@" || rc=$?
    [ "$rc" -ne 0 ] || red "$name" "expected a refusal, got exit 0"
    grep -qF -- "$frag" "$SCRATCH/$name.err" || red "$name" "refused (rc=$rc) but without the expected message: '$frag'"
    ok "refused with the engine's own message"
}
refuse_open ctx-ceiling "exceeds 1048576" --ctx 1048577 --bench 1
# The URL names no server on purpose: an unreachable store is a warning, not the refusal.
echo 'postgresql://127.0.0.1:1/none' >"$SCRATCH/store.url"
refuse_open prompt-store "needs a V4.1 run with --dspark" --ctx 512 --port "$PORT" --prompt-store "$SCRATCH/store.url"

# --- the reply ends on a stop id: a short prompt ends short of a large budget ---
cell "end of reply before the token budget"
decode stop --max-mem "$MEM" --ctx 4096 --prompt "Reply with the single word: hi" --bench 2048 \
    --dump-ids "$SCRATCH/stop.ids" || red stop "decode failed rc=$? — see stop.err"
STOPPED=$(count_ids "$SCRATCH/stop.ids")
[ "$STOPPED" -gt 0 ] && [ "$STOPPED" -lt 2048 ] || red stop "no end of reply: $STOPPED ids of a 2048 budget"
python3 -c '
import re, sys
_, closed, reply = open(sys.argv[1], encoding="utf-8").read().rpartition("</think>")
sys.exit(not (closed and re.fullmatch(r"\W*hi\W*", reply, re.I)))
' "$SCRATCH/stop.out" || red stop "the reply after </think> is not the word asked for — see stop.out"
ok "stopped after $STOPPED of 2048 tokens"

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

STATUS=$(curl -s --max-time 60 -o "$SCRATCH/effort.json" -w '%{http_code}' \
    -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"reasoning_effort":"medium"}') ||
    red serve "the reasoning_effort request failed"
[ "$STATUS" = 400 ] || red serve "reasoning_effort medium answered $STATUS, want 400"
grep -qF "unsupported reasoning_effort value" "$SCRATCH/effort.json" ||
    red serve "the 400 does not name reasoning_effort — see effort.json"
ok "reasoning_effort medium refused with 400, naming the field"
smoke_serve_down
# The driver frees the server's memory after the lock is free (36,941 MiB still held, 2026-12-22), and
# the next arm's guard would call that a tenant: wait for both. Memory that stays is that guard's find.
/usr/bin/flock "$LOCK" true
for _ in $(seq 60); do
    [ "$(gtt_used)" -gt $((1 << 30)) ] || break
    sleep 1
done

# --- `--attn` inertness above the indexer's dense regime (tests/smoke-qwen-lib.sh) ---
attn_sparse_ab_cell "toggles nothing"

# --- a prefill of more than one chunk (4096 tokens) runs and decodes; that its text is right is
# tests/qwen4-moe-longctx.sh's claim ---
cell "prefill across a chunk boundary"
write_attn_ab_prompt "$SCRATCH/long-prompt.txt" 240
decode long --max-mem "$MEM" --ctx 8192 --prompt-file "$SCRATCH/long-prompt.txt" --bench 8 \
    --dump-ids "$SCRATCH/long.ids" || red long "decode failed rc=$? — see long.err"
LONG=$(prefill_tokens "$SCRATCH/long.err")
[ "${LONG:-0}" -gt 4096 ] || red long "measured prefill '${LONG:-absent}' is not over one 4096-token chunk"
[ "$(count_ids "$SCRATCH/long.ids")" -eq 8 ] || red long "expected 8 ids, got [$(ids_of "$SCRATCH/long.ids")]"
ok "prefill of $LONG tokens decoded 8 ids"

# --- first-party reference ids; a missing file is RED (tests/smoke-qwen-lib.sh) ---
# The README conversation's user text; `<think>` in it is text, not a control token.
# Both files name their prompt on a `# prompt-ids` line, and the two lines must be equal: the ids of
# another prompt are no reference.
first_party_cell() { # $1 cell and reference file stem, $2 prompt
    local ref prompt
    ref="$(dirname "$0")/qwen4-moe-reference-$1.ids"
    cell "$1 against its first-party reference"
    pinned_ids_cell "$1" "$ref" 32 --max-mem "$MEM" --ctx 512 --prompt "$2" --bench 32
    prompt=$(grep '^# prompt-ids [0-9]' "$ref") || red "$1" "$ref names no prompt ids"
    grep -qxF -- "$prompt" "$SCRATCH/$1.ids" || red "$1" "the engine ran another prompt than the reference: want [$prompt]"
    ok "32/32 ids match the $1 reference"
}
first_party_cell load32 "Write a Python function to merge two sorted linked lists. <think>"
first_party_cell ngram "Explain why hashed bigram and trigram tables placed at layer one overlap host memory prefetching with layer zero compute, and verify all four dilated convolution taps."

smoke_done
