#!/usr/bin/env bash
# The smoke gates' shared cells: the classifier, the refusal cell, the witnessed decode arm, the
# serve round-trip and the --expect-red trailer. Sourced, never executed.
#
#   source "$(dirname "$0")/smoke-lib.sh"
#   smoke_setup <scratch-stem> <port|''> "$@"   # sets ARTIFACT, MEM, BIN, LOCK, SCRATCH, PORT,
#                                               # EXPECT_RED, EXPECT_FRAG, pass
#   refuse <cell> <stderr-fragment> <rivoli args…> ; refuse_witnessed (same, under the lock) ;
#   refuse_clap_exclusivity ; refuse_other_copy
#   decode <stem> <rivoli args…> || red <cell> "…"   # witnessed arm; returns the arm's rc
#   GOT=$(ids_of <dump-file>) ; N=$(count_ids <dump-file>) ; bench_hi4 <rivoli args…>   # the pinned 4-id cell; sets GOT
#   smoke_serve_up <rivoli args…>                # sets SPID
#   smoke_chat <stem> <body> <check> <ok>  (or smoke_chat_channels) ; smoke_stream ;
#   smoke_serve_down
#   refuse_open ; pinned_ids_cell ; load32_cell ; end_of_reply_cell ; long_prefill_cell <pass tokens> ;
#   smoke_models_list ; smoke_stream_ordered [body] ; smoke_bad_effort <word> <fragment>
#   determinism_member ; longctx_member ; parity_member   # the per-member wrappers of the shared gates
#   smoke_done                                # the --expect-red trailer + SMOKE GREEN
#
# Extracted 2026-12-10 from five smoke scripts that each carried a copy of every function here
# (the classifier three times verbatim, refuse() four times plus once inline, the serve
# round-trip three times).
#
# CONTRACT with the sourcing script:
#  (1) smoke_setup gets the script's own "$@": `[--expect-red[=FRAGMENT]] <artifact-dir>
#      [max-mem-GiB]`. A script whose artifact has a default sets ARTIFACT_DEFAULT first.
#      It sources tests/scratch.sh and tests/gpu-witness.sh (whose run_arm `decode` uses).
#  (2) A script that calls bench_hi4 sets PINNED_IDS (empty = unpinned, and the cell says so).
#  (3) Exit codes: 0 green (or the planted red seen under --expect-red), 1 red, 2 usage, 4 a red-proof
#      that reddened for the wrong reason, 66 a missing lock file; run_arm adds 2 (unarmed GTT
#      guard) and 3 (arm discarded: foreign GPU tenant). Exit 2 thus means usage OR unarmed;
#      the message on stderr says which.
#  (4) Red-proofing a refusal fragment: plant a WRONG fragment in one `refuse` cell (say
#      `refuse plant "NOT-THE-TABLE-S-WORDING" --mtp --bench 1`) and run the script with
#      `--expect-red='without the expected message'`. It must exit 0 reporting that cell RED; if
#      every cell comes out green the run fails, because a gate that cannot go red is not
#      evidence. Revert the plant afterwards. The same `red()` serves both modes, so the proof is
#      of THIS gate rather than of a bespoke reading.

# shellcheck source=tests/expect-red.sh
source "$(dirname "${BASH_SOURCE[0]}")/expect-red.sh"  # expect_red_arg

smoke_setup() { # $1 scratch stem, $2 default port ('' = none; SMOKE_PORT overrides), rest = "$@"
    local stem=$1 port=$2 here
    shift 2
    EXPECT_RED="" EXPECT_FRAG=""
    if expect_red_arg "${1:-}"; then shift; fi
    ARTIFACT=${1:-${ARTIFACT_DEFAULT:-}}
    [ -n "$ARTIFACT" ] || { echo "usage: ${0##*/} [--expect-red[=FRAGMENT]] <artifact-dir> [max-mem-GiB]" >&2; exit 2; }
    MEM=${2:-100}
    here=$(dirname "${BASH_SOURCE[0]}")
    BIN=${SMOKE_BIN:-${CARGO_TARGET_DIR:-$here/../target}/debug/rivoli}
    LOCK=/var/run/sys-gpu.lock
    source "$here/scratch.sh"  # never /tmp: tests/scratch.sh
    SCRATCH=$(scratch_dir "$stem")
    source "$here/gpu-witness.sh"  # LOCK + SCRATCH are its contract
    PORT=${SMOKE_PORT:-$port}
    [ -x "$BIN" ] || { echo "FAIL: rivoli binary missing: $BIN (cargo build first — rocm is default since the 2026-08-16 fuse)" >&2; exit 1; }
    [ -e "$LOCK" ] || { echo "FAIL: GPU lock file missing: $LOCK" >&2; exit 66; }
    pass=0
}

cell() { echo "== cell: $1"; }
ok() { pass=$((pass + 1)); echo "   ok: $1"; }
# The ONE classifier, green run and --expect-red run alike. Under --expect-red the cell is the
# proof: the red must be the one planted (`EXPECT_FRAG`), and a red for the wrong reason fails.
red() { # $1 cell name, $2 message
    if [ -n "$EXPECT_RED" ]; then
        if [ -n "$EXPECT_FRAG" ] && ! printf '%s' "$2" | grep -qF -- "$EXPECT_FRAG"; then
            echo "RED-PROOF FAILED: '$1' went red on '$2', which does not contain '$EXPECT_FRAG' — a red for the wrong reason is not the proof you planted." >&2
            exit 4
        fi
        echo "   RED (as the proof demanded) in '$1': $2"
        exit 0
    fi
    echo "${GATE:-SMOKE} RED in cell '$1': $2 — see $SCRATCH" >&2
    exit 1
}

# A refusal cell: no GPU, the legality check runs before any weight is placed. The fragment
# quotes the source's own message (core/src/legality/messages.rs's consts, or clap's
# "cannot be used with"); if a message is reworded at its source, reword the cell — a fragment
# match keeps a cell from passing on some unrelated error.
refuse() { refuse_by run_unlocked "$@"; } # $1 cell name, $2 expected stderr fragment, rest = args
# The same cell for a refusal the engine reaches only after opening the device (budget discovery,
# the pin's geometry): run through `decode`, so under the flock and the contention witness.
refuse_witnessed() { refuse_by decode "$@"; }
refuse_other_copy() { # a packed copy of another revision, by copy.rs's COPY_OF_ANOTHER_REVISION
    mkdir -p "$SCRATCH/other-copy"
    echo "not-this-snapshot" > "$SCRATCH/other-copy/REVISION"
    refuse_witnessed copy-revision "streams another model's experts" \
        --max-mem "$MEM" --expert-copy "$SCRATCH/other-copy" --bench 1
}
run_unlocked() { # $1 evidence stem, rest = rivoli args after the artifact
    local stem=$1; shift
    "$BIN" "$ARTIFACT" "$@" >"$SCRATCH/$stem.out" 2>"$SCRATCH/$stem.err"
}
refuse_by() { # $1 runner (run_unlocked | decode), $2 cell name, $3 expected stderr fragment, rest = args
    local run=$1 name=$2 frag=$3; shift 3
    cell "refuse: $name"
    local rc=0
    "$run" "$name" "$@" || rc=$?
    [ "$rc" -ne 0 ] || red "$name" "expected a refusal, got exit 0"
    grep -q "$frag" "$SCRATCH/$name.err" ||
        red "$name" "refused (rc=$rc) but without the expected message '$frag'"
    ok "refused with the table's own message"
}

# clap-level exclusivity, arch-independent — the `requires` spelling was measured inert (clap
# 4.6.6), so these cells watch the conflicts_with replacement stay alive.
refuse_clap_exclusivity() {
    refuse bench-vs-port "cannot be used with" --bench 1 --port "$PORT"
    refuse think-needs-port "cannot be used with" --bench 1 --think
}

# One decode arm through run_arm: the flock plus the KFD/GTT contention witness, streams to
# `<stem>.out`/`<stem>.err`. The caller reds on a non-zero return with its own cell's words.
decode() { # $1 evidence stem, rest = rivoli args after the artifact
    local stem=$1; shift
    run_arm "$stem" "$SCRATCH/$stem.out" "$SCRATCH/$stem.err" "$BIN" "$ARTIFACT" "$@"
}

# The generated ids of a --dump-ids file, space-joined (header comments stripped). `|| true`
# because under `set -euo pipefail` an all-comment dump fails grep, the pipeline and then the
# ASSIGNMENT — exiting silently before the check that exists to name it.
ids_of() { grep -vE '^(#|[[:space:]]*$)' "$1" | tr '\n' ' ' || true; }
count_ids() { ids_of "$1" | wc -w; }

# The 4-id "Hi" bench cell: decode, then four generated ids, equal to PINNED_IDS when one is set
# (empty = unpinned, and the cell says so). Leaves the ids in GOT for later cells to compare.
bench_hi4() { # rest = rivoli args before --prompt/--bench/--dump-ids
    decode bench "$@" --prompt "Hi" --bench 4 --dump-ids "$SCRATCH/bench.ids" ||
        red bench "decode failed rc=$? — see bench.err"
    GOT=$(ids_of "$SCRATCH/bench.ids")
    [ "$(echo "$GOT" | wc -w)" -eq 4 ] || red bench "expected 4 generated ids, got [$GOT]"
    if [ -n "${PINNED_IDS:-}" ]; then
        [ "${GOT% }" = "${PINNED_IDS% }" ] || red bench "ids [$GOT] != pinned [$PINNED_IDS]"
        ok "4/4 ids match the pinned reference decode"
    else
        ok "4 ids decoded, NOT PINNED (SMOKE_PIN_IDS pins one): [$GOT]"
    fi
}

# --- the serve round-trip: readiness contract + all three endpoints over a live decode -------
# With SMOKE_SERVE_WITNESSED set the server carries `run_arm`'s two guards by hand — it is
# long-lived, so it cannot take run_arm's launch-then-wait shape: the pre-arm refusals, then the
# KFD witness sampled against SPID for its whole life, joined by smoke_serve_down. A foreign
# tenant is DISCARD (exit 3), never a red: the arm's evidence is void, not wrong.
smoke_serve_up() { # rest = rivoli serve args after the artifact (they include --port "$PORT")
    cell "serve"
    WPID=""
    [ -z "${SMOKE_SERVE_WITNESSED:-}" ] || arm_guards serve
    setsid /usr/bin/flock "$LOCK" "$BIN" "$ARTIFACT" "$@" >"$SCRATCH/serve.out" 2>"$SCRATCH/serve.err" &
    SPID=$!
    if [ -n "${SMOKE_SERVE_WITNESSED:-}" ]; then
        : >"$SCRATCH/witness-serve"
        witness "$SCRATCH/witness-serve" "$SPID" &
        WPID=$!
    fi
    # Any red between here and the kill would otherwise orphan a server that holds BOTH the GPU
    # and the flock, wedging every later flock on this machine (review 2026-08-16).
    trap 'kill $WPID 2>/dev/null || true; kill -- -"$SPID" 2>/dev/null || true' EXIT
    # The port opens only once the model is loaded — that IS the readiness signal, so polling it
    # is the contract under test, not a workaround. Dev-profile load takes minutes; 20 min is
    # generous headroom, and a dead server ends the wait early.
    local up=""
    for _ in $(seq 240); do
        kill -0 "$SPID" 2>/dev/null || red serve "server exited during load — see serve.err"
        if curl -sf --max-time 5 "http://127.0.0.1:$PORT/health" >"$SCRATCH/health.json" 2>/dev/null; then
            up=1; break
        fi
        sleep 5
    done
    [ -n "$up" ] || red serve "port never opened within 20 min"
    ok "readiness: port opened after load, /health 200"

    curl -sf --max-time 10 "http://127.0.0.1:$PORT/v1/models" >"$SCRATCH/models.json" ||
        red serve "/v1/models failed"
    grep -q '"id"' "$SCRATCH/models.json" || red serve "/v1/models carries no model id"
    ok "/v1/models lists the model"
}

# One non-stream completion; $3 is Python run with `msg` bound to choices[0].message, and it
# must assert what the cell claims.
smoke_chat() { # $1 evidence stem, $2 request body, $3 python check over `msg`, $4 ok text
    curl -sf --max-time 1200 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' -d "$2" \
        >"$SCRATCH/$1.json" || red serve "non-stream completion failed ($1)"
    python3 -c "
import json
msg = json.load(open('$SCRATCH/$1.json'))['choices'][0]['message']
$3" || red serve "non-stream body malformed — see $1.json"
    ok "$4"
}

# The Inkling template's two reply channels, shared by both Inkling members. Inkling may
# legitimately spend all 4 tokens in `<|content_thinking|>`, so `content` alone is not the
# contract on the first request: the reply must arrive in ONE of the two channels. Inkling emits
# a short thinking block even at `Thinking effort level: 0` before opening `<|content_text|>`
# (measured 2026-11-25 on the first-party Mini checkpoint: `enable_thinking: false` emits ~25
# thinking tokens then the answer), so the second request gives 64 tokens and the serve
# splitter is exercised on BOTH `reasoning_content` and `content` live.
smoke_chat_channels() {
    smoke_chat chat '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4}' "
text = msg.get('content') or msg.get('reasoning_content')
assert text, 'neither content nor reasoning_content'
print('   reply:', repr(text))" "non-stream completion returned content or reasoning_content"
    smoke_chat chat-nothink '{"messages":[{"role":"user","content":"Reply with one word: hi"}],"max_tokens":64,"enable_thinking":false}' "
c = msg.get('content')
assert c, f'expected content in 64 tokens, got {msg!r}'
print('   content:', repr(c), 'reasoning:', repr(msg.get('reasoning_content')))" \
        "enable_thinking=false returns content (channel split live)"
}

smoke_stream() {
    curl -sfN --max-time 1200 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"stream":true}' \
        >"$SCRATCH/stream.sse" || red serve "stream completion failed"
    grep -q '^data: ' "$SCRATCH/stream.sse" || red serve "no SSE data frames"
    grep -q 'data: \[DONE\]' "$SCRATCH/stream.sse" || red serve "stream never sent [DONE]"
    ok "stream: SSE frames + [DONE] terminator"
}

smoke_serve_down() {
    kill -- -"$SPID" 2>/dev/null || true
    wait "$SPID" 2>/dev/null || true
    if [ -n "$WPID" ]; then
        kill "$WPID" 2>/dev/null || true
        wait "$WPID" 2>/dev/null || true
        trap - EXIT
        witness_join serve "$SCRATCH/witness-serve"
    fi
    ok "server shut down"
}

# A refusal the engine gives with the device open, so a witnessed GPU arm.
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
# A decode pinned to a recorded reference: the reference must exist and hold `n` ids (missing is
# RED — a gate that skips when its oracle is absent cannot fail when the oracle is deleted), the
# witnessed arm must dump exactly `n`, and they must equal the reference id for id.
pinned_ids_cell() { # $1 cell, $2 reference file, $3 n, rest = rivoli args before --dump-ids
    local name=$1 ref=$2 n=$3 want got
    shift 3
    [ -f "$ref" ] ||
        red "$name" "reference ids file missing: $ref — must be produced by the checkpoint/reference lane, never skipped"
    want=$(ids_of "$ref")
    [ "$(echo "$want" | wc -w)" -eq "$n" ] || red "$name" "reference file $ref must contain $n ids, found [$want]"
    decode "$name" "$@" --dump-ids "$SCRATCH/$name.ids" ||
        red "$name" "decode failed rc=$? — see $name.err"
    got=$(ids_of "$SCRATCH/$name.ids")
    [ "$(echo "$got" | wc -w)" -eq "$n" ] || red "$name" "expected $n generated ids, got [$got]"
    [ "$got" = "$want" ] || red "$name" "ids [$got] != reference [$want]"
}

# An engine's prefill count, from its seam log line
# `PREFILL ({label}): {n} tokens in {s} s | {misses} expert reads`, label-agnostic. Empty when
# the line is absent, so the caller reds rather than reading a blank as zero.
prefill_tokens() { # $1 = stderr file; prints nothing when the line is absent
    # `|| true` on the whole pipeline: with `set -o pipefail` an absent line (first grep exits 1)
    # or a `head -1` that closes the pipe early would otherwise abort the script through `set -e`.
    grep -oE 'PREFILL( \([^)]*\))?: [0-9]+ tokens' "$1" 2>/dev/null |
        grep -oE '[0-9]+ tokens' | awk '{print $1}' | head -1 || true
}

# A deterministic prompt of numbered sentences, as long as the caller's claim needs.
write_numbered_prompt() { # $1 = out file, $2 = sentence count
    python3 - "$1" "$2" <<'EOF'
import sys

out_path, count = sys.argv[1], int(sys.argv[2])
topics = [
    "memory", "bandwidth", "latency", "cache", "expert", "block", "stream",
    "kernel", "budget", "window", "index", "score", "token", "layer",
    "delta", "state", "residual", "router", "prefix", "shard",
]
with open(out_path, "w", encoding="utf-8") as f:
    for i in range(count):
        t0 = topics[i % 20]
        t1 = topics[(i + 5) % 20]
        t2 = topics[(i + 11) % 20]
        f.write(
            f"Entry {i:05d}: the {t0} subsystem transfers {t1} state across {t2} "
            f"boundaries while maintaining causal alignment.\n"
        )
EOF
}

# smoke_serve_up only greps models.json for an id; this asserts the payload's shape.
smoke_models_list() {
    python3 - "$SCRATCH/models.json" <<'EOF' || red serve "/v1/models payload malformed — see models.json"
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("object") == "list", f"unexpected object: {d.get('object')!r}"
data = d.get("data") or []
assert len(data) >= 1 and data[0].get("id"), f"missing model id: {d!r}"
EOF
    ok "/v1/models payload is a list naming the model"
}

# A stream held to its frame order: content, one terminal finish_reason, then [DONE] last.
smoke_stream_ordered() { # $1 = request body (stream on); the default ends inside 4 tokens without thinking
    local body=${1:-'{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"enable_thinking":false,"stream":true}'}
    curl -sfN --max-time 1200 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d "$body" \
        >"$SCRATCH/stream.sse" || red serve "stream completion failed"
    python3 - "$SCRATCH/stream.sse" <<'EOF' || red serve "stream SSE frame sequence malformed — see stream.sse"
import json, sys

raw = open(sys.argv[1], encoding="utf-8", errors="replace").read()
data_lines = [line[len("data: "):] for line in raw.splitlines() if line.startswith("data: ")]
assert len(data_lines) >= 2, f"expected >= 2 SSE data frames (content + finish + [DONE]), got {len(data_lines)}"
assert data_lines[-1] == "[DONE]", f"last SSE frame must be [DONE], got {data_lines[-1]!r}"
assert "[DONE]" not in data_lines[:-1], "found [DONE] before the final SSE frame"

content_parts = []
finish_indices = []
for idx, payload in enumerate(data_lines[:-1]):
    frame = json.loads(payload)
    choices = frame.get("choices") or []
    assert len(choices) == 1, f"frame {idx}: expected 1 choice, got {len(choices)}"
    choice = choices[0]
    delta = choice.get("delta")
    assert isinstance(delta, dict), f"frame {idx}: delta must be an object, got {delta!r}"
    c = delta.get("content")
    if isinstance(c, str) and c:
        assert not finish_indices, f"frame {idx}: content arrived after terminal finish frame"
        content_parts.append(c)
    fr = choice.get("finish_reason")
    if fr is not None:
        finish_indices.append((idx, fr))

joined = "".join(content_parts)
assert len(joined) > 0, "SSE stream emitted no non-empty content delta"
assert len(finish_indices) == 1, f"expected exactly 1 terminal finish frame, got {finish_indices!r}"
assert finish_indices[0][0] == len(data_lines) - 2, (
    f"terminal finish frame must immediately precede [DONE] (idx {len(data_lines) - 2}), got {finish_indices[0]}"
)
print("   stream content:", repr(joined), "finish_reason:", repr(finish_indices[0][1]))
EOF
    ok "stream: ordered SSE frames (content + terminal finish_reason + [DONE] last)"
}

# The reply ends on a stop id: a short prompt ends short of a large budget, on the word asked for
# after `</think>`.
end_of_reply_cell() { # no args: 4096 context, 2048-token budget
    local stopped
    cell "end of reply before the token budget"
    decode stop --max-mem "$MEM" --ctx 4096 --prompt "Reply with the single word: hi" --bench 2048 \
        --dump-ids "$SCRATCH/stop.ids" || red stop "decode failed rc=$? — see stop.err"
    stopped=$(count_ids "$SCRATCH/stop.ids")
    [ "$stopped" -gt 0 ] && [ "$stopped" -lt 2048 ] || red stop "no end of reply: $stopped ids of a 2048 budget"
    python3 -c '
import re, sys
_, closed, reply = open(sys.argv[1], encoding="utf-8").read().rpartition("</think>")
sys.exit(not (closed and re.fullmatch(r"\W*hi\W*", reply, re.I)))
' "$SCRATCH/stop.out" || red stop "the reply after </think> is not the word asked for — see stop.out"
    ok "stopped after $stopped of 2048 tokens"
}

# A prefill of more than one pass runs and decodes; that its text is right is the long-context
# gate's claim.
long_prefill_cell() { # $1 = tokens in one pass, the prompt must measure over it
    local long
    cell "prefill across a pass boundary"
    write_numbered_prompt "$SCRATCH/long-prompt.txt" 240
    decode long --max-mem "$MEM" --ctx 8192 --prompt-file "$SCRATCH/long-prompt.txt" --bench 8 \
        --dump-ids "$SCRATCH/long.ids" || red long "decode failed rc=$? — see long.err"
    long=$(prefill_tokens "$SCRATCH/long.err")
    [ "${long:-0}" -gt "$1" ] || red long "measured prefill '${long:-absent}' is not over one $1-token pass"
    [ "$(count_ids "$SCRATCH/long.ids")" -eq 8 ] || red long "expected 8 ids, got [$(ids_of "$SCRATCH/long.ids")]"
    ok "prefill of $long tokens decoded 8 ids"
}

# 32 ids against a vendored first-party reference. Both files name their prompt on a `# prompt-ids`
# line, and the two lines must be equal: the ids of another prompt are no reference.
load32_cell() { # $1 cell, $2 reference file, $3 prompt, rest = extra rivoli args
    local name=$1 ref=$2 prompt=$3 want
    shift 3
    cell "$name against the first-party load32 reference"
    pinned_ids_cell "$name" "$ref" 32 --max-mem "$MEM" --ctx 512 --bench 32 --prompt "$prompt" "$@"
    want=$(grep '^# prompt-ids [0-9]' "$ref") || red "$name" "$ref names no prompt ids"
    grep -qxF -- "$want" "$SCRATCH/$name.ids" || red "$name" "the engine ran another prompt than the reference: want [$want]"
    ok "32/32 ids match the load32 reference"
}

# A reasoning effort the member does not take is a 400 naming the field, not a silent default.
smoke_bad_effort() { # $1 = the refused word, $2 = fragment the 400 body must carry
    local status
    status=$(curl -s --max-time 60 -o "$SCRATCH/effort.json" -w '%{http_code}' \
        -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"reasoning_effort":"'"$1"'"}') ||
        red serve "the reasoning_effort request failed"
    [ "$status" = 400 ] || red serve "reasoning_effort $1 answered $status, want 400"
    grep -qF -- "$2" "$SCRATCH/effort.json" ||
        red serve "the 400 does not name reasoning_effort — see effort.json"
    ok "reasoning_effort $1 refused with 400, naming the field"
}

# A member's determinism gate: tests/determinism-glm.sh with its artifact and flags, once per budget.
# DETERMINISM_IDS_DIR, when set, keeps each green budget's ids as `<dir>/<budget>.ids`.
determinism_member() { # $1 gate name, $2 default artifact, $3 default budgets, rest = the wrapper's "$@"
    local gate=$1 artifact=$2 budgets=$3 body mem
    shift 3
    export DETERMINISM_GATE=$gate
    export DETERMINISM_ARM_FLAGS="--ctx 4096${EXPERT_COPY:+ --expert-copy $EXPERT_COPY}"
    body=$(dirname "${BASH_SOURCE[0]}")/determinism-glm.sh
    [ "${1:-}" != --self-test ] || exec "$body" --self-test
    for mem in ${3:-$budgets}; do
        DETERMINISM_IDS_OUT=${DETERMINISM_IDS_DIR:+$DETERMINISM_IDS_DIR/$mem.ids} \
            "$body" "${1:-$artifact}" "${2:-512}" "$mem"
    done
}

# A member's long-context gate: tests/qwen-longctx.sh with its artifact and, by default, a 32k window.
longctx_member() { # $1 name, $2 default artifact, $3 default token budget, $4 tokens per haystack sentence, rest = "$@"
    export LONGCTX_NAME=$1
    export LONGCTX_CTX=${LONGCTX_CTX:-32768}
    # These members think, so the answer comes late, after `</think>`.
    export LONGCTX_THINKS=1
    export LONGCTX_NGEN=${LONGCTX_NGEN:-$3}
    export LONGCTX_SENTENCES=${LONGCTX_SENTENCES:-$(((LONGCTX_CTX - LONGCTX_NGEN - 1024) / $4))}
    export LONGCTX_MIN_PREFILL=${LONGCTX_MIN_PREFILL:-$((LONGCTX_SENTENCES * ($4 - 1)))}
    export LONGCTX_ARTIFACT=${LONGCTX_ARTIFACT:-$2}
    shift 4
    exec "$(dirname "${BASH_SOURCE[0]}")/qwen-longctx.sh" "$@"
}

# A member's parity gate: tests/qwen-parity.sh with its row of the scorer's table and its model directory.
parity_member() { # $1 member, $2 default model directory, rest = the wrapper's "$@"
    local flag=() artifact=$2
    export QWEN_PARITY_MEMBER=$1
    shift 2
    case ${1:-} in --expect-red*) flag=("$1"); shift ;; esac
    exec "$(dirname "${BASH_SOURCE[0]}")/qwen-parity.sh" "${flag[@]}" "${1:-$artifact}" "${2:-100}"
}

# Every cell green. Under --expect-red that is the failure: the gate did not see the plant.
smoke_done() {
    if [ -n "$EXPECT_RED" ]; then
        echo "RED-PROOF FAILED: every cell came out green under --expect-red — the gate cannot see the planted defect. Debug the tree, not the proof." >&2
        exit 1
    fi
    echo "SMOKE GREEN: $pass cells | evidence: $SCRATCH"
}
