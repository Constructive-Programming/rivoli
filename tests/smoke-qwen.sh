#!/usr/bin/env bash
# S6/S7 exit gate: Qwen3.8-Flash-Next (`qwen4_exp`) end to end, on the SAME contract shape as
# tests/smoke-glm.sh, tests/smoke-v4.sh, and tests/smoke-inkling.sh — every legality refusal fires
# with the table's own wording, the bench decode matches `tests/qwen-bench32.ids`, `--attn` is
# inert ON THE SPARSE QSA PATH (a >2051-token A/B pair: warn + identical ids), a prompt crossing
# the layer-1 n-gram injection matches `tests/qwen-ngram.ids` exactly, and the server answers
# /health, /v1/models, non-stream, and ordered SSE frames (content + terminal finish_reason +
# [DONE] last) with clean shutdown.
#
#   tests/smoke-qwen.sh [--expect-red[=FRAGMENT]] <artifact-dir> [max-mem-GiB]
#
# **Red-proofing a refusal fragment.** Plant a WRONG fragment in one `refuse` cell below (say
# `refuse mtp "NOT-THE-TABLE-S-WORDING" --mtp --bench 1`) and run
# `tests/smoke-qwen.sh --expect-red='without the expected message' <artifact-dir>`. The gate must
# exit 0 reporting that cell RED; if every cell comes out green the classifier has stopped seeing
# the plant and the run fails, because a gate that cannot go red is not evidence (P7). Revert the
# plant afterwards — the same `red()` classifier serves both modes.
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
# Exit codes:
#   0  all cells green (or confirmed red under --expect-red)
#   1  gate RED (or --expect-red failed to redden)
#   2  setup error (missing binary, artifact or reference file; unarmed GTT/KFD witness)
#   3  arm discarded (foreign GPU tenant witnessed, or >1 GiB GTT held before the arm) — rerun
set -euo pipefail

EXPECT_RED="" EXPECT_FRAG=""
case "${1:-}" in
    --expect-red=*) EXPECT_RED=1 EXPECT_FRAG=${1#--expect-red=}; shift ;;
    --expect-red) EXPECT_RED=1; shift ;;
esac

HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${SMOKE_BIN:-${CARGO_TARGET_DIR:-$HERE/../target}/debug/rivoli}
ARTIFACT=${1:?usage: smoke-qwen.sh [--expect-red[=FRAGMENT]] <artifact-dir> [max-mem-GiB]}
MEM=${2:-100}
LOCK=/var/run/sys-gpu.lock
source "$HERE/scratch.sh"  # never /tmp: tests/scratch.sh
SCRATCH=$(scratch_dir smoke-qwen)
PORT=${SMOKE_PORT:-18176}

# Recorded reference decode ids (produced by the checkpoint/reference lane, never hand-crafted).
# Missing file is RED, never a skip.
IDS_REF=${QWEN_BENCH32_IDS:-$HERE/qwen-bench32.ids}
NGRAM_IDS_REF=${QWEN_NGRAM_IDS:-$HERE/qwen-ngram.ids}

# Expected stderr fragments from `crates/core/src/legality.rs` for Qwen's post-S6 row.
# Default quotes `QWEN_MTP_NOT_LOADED`, `QWEN_TRACE_NOT_AVAILABLE`, and `QWEN_ATTN_IS_GDN_PLUS_QSA`
# ("toggles nothing"). Override via env only if testing a pre-flip or reworded const; a wrong
# fragment MUST redden the gate.
MTP_FRAG=${QWEN_MTP_FRAG:-"DRAFT LAYER IS NOT IN THE ARTIFACT"}
TRACE_FRAG=${QWEN_TRACE_FRAG:-"directly from safetensors shards"}
ATTN_INERT_FRAG=${QWEN_ATTN_INERT_FRAG:-"toggles nothing"}
[ -x "$BIN" ] || { echo "FAIL: rivoli binary missing: $BIN (cargo build first — rocm is default since the 2026-08-16 fuse)" >&2; exit 2; }
[ -e "$LOCK" ] || { echo "FAIL: GPU lock file missing: $LOCK" >&2; exit 66; }
[ -d "$ARTIFACT" ] || { echo "FAIL: artifact dir missing: $ARTIFACT" >&2; exit 2; }

# shellcheck source=tests/gpu-witness.sh
. "$HERE/gpu-witness.sh"

pass=0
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
    echo "SMOKE RED in cell '$1': $2 — see $SCRATCH" >&2
    exit 1
}

# --- refusal cells: no GPU, the legality check runs before any weight is placed ------
# Fragments quote `crates/core/src/legality.rs`'s message consts and clap's own
# `"cannot be used with"`. A fragment match keeps a cell from passing on some unrelated error
# (e.g., a pre-S6 `QWEN_ARM_NOT_BUILT` refusal will NOT match `DRAFT LAYER IS NOT IN THE ARTIFACT`).
refuse() { # $1 cell name, $2 expected stderr fragment, rest = args
    local name=$1 frag=$2; shift 2
    cell "refuse: $name"
    local rc=0
    "$BIN" "$ARTIFACT" "$@" >"$SCRATCH/$name.out" 2>"$SCRATCH/$name.err" || rc=$?
    [ "$rc" -ne 0 ] || red "$name" "expected a refusal, got exit 0"
    grep -qF -- "$frag" "$SCRATCH/$name.err" ||
        red "$name" "refused (rc=$rc) but without the expected message '$frag'"
    ok "refused with the table's message"
}

# Qwen's draft layer (`mtp.*`, 2.607 B params) is excluded by name in `tensor-families.tsv` and
# `convert_qwen`. Post-S6 `--mode` falls back loudly so `--mtp` and `--trace` are reached directly.
refuse mtp "$MTP_FRAG" --mtp --bench 1
# Qwen streams FP8 experts directly from safetensors shards rather than through the v2 binary pool,
# so `--trace` refuses quoting `QWEN_TRACE_NOT_AVAILABLE`.
refuse trace "$TRACE_FRAG" --trace "$SCRATCH/trace.bin" --bench 1
# clap-level exclusivity — `requires` was measured inert (clap 4.6.6), so these cells watch the
# `conflicts_with` replacement stay alive on Qwen invocations too.
refuse bench-vs-port "cannot be used with" --bench 1 --port "$PORT"
refuse think-needs-port "cannot be used with" --bench 1 --think
refuse bench-zero "not in 1.." --bench 0
# --- layer-1 n-gram injection cell: crosses bigram + trigram + dilated conv taps -----
# Qwen's PLE hashed n-gram table is hosted at `layer_idx = 1` (`ple_layer_ids: [2]`, one-indexed).
# Its dilated depthwise conv has kernel_size=4, dilation=3 -> state width (4-1)*3 = 9, reading
# taps {t-9, t-6, t-3, t} across both bigram (heads 0..8) and trigram (heads 8..16) hashes.
# A prompt >= 16 tokens guarantees every bigram, trigram, and all 4 dilated conv taps are non-pad
# on layer 1 before decode begins, and asserts finite decoded tokens (no NaN/Inf/abort).
cell "ngram layer-1 injection against tests/qwen-ngram.ids"
[ -f "$NGRAM_IDS_REF" ] ||
    red ngram "reference ids file missing: $NGRAM_IDS_REF — must be produced by the checkpoint/reference lane, never skipped"
WANT_NGRAM=$(grep -vE '^(#|[[:space:]]*$)' "$NGRAM_IDS_REF" | tr '\n' ' ' || true)
WANT_NGRAM_N=$(printf '%s' "$WANT_NGRAM" | wc -w)
[ "$WANT_NGRAM_N" -eq 8 ] ||
    red ngram "reference file $NGRAM_IDS_REF must contain 8 ids, found $WANT_NGRAM_N"

NGRAM_PROMPT="Explain why hashed bigram and trigram tables placed at layer one overlap host memory prefetching with layer zero compute, and verify all four dilated convolution taps."
rc=0
run_arm ngram "$SCRATCH/ngram.out" "$SCRATCH/ngram.err" \
    "$BIN" "$ARTIFACT" --max-mem "$MEM" --ctx 512 \
    --prompt "$NGRAM_PROMPT" --bench 8 --dump-ids "$SCRATCH/ngram.ids" || rc=$?
[ "$rc" -eq 0 ] || red ngram "layer-1 n-gram decode failed rc=$rc — see ngram.err"
GOT_NGRAM=$(grep -vE '^(#|[[:space:]]*$)' "$SCRATCH/ngram.ids" | tr '\n' ' ' || true)
GOT_NGRAM_N=$(printf '%s' "$GOT_NGRAM" | wc -w)
[ "$GOT_NGRAM_N" -eq 8 ] || red ngram "expected 8 generated ids, got $GOT_NGRAM_N [$GOT_NGRAM]"
[ "$GOT_NGRAM" = "$WANT_NGRAM" ] || red ngram "ids [$GOT_NGRAM] != reference [$WANT_NGRAM]"
if grep -qiE '\b(nan|inf|-inf)\b' "$SCRATCH/ngram.err"; then
    red ngram "non-finite value logged during layer-1 n-gram decode — see ngram.err"
fi
ok "8/8 layer-1 n-gram ids match $NGRAM_IDS_REF"

# --- bench32 cell: exact token-id pin against tests/qwen-bench32.ids -----------------
# Missing reference file is RED, never a skip: a gate that skips when its oracle is absent
# cannot fail when the oracle is deleted or ungenerated.
cell "bench 32 against tests/qwen-bench32.ids"
[ -f "$IDS_REF" ] ||
    red bench32 "reference ids file missing: $IDS_REF — must be produced by the checkpoint/reference lane, never skipped"
WANT=$(grep -vE '^#' "$IDS_REF" | tr '\n' ' ' || true)
WANT_N=$(printf '%s' "$WANT" | wc -w)
[ "$WANT_N" -eq 32 ] ||
    red bench32 "reference file $IDS_REF must contain 32 ids, found $WANT_N"

rc=0
run_arm bench32 "$SCRATCH/bench32.out" "$SCRATCH/bench32.err" \
    "$BIN" "$ARTIFACT" --max-mem "$MEM" --ctx 2048 \
    --bench 32 --dump-ids "$SCRATCH/bench32.ids" || rc=$?
[ "$rc" -eq 0 ] || red bench32 "bench 32 decode failed rc=$rc — see bench32.err"
GOT=$(grep -vE '^#' "$SCRATCH/bench32.ids" | tr '\n' ' ' || true)
GOT_N=$(printf '%s' "$GOT" | wc -w)
[ "$GOT_N" -eq 32 ] || red bench32 "expected 32 generated ids, got $GOT_N [$GOT]"
[ "$GOT" = "$WANT" ] || red bench32 "ids [$GOT] != reference [$WANT]"
ok "32/32 ids match $IDS_REF"

# --- `--attn` inertness on the SPARSE path: a >2051-token A/B pair -------------------
# A dense-regime comparison is vacuous: `QWEN_ATTN_IS_GDN_PLUS_QSA` says the 12 QSA layers are
# "provably dense at or below 2051 tokens", so a 17-token prompt emits identical ids whether or
# not the flag ever reaches the indexer. Above 2051 the trained-in lightning indexer selects its
# top-512 blocks — the path `--attn` would have to move — so this cell frames a deterministic
# prompt whose MEASURED prefill (the seam log's own count, never a predicted one) is > 2051, runs
# it twice, and requires all 8 ids to match.
#
# Both halves of the warning are required in the dsa arm because `requested_flags`
# (`crates/cli/src/args.rs`) judges `--mode`/`--attn` on their RESOLVED values, defaults
# included: the DEFAULT arm warns too. So the literal `--attn dsa` is what proves the typed
# value reached the table, and `toggles nothing` is the table's own wording.
AB_SENTENCES=120  # ~23 BPE tokens/sentence -> ~2760 > 2051, and ~2760 + 8 < --ctx 4096
AB_PROMPT="$SCRATCH/attn-sparse-prompt.txt"
python3 - "$AB_PROMPT" "$AB_SENTENCES" <<'EOF'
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

# The seam log's prefill count (`crates/engine/src/seam/helpers.rs`:
# `PREFILL ({label}): {n} tokens in {s} s | {misses} expert reads`), label-agnostic. Empty when
# the line is absent, so the caller reds rather than reading a blank as zero.
prefill_tokens() { # $1 = stderr file; prints nothing when the line is absent
    # `|| true` on the whole pipeline: with `set -o pipefail` an absent line (first grep exits 1)
    # or a `head -1` that closes the pipe early would otherwise abort the script through `set -e`.
    grep -oE 'PREFILL \([^)]*\): [0-9]+ tokens' "$1" 2>/dev/null |
        grep -oE '[0-9]+ tokens' | awk '{print $1}' | head -1 || true
}

cell "attn sparse A/B: default vs --attn dsa above 2051 tokens"
rc=0
run_arm attn-dense "$SCRATCH/attn-dense.out" "$SCRATCH/attn-dense.err" \
    "$BIN" "$ARTIFACT" --max-mem "$MEM" --ctx 4096 \
    --prompt-file "$AB_PROMPT" --bench 8 --dump-ids "$SCRATCH/attn-dense.ids" || rc=$?
[ "$rc" -eq 0 ] || red attn-ab "default decode failed rc=$rc — see attn-dense.err"
rc=0
run_arm attn-dsa "$SCRATCH/attn-dsa.out" "$SCRATCH/attn-dsa.err" \
    "$BIN" "$ARTIFACT" --attn dsa --max-mem "$MEM" --ctx 4096 \
    --prompt-file "$AB_PROMPT" --bench 8 --dump-ids "$SCRATCH/attn-dsa.ids" || rc=$?
[ "$rc" -eq 0 ] || red attn-ab "--attn dsa decode failed rc=$rc — see attn-dsa.err"

N_DENSE=$(prefill_tokens "$SCRATCH/attn-dense.err")
N_DSA=$(prefill_tokens "$SCRATCH/attn-dsa.err")
[ -n "$N_DENSE" ] ||
    red attn-ab "default arm logged no 'PREFILL (<label>): N tokens' line — a sparse-path claim cannot rest on a run whose prefill length is unrecorded"
[ -n "$N_DSA" ] ||
    red attn-ab "--attn dsa arm logged no 'PREFILL (<label>): N tokens' line — a sparse-path claim cannot rest on a run whose prefill length is unrecorded"
[ "$N_DENSE" -gt 2051 ] ||
    red attn-ab "default prefill was $N_DENSE tokens (<= 2051), where the QSA indexer is dense by construction — this would compare two dense runs; raise AB_SENTENCES"
[ "$N_DSA" -gt 2051 ] ||
    red attn-ab "--attn dsa prefill was $N_DSA tokens (<= 2051), where the QSA indexer is dense by construction — this would compare two dense runs; raise AB_SENTENCES"

grep -qF -- "--attn dsa" "$SCRATCH/attn-dsa.err" ||
    red attn-ab "--attn dsa proceeded without the table's warning naming '--attn dsa' — see attn-dsa.err"
grep -qF -- "$ATTN_INERT_FRAG" "$SCRATCH/attn-dsa.err" ||
    red attn-ab "--attn dsa proceeded without '$ATTN_INERT_FRAG' — see attn-dsa.err"
if grep -qF -- "--attn dsa" "$SCRATCH/attn-dense.err"; then
    red attn-ab "the DEFAULT arm's stderr names '--attn dsa' — the flag was not the only difference between the arms"
fi

GOT_DENSE=$(grep -vE '^#' "$SCRATCH/attn-dense.ids" | tr '\n' ' ' || true)
GOT_DSA=$(grep -vE '^#' "$SCRATCH/attn-dsa.ids" | tr '\n' ' ' || true)
[ "$(printf '%s' "$GOT_DENSE" | wc -w)" -eq 8 ] ||
    red attn-ab "default arm expected 8 generated ids, got [$GOT_DENSE]"
[ "$(printf '%s' "$GOT_DSA" | wc -w)" -eq 8 ] ||
    red attn-ab "--attn dsa arm expected 8 generated ids, got [$GOT_DSA]"
[ "$GOT_DSA" = "$GOT_DENSE" ] ||
    red attn-ab "--attn dsa moved decoded ids above 2051 tokens: [$GOT_DSA] != default [$GOT_DENSE]"
ok "--attn dsa inert above 2051 tokens (prefill $N_DENSE/$N_DSA, 8/8 ids identical)"

# --- serve cell: readiness, /v1/models, non-stream, SSE + [DONE], clean shutdown -----
# The server is long-lived, so it cannot use `run_arm`'s launch-then-wait shape — but it carries
# the same two guards by hand: the GTT ghost-tenant baseline and the KFD contention witness,
# sampled against SPID for the arm's whole life. A foreign tenant is DISCARD (exit 3), never a
# red: the arm's evidence is void, not wrong.
cell "serve"
[ -d /sys/class/kfd/kfd/proc ] || {
    echo "FAIL: /sys/class/kfd/kfd/proc is not a directory — the KFD contention witness is UNARMED, and an unarmed guard reads exactly like a clean box" >&2
    exit 2
}
GTT_SERVE=$(gtt_used || true)
[ -n "$GTT_SERVE" ] || {
    echo "FAIL: no readable mem_info_gtt_used under /sys/class/drm/card*/device — the ghost-tenant guard is UNARMED" >&2
    exit 2
}
[ "$GTT_SERVE" -le $((1 << 30)) ] || {
    echo "DISCARD arm 'serve': $((GTT_SERVE >> 20)) MiB GTT already held before the arm started — a ghost tenant (Vulkan/llama-swap?) KFD cannot see" >&2
    exit 3
}
setsid /usr/bin/flock "$LOCK" "$BIN" "$ARTIFACT" --max-mem "$MEM" \
    --ctx 512 --port "$PORT" >"$SCRATCH/serve.out" 2>"$SCRATCH/serve.err" &
SPID=$!
SERVE_WITNESS="$SCRATCH/witness-serve"
: >"$SERVE_WITNESS"
witness "$SERVE_WITNESS" "$SPID" &
WPID=$!
# Any red between here and shutdown would otherwise orphan a server holding both the GPU and the
# flock (and its witness), wedging every later GPU arm on this box.
trap 'kill "$WPID" 2>/dev/null || true; kill -- -"$SPID" 2>/dev/null || true' EXIT
up=""
for _ in $(seq 240); do
    kill -0 "$SPID" 2>/dev/null || red serve "server exited during load — see serve.err"
    if curl -sf --max-time 5 "http://127.0.0.1:$PORT/health" >"$SCRATCH/health.json" 2>/dev/null; then
        up=1; break
    fi
    sleep 5
done
[ -n "$up" ] ||
    red serve "port never opened within 20 min (if another arm held $LOCK, flock was still waiting for it)"
ok "readiness: port opened after load, /health 200"

curl -sf --max-time 10 "http://127.0.0.1:$PORT/v1/models" >"$SCRATCH/models.json" ||
    red serve "/v1/models failed"
python3 - "$SCRATCH/models.json" <<'EOF' || red serve "/v1/models payload malformed — see models.json"
import json, sys
d = json.load(open(sys.argv[1]))
assert d.get("object") == "list", f"unexpected object: {d.get('object')!r}"
data = d.get("data") or []
assert len(data) >= 1 and data[0].get("id"), f"missing model id: {d!r}"
EOF
ok "/v1/models lists the model"

# Non-stream: the request says `enable_thinking: false`, which `thinking_mode` in
# `crates/cli/src/serve/mod.rs` lets outrank the server default, so the reply must arrive as
# NON-EMPTY `content` — not `reasoning_content`. That is the contract this cell pins. A
# thinking-on request is deliberately not made here: a 4-token budget would be spent inside
# ` thinking` and the assertion would then be about the channel split rather than the template.
curl -sf --max-time 1200 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"enable_thinking":false}' \
    >"$SCRATCH/chat.json" || red serve "non-stream completion failed"
python3 - "$SCRATCH/chat.json" <<'EOF' || red serve "non-stream body malformed — see chat.json"
import json, sys
d = json.load(open(sys.argv[1]))
choices = d.get("choices") or []
assert len(choices) == 1, f"expected 1 choice, got {len(choices)}"
msg = choices[0]["message"]
text = msg.get("content")
assert isinstance(text, str) and len(text) > 0, f"expected non-empty content, got {msg!r}"
print("   non-stream content:", repr(text))
EOF
ok "non-stream completion returned content"

curl -sfN --max-time 1200 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"enable_thinking":false,"stream":true}' \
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
kill -TERM -- -"$SPID" 2>/dev/null || true
wait "$SPID" 2>/dev/null || true
kill "$WPID" 2>/dev/null || true
wait "$WPID" 2>/dev/null || true
trap - EXIT
# Verify the port is actually closed after shutdown.
if curl -sf --max-time 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    red serve "server still answering /health after SIGTERM"
fi
# The witness is joined only now: a foreign tenant at ANY point in the arm's life voids the arm,
# and a void arm is a rerun (exit 3), not a verdict on the tree.
if [ -s "$SERVE_WITNESS" ]; then
    echo "DISCARD arm 'serve': foreign GPU tenant witnessed:" >&2
    sort -u "$SERVE_WITNESS" >&2
    exit 3
fi
ok "server shut down cleanly (no foreign GPU tenant witnessed)"

if [ -n "$EXPECT_RED" ]; then
    echo "RED-PROOF FAILED: every cell came out green under --expect-red — the gate cannot see the planted defect. Debug the tree, not the proof." >&2
    exit 1
fi

echo "SMOKE GREEN: $pass cells | evidence: $SCRATCH"
