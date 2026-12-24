#!/usr/bin/env bash
# The cells the Qwen family's two smoke gates share, over tests/smoke-lib.sh's contract. Sourced
# after it, never executed.

# The refusals both members' legality row gives before any weight is placed.
qwen_refusal_cells() { # $1 = the --trace message fragment
    refuse trace "$1" --trace "$SCRATCH/trace.bin" --bench 1
    refuse_clap_exclusivity
    refuse bench-zero "not in 1.." --bench 0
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

# The Qwen engine's prefill count (`crates/engine/src/qwen/decode.rs`:
# `PREFILL ({label}): {n} tokens in {s} s | {misses} expert reads`), label-agnostic. Empty when
# the line is absent, so the caller reds rather than reading a blank as zero.
prefill_tokens() { # $1 = stderr file; prints nothing when the line is absent
    # `|| true` on the whole pipeline: with `set -o pipefail` an absent line (first grep exits 1)
    # or a `head -1` that closes the pipe early would otherwise abort the script through `set -e`.
    grep -oE 'PREFILL \([^)]*\): [0-9]+ tokens' "$1" 2>/dev/null |
        grep -oE '[0-9]+ tokens' | awk '{print $1}' | head -1 || true
}

# A deterministic prompt of numbered sentences, long enough to leave the dense regime.
write_attn_ab_prompt() { # $1 = out file, $2 = sentence count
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

# A dense-regime comparison is vacuous: `QWEN_ATTN_IS_GDN_PLUS_QSA` says the QSA layers are
# "provably dense while the causal prefix fits the indexer's block budget" (2051 tokens on both
# members: budget 2048, compress ratio 4), so a 17-token prompt emits identical ids whether or
# not the flag ever reaches the indexer. Above 2051 the trained-in lightning indexer selects its
# top-512 blocks — the path `--attn` would have to move — so this cell frames a deterministic
# prompt whose MEASURED prefill (the seam log's own count, never a predicted one) is > 2051, runs
# it twice, and requires all 8 ids to match.
#
# Both halves of the warning are required in the dsa arm because `requested_flags`
# (`crates/cli/src/args.rs`) judges `--mode`/`--attn` on their RESOLVED values, defaults
# included: the DEFAULT arm warns too. So the literal `--attn dsa` is what proves the typed
# value reached the table, and `toggles nothing` is the table's own wording.
attn_sparse_ab_cell() { # $1 = the fragment of the table's own --attn warning
    local frag=$1 AB_SENTENCES=120  # ~23 BPE tokens/sentence -> ~2760 > 2051, and ~2760 + 8 < --ctx 4096
    local prompt="$SCRATCH/attn-sparse-prompt.txt"
    local N_DENSE N_DSA GOT_DENSE GOT_DSA
    write_attn_ab_prompt "$prompt" "$AB_SENTENCES"

    cell "attn sparse A/B: default vs --attn dsa above 2051 tokens"
    decode attn-dense --max-mem "$MEM" --ctx 4096 \
        --prompt-file "$prompt" --bench 8 --dump-ids "$SCRATCH/attn-dense.ids" ||
        red attn-ab "default decode failed rc=$? — see attn-dense.err"
    decode attn-dsa --attn dsa --max-mem "$MEM" --ctx 4096 \
        --prompt-file "$prompt" --bench 8 --dump-ids "$SCRATCH/attn-dsa.ids" ||
        red attn-ab "--attn dsa decode failed rc=$? — see attn-dsa.err"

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
    grep -qF -- "$frag" "$SCRATCH/attn-dsa.err" ||
        red attn-ab "--attn dsa proceeded without '$frag' — see attn-dsa.err"
    if grep -qF -- "--attn dsa" "$SCRATCH/attn-dense.err"; then
        red attn-ab "the DEFAULT arm's stderr names '--attn dsa' — the flag was not the only difference between the arms"
    fi

    GOT_DENSE=$(ids_of "$SCRATCH/attn-dense.ids")
    GOT_DSA=$(ids_of "$SCRATCH/attn-dsa.ids")
    [ "$(printf '%s' "$GOT_DENSE" | wc -w)" -eq 8 ] ||
        red attn-ab "default arm expected 8 generated ids, got [$GOT_DENSE]"
    [ "$(printf '%s' "$GOT_DSA" | wc -w)" -eq 8 ] ||
        red attn-ab "--attn dsa arm expected 8 generated ids, got [$GOT_DSA]"
    [ "$GOT_DSA" = "$GOT_DENSE" ] ||
        red attn-ab "--attn dsa moved decoded ids above 2051 tokens: [$GOT_DSA] != default [$GOT_DENSE]"
    ok "--attn dsa inert above 2051 tokens (prefill $N_DENSE/$N_DSA, 8/8 ids identical)"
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
smoke_stream_ordered() {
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
}
