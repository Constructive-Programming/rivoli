#!/usr/bin/env bash
# The full-model parity gate against first-party references (W8A8 experts, fp32 pipeline). By itself it
# scores Qwen3.8-Flash-Next; tests/qwen4-moe-parity.sh and tests/glm53-parity.sh run this same body for
# Qwen4-35B-A3B and GLM-5.3-Flash.
#
#   tests/qwen-parity.sh [--expect-red[=FRAGMENT]] <model-dir> [max-mem-GiB]
#
# Windows: paired per-position dNLL over the member's fixed set of texts, each of a pinned length. The pooled 95%
# interval must lie inside +/-ln(1.01) and its half-width below that band (an underpowered sample is
# RED). Exact ids are no predicate there: a different order of summation flips near-ties.
# Greedy prompts, where the member has them: at the first position the engine leaves the reference, the
# reference's own top-two margin must be at most the member's bound, and where the engine ends its reply first, the
# reference's runner-up must be a stop id. A reference that was forced on the engine's own reply is
# judged at every difference, not the first alone; when the engine's reply changes, it is RED until the
# reference is captured again on the new one, which the run leaves as p*.ids.
# The counts, the bounds, the fixture census and the header checks are tests/qwen-parity-score.py's.
#
# Environment:
#   QWEN_PARITY_MEMBER       the row of the scorer's member table (default qwen-flash-next)
#   QWEN_PARITY_FIXTURE_DIR  another fixture tree, for a red proof on a perturbed copy
#   QWEN_PARITY_CELLS        space-separated cells to run while debugging; such a run is always RED
#   QWEN_PARITY_SCRATCH      the directory of an earlier run, to keep its finished arms. An arm is kept
#                            only from the same binary, artifact, copy, budget and input text; any other is RED.
#   EXPERT_COPY              run every arm from this packed copy of the snapshot (`--expert-copy`)
#
# This gate NEVER builds. The binary needs --features teacher-forcing. GPU arms go through
# tests/gpu-witness.sh. Exit: 0 green (or confirmed red), 1 RED, 2 setup error, 3 witness discard (run
# again with QWEN_PARITY_SCRATCH), 4 wrong red, 66 no lock.
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
# The classifier (`red`, under GATE) and the --expect-red argument are tests/smoke-lib.sh's.
source "$HERE/smoke-lib.sh"
GATE=PARITY EXPECT_RED="" EXPECT_FRAG=""
if expect_red_arg "${1:-}"; then shift; fi
BIN=${PARITY_BIN:-${CARGO_TARGET_DIR:-$HERE/../target}/release/rivoli}
ARTIFACT=${1:?usage: qwen-parity.sh [--expect-red[=FRAGMENT]] <model-dir> [max-mem-GiB]}
MEM=${2:-100}
MEMBER=${QWEN_PARITY_MEMBER:-qwen-flash-next}
LOCK=/var/run/sys-gpu.lock
FIXTURE_DIR=${QWEN_PARITY_FIXTURE_DIR:-$HERE/qwen-parity}
source "$HERE/scratch.sh"
SCRATCH=${QWEN_PARITY_SCRATCH:-$(scratch_dir "parity-$MEMBER")}

[ -x "$BIN" ] || { echo "FAIL: rivoli binary missing: $BIN" >&2; exit 2; }
[ -e "$LOCK" ] || { echo "FAIL: GPU lock file missing: $LOCK" >&2; exit 66; }
INDEX=$(python3 "$HERE/qwen-parity-score.py" show "$MEMBER" index) || exit 2
[ -f "$ARTIFACT/$INDEX" ] || { echo "FAIL: no artifact at $ARTIFACT: $INDEX is missing" >&2; exit 2; }
[ -d "${EXPERT_COPY:-$ARTIFACT}" ] || { echo "FAIL: EXPERT_COPY names no directory: $EXPERT_COPY" >&2; exit 2; }
[ -d "$SCRATCH" ] || { echo "FAIL: QWEN_PARITY_SCRATCH names no earlier run: $SCRATCH" >&2; exit 2; }
. "$HERE/gpu-witness.sh"

scorer() { # $1 = stdout file, rest = the scorer's arguments
    python3 "$HERE/qwen-parity-score.py" "${@:2}" >"$1" 2>"$SCRATCH/score.err"
}
score_reason() { tail -n 1 "$SCRATCH/score.err"; }

scorer "$SCRATCH/cells" census "$MEMBER" "$FIXTURE_DIR" || red fixtures "$(score_reason)"
mapfile -t CELLS <"$SCRATCH/cells"
if [ -n "${QWEN_PARITY_CELLS:-}" ]; then read -r -a CELLS <<<"$QWEN_PARITY_CELLS"; fi

binary_sha() { sha256sum <"$BIN"; }
BIN_SHA=$(binary_sha)
# The tree a verdict stands on: a commit's, or named as not one.
if TREE=$(git -C "$FIXTURE_DIR" rev-parse HEAD:./ 2>/dev/null) && [ -z "$(git -C "$FIXTURE_DIR" status --porcelain .)" ]; then
    TREE="committed fixtures ${TREE:0:12}"
else
    TREE="UNCOMMITTED fixtures $FIXTURE_DIR"
fi
# The shards are too large to hash here: the index's bytes, and every file's name, size and time.
listing() { find -L "$1" -type f -printf '%P %s %T@\n' | sort; }
ARTIFACT_SHA=$({ cat "$ARTIFACT/$INDEX"; listing "$ARTIFACT"; [ -z "${EXPERT_COPY:-}" ] || listing "$EXPERT_COPY"; } | sha256sum)
MODEL_FLAGS=(--max-mem "$MEM" ${EXPERT_COPY:+--expert-copy "$EXPERT_COPY"})

echo "== $MEMBER: ${#CELLS[@]} cells, $TREE | evidence, and QWEN_PARITY_SCRATCH to resume: $SCRATCH"
for cell in "${CELLS[@]}"; do
    out="$SCRATCH/$cell"
    case $cell in
        w*)
            input="$FIXTURE_DIR/$cell.txt" kept=("$cell.nll" "$cell.ids")
            args=(--ctx 256 --ppl "$input" --ppl-out "$out.nll" --ppl-ids-out "$out.ids" --ppl-top2-out "$out.top2")
            ;;
        *)
            input="$FIXTURE_DIR/$cell.prompt" kept=("$cell.ids")
            args=(--ctx 4096 --prompt-file "$input" --bench 256 --dump-ids "$out.ids")
            ;;
    esac
    [ -f "$input" ] || red fixtures "no such cell: $cell"
    engine_args=${args[*]//"$SCRATCH/"/}
    key=$(printf '%s\n' "binary $BIN_SHA" "artifact $ARTIFACT_SHA" "input $(sha256sum <"$input")" \
        "arguments ${MODEL_FLAGS[*]} ${engine_args//"$FIXTURE_DIR/"/}")
    if [ -f "$out.arm" ]; then
        [ "$(head -n 4 "$out.arm")" = "$key" ] ||
            red reuse "$cell was run with another binary, artifact, input or budget, see $cell.arm"
        (cd "$SCRATCH" && tail -n +5 "$out.arm" | sha256sum --status -c -) ||
            red reuse "the evidence of $cell changed after its arm"
        echo "   arm '$cell': reused"
        continue
    fi
    rc=0
    run_arm "$cell" "$out.out" "$out.err" "$BIN" "$ARTIFACT" "${MODEL_FLAGS[@]}" "${args[@]}" || rc=$?
    if [ "$rc" -ne 0 ]; then
        if grep -qF 'teacher-forced scoring (--ppl) is not in this build' "$out.err"; then
            echo "FAIL: $BIN lacks teacher-forcing; build with --features teacher-forcing" >&2
            exit 2
        fi
        red parity "the engine failed rc=$rc on $cell — see $cell.err"
    fi
    [ "$(binary_sha)" = "$BIN_SHA" ] || red parity "the binary changed during the run: $BIN"
    # Written last and moved into place: the stamp is what says the arm finished under a clean witness.
    { echo "$key"; (cd "$SCRATCH" && sha256sum "${kept[@]}"); } >"$out.arm.part"
    mv "$out.arm.part" "$out.arm"
done

rc=0
scorer "$SCRATCH/score.out" score "$MEMBER" "$FIXTURE_DIR" "$SCRATCH" "${CELLS[@]}" || rc=$?
cat "$SCRATCH/score.out"
[ "$rc" -eq 0 ] || red parity "$(score_reason)"

if [ -n "$EXPECT_RED" ]; then
    echo "RED-PROOF FAILED: parity stayed green" >&2
    exit 4
fi
echo "PARITY GREEN: $MEMBER, ${#CELLS[@]} cells, $TREE | evidence: $SCRATCH"
