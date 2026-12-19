#!/usr/bin/env bash
# D6 step 3 (`docs/investigations/standard-formats.md` §5): the expert-source arms on DeepSeek
# V4.1, A/B'd on one binary at one --max-mem.
#
#   tests/d6-ab.sh [--expect-red[=ARM]] COPY_DIR
#
#   a1   the snapshot as converted: two raw reads per miss (ring 64)
#   b    --scales-in-ram: one read of the weight run, scales GPU-decoded from RAM (ring 32)
#   a2   a1 again — the A-vs-A floor every speed difference is read against
#   c    --expert-copy COPY_DIR: one read of a rANS-head record per miss (ring 32)
#   b64  b at --fetch-ring 64, and c64 likewise: the controls that say whether a b/c speed
#        difference is the ring's (an A control at ring 32 cannot run: prefill submits 48 reads)
#
# GATED (exit 1): every arm's ids byte-identical to a1's (P4: the source moves bytes, never text);
# every arm printing its `expert source applied:` line with its own mode and ring; b and c also
# printing the line their path prints the first time it RUNS (an arm that never applied and one
# that does not help produce the same speed). REPORTED: tok/s, decode hits/misses, and the
# measured run totals (B/miss from disk and from RAM), each arm's pool slots after its fetch ring
# and RAM heads are charged to the same --max-mem; KEEP/DROP per arm on "beats both A arms
# by more than |a1 - a2|" — the decision is the coordinator's, on a witnessed run.
# `--expect-red` inverts the verdict so a planted defect is judged by this script's own
# comparison; `=ARM` additionally requires that arm to be among the red.
#
# Never builds (parity-glm.sh's rule): build a release binary first, outside the lock.
# env: D6_BIN (default $CARGO_TARGET_DIR/release/rivoli), RIVOLI_V41_ART, D6_TOKENS (default 128,
#      the prior A-vs-A's length), D6_MAXMEM (default 108).
# exit: 0 green · 1 red · 2 refused at setup · 3 an arm DISCARDED on contention (run_arm's)
set -uo pipefail

# shellcheck source=tests/v41-arms.sh
source "$(dirname "$0")/v41-arms.sh" d6-ab D6 128  # BIN TOKENS MAXMEM ART SCRATCH, arm, judge_ids
if expect_red_arg "${1:-}"; then shift; fi
COPY=${1:-}
[ -n "$COPY" ] && [ -f "$COPY/REVISION" ] || { echo "usage: $0 [--expect-red[=ARM]] COPY_DIR (a pack_snapshot copy)" >&2; exit 2; }

# name | mode the applied line must name | ring | line the path prints when it first runs | flags
ARMS=(
    "a1|raw|64||"
    "b|scales-in-ram|32|SCALES FROM RAM applied|--scales-in-ram"
    "a2|raw|64||"
    "c|rans-head-copy|32|RANS-HEAD COPY applied|--expert-copy $COPY"
    "b64|scales-in-ram|64|SCALES FROM RAM applied|--scales-in-ram --fetch-ring 64"
    "c64|rans-head-copy|64|RANS-HEAD COPY applied|--expert-copy $COPY --fetch-ring 64"
)

reds=() checked=0
declare -A TOKS
for row in "${ARMS[@]}"; do
    IFS='|' read -r name mode ring ran flags <<<"$row"
    # shellcheck disable=SC2086  # flags is a word list by construction
    arm "$name" --prompt "$PROSE" $flags
    log=$SCRATCH/$name.log
    n=$(wc -l < "$SCRATCH/$name.ids")
    [ "$n" -ge "$TOKENS" ] || { echo "FAIL: $name emitted $n ids, want >= $TOKENS" >&2; exit 2; }
    bench=$(grep -o 'BENCH .*' "$log" | tail -1)
    TOKS[$name]=$(awk '{print $2}' <<<"$bench")
    echo "   $name: ${bench:-NO BENCH LINE}"
    echo "   $name: $(grep -o 'routed pool totals: .*' "$log" || echo 'NO TOTALS LINE')"
    # The pool each arm actually got: the fetch ring and B's RAM heads come out of the same
    # --max-mem, so an arm's slot count is part of what its tok/s compares.
    echo "   $name: $(grep -o 'partition: .*' "$log" | head -1 || echo 'NO PARTITION LINE')"
    echo "   $name: $(grep -o 'routed pool \[.*' "$log" | head -1 || echo 'NO POOL LINE')"
    applied=$(grep -o 'expert source applied: .*' "$log" | head -1)
    echo "   $name: ${applied:-NO APPLIED LINE}"
    if [[ "$applied" != "expert source applied: $mode:"*"; ring $ring" ]]; then
        echo "RED   $name: applied line does not name mode $mode at ring $ring"; reds+=("$name"); continue
    fi
    if [ -n "$ran" ] && ! grep -q "$ran" "$log"; then
        echo "RED   $name: configured but never ran (no '$ran' line)"; reds+=("$name"); continue
    fi
    [ "$name" = a1 ] || judge_ids a1 "$name" || reds+=("$name")
done

# Speed, reported and never gated: a bigger-than-floor win over BOTH A arms is a KEEP.
a1=${TOKS[a1]} a2=${TOKS[a2]}
awk -v a1="$a1" -v a2="$a2" 'BEGIN { printf "A-vs-A floor %.2f tok/s (a1 %.2f, a2 %.2f)\n", (a1 > a2 ? a1 - a2 : a2 - a1), a1, a2 }'
for row in "${ARMS[@]}"; do
    name=${row%%|*}
    case $name in a1 | a2) continue ;; esac
    awk -v n="$name" -v v="${TOKS[$name]}" -v a1="$a1" -v a2="$a2" 'BEGIN {
        floor = a1 > a2 ? a1 - a2 : a2 - a1; top = a1 > a2 ? a1 : a2
        printf "  %-4s %.2f tok/s: %+.2f over the better A -> %s\n", n, v, v - top, (v - top > floor ? "KEEP" : "DROP")
    }'
done
finish_gate "every expert source decodes a1's ids" "${reds[@]}"
