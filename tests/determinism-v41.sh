#!/usr/bin/env bash
# P4 on DeepSeek V4.1: greedy ids are a function of the prompt alone, so repeats, the expert
# source and the memory budget must all decode the same ids. 512 tokens by default, because
# 128 saw nothing: on 2026-12-21 (rivoli 9d28fb1, a foreign CPU tenant at loadavg 7-20, GPU
# witness empty; /var/cache/rivoli/scratch/d6-b-repeat/coordinator.log) ten 128-token arms
# agreed, while at 512 the default source differed from itself at 388 and `--scales-in-ram`
# from the default source at 294, 230 and 158.
#
#   DET_BIN=<release rivoli> tests/determinism-v41.sh [--expect-red[=ARM]] [FLAG ...]
#
#   a1   the default expert source at DET_MAXMEM
#   a2   a1 again — the A-vs-A repeat
#   b1   --scales-in-ram (a different read path and a smaller pool)
#   b2   b1 again: b1 also differed from itself on 2026-12-21
#   lo   a1 at --max-mem 80, a smaller pool: P4 across budgets
#
# Every FLAG is appended to every arm (e.g. `--copy-via-cpu`, the fetch-path fix candidate of
# `docs/investigations/glm-nondeterminism-closeout.md` §6). GATED (exit 1): every arm's ids
# identical to a1's, first differing position printed; an arm that never took its path (no
# applied line, or lo on a1's pool) is a SETUP red, named `<arm>:setup` so `--expect-red=ARM`
# is met only by an id comparison. a1 short of DET_TOKENS (an early EOS) refuses at setup.
# `--expect-red` inverts the verdict so a planted defect is judged by this script's own code.
# `D6_TOKENS=512 tests/d6-ab.sh` compares a1/a2/b too, with no budget arm and a COPY_DIR.
#
# Never builds (parity-glm.sh's rule): build a release binary first, outside the lock.
# env: DET_BIN (REQUIRED: the login CARGO_TARGET_DIR names a shared dir, so its default could be a
#      sibling's binary), RIVOLI_V41_ART, DET_TOKENS (512), DET_MAXMEM (108).
# exit: 0 green · 1 red · 2 refused at setup · 3 an arm DISCARDED on contention (run_arm's)
set -uo pipefail

[ -n "${DET_BIN:-}" ] || { echo "FAIL: set DET_BIN to the release binary under test" >&2; exit 2; }
# shellcheck source=tests/v41-arms.sh
source "$(dirname "$0")/v41-arms.sh" determinism-v41 DET 512  # BIN TOKENS MAXMEM SCRATCH, arm
if expect_red_arg "${1:-}"; then shift; fi
FLAGS=("$@")
echo "binary $BIN sha256 $(sha256sum "$BIN" | cut -c1-16)"

reds=() checked=0
pool() { grep -o 'partition: [0-9]* of' "$SCRATCH/$1.log" | head -1; }
run() { # $1 = arm, $2 = the line its path must log, rest = its own flags; the gate's FLAGs follow
    local name=$1 line=$2; shift 2
    arm "$name" --prompt "$PROSE" "$@" "${FLAGS[@]}"
    echo "   $name: $(grep -o 'DECODE: .*' "$SCRATCH/$name.log" | tail -1) | $(pool "$name")"
    grep -q "$line" "$SCRATCH/$name.log" || { echo "RED   $name: never logged '$line'"; reds+=("$name:setup"); }
}
RAW='expert source applied: raw:'
run a1 "$RAW"
require_full a1
run a2 "$RAW"
run b1 'SCALES FROM RAM applied' --scales-in-ram
run b2 'SCALES FROM RAM applied' --scales-in-ram
MAXMEM=80 run lo "$RAW"
[ "$(pool lo)" != "$(pool a1)" ] || { echo "RED   lo: a1's pool ($(pool a1)), so no budget was varied"; reds+=(lo:setup); }
for name in a2 b1 b2 lo; do
    [[ " ${reds[*]} " == *" $name:setup "* ]] || judge_ids a1 "$name" || reds+=("$name")
done
finish_gate "every arm decodes a1's ids" "${reds[@]}"
