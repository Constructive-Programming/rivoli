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
# applied line for its source or its FLAG, or lo on a1's pool) is a SETUP red, named
# `<arm>:setup` so `--expect-red=ARM` is met only by an id comparison. a1 short of DET_TOKENS (an
# early EOS) refuses at setup.
# `--expect-red` inverts the verdict so a planted defect is judged by this script's own code.
# `D6_TOKENS=512 tests/d6-ab.sh` compares a1/a2/b too, with no budget arm and a COPY_DIR.
#
# Never builds (parity-glm.sh's rule): build a release binary first, outside the lock.
# env: DET_BIN (REQUIRED: the login CARGO_TARGET_DIR names a shared dir, so its default could be a
#      sibling's binary), RIVOLI_V41_ART, DET_TOKENS (512), DET_MAXMEM (108),
#      DET_DIVLOG (unset; `light` or a `--divergence-folds` list: a `corruption-probe` binary
#      writes every arm's `--divergence-log`; a2 and lo are diffed against a1, b1 against a1 and b2
#      against b1, cross-pool pairs on the residual folds only. A pair whose ids differ while no
#      fold differs by the pass that produced the first differing id is RED `<arm>:divlog`. An
#      env var because this is a script, not a cargo run; every arm's log records its flags.)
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
# A FLAG with an applied line must print it in every arm: an arm that never logs it reads
# exactly like one that ignored the flag. (The line proves the CPU copy ran, which a zstd
# set's cacheable bounce also does; V4.1's snapshot has no zstd.)
FLAG_LINES=()
[[ " ${FLAGS[*]} " == *" --copy-via-cpu "* ]] && FLAG_LINES+=('COPY VIA CPU applied')
run() { # $1 = arm, $2 = the line its path must log, rest = its own flags; the gate's FLAGs follow
    local name=$1 line=$2 l div=(); shift 2
    [ -z "${DET_DIVLOG:-}" ] || div=(--divergence-log "$SCRATCH/$name.div")
    [ "${DET_DIVLOG:-light}" = light ] || div+=(--divergence-folds "$DET_DIVLOG")
    arm "$name" --prompt "$PROSE" "$@" "${FLAGS[@]}" "${div[@]}"
    echo "   $name: $(grep -o 'DECODE: .*' "$SCRATCH/$name.log" | tail -1) | $(pool "$name")"
    for l in "$line" "${FLAG_LINES[@]}"; do
        grep -q "$l" "$SCRATCH/$name.log" || { echo "RED   $name: never logged '$l'"; reds+=("$name:setup"); break; }
    done
}
RAW='expert source applied: raw:'
run a1 "$RAW"
require_full a1
run a2 "$RAW"
run b1 'SCALES FROM RAM applied' --scales-in-ram
run b2 'SCALES FROM RAM applied' --scales-in-ram
MAXMEM=80 run lo "$RAW"
[ "$(pool lo)" != "$(pool a1)" ] || { echo "RED   lo: a1's pool ($(pool a1)), so no budget was varied"; reds+=(lo:setup); }
# Across pools only the residual folds must agree: `h` and `ac` are laid out in launch order
# (residents first) and the host columns ARE the residency, so both move with the pool.
residual() { awk '/^# rivoli-divergence v5 / { print $1, $2, $3, $4, $5, $6, $7, $8, $11; next }
    /^# rivoli-divergence v/ { print "# rivoli-divergence: not v5, columns unknown"; next }
    /^#/ { print; next } { print $1, $2, $3, $4, $5, $8 }' "$1"; }
divcheck() { # $1 = reference arm, $2 = arm, $3 = full|residual: name the first differing log row
    local a=$SCRATCH/$1.div b=$SCRATCH/$2.div out d n pos
    [ "$3" = residual ] || "$(dirname "$0")/divergence-columns.sh" "$a" "$b" ||
        { echo "RED   $2: divergence-columns.sh refused the pair"; reds+=("$2:divlog"); }
    # The timing test reads the residual folds even for a same-config pair: a residency column
    # (sl, misses) moving early would otherwise "see" an event every value fold missed.
    residual "$a" > "$a.r"; residual "$b" > "$b.r"
    out=$("$(dirname "$0")/divergence-columns.sh" "$a.r" "$b.r") ||
        { echo "RED   $2: divergence-columns.sh refused the residual pair"; reds+=("$2:divlog"); return; }
    [ "$3" = full ] || echo "$out"
    d=$(first_diff "$SCRATCH/$1.ids" "$SCRATCH/$2.ids")
    [ "$d" != none ] || return 0
    n=$(grep -o 'PREFILL: [0-9]*' "$SCRATCH/$1.log" | grep -o '[0-9]*$' | head -1)
    [ -n "$n" ] || { echo "RED   $1: no PREFILL line, so no pass can be named"; reds+=("$1:setup"); return; }
    # Id d comes from the pass at position n + d - 1 (n prompt tokens): a fold that saw the event
    # differs there or earlier. A first difference at n + d is only the differing id fed back.
    pos=$(grep -o 'FIRST DIVERGENCE at row [0-9]*: *pos=[0-9]*' <<<"$out" | grep -o '[0-9]*$')
    [ -n "$pos" ] && [ "$pos" -le $((n + d - 1)) ] && return
    echo "RED   $2: ids differ from $1's at $d, but no residual fold differs by the pass that" \
        "produced it (pos $((n + d - 1)); first at ${pos:-none}): the head/argmax, or a blind probe"
    reds+=("$2:divlog")
}
for name in a2 b1 b2 lo; do
    [[ " ${reds[*]} " == *" $name:setup "* ]] || judge_ids a1 "$name" || reds+=("$name")
done
# Same-config pairs diff whole rows; cross-pool pairs only the residual folds.
if [ -n "${DET_DIVLOG:-}" ]; then
    divcheck a1 a2 full; divcheck a1 b1 residual; divcheck b1 b2 full; divcheck a1 lo residual
fi
finish_gate "every arm decodes a1's ids" "${reds[@]}"
