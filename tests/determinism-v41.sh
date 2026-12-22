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
#   lo   a1 at --max-mem 80, a smaller pool: P4 across budgets (partition 3948 against a1's 4176
#        at 84, measured 2026-12-22, window 13)
#
# Every FLAG is appended to every arm (e.g. `--copy-via-cpu`, the fetch-path fix candidate of
# `docs/investigations/glm-nondeterminism-closeout.md` §6). GATED (exit 1): every arm's ids
# identical to a1's, first differing position printed; an arm that never took its path (no
# applied line for its source or its FLAG, or lo on a1's pool) is a SETUP red, named
# `<arm>:setup` so `--expect-red=ARM` is met only by an id comparison. a1 short of DET_TOKENS (an
# early EOS) refuses at setup — under DET_DIVLOG only after every arm ran and its logs were read.
# `--expect-red` inverts the verdict so a planted defect is judged by this script's own code.
# `D6_TOKENS=512 tests/d6-ab.sh` compares a1/a2/b too, with no budget arm and a COPY_DIR.
#
# Never builds (parity-glm.sh's rule): build a release binary first, outside the lock.
# env: DET_BIN (REQUIRED: the login CARGO_TARGET_DIR names a shared dir, so its default could be a
#      sibling's binary), RIVOLI_V41_ART, DET_TOKENS (512), DET_MAXMEM (84,
#      production's budget; 108 left under 2 GiB MemAvailable on rh-anine and two windows were
#      stopped by the memory guard, 2026-12-22),
#      DET_DIVLOG (unset; `light` or a `--divergence-folds` list (`ex` adds per-expert slot hashes and
#      the excheck reader): a `corruption-probe` binary
#      writes every arm's `--divergence-log`; a2 and lo are diffed against a1, b1 against a1 and b2
#      against b1, cross-pool pairs on the residual folds only. A pair whose ids differ while no
#      fold differs by the pass that produced the first differing id is RED `<arm>:divlog`. An
#      env var because this is a script, not a cargo run; every arm's log records its flags.)
# exit: 0 green · 1 red · 2 refused at setup · 3 an arm DISCARDED on contention (run_arm's)
set -uo pipefail

[ -n "${DET_BIN:-}" ] || { echo "FAIL: set DET_BIN to the release binary under test" >&2; exit 2; }
# shellcheck source=tests/v41-arms.sh
: "${DET_MAXMEM:=84}"  # production's budget; v41-arms.sh's default (108) is this gate's old one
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
# A short a1 (an early EOS) refuses the ids gate either way. Under DET_DIVLOG the arms still run:
# divergence-columns.sh compares the common prefix of two logs, and the event is the finding.
short=
if [ -n "${DET_DIVLOG:-}" ]; then
    short=$(short_of a1)
    [ -z "$short" ] || echo "NOTE  $short: the ids gate will refuse; logs compare on their common prefix"
else
    require_full a1
fi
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
# `ex` (a `.ex` beside each log): an expert's bytes are a constant of the model, so every use of a
# (layer, expert) in every arm must fold to one hash. A reader: it prints each arm's use count,
# each key with more than one hash (the arm and pos where each first appeared) and every CHANGE
# line, whose fields say which case it was (crates/engine/src/probe/experts.rs). Every decode pass
# (ids - 1 of them; id 0 is prefill's) folds top_k experts on each MoE layer (a `.div` row with a
# `pk`), so an arm with no `.ex`, or fewer uses than passes x MoE layers, is RED `<arm>:ex`: an
# empty reader reads exactly like a clean one. Loose by top_k on purpose: it catches an arm that
# folds only some layers, not one that folds fewer experts. So is a refused header.
# awk: map each header name to its field, the header's fields counted from `first`.
COLS='function cols(first) { split("", c); for (i = first; i <= NF; i++) c[$i] = i - first + 1 }'
excheck() {
    local f=() a n moe want
    for a in a1 a2 b1 b2 lo; do
        n=$(grep -cv '^#' "$SCRATCH/$a.div.ex" 2>/dev/null)
        moe=$(awk "$COLS"' /^# rivoli-divergence v5 / { cols(4); next } /^#/ { next }
            $c["pk"] != "-" { L[$c["layer"]] = 1 } END { print length(L) }' "$SCRATCH/$a.div" 2>/dev/null)
        want=$(( ($(n_ids "$a") - 1) * ${moe:-0} ))
        echo "EX    $a: ${n:-no .ex} uses; floor $want (passes x $moe MoE layers)"
        [ "${n:-0}" -ge "$want" ] && [ "${n:-0}" -gt 0 ] ||
            { echo "RED   $a: ex armed but too little examined (VACUOUS)"; reds+=("$a:ex"); continue; }
        f+=("$SCRATCH/$a.div.ex")
    done
    [ ${#f[@]} -gt 0 ] || return 0
    grep -H '^# CHANGE' "${f[@]}"
    # Columns by NAME from each file's header, so a format change refuses instead of mis-keying.
    awk "$COLS"' FNR == 1 { if ($2 != "rivoli-divergence-ex") { print "EX    refused: " FILENAME " has no ex header"; refused = 1; nextfile }
                    cols(3)
                    if (!("pos" in c && "layer" in c && "expert" in c && "hash" in c && "use" in c)) {
                        print "EX    refused: " FILENAME " lacks a column excheck keys on"; refused = 1; nextfile } }
        /^#/ { next }
        { k = $c["layer"] " " $c["expert"]; h = $c["hash"]; arm = FILENAME; sub(/.*\//, "", arm); sub(/\.div\.ex$/, "", arm)
          if (!((k, h) in seen)) { seen[k, h] = arm "@" $c["pos"] " " $c["use"]; n[k]++; at[k] = at[k] " " h "=" seen[k, h] } }
        END { for (k in n) if (n[k] > 1) { printf "EX    layer expert %s: %d hashes:%s\n", k, n[k], at[k]; bad++ }
              printf "EX    %d (layer, expert) keys with more than one hash\n", bad + 0; exit refused * 3 }' "${f[@]}" ||
        reds+=(ex:format)
}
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
    # One stream a prefix of the other (an early EOS) has no event to time: judge_ids' rule.
    ! prefix_only "$(n_ids "$1")" "$(n_ids "$2")" "$d" || return 0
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
    [[ ",${DET_DIVLOG// /}," != *,ex,* ]] || excheck
fi
[ -z "$short" ] || { echo "FAIL: ids gate refused: $short" >&2; exit 2; }
finish_gate "every arm decodes a1's ids" "${reds[@]}"
