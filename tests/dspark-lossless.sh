#!/usr/bin/env bash
# DSpark is LOSSLESS or it is wrong: `--dspark` decode must emit exactly the target's own greedy
# ids. `decode.rs` documented the property and nothing checked it; it was false at 3236f82, found
# 2026-12-09 by a `--dspark-min-conf` sweep — every DSpark arm left greedy at 256 tokens (code
# prompt, default 0.85: first differing id at 132; 0.99 at 173; 0.7 at 107), while greedy
# reproduced itself on both prompts and each DSpark arm reproduced itself. The 64-token benches
# every earlier DSpark number came from never reached the first divergence.
# Cause and fix (same day): rejected verify rows past position `window` evicted live target ring
# slots that the rollback never restored — `V41Engine::stash_ring`, gate-red-proofs.md §26.
#
#   tests/dspark-lossless.sh [--expect-red[=PROMPT]] [min-conf ...]
#
# Per prompt (a prose continuation and a code prompt): one greedy arm, then one `--dspark` arm per
# min-conf (default: 0.85, the shipped default, and 0.7, which speculates more). Each DSpark arm's
# ids are compared to that prompt's greedy ids; the first differing position is printed.
# `--expect-red` inverts the verdict so a red proof is judged by this script's own comparison;
# `=PROMPT` additionally requires that prompt to be among the red ones.
#
# Never builds (parity-glm.sh's rule): build a release binary first, outside the lock —
#   CARGO_TARGET_DIR=/var/cache/rivoli/target/<checkout> cargo build --release -p rivoli
# env: DSPARK_BIN (default $CARGO_TARGET_DIR/release/rivoli), RIVOLI_V41_ART, RIVOLI_DSPARK_ART,
#      DSPARK_TOKENS (default 256), DSPARK_MAXMEM (default 108).
# exit: 0 green · 1 red · 2 refused at setup · 3 an arm DISCARDED on contention (run_arm's)
set -uo pipefail

EXPECT_RED="" EXPECT_PROMPT=""
case "${1:-}" in
    --expect-red=*) EXPECT_RED=1 EXPECT_PROMPT=${1#--expect-red=}; shift ;;
    --expect-red) EXPECT_RED=1; shift ;;
esac
CONFS=("$@")
[ ${#CONFS[@]} -gt 0 ] || CONFS=(0.85 0.7)

BIN=${DSPARK_BIN:-${CARGO_TARGET_DIR:-}/release/rivoli}
# The cold copy: hot NVMe has no room for the snapshot's 425 GB (2026-12-18).
ART=${RIVOLI_V41_ART:-/swarm/storage/ai/rivoli/deepseek-v4.1-flash-1214}
# The drafter is the snapshot's own `mtp.*` layers.
DRAFT=${RIVOLI_DSPARK_ART:-$ART}
TOKENS=${DSPARK_TOKENS:-256}
MAXMEM=${DSPARK_MAXMEM:-108}
LOCK=/var/run/sys-gpu.lock
source "$(dirname "$0")/scratch.sh"  # never /tmp: tests/scratch.sh
SCRATCH=$(scratch_dir dspark-lossless)
source "$(dirname "$0")/gpu-witness.sh"  # LOCK + SCRATCH are its contract

[ -x "$BIN" ] || { echo "FAIL: no release binary at $BIN (build first, outside the lock)" >&2; exit 2; }
[ -e "$LOCK" ] || { echo "FAIL: GPU lock file missing: $LOCK" >&2; exit 2; }
for d in "$ART" "$DRAFT"; do
    [ -f "$d/model.safetensors.index.json" ] || { echo "FAIL: no snapshot index at $d" >&2; exit 2; }
done

# Prose replaced the binary's default prompt 2026-12-09: once V4.1 bench honoured EOS (6db369b,
# tokenizer_config's `eos_token`), "The sky is blue because" ended after 5 ids and the arm
# refused at setup. A document continuation does not reach a natural stop inside 256 tokens.
PROSE='Chapter One. The history of the lighthouse keepers of the northern coast is long, and most of it was never written down. What follows is'
CODE='Write a complete Rust implementation of a lock-free ring buffer with detailed comments explaining memory ordering: #![feature(no_std)] // ... Provide the full implementation.'

arm() { # $1 = name, rest = extra args; leaves $SCRATCH/$1.ids (ids only, no header)
    local name=$1; shift
    run_arm "$name" "$SCRATCH/$name.out" "$SCRATCH/$name.log" "$BIN" "$ART" \
        --bench "$TOKENS" --max-mem "$MAXMEM" --ctx 2048 --dump-ids "$SCRATCH/$name.raw" "$@"
    local rc=$?
    [ $rc -eq 0 ] || { echo "arm $name exited $rc (log: $SCRATCH/$name.log)" >&2; exit $(( rc == 3 ? 3 : 2 )); }
    grep -v '^#' "$SCRATCH/$name.raw" > "$SCRATCH/$name.ids"
}

first_diff() { # $1 $2 = id files → first differing 0-based position, or "none"
    paste -d' ' "$1" "$2" | awk '$1 != $2 { print NR - 1; found = 1; exit } END { if (!found) print "none" }'
}

reds=() checked=0
for prompt in prose code; do
    pargs=(--prompt "$PROSE")
    [ "$prompt" = code ] && pargs=(--prompt "$CODE")
    arm "greedy-$prompt" "${pargs[@]}"
    n=$(wc -l < "$SCRATCH/greedy-$prompt.ids")
    [ "$n" -ge "$TOKENS" ] || { echo "FAIL: greedy-$prompt emitted $n ids, want >= $TOKENS" >&2; exit 2; }
    for c in "${CONFS[@]}"; do
        name="dspark-$prompt-$c"
        arm "$name" "${pargs[@]}" --dspark "$DRAFT" --dspark-min-conf "$c"
        [ "$(wc -l < "$SCRATCH/$name.ids")" -eq "$n" ] || { echo "RED $name: id count differs from greedy"; reds+=("$prompt"); continue; }
        d=$(first_diff "$SCRATCH/greedy-$prompt.ids" "$SCRATCH/$name.ids")
        checked=$((checked + n))
        if [ "$d" = none ]; then
            echo "GREEN $name: $n ids identical to greedy"
        else
            echo "RED   $name: first differing id at position $d of $n"
            reds+=("$prompt")
        fi
    done
done

[ "$checked" -gt 0 ] || { echo "VACUOUS: no ids compared" >&2; exit 1; }
echo "compared $checked ids; scratch $SCRATCH"
if [ -n "$EXPECT_RED" ]; then
    [ ${#reds[@]} -gt 0 ] || { echo "EXPECT-RED FAILED: every arm green"; exit 1; }
    if [ -n "$EXPECT_PROMPT" ] && [[ " ${reds[*]} " != *" $EXPECT_PROMPT "* ]]; then
        echo "EXPECT-RED FAILED: prompt $EXPECT_PROMPT not among the red"; exit 1
    fi
    echo "EXPECT-RED OK: reddened as required"; exit 0
fi
[ ${#reds[@]} -eq 0 ] || exit 1
echo "GREEN: DSpark is lossless on every arm"
