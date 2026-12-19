# shellcheck shell=bash
# The V4.1 id-identity gates' shared half (dspark-lossless.sh, d6-ab.sh): the setup and refusals,
# one greedy bench arm under the GPU lock, and the id comparison arms are judged by. Sourced,
# never executed, with the gate's scratch stem as its argument:
#
#   BIN=... TOKENS=... MAXMEM=...; source "$(dirname "$0")/v41-arms.sh" <stem>
#
# Sets ART (the snapshot), LOCK and SCRATCH, and sources gpu-witness.sh (run_arm).
# shellcheck source=tests/v41-snapshot.sh
source "$(dirname "${BASH_SOURCE[0]}")/v41-snapshot.sh"
ART=$V41_SNAPSHOT
LOCK=/var/run/sys-gpu.lock
source "$(dirname "${BASH_SOURCE[0]}")/scratch.sh"  # never /tmp: tests/scratch.sh
SCRATCH=$(scratch_dir "$1")
source "$(dirname "${BASH_SOURCE[0]}")/gpu-witness.sh"  # LOCK + SCRATCH are its contract

[ -x "$BIN" ] || { echo "FAIL: no release binary at $BIN (build first, outside the lock)" >&2; exit 2; }
[ -e "$LOCK" ] || { echo "FAIL: GPU lock file missing: $LOCK" >&2; exit 2; }
[ -f "$ART/model.safetensors.index.json" ] || { echo "FAIL: no snapshot index at $ART" >&2; exit 2; }

# Prose replaced the binary's default prompt 2026-12-09: once V4.1 bench honoured EOS (6db369b,
# tokenizer_config's `eos_token`), "The sky is blue because" ended after 5 ids and the arm
# refused at setup. A document continuation does not reach a natural stop inside 256 tokens.
# shellcheck disable=SC2034  # read by the sourcing gate
PROSE='Chapter One. The history of the lighthouse keepers of the northern coast is long, and most of it was never written down. What follows is'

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

judge_expect_red() { # $1 = the member that must be red ('' = any), rest = the red names; exits
    local want=$1; shift
    [ $# -gt 0 ] || { echo "EXPECT-RED FAILED: every arm green"; exit 1; }
    if [ -n "$want" ] && [[ " $* " != *" $want "* ]]; then
        echo "EXPECT-RED FAILED: $want not among the red"; exit 1
    fi
    echo "EXPECT-RED OK: reddened as required"; exit 0
}
