# shellcheck shell=bash
# The id-identity gates' shared half, V4.1's by default (every tests/*.sh that sources it): the setup, knobs and
# refusals, one greedy bench arm under the GPU lock, and the id comparison arms are judged by.
# Sourced, never executed, before the gate reads its own arguments:
#
#   source "$(dirname "$0")/v41-arms.sh" <stem> <ENV_PREFIX> <default tokens> [index file]
#
# Reads <ENV_PREFIX>_BIN (default $CARGO_TARGET_DIR/release/rivoli), <ENV_PREFIX>_TOKENS,
# <ENV_PREFIX>_MAXMEM (default 108) and <ENV_PREFIX>_ART (default the V4.1 snapshot) into BIN,
# TOKENS, MAXMEM and ART; sets CTX, LOCK and SCRATCH; sources gpu-witness.sh (run_arm) and expect-red.sh (expect_red_arg, EXPECT_RED).
# shellcheck source=tests/expect-red.sh
source "$(dirname "${BASH_SOURCE[0]}")/expect-red.sh"
knob() { printf '%s' "${!1:-$2}"; }  # $1 = variable name, $2 = default
# shellcheck source=tests/v41-snapshot.sh
source "$(dirname "${BASH_SOURCE[0]}")/v41-snapshot.sh"
ART=$(knob "$2_ART" "$V41_SNAPSHOT")
CTX=2048
LOCK=/var/run/sys-gpu.lock
source "$(dirname "${BASH_SOURCE[0]}")/scratch.sh"  # never /tmp: tests/scratch.sh
SCRATCH=$(scratch_dir "$1")
BIN=$(knob "$2_BIN" "${CARGO_TARGET_DIR:-}/release/rivoli")
TOKENS=$(knob "$2_TOKENS" "$3")
MAXMEM=$(knob "$2_MAXMEM" 108)
source "$(dirname "${BASH_SOURCE[0]}")/gpu-witness.sh"  # LOCK + SCRATCH are its contract

[ -x "$BIN" ] || { echo "FAIL: no release binary at $BIN (build first, outside the lock)" >&2; exit 2; }
[ -e "$LOCK" ] || { echo "FAIL: GPU lock file missing: $LOCK" >&2; exit 2; }
[ -f "$ART/${4:-model.safetensors.index.json}" ] || { echo "FAIL: no artifact index at $ART" >&2; exit 2; }

# Prose replaced the binary's default prompt 2026-12-09: once V4.1 bench honoured EOS (6db369b,
# tokenizer_config's `eos_token`), "The sky is blue because" ended after 5 ids and the arm
# refused at setup. A document continuation does not reach a natural stop inside 256 tokens.
# shellcheck disable=SC2034  # read by the sourcing gate
PROSE='Chapter One. The history of the lighthouse keepers of the northern coast is long, and most of it was never written down. What follows is'
# shellcheck disable=SC2034
CODE='Write a complete Rust implementation of a lock-free ring buffer with detailed comments explaining memory ordering: #![feature(no_std)] // ... Provide the full implementation.'

arm() { # $1 = name, rest = extra args; leaves $SCRATCH/$1.ids (ids only, no header)
    local name=$1; shift
    run_arm "$name" "$SCRATCH/$name.out" "$SCRATCH/$name.log" "$BIN" "$ART" \
        --bench "$TOKENS" --max-mem "$MAXMEM" --ctx "$CTX" --dump-ids "$SCRATCH/$name.raw" "$@"
    local rc=$?
    [ $rc -eq 0 ] || { echo "arm $name exited $rc (log: $SCRATCH/$name.log)" >&2; exit $(( rc == 3 ? 3 : 2 )); }
    grep -v '^#' "$SCRATCH/$name.raw" > "$SCRATCH/$name.ids"
}

n_ids() { wc -l < "$SCRATCH/$1.ids"; } # $1 = arm

short_of() { # $1 = arm; prints why it emitted fewer than TOKENS ids, nothing when it did not
    local n
    n=$(n_ids "$1")
    [ "$n" -ge "$TOKENS" ] || echo "$1 emitted $n ids, want >= $TOKENS"
}

require_full() { # $1 = arm; refuses setup (exit 2) when it emitted fewer than TOKENS ids
    local m
    m=$(short_of "$1")
    [ -z "$m" ] || { echo "FAIL: $m" >&2; exit 2; }
}

first_diff() { # $1 $2 = id files → first differing 0-based position, or "none"
    paste -d' ' "$1" "$2" | awk '$1 != $2 { print NR - 1; found = 1; exit } END { if (!found) print "none" }'
}


# `first_diff` reads a missing id as a difference, so a stream that is a prefix of the other
# reports the shorter length: only then is the count the finding, and a real divergence earlier in
# a stream that also stopped early keeps its position.
prefix_only() { # $1 $2 = two id counts, $3 = their first_diff; true when it is only the shorter's end
    [ "$1" -ne "$2" ] && [ "$3" = $(($1 < $2 ? $1 : $2)) ]
}

judge_ids() { # $1 = reference arm, $2 = arm; adds to `checked`, fails when the ids differ
    local n m d
    n=$(n_ids "$2") m=$(n_ids "$1")
    d=$(first_diff "$SCRATCH/$1.ids" "$SCRATCH/$2.ids")
    ! prefix_only "$n" "$m" "$d" || d="the count ($n ids against $m)"
    checked=$((checked + n))
    if [ "$d" = none ]; then
        echo "GREEN $2: $n ids identical to $1"
        return 0
    fi
    echo "RED   $2: ids differ from $1 at $d"
    return 1
}

finish_gate() { # $1 = the green verdict, rest = the red names; exits
    local green=$1; shift
    # VACUOUS only when nothing was compared AND nothing went red: an arm refused before its
    # comparison is a red, not an empty run.
    [ "$checked" -gt 0 ] || [ $# -gt 0 ] || { echo "VACUOUS: no ids compared" >&2; exit 1; }
    echo "compared $checked ids; scratch $SCRATCH"
    [ -z "$EXPECT_RED" ] || judge_expect_red "$EXPECT_FRAG" "$@"
    [ $# -eq 0 ] || exit 1
    echo "GREEN: $green"
    exit 0
}
