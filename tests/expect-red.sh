# shellcheck shell=bash
# The `--expect-red[=FRAGMENT]` convention every gate script shares: parse it, and judge a run
# under it. Sourced, never executed. Under it a gate exits 0 only when it went red — and, given a
# FRAGMENT, only when that member is among the reds — so a red proof is judged by the gate's own
# code; a gate whose every cell stays green under a plant has proven nothing.

# `--expect-red[=FRAGMENT]` as $1: sets EXPECT_RED/EXPECT_FRAG and succeeds when it consumed the
# argument, so a gate with flags of its own can loop over it.
# shellcheck disable=SC2034  # EXPECT_RED/EXPECT_FRAG are read by the sourcing gate
EXPECT_RED="" EXPECT_FRAG=""
expect_red_arg() { # $1 = the argument to read
    case "${1:-}" in
        --expect-red=*) EXPECT_RED=1 EXPECT_FRAG=${1#--expect-red=} ;;
        --expect-red) EXPECT_RED=1 ;;
        *) return 1 ;;
    esac
}

judge_expect_red() { # $1 = the member that must be red ('' = any), rest = the red names; exits
    local want=$1; shift
    [ $# -gt 0 ] || { echo "EXPECT-RED FAILED: every arm green"; exit 1; }
    if [ -n "$want" ] && [[ " $* " != *" $want "* ]]; then
        echo "EXPECT-RED FAILED: $want not among the red"; exit 1
    fi
    echo "EXPECT-RED OK: reddened as required"; exit 0
}
