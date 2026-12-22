#!/usr/bin/env bash
# The long-context gate for Qwen4-35B-A3B: tests/qwen-longctx.sh with this member's artifact and,
# by default, a 32k window. The cells, flags and exit codes are that script's.
#
#   tests/qwen4-moe-longctx.sh [--expect-red[=FRAGMENT]] [--red-proof-truncate-block] \
#       [artifact-dir [max-mem-GiB]]
#
# LONGCTX_CTX=<tokens, up to 1048576> runs a larger window.
set -euo pipefail

export LONGCTX_NAME=qwen4-moe-longctx
export LONGCTX_CTX=${LONGCTX_CTX:-32768}
# The bench asks this member to think, so the answer comes late, after `</think>`.
export LONGCTX_THINKS=1
export LONGCTX_NGEN=${LONGCTX_NGEN:-1024}
export LONGCTX_SENTENCES=${LONGCTX_SENTENCES:-$(((LONGCTX_CTX - LONGCTX_NGEN - 1024) / 23))}
export LONGCTX_MIN_PREFILL=${LONGCTX_MIN_PREFILL:-$((LONGCTX_SENTENCES * 22))}
export LONGCTX_ARTIFACT=${LONGCTX_ARTIFACT:-/var/db/rivoli/qwen4-35b-a3b-fp8-art}
exec "$(dirname "$0")/qwen-longctx.sh" "$@"
