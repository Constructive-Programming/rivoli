#!/usr/bin/env bash
# The long-context gate for Qwen4-35B-A3B: tests/qwen-longctx.sh with this member's artifact and,
# by default, a 32k window. The cells, flags and exit codes are that script's.
#
#   tests/qwen4-moe-longctx.sh [--expect-red[=FRAGMENT]] [--red-proof-truncate-block] \
#       [artifact-dir [max-mem-GiB]]
#
# LONGCTX_CTX=<tokens, up to 1048576> runs a larger window.
set -euo pipefail

source "$(dirname "$0")/smoke-lib.sh"
longctx_member qwen4-moe-longctx /var/db/rivoli/qwen4-35b-a3b-fp8-art 1024 23 "$@"
