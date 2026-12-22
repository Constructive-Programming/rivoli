#!/usr/bin/env bash
# The parity gate for Qwen4-35B-A3B: tests/qwen-parity.sh with this member's row, 40 windows and 8
# greedy prompts. The predicates, environment and exit codes are that script's.
#
#   tests/qwen4-moe-parity.sh [--expect-red[=FRAGMENT]] [artifact-dir] [max-mem-GiB]
set -euo pipefail

export QWEN_PARITY_MEMBER=qwen4-moe
flag=()
case ${1:-} in --expect-red*) flag=("$1"); shift ;; esac
exec "$(dirname "$0")/qwen-parity.sh" "${flag[@]}" "${1:-/var/db/rivoli/qwen4-35b-a3b-fp8-art}" "${2:-100}"
