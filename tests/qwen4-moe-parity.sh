#!/usr/bin/env bash
# The parity gate for Qwen4-35B-A3B: tests/qwen-parity.sh with this member's row, 40 windows and 8
# greedy prompts. The predicates, environment and exit codes are that script's.
#
#   tests/qwen4-moe-parity.sh [--expect-red[=FRAGMENT]] [artifact-dir] [max-mem-GiB]
set -euo pipefail

source "$(dirname "$0")/smoke-lib.sh"
parity_member qwen4-moe /var/db/rivoli/qwen4-35b-a3b-fp8-art "$@"
