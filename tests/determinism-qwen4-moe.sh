#!/usr/bin/env bash
# The determinism gate for Qwen4-35B-A3B: tests/determinism-glm.sh with this member's artifact,
# flags and labels. The comparator, length floor, witness and exit codes are that script's.
#
#   green:      tests/determinism-qwen4-moe.sh [artifact-dir] [ngen] [max-mem-GiB]
#   red-proof:  tests/determinism-qwen4-moe.sh --self-test   (deviceless)
#
# The default budget of 100 GiB pins every expert; run it again at 20 to stream them.
# The length floor is the GLM one, taken unchanged: this member has no measured rate of its own.
set -euo pipefail

export DETERMINISM_GATE=determinism-qwen4-moe
export DETERMINISM_ARM_FLAGS='--ctx 4096'
body=$(dirname "$0")/determinism-glm.sh
[ "${1:-}" != --self-test ] || exec "$body" --self-test
exec "$body" "${1:-/var/db/rivoli/qwen4-35b-a3b-fp8-art}" "${2:-512}" "${3:-100}"
