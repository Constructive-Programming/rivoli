#!/usr/bin/env bash
# `--mtp` on Qwen4-35B-A3B decodes the ids of a run without it: tests/mtp-lossless-lib.sh with this
# member's artifact. 100 GiB pins every expert, 20 streams them.
#
#   tests/qwen4-moe-mtp-lossless.sh [--expect-red[=PROMPT]]
set -uo pipefail

source "$(dirname "$0")/mtp-lossless-lib.sh"
mtp_lossless qwen4-moe-mtp-lossless /var/db/rivoli/qwen4-35b-a3b-fp8-art \
    drafter/resident.safetensors 20 "$@"
