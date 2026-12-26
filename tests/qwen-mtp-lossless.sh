#!/usr/bin/env bash
# `--mtp` on Qwen3.8-Flash-Next decodes the ids of a run without it: tests/mtp-lossless-lib.sh with
# this member's artifact. Both budgets stream experts, 40 GiB most of them.
#
#   tests/qwen-mtp-lossless.sh [--expect-red[=PROMPT]]
set -uo pipefail

source "$(dirname "$0")/mtp-lossless-lib.sh"
mtp_lossless qwen-mtp-lossless /var/db/rivoli/qwen38-flash-next-rivoli \
    drafter/resident.safetensors 40 "$@"
