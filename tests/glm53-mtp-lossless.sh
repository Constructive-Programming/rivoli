#!/usr/bin/env bash
# `--mtp` on GLM-5.3-Flash decodes the ids of a run without it: tests/mtp-lossless-lib.sh with this
# member's snapshot. Both budgets stream experts, 40 GiB most of them.
#
#   tests/glm53-mtp-lossless.sh [--expect-red[=PROMPT]]
set -uo pipefail

source "$(dirname "$0")/mtp-lossless-lib.sh"
mtp_lossless glm53-mtp-lossless /var/db/rivoli/glm-5.3-flash model.safetensors.index.json 40 "$@"
