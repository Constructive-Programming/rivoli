#!/usr/bin/env bash
# The parity gate for GLM-5.3-Flash: tests/qwen-parity.sh with this member's row, 40 windows and 8
# prompts whose reference was forced on the engine's reply. The predicates, environment and exit codes
# are that script's.
#
#   tests/glm53-parity.sh [--expect-red[=FRAGMENT]] [snapshot-dir] [max-mem-GiB]
#
# EXPERT_COPY=/var/db/rivoli/glm-5.3-flash-packed runs every arm from the packed copy.
set -euo pipefail

source "$(dirname "$0")/smoke-lib.sh"
parity_member glm53-flash /var/db/rivoli/glm-5.3-flash "$@"
