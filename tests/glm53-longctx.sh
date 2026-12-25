#!/usr/bin/env bash
# The long-context gate for GLM-5.3-Flash: tests/qwen-longctx.sh with this member's snapshot and,
# by default, a 32k window, the needle more than 16k tokens before the question. The cells, flags
# and exit codes are that script's.
#
#   tests/glm53-longctx.sh [--expect-red[=FRAGMENT]] [--red-proof-truncate-block] \
#       [snapshot-dir [max-mem-GiB]]
#
# LONGCTX_CTX=1048576 runs the 1M window. The 4096-token budget is room for the thought: the bench
# frames at the template's default effort, its highest. A haystack sentence is 19.7 of this
# tokenizer's tokens at 32k (25,885 of 1,316, 2026-12-25), so 20 sizes the prompt and 19 is its floor.
set -euo pipefail

source "$(dirname "$0")/smoke-lib.sh"
longctx_member glm53-longctx /var/db/rivoli/glm-5.3-flash 4096 20 "$@"
