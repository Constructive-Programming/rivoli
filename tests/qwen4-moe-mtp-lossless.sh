#!/usr/bin/env bash
# `--mtp` on Qwen4-35B-A3B is LOSSLESS or it is wrong: drafting with the checkpoint's extra layer
# must emit exactly the ids of a run without it.
#
#   tests/qwen4-moe-mtp-lossless.sh [--expect-red[=PROMPT]]
#
# Five prompts, one plain arm each, then one `--mtp` arm per budget: 100 GiB pins every expert, 20
# streams them, so the drafts' experts and the text's compete for the same slots. The `long` prompt
# is past the indexer's 2,048-token budget: there attention reads selected blocks, and a wrong draft
# has to leave the open block and the selection as it found them. `cross` passes the budget while it
# decodes.
#
# Never builds (parity-glm.sh's rule). env: MTP_BIN (default $CARGO_TARGET_DIR/release/rivoli),
# MTP_ART, MTP_TOKENS (default 256).
# exit: 0 green · 1 red · 2 refused at setup · 3 an arm DISCARDED on contention (run_arm's)
set -uo pipefail

export MTP_ART=${MTP_ART:-/var/db/rivoli/qwen4-35b-a3b-fp8-art}
# shellcheck source=tests/v41-arms.sh
source "$(dirname "$0")/v41-arms.sh" qwen4-moe-mtp-lossless MTP 256 drafter/resident.safetensors
expect_red_arg "${1:-}"

declare -A PROMPTS=(
    [prose]=$PROSE
    [code]=$CODE
    [zh]='请用中文写一篇短文，介绍长江的地理、历史和它对中国经济的重要性。'
    [long]=$(cat "$(dirname "$0")/ppl-corpus-5000.txt")
)
PROMPTS[cross]=${PROMPTS[long]:0:9300}  # about 1,900 tokens

reds=() checked=0
for prompt in prose code zh long cross; do
    CTX=2048
    case $prompt in long | cross) CTX=8192 ;; esac
    MAXMEM=100
    arm "plain-$prompt" --prompt "${PROMPTS[$prompt]}"
    require_full "plain-$prompt"
    for MAXMEM in 100 20; do
        name=mtp-$prompt-$MAXMEM
        arm "$name" --prompt "${PROMPTS[$prompt]}" --mtp
        # A run that never drafted has the plain ids and proves nothing, a red proof included.
        grep -q 'SPECULATIVE (MTP): .* [1-9][0-9]* of ' "$SCRATCH/$name.log" ||
            { echo "FAIL: $name accepted no draft" >&2; exit 2; }
        judge_ids "plain-$prompt" "$name" || reds+=("$prompt")
    done
done

finish_gate "--mtp decodes the plain ids on every arm" "${reds[@]}"
