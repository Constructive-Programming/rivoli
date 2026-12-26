# shellcheck shell=bash
# The `--mtp` gates' shared body: drafting with a checkpoint's own extra layer is LOSSLESS or it is
# wrong, so every `--mtp` arm must emit exactly the ids of the plain run. Sourced, never executed;
# the gate then calls
#
#   mtp_lossless <stem> <default artifact> <index file> <streaming budget, GiB> [--expect-red[=PROMPT]]
#
# Five prompts, one plain arm each at 100 GiB, then one `--mtp` arm there and one at the streaming
# budget, where the drafts' experts and the text's compete for the same slots. The `long` prompt is
# past the indexer's 2,048-token budget: there attention reads selected blocks, and a wrong draft
# has to leave the open block and the selection as it found them. `cross` passes the budget while it
# decodes.
#
# Never builds (parity-glm.sh's rule). env: MTP_BIN (default $CARGO_TARGET_DIR/release/rivoli),
# MTP_ART, MTP_TOKENS (default 256).
# exit: 0 green · 1 red · 2 refused at setup · 3 an arm DISCARDED on contention (run_arm's)
mtp_lossless() {
    local stem=$1 index=$3 streaming=$4 here prompt name line
    here=$(dirname "${BASH_SOURCE[0]}")
    export MTP_ART=${MTP_ART:-$2}
    # shellcheck source=tests/v41-arms.sh
    source "$here/v41-arms.sh" "$stem" MTP 256 "$index"
    expect_red_arg "${5:-}"

    local -A prompts=(
        [prose]=$PROSE
        [code]=$CODE
        [zh]='请用中文写一篇短文，介绍长江的地理、历史和它对中国经济的重要性。'
        [long]=$(cat "$here/ppl-corpus-5000.txt")
    )
    prompts[cross]=${prompts[long]:0:9300}  # about 1,900 tokens

    local reds=()
    checked=0
    for prompt in prose code zh long cross; do
        CTX=2048
        case $prompt in long | cross) CTX=8192 ;; esac
        MAXMEM=100
        arm "plain-$prompt" --prompt "${prompts[$prompt]}"
        # Qwen3.8's prose reply ends by itself after 75 ids: the drafted one has to end there too.
        [ "$prompt" = prose ] && [ "$(n_ids plain-prose)" -ge 64 ] || require_full "plain-$prompt"
        for MAXMEM in 100 "$streaming"; do
            name=mtp-$prompt-$MAXMEM
            arm "$name" --prompt "${prompts[$prompt]}" --mtp
            # A run that never drafted has the plain ids and proves nothing, a red proof included.
            line=$(grep -o 'SPECULATIVE (MTP): .* [1-9][0-9]* of .*' "$SCRATCH/$name.log") ||
                { echo "FAIL: $name accepted no draft" >&2; exit 2; }
            echo "      $name: $line"
            judge_ids "plain-$prompt" "$name" || reds+=("$prompt")
        done
    done

    finish_gate "--mtp decodes the plain ids on every arm" "${reds[@]}"
}
