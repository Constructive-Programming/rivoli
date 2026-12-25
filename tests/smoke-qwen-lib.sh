#!/usr/bin/env bash
# The cells the Qwen family's two smoke gates share, over tests/smoke-lib.sh's contract. Sourced
# after it, never executed.

# The refusals both members' legality row gives before any weight is placed.
qwen_refusal_cells() { # $1 = the --trace message fragment
    refuse trace "$1" --trace "$SCRATCH/trace.bin" --bench 1
    refuse_clap_exclusivity
    refuse bench-zero "not in 1.." --bench 0
}

# A dense-regime comparison is vacuous: `QWEN_ATTN_IS_GDN_PLUS_QSA` says the QSA layers are
# "provably dense while the causal prefix fits the indexer's block budget" (2051 tokens on both
# members: budget 2048, compress ratio 4), so a 17-token prompt emits identical ids whether or
# not the flag ever reaches the indexer. Above 2051 the trained-in lightning indexer selects its
# top-512 blocks — the path `--attn` would have to move — so this cell frames a deterministic
# prompt whose MEASURED prefill (the seam log's own count, never a predicted one) is > 2051, runs
# it twice, and requires all 8 ids to match.
#
# Both halves of the warning are required in the dsa arm because `requested_flags`
# (`crates/cli/src/args.rs`) judges `--mode`/`--attn` on their RESOLVED values, defaults
# included: the DEFAULT arm warns too. So the literal `--attn dsa` is what proves the typed
# value reached the table, and `toggles nothing` is the table's own wording.
attn_sparse_ab_cell() { # $1 = the fragment of the table's own --attn warning
    local frag=$1 AB_SENTENCES=120  # ~23 BPE tokens/sentence -> ~2760 > 2051, and ~2760 + 8 < --ctx 4096
    local prompt="$SCRATCH/attn-sparse-prompt.txt"
    local N_DENSE N_DSA GOT_DENSE GOT_DSA
    write_numbered_prompt "$prompt" "$AB_SENTENCES"

    cell "attn sparse A/B: default vs --attn dsa above 2051 tokens"
    decode attn-dense --max-mem "$MEM" --ctx 4096 \
        --prompt-file "$prompt" --bench 8 --dump-ids "$SCRATCH/attn-dense.ids" ||
        red attn-ab "default decode failed rc=$? — see attn-dense.err"
    decode attn-dsa --attn dsa --max-mem "$MEM" --ctx 4096 \
        --prompt-file "$prompt" --bench 8 --dump-ids "$SCRATCH/attn-dsa.ids" ||
        red attn-ab "--attn dsa decode failed rc=$? — see attn-dsa.err"

    N_DENSE=$(prefill_tokens "$SCRATCH/attn-dense.err")
    N_DSA=$(prefill_tokens "$SCRATCH/attn-dsa.err")
    [ -n "$N_DENSE" ] ||
        red attn-ab "default arm logged no 'PREFILL (<label>): N tokens' line — a sparse-path claim cannot rest on a run whose prefill length is unrecorded"
    [ -n "$N_DSA" ] ||
        red attn-ab "--attn dsa arm logged no 'PREFILL (<label>): N tokens' line — a sparse-path claim cannot rest on a run whose prefill length is unrecorded"
    [ "$N_DENSE" -gt 2051 ] ||
        red attn-ab "default prefill was $N_DENSE tokens (<= 2051), where the QSA indexer is dense by construction — this would compare two dense runs; raise AB_SENTENCES"
    [ "$N_DSA" -gt 2051 ] ||
        red attn-ab "--attn dsa prefill was $N_DSA tokens (<= 2051), where the QSA indexer is dense by construction — this would compare two dense runs; raise AB_SENTENCES"

    grep -qF -- "--attn dsa" "$SCRATCH/attn-dsa.err" ||
        red attn-ab "--attn dsa proceeded without the table's warning naming '--attn dsa' — see attn-dsa.err"
    grep -qF -- "$frag" "$SCRATCH/attn-dsa.err" ||
        red attn-ab "--attn dsa proceeded without '$frag' — see attn-dsa.err"
    if grep -qF -- "--attn dsa" "$SCRATCH/attn-dense.err"; then
        red attn-ab "the DEFAULT arm's stderr names '--attn dsa' — the flag was not the only difference between the arms"
    fi

    GOT_DENSE=$(ids_of "$SCRATCH/attn-dense.ids")
    GOT_DSA=$(ids_of "$SCRATCH/attn-dsa.ids")
    [ "$(printf '%s' "$GOT_DENSE" | wc -w)" -eq 8 ] ||
        red attn-ab "default arm expected 8 generated ids, got [$GOT_DENSE]"
    [ "$(printf '%s' "$GOT_DSA" | wc -w)" -eq 8 ] ||
        red attn-ab "--attn dsa arm expected 8 generated ids, got [$GOT_DSA]"
    [ "$GOT_DSA" = "$GOT_DENSE" ] ||
        red attn-ab "--attn dsa moved decoded ids above 2051 tokens: [$GOT_DSA] != default [$GOT_DENSE]"
    ok "--attn dsa inert above 2051 tokens (prefill $N_DENSE/$N_DSA, 8/8 ids identical)"
}
