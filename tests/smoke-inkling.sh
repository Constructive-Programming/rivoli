#!/usr/bin/env bash
# S5 exit gate: Inkling 2 Mini (`inkling2_loop`) end to end, on the SAME contract shape as
# tests/smoke-glm.sh — the legality refusals fire with the table's own wording, the bench path
# decodes, and the server answers all three endpoints over a live decode.
#
#   tests/smoke-inkling.sh [--expect-red[=FRAGMENT]] <artifact-dir> [max-mem-GiB]
#
# Red-proofing a refusal fragment: tests/smoke-lib.sh's contract (4).
#
# **What is deliberately NOT here.** No per-flag matrix: Mini's row of the legality table has
# exactly one supported decode cell (dense attention), and the
# refusals below are the part that regresses silently — a flag that stops refusing is a scope cut
# nobody decided. Both members are covered by crates/core/src/legality/tests.rs; THIS script runs
# a Mini artifact only, so Small's row has no cell here until S6 gives it an arm.
#
# GPU cells run serially, dev profile (correctness, not timing). Cells, the contention witness
# and exit codes: tests/smoke-lib.sh's contract.
set -euo pipefail

source "$(dirname "$0")/smoke-lib.sh"
smoke_setup smoke-inkling 18174 "$@"

# PINNED_IDS — first-party Mini greedy decode ids on "Hi" with reasoning_effort="none", measured
# 2026-11-25 via transformers `Inkling2LoopForConditionalGeneration.from_pretrained` @ d8f10a82:
# [200001, 200008, 371, 150409, 150239, 150330, 196980, 4896] (8/8 matched by rivoli Mini).
# `SMOKE_PIN_IDS` overrides without editing the file.
PINNED_IDS=${SMOKE_PIN_IDS:-"200001 200008 371 150409"}

# --- refusal cells: the fragments quote core/src/legality/messages.rs's message consts (Mini's row)
# and clap's own "cannot be used with".
# Mini's attention is hybrid sliding/full with relative bias and sinks — not a row selection,
# so the three sparse values refuse while `dense` is what its full layers genuinely do.
refuse dsa "does not offer the choice" --attn dsa --bench 1
refuse streaming "does not offer the choice" --attn streaming --bench 1
refuse misa "does not offer the choice" --attn misa --bench 1
# The block partition is a fixed layer prefix: the policy is not a choice either.
refuse cache-policy "fixed LAYER PREFIX" --cache-policy lru --bench 1
# `--trace` is the ARTIFACT's fact (2026-12-01): a pool-less (bf16-routed) artifact is refused
# at open, before the device is touched; a pool-backed one (`f4_source`/`mxfp8_source` in its
# manifest) writes the v2 trace, checked in the GPU cells below. Every Mini artifact on rh-anine
# is pool-backed (2026-12-01), so the refusal cell is dormant there and SAYS so.
if grep -q '"f4_source"\|"mxfp8_source"' "$ARTIFACT/manifest.json"; then
    echo "  skipped: refuse trace — $ARTIFACT has an expert pool (see the trace cell below)"
else
    refuse trace "NO EXPERT POOL" --trace "$SCRATCH/trace.bin" --bench 1
fi
# The ONE cell that refuses even though the arm exists: the draft stack is excluded by name.
refuse mtp "DRAFT STACK IS NOT IN THE ARTIFACT" --mtp --bench 1
refuse_clap_exclusivity

# --- bench cell: the one supported cell, framed in Mini's own chat template ----------
cell "bench dense x bf16"
bench_hi4 --max-mem "$MEM" --ctx 512

# --- trace cell (2026-12-01): on a pool-backed artifact `--trace` writes one v2 line per layer
# visit, so the line count is a positive multiple of Mini's 48 visits (6 + 3 x 12 + 6). The
# count is printed, so a capture that wrote nothing cannot read as a pass.
if grep -q '"f4_source"\|"mxfp8_source"' "$ARTIFACT/manifest.json"; then
    cell "trace: one v2 line per layer visit"
    decode trace --max-mem "$MEM" --ctx 512 --prompt "Hi" --bench 2 \
        --trace "$SCRATCH/trace.v2" ||
        red trace "decode with --trace failed rc=$? — see trace.err"
    N=$(grep -vc '^#' "$SCRATCH/trace.v2" || true)
    [ "$N" -gt 0 ] && [ $((N % 48)) -eq 0 ] ||
        red trace "$N trace lines is not a positive multiple of 48 layer visits"
    ok "$N lines = $((N / 48)) positions x 48 visits"
fi

# --- fallback cell: --mode is a LOUD fallback, not a refusal, and the user must be told ---
# Mini's artifact stores its expert blocks DEQUANTIZED to bf16, so `--mode int4` names a format
# the run does not store. The run proceeds — and the warning on stderr is the whole contract: a
# silent degrade is how a benchmark ends up measuring something other than its command line.
cell "fallback-loudly: --mode int4"
decode int4 --max-mem "$MEM" --ctx 512 --mode int4 \
    --prompt "Hi" --bench 1 --dump-ids "$SCRATCH/int4.ids" ||
    red int4 "--mode int4 decode failed rc=$? — see int4.err"
grep -q "DEQUANTIZED" "$SCRATCH/int4.err" ||
    red int4 "--mode int4 produced no DEQUANTIZED bf16 warning on stderr — see int4.err"
grep -q "bf16" "$SCRATCH/int4.err" ||
    red int4 "the fallback warning does not name the bf16 container — see int4.err"
[ "$(count_ids "$SCRATCH/int4.ids")" -eq 1 ] ||
    red int4 "--mode int4 produced no id — the run did not decode"
ok "--mode int4 accepted with the DEQUANTIZED bf16 fallback warning"

smoke_serve_up --max-mem "$MEM" --ctx 512 --port "$PORT"
smoke_chat_channels
smoke_stream
smoke_serve_down

smoke_done
