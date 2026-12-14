#!/usr/bin/env bash
# M6 exit gate: the CLI end to end — every legality refusal fires with the table's own
# message, the bench path decodes token-identically to the recorded reference run, and
# the server answers all three endpoints over a live decode. The old tree's
# smoke-matrix.sh covered mode x policy x attn cells; this tree's matrix is currently
# one supported cell (int3-vq x dense) plus a wall of refusals, and the REFUSALS are
# the part that regresses silently — a flag that stops refusing is a scope cut nobody
# decided (the clap `requires` defect this suite's --think cell pins was found live).
#
#   tests/smoke-glm.sh [--expect-red[=FRAGMENT]] <artifact-dir> [max-mem-GiB]
#
# GPU cells run serially under the flock, dev profile (correctness, not timing); decode cells
# also carry tests/gpu-witness.sh's contention witness. Cost is ~45 min, dominated by two
# prefills at dev-profile speed. Exit 0 all cells green; first red exits 1 with the cell named.
# Cells and the --expect-red red proof: tests/smoke-lib.sh.
set -euo pipefail

source "$(dirname "$0")/smoke-lib.sh"
smoke_setup smoke-glm 18173 "$@"

# --- refusal cells: the legality cells quote fragments of core/src/legality/messages.rs's
# message consts; the two clap-exclusivity cells quote clap's own "cannot be used with".
refuse hybrid "FormatPlan" --mode hybrid --bench 1
refuse dsa "only --attn dense decodes today" --attn dsa --bench 1
refuse streaming "only --attn dense decodes today" --attn streaming --bench 1
refuse mtp "deferred past parity" --mtp --bench 1
# The three V4.1 expert-read knobs (legality/expert_read.rs's two consts).
refuse scales-in-ram "streams no V4.1 snapshot" --scales-in-ram --bench 1
refuse expert-copy "streams no V4.1 snapshot" --expert-copy "$SCRATCH" --bench 1
refuse fetch-ring "wired into the DeepSeek V4.1 pin only" --fetch-ring 64 --bench 1
refuse_clap_exclusivity

# --- bench cell: the one supported matrix cell, ids pinned to the recorded run ------
# [13041, 1052, 0, 358] is the reference binary's own decode at the pin (6b7f496e,
# "Hi", recorded 2026-08-15 in docs/investigations/rewrite.md M4 and re-verified
# through this CLI the same night). A drift here is a decode regression, full stop.
PINNED_IDS="13041 1052 0 358"
cell "bench int3-vq x dense"
bench_hi4 --mode int3-vq --attn dense --max-mem "$MEM"

smoke_serve_up --mode int3-vq --attn dense --max-mem "$MEM" --port "$PORT" --ctx 4096
smoke_chat chat '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4}' "
c = msg['content']
assert c, 'empty content'
print('   content:', repr(c))" "non-stream completion returned content"
smoke_stream
smoke_serve_down

smoke_done
