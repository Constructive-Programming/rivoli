#!/usr/bin/env bash
# S7 exit gate: DeepSeek-V4.1-Flash-1214 end to end, read in place from its snapshot, thin on
# purpose — smoke-glm.sh owns the server path and the clap-exclusivity cells
# (arch-independent), so this suite pins only what is V4.1's own: the legality row
# (`legality/tests.rs`'s `deepseek_v41_row_cell_by_cell`) refuses `--mtp` with the
# kernel-shaped reason, the expert-read knobs refuse what this arm cannot run, and one witnessed
# `--bench 16` arm loads the snapshot, prefills inside `--ctx 2048`, and decodes.
#
#   tests/smoke-v41.sh [--expect-red[=FRAGMENT]] [artifact-dir] [max-mem-GiB]
#
# The snapshot defaults to tests/v41-snapshot.sh's; `RIVOLI_V41_ART` overrides without editing
# the file.
# GPU cells run through tests/gpu-witness.sh (flock + KFD contention witness, never builds).
# Exit 0 all cells green; first red exits 1 with the cell named.
#
# Red-proofing a refusal fragment: tests/smoke-lib.sh's contract (4).
set -euo pipefail

source "$(dirname "$0")/smoke-lib.sh"
# shellcheck source=tests/v41-snapshot.sh
source "$(dirname "$0")/v41-snapshot.sh"
ARTIFACT_DEFAULT=$V41_SNAPSHOT
# 18176, not 18175: smoke-inkling-small.sh owns 18175 (they defaulted alike until 2026-12-10).
smoke_setup smoke-v41 18176 "$@"
[ -f "$ARTIFACT/model.safetensors.index.json" ] || { echo "FAIL: no snapshot index at $ARTIFACT/model.safetensors.index.json — set RIVOLI_V41_ART" >&2; exit 66; }

# --- refusal cells: the `mtp` fragment quotes core/src/legality/messages.rs's
# MTP_NEEDS_A_MULTI_ROW_EXPERT_KERNEL. The two clap cells quote clap's own "cannot be used with"
# and watch the conflicts_with replacement stay alive.
refuse mtp "missing KERNEL" --mtp --bench 1
refuse_clap_exclusivity
# The expert-read knobs' refusals on their own arm. Two are clap's (exclusive sources, a ring that
# is not a power of two); two are reached only once the engine has the pool's geometry or the
# copy's REVISION, so they run under the lock: residency.rs's FETCH_RING_BELOW_BATCH and copy.rs's
# COPY_OF_ANOTHER_REVISION.
refuse scales-vs-copy "cannot be used with" --scales-in-ram --expert-copy "$SCRATCH" --bench 1
refuse ring-not-pow2 "is not a power of two" --fetch-ring 48 --bench 1
refuse_witnessed ring-below-batch "at or above the reads one layer" \
    --max-mem "$MEM" --fetch-ring 32 --bench 1
mkdir -p "$SCRATCH/other-copy"
echo "not-this-snapshot" > "$SCRATCH/other-copy/REVISION"
refuse_witnessed copy-revision "streams another model's experts" \
    --max-mem "$MEM" --expert-copy "$SCRATCH/other-copy" --bench 1

# --- bench cell: the one decode cell, witnessed, ids non-empty ----------------------
# run_arm owns the flock and samples the KFD witness every 5 s for the arm's duration; it
# exits 3 on a foreign tenant and 2 when the GTT guard is unarmed, so a dirty arm cannot be
# read as a decode result. `--bench 16` keeps the cell inside a dev-profile smoke's cost.
cell "bench 16 @ ctx 2048"
decode bench --max-mem "$MEM" --ctx 2048 \
    --bench 16 --dump-ids "$SCRATCH/bench.ids" ||
    red bench "decode failed rc=$? — see bench.err"
NIDS=$(count_ids "$SCRATCH/bench.ids")
[ "$NIDS" -gt 0 ] || red bench "the run exited 0 but dumped no generated ids — bench.ids has only comments"
ok "$NIDS generated ids"
[ ! -s "$SCRATCH/witness-bench" ] ||
    red bench "foreign GPU tenant witnessed — see witness-bench (run_arm should have discarded this arm)"
ok "witness clean: no foreign GPU tenant during the arm"

smoke_done
