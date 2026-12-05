#!/usr/bin/env bash
# S7 exit gate: DeepSeek-V4.1-Flash-1017 end to end, thin on purpose — smoke-glm.sh owns the
# server path and the clap-exclusivity cells (arch-independent), so this suite pins only what
# is V4.1's own: the legality row (V4's, cell by cell, `legality/tests.rs`'s
# `v41_shares_the_v4_row_cell_by_cell`) refuses `--mtp` with the kernel-shaped reason, and one
# witnessed `--bench 16` arm loads the artifact, prefills inside `--ctx 2048`, and decodes.
#
#   tests/smoke-v41.sh [--expect-red[=FRAGMENT]] [artifact-dir] [max-mem-GiB]
#
# The artifact defaults to the hot copy; `RIVOLI_V41_ART` overrides without editing the file.
# GPU cells run through tests/gpu-witness.sh (flock + KFD contention witness, never builds).
# Exit 0 all cells green; first red exits 1 with the cell named.
#
# **Red-proofing a refusal fragment.** Plant a WRONG fragment in the `refuse mtp` cell (say
# `refuse mtp "NOT-THE-TABLE-S-WORDING" --mtp --bench 1`) and run
# `tests/smoke-v41.sh --expect-red='without the expected message' <artifact-dir>`. The gate
# must exit 0 reporting that cell RED; if every cell comes out green the classifier has stopped
# seeing the plant and the run fails, because a gate that cannot go red is not evidence. Revert
# the plant afterwards — the same `red()` classifier serves both modes, so the proof is of THIS
# gate rather than of a bespoke reading.
set -euo pipefail

EXPECT_RED="" EXPECT_FRAG=""
case "${1:-}" in
    --expect-red=*) EXPECT_RED=1 EXPECT_FRAG=${1#--expect-red=}; shift ;;
    --expect-red) EXPECT_RED=1; shift ;;
esac

BIN=${SMOKE_BIN:-${CARGO_TARGET_DIR:-$(dirname "$0")/../target}/debug/rivoli}
ARTIFACT=${1:-${RIVOLI_V41_ART:-/swarm/storage/ai/rivoli/v41-f4-full}}
MEM=${2:-100}
LOCK=/var/run/sys-gpu.lock
source "$(dirname "$0")/scratch.sh"  # never /tmp: tests/scratch.sh
SCRATCH=$(scratch_dir smoke-v41)
source "$(dirname "$0")/gpu-witness.sh"  # LOCK + SCRATCH are its contract
PORT=${SMOKE_PORT:-18175}

[ -x "$BIN" ] || { echo "FAIL: rivoli binary missing: $BIN (cargo build first — rocm is default since the 2026-08-16 fuse)" >&2; exit 1; }
[ -e "$LOCK" ] || { echo "FAIL: GPU lock file missing: $LOCK" >&2; exit 66; }
[ -f "$ARTIFACT/manifest.json" ] || { echo "FAIL: no artifact manifest at $ARTIFACT/manifest.json — set RIVOLI_V41_ART" >&2; exit 66; }

pass=0
cell() { echo "== cell: $1"; }
ok() { pass=$((pass + 1)); echo "   ok: $1"; }
# The ONE classifier, green run and --expect-red run alike. Under --expect-red the cell is the
# proof: the red must be the one planted (`EXPECT_FRAG`), and a red for the wrong reason fails.
red() { # $1 cell name, $2 message
    if [ -n "$EXPECT_RED" ]; then
        if [ -n "$EXPECT_FRAG" ] && ! printf '%s' "$2" | grep -qF -- "$EXPECT_FRAG"; then
            echo "RED-PROOF FAILED: '$1' went red on '$2', which does not contain '$EXPECT_FRAG' — a red for the wrong reason is not the proof you planted." >&2
            exit 4
        fi
        echo "   RED (as the proof demanded) in '$1': $2"
        exit 0
    fi
    echo "SMOKE RED in cell '$1': $2 — see $SCRATCH" >&2
    exit 1
}

# --- refusal cells: no GPU, the legality check runs before any weight is placed ------
# The `mtp` fragment quotes crates/core/legality.rs's V4_MTP_NEEDS_A_KERNEL — V4.1's row IS
# V4's, so the wording is shared until S7 gives it a row of its own. The two clap cells quote
# clap's own "cannot be used with" and watch the conflicts_with replacement stay alive.
refuse() { # $1 cell name, $2 expected stderr fragment, rest = args
    local name=$1 frag=$2; shift 2
    cell "refuse: $name"
    local rc=0
    "$BIN" "$ARTIFACT" "$@" >"$SCRATCH/$name.out" 2>"$SCRATCH/$name.err" || rc=$?
    [ "$rc" -ne 0 ] || red "$name" "expected a refusal, got exit 0"
    grep -q "$frag" "$SCRATCH/$name.err" ||
        red "$name" "refused (rc=$rc) but without the expected message '$frag'"
    ok "refused with the table's own message"
}

refuse mtp "missing KERNEL" --mtp --bench 1
refuse bench-vs-port "cannot be used with" --bench 1 --port "$PORT"
refuse think-needs-port "cannot be used with" --bench 1 --think

# --- bench cell: the one decode cell, witnessed, ids non-empty ----------------------
# run_arm owns the flock and samples the KFD witness every 5 s for the arm's duration; it
# exits 3 on a foreign tenant and 2 when the GTT guard is unarmed, so a dirty arm cannot be
# read as a decode result. `--bench 16` keeps the cell inside a dev-profile smoke's cost.
cell "bench 16 @ ctx 2048"
rc=0
run_arm bench "$SCRATCH/bench.out" "$SCRATCH/bench.err" \
    "$BIN" "$ARTIFACT" --max-mem "$MEM" --ctx 2048 \
    --bench 16 --dump-ids "$SCRATCH/bench.ids" || rc=$?
[ "$rc" -eq 0 ] || red bench "decode failed rc=$rc — see bench.err"
# `|| true` for the reason smoke-v4.sh's id cells carry it: under `set -euo pipefail` an
# EMPTY id dump fails the pipeline, failing the assignment and exiting before the check that
# exists to name it.
NIDS=$(grep -cvE '^#' "$SCRATCH/bench.ids" || true)
[ "${NIDS:-0}" -gt 0 ] || red bench "the run exited 0 but dumped no generated ids — bench.ids has only comments"
ok "$NIDS generated ids"
[ ! -s "$SCRATCH/witness-bench" ] ||
    red bench "foreign GPU tenant witnessed — see witness-bench (run_arm should have discarded this arm)"
ok "witness clean: no foreign GPU tenant during the arm"

if [ -n "$EXPECT_RED" ]; then
    echo "RED-PROOF FAILED: every cell came out green under --expect-red — the gate cannot see the planted defect. Debug the tree, not the proof." >&2
    exit 1
fi

echo "SMOKE GREEN: $pass cells | evidence: $SCRATCH"
