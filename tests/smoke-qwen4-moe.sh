#!/usr/bin/env bash
# The smoke gate for Qwen4-35B-A3B (`qwen4_moe`): every refusal fires with its own message.
#
#   tests/smoke-qwen4-moe.sh [--refusals] [--expect-red[=FRAGMENT]] [artifact-dir] [max-mem-GiB]
#
# `--refusals` stops after the rows that load no weights and take no GPU lock. Red-proofing a
# fragment and the exit codes: tests/smoke-lib.sh's contract.
set -euo pipefail

source "$(dirname "$0")/smoke-lib.sh"
source "$(dirname "$0")/smoke-qwen-lib.sh"
REFUSALS_ONLY=""
if [ "${1:-}" = --refusals ]; then REFUSALS_ONLY=1; shift; fi
ARTIFACT_DEFAULT=/var/db/rivoli/qwen4-35b-a3b-fp8-art
smoke_setup smoke-qwen4-moe 18178 "$@"
[ -d "$ARTIFACT" ] || { echo "FAIL: artifact dir missing: $ARTIFACT" >&2; exit 2; }

# --- refusals that run before any weight is placed ---
qwen_refusal_cells "DRAFT LAYER IS NOT IN THE ARTIFACT" "directly from safetensors shards"
[ -z "$REFUSALS_ONLY" ] || { smoke_done; exit 0; }

# --- refusals the engine gives with the device open, so each is a witnessed GPU arm ---
refuse_open() { # $1 cell, $2 stderr fragment, rest = rivoli args
    local name=$1 frag=$2 rc=0
    shift 2
    cell "refuse: $name"
    # The timeout ends a run that wrongly starts serving.
    run_arm "$name" "$SCRATCH/$name.out" "$SCRATCH/$name.err" \
        timeout 1200 "$BIN" "$ARTIFACT" --max-mem "$MEM" "$@" || rc=$?
    [ "$rc" -ne 0 ] || red "$name" "expected a refusal, got exit 0"
    grep -qF -- "$frag" "$SCRATCH/$name.err" || red "$name" "refused (rc=$rc) but without the expected message: '$frag'"
    ok "refused with the engine's own message"
}
refuse_open ctx-ceiling "exceeds 1048576" --ctx 1048577 --bench 1
# The URL names no server on purpose: an unreachable store is a warning, not the refusal.
echo 'postgresql://127.0.0.1:1/none' >"$SCRATCH/store.url"
refuse_open prompt-store "needs a V4.1 run with --dspark" --ctx 512 --port "$PORT" --prompt-store "$SCRATCH/store.url"

smoke_done
