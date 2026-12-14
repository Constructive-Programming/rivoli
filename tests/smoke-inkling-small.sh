#!/usr/bin/env bash
# S6 exit gate: Inkling 2 Small (`inkling2`, the MXFP8 member) end to end, on the SAME contract
# shape as tests/smoke-inkling.sh — the legality refusals fire with the table's own wording, the
# bench path decodes and is budget-invariant, and the server answers all three endpoints over a
# live decode.
#
#   tests/smoke-inkling-small.sh [--expect-red[=FRAGMENT]] <artifact-dir> [max-mem-GiB]
#
# `tests/smoke-inkling.sh` runs the Mini arm; this one runs Small, whose differences are exactly
# the routed pool's: the experts are native `.mxfp8` streamed through `RoutedPool`, so
# `--cache-policy`, `--max-mem`, `--ctx` and `--trace` are REAL choices here, `--mode` falls back
# loudly to MXFP8, and the refusals that remain are the text stack's (sparse attention, the draft
# stack) plus clap's own exclusivity.
#
# Red-proofing a refusal fragment: tests/smoke-lib.sh's contract (4).
#
# **P4 is the bench cell's real content.** Small's routed set is ~600 GB, so `--max-mem` decides
# how much of it is pinned and the deficit is streamed from NVMe. Two arms at the SAME prompt with
# DIFFERENT budgets must emit the SAME ids: a token that moves when only residency changed is a
# pool defect (a slot refilled under a live launch, an evicted expert decoded from a stale block),
# not a numerics difference. The A-vs-A rerun pins the other half — the arm's own determinism —
# so a mismatch can be attributed rather than argued about.
#
# Serial GPU cells at dev profile; the witness, the classifier and exit codes live in
# tests/smoke-lib.sh's contract.
set -euo pipefail

source "$(dirname "$0")/smoke-lib.sh"
# The tight arm's budget. It must sit ABOVE the always-resident floor and BELOW
# floor + the routed set (~600 GB), so the pool pins a small prefix and streams the rest.
# Small's floor is the embed + lm_head (~3.7 GB bf16) plus ~8 GB of dense projections plus the KV
# slab, so ~13 GB is the boundary and 24 GiB clears it while pinning ~350 of the 18,432 experts
# (one slot is `mxfp8_expert_stride(4608, 2304)` = 32,845,824 B). `SMOKE_TIGHT_MEM` overrides for
# an artifact whose dense share differs; a budget below the floor reddens this cell with the
# pin's own arithmetic, which is the loud failure rather than a silent one.
TIGHT=${SMOKE_TIGHT_MEM:-24}
smoke_setup smoke-inkling-small 18175 "$@"

# PINNED_IDS — first-party Small greedy decode ids, for an operator who has measured them. No
# value ships by default: the first-party Small decode needs the 619 GB checkpoint, and a gate
# that refuses to run until that lands is not a gate this tree can hold green. The budget-invariant
# and A-vs-A cells below are the pin this milestone CAN carry; `SMOKE_PIN_IDS="a b c d"` adds the
# absolute pin on top without editing the file.
PINNED_IDS=${SMOKE_PIN_IDS:-}

# --- refusal cells: the fragments quote core/src/legality/messages.rs's message consts
# (Small's row) and clap's own "cannot be used with".
# Small's attention is the text stack's hybrid of sliding-window and full layers — not a row
# selection — so the three sparse values refuse while `dense` is what its full layers genuinely do.
refuse dsa "does not offer the choice" --attn dsa --bench 1
refuse streaming "does not offer the choice" --attn streaming --bench 1
refuse misa "does not offer the choice" --attn misa --bench 1
# The draft stack is excluded by name on BOTH members.
refuse mtp "DRAFT STACK IS NOT IN THE ARTIFACT" --mtp --bench 1
refuse_clap_exclusivity

# --- cache cell: the policy IS a real choice on this arm, so it must be accepted ------
# Mini refuses `--cache-policy` (fixed layer prefix); Small's pool evicts by policy, so a refusal
# here would be the S5 row leaking into S6. One token is enough — the cell is the door, not
# the decode.
cell "cache-policy 2q"
decode policy --max-mem "$MEM" --ctx 512 --cache-policy 2q \
    --prompt "Hi" --bench 1 --dump-ids "$SCRATCH/policy.ids" ||
    red cache-policy "--cache-policy 2q refused rc=$? — see policy.err"
[ "$(count_ids "$SCRATCH/policy.ids")" -eq 1 ] ||
    red cache-policy "--cache-policy 2q produced no id — the run did not decode"
ok "--cache-policy 2q accepted and decoded"

# --- fallback cell: --mode is a LOUD fallback, not a refusal, and the user must be told ---
# Small's artifact stores its experts as native MXFP8, so `--mode int4` names a format the run
# does not store. The run proceeds — and the warning on stderr is the whole contract: a silent
# degrade is how a benchmark ends up measuring something other than its command line.
cell "fallback-loudly: --mode int4"
decode int4 --max-mem "$MEM" --ctx 512 --mode int4 \
    --prompt "Hi" --bench 1 --dump-ids "$SCRATCH/int4.ids" ||
    red int4 "--mode int4 decode failed rc=$? — see int4.err"
grep -qF "repacked byte-for-byte into .mxfp8" "$SCRATCH/int4.err" ||
    red int4 "--mode int4 produced no MXFP8 fallback warning on stderr — see int4.err"
grep -qF ".mxfp8" "$SCRATCH/int4.err" ||
    red int4 "the fallback warning does not name the .mxfp8 container — see int4.err"
[ "$(count_ids "$SCRATCH/int4.ids")" -eq 1 ] ||
    red int4 "--mode int4 produced no id — the run did not decode"
ok "--mode int4 accepted with the MXFP8 fallback warning"

# --- bench cells: decode, then the two invariants smaller than a reference pin can carry ---
# One budget, 4 tokens: the ids cell.
cell "bench dense x mxfp8"
bench_hi4 --max-mem "$MEM" --ctx 512 --attn dense

# A-vs-A: the SAME flags twice. GLM does not repeat itself at the byte level, so this cell is
# what tells a later mismatch between budgets apart from the arm's own run-to-run drift.
cell "determinism A-vs-A"
decode bench-a2 --max-mem "$MEM" --ctx 512 --attn dense \
    --prompt "Hi" --bench 4 --dump-ids "$SCRATCH/bench-a2.ids" ||
    red determinism "rerun failed rc=$? — see bench-a2.err"
GOT2=$(ids_of "$SCRATCH/bench-a2.ids")
[ "$GOT2" = "$GOT" ] ||
    red determinism "ids moved between identical runs: [$GOT] then [$GOT2] — a comparison below this floor is not a measurement"
ok "identical ids across two runs at identical flags"

# P4: a budget that pins a prefix and streams the rest must not move a single token. The budget
# is the only knob that changes; the prompt, the flags and the model are the same.
cell "p4: tight budget, identical ids"
decode bench-tight --max-mem "$TIGHT" --ctx 512 --attn dense \
    --prompt "Hi" --bench 4 --dump-ids "$SCRATCH/bench-tight.ids" ||
    red p4 "tight-budget (--max-mem $TIGHT) decode failed rc=$? — see bench-tight.err"
GOT3=$(ids_of "$SCRATCH/bench-tight.ids")
[ "$GOT3" = "$GOT" ] ||
    red p4 "ids moved when only residency changed: [--max-mem $MEM] $GOT vs [--max-mem $TIGHT] $GOT3 — P4 says bytes/token may move, TEXT must not"
ok "P4: identical ids at --max-mem $MEM and --max-mem $TIGHT"

# Small shares Mini's text stack and template, so the channel split is the same code.
smoke_serve_up --max-mem "$MEM" --ctx 512 --port "$PORT"
smoke_chat_channels
smoke_stream
smoke_serve_down

smoke_done
