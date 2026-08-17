#!/usr/bin/env bash
# M6 exit gate: the CLI end to end — every legality refusal fires with the table's own
# message, the bench path decodes token-identically to the recorded reference run, and
# the server answers all three endpoints over a live decode. The old tree's
# smoke-matrix.sh covered mode x policy x attn cells; this tree's matrix is currently
# one supported cell (int3-vq x dense) plus a wall of refusals, and the REFUSALS are
# the part that regresses silently — a flag that stops refusing is a scope cut nobody
# decided (the clap `requires` defect this suite's --think cell pins was found live).
#
#   tests/smoke-glm.sh <artifact-dir> [max-mem-GiB]
#
# GPU cells run under flock, serially, dev profile (correctness, not timing). Cost is
# ~45 min, dominated by two prefills at dev-profile speed. Exit 0 all cells green;
# first red exits 1 with the cell named.
set -euo pipefail

BIN=${SMOKE_BIN:-${CARGO_TARGET_DIR:-$(dirname "$0")/../target}/debug/rivoli}
ARTIFACT=${1:?usage: smoke-glm.sh <artifact-dir> [max-mem-GiB]}
MEM=${2:-100}
LOCK=/var/run/sys-gpu.lock
SCRATCH=$(mktemp -d "${TMPDIR:-/tmp}/smoke-glm.XXXXXX")
PORT=${SMOKE_PORT:-18173}

[ -x "$BIN" ] || { echo "FAIL: rivoli binary missing: $BIN (cargo build first — rocm is default since the 2026-08-16 fuse)" >&2; exit 1; }
[ -e "$LOCK" ] || { echo "FAIL: GPU lock file missing: $LOCK" >&2; exit 66; }

pass=0
cell() { echo "== cell: $1"; }
ok() { pass=$((pass + 1)); echo "   ok: $1"; }
red() { echo "SMOKE RED in cell '$1': $2 — see $SCRATCH" >&2; exit 1; }

# --- refusal cells: no GPU, the legality check runs before any weight is placed ------
# The legality cells quote fragments of core/legality.rs's message consts; the two
# clap-exclusivity cells quote clap's own "cannot be used with". If a message is
# reworded at its source, reword it here — a fragment match keeps a cell from passing
# on some unrelated error.
refuse() { # $1 cell name, $2 expected stderr fragment, rest = args
    local name=$1 frag=$2; shift 2
    cell "refuse: $name"
    local rc=0
    "$BIN" "$ARTIFACT" "$@" >"$SCRATCH/$name.out" 2>"$SCRATCH/$name.err" || rc=$?
    [ "$rc" -ne 0 ] || red "$name" "expected a refusal, got exit 0"
    grep -q "$frag" "$SCRATCH/$name.err" ||
        red "$name" "refused (rc=$rc) but without the expected message '$frag'"
    ok "refused with the table's message"
}

refuse hybrid "FormatPlan" --mode hybrid --bench 1
# `--attn dsa` LEFT this list at M13 — its run cells are below. The other two stayed and now
# quote DIFFERENT consts, which is what the split was for: a single fragment matching both
# would let them silently collapse back into one reason.
#
# THESE TWO FRAGMENTS ARE GATED DEVICELESS by `crates/cli/tests/smoke_fragments.rs`, which
# parses the `refuse` lines below and confronts each --attn/--mode fragment with the message
# `legality::decide` actually produces. It exists because the first cut of the misa cell grepped
# "next increment" — a phrase that appears only in the const's NAME and in a comment, never in
# its text — so the cell reddened on a correct tree, in seconds, before any GPU work. A fragment
# is a coupling between a shell string and a Rust const, and nothing but a gate watches it.
refuse streaming "skip permanently" --attn streaming --bench 1
refuse misa "head-router laid over" --attn misa --bench 1
# `--mtp` LEFT this list at M12 — its run cell is at the bottom of the file. What stays
# here are the two pairings around it, which are hand-checked in `main` rather than by
# clap (`requires` is inert in this tree) and are therefore the ones that can rot silently.
refuse mtp-conf-needs-mtp "was given without --mtp" --mtp-min-conf 0.5 --bench 1
refuse mtp-conf-range "outside \[0, 1\]" --mtp --mtp-min-conf 1.5 --bench 1
refuse mtp-vs-trace "cannot be combined with --trace" --mtp --trace "$SCRATCH/t.trace" --bench 1
# clap-level exclusivity — the `requires` spelling was measured inert (clap 4.6.6),
# so these cells watch the conflicts_with replacement stay alive.
refuse bench-vs-port "cannot be used with" --bench 1 --port "$PORT"
refuse think-needs-port "cannot be used with" --bench 1 --think

# --- bench cell: the one supported matrix cell, ids pinned to the recorded run ------
# [13041, 1052, 0, 358] is the reference binary's own decode at the pin (6b7f496e,
# "Hi", recorded 2026-08-15 in docs/investigations/rewrite.md M4 and re-verified
# through this CLI the same night). A drift here is a decode regression, full stop.
cell "bench int3-vq x dense"
flock "$LOCK" "$BIN" "$ARTIFACT" --mode int3-vq --attn dense --max-mem "$MEM" \
    --prompt "Hi" --bench 4 --dump-ids "$SCRATCH/bench.ids" \
    >"$SCRATCH/bench.out" 2>"$SCRATCH/bench.err" ||
    red bench "decode failed rc=$? — see bench.err"
GOT=$(grep -vE '^#' "$SCRATCH/bench.ids" | tr '\n' ' ')
[ "$GOT" = "13041 1052 0 358 " ] ||
    red bench "ids [$GOT] != recorded [13041 1052 0 358]"
ok "4/4 ids match the recorded reference decode"

# --- mtp cell (M12): the losslessness claim, run as a cell rather than asserted in prose --
# Speculative decode DECIDES nothing — the verify pass produces the same argmax the
# sequential pass would have, so the ids must be the ids above, byte for byte. That is the
# whole claim, and it is the one a two-token bench cannot make: at --bench 4 an accepted
# draft has somewhere to land. 32 tokens, so the histogram has counts in it.
#
# The header line is deliberately EXCLUDED from the comparison (`grep -vE '^#'`) because it
# is the one line that MUST differ — `mtp=off` against `mtp=0.5`. A diff of whole files
# would be red on every run and would therefore never be believed.
bench32() { # $1 arm name, rest = extra args
    local arm=$1
    shift
    local rc=0
    flock "$LOCK" "$BIN" "$ARTIFACT" --mode int3-vq --attn dense --max-mem "$MEM" \
        --prompt "Hi" --bench 32 --dump-ids "$SCRATCH/mtp-$arm.ids" "$@" \
        >"$SCRATCH/mtp-$arm.out" 2>"$SCRATCH/mtp-$arm.err" || rc=$?
    [ "$rc" -eq 0 ] || red mtp "arm '$arm' failed rc=$rc — see mtp-$arm.err"
    grep -vE '^#' "$SCRATCH/mtp-$arm.ids" >"$SCRATCH/mtp-$arm.body"
}

# THE LENGTH IS PART OF THE CLAIM, and 32 is not conservatism. Measured 2026-08-17: GLM decode
# does not reproduce itself at 512 generated tokens — two runs with speculation OFF and
# identical flags differed at 496 of 512 ids (first at position 13), on a quiet box at 61/512,
# and on the old-tree binary at 247/512. At that length NO ids-identity gate can pass, for any
# change. At 32 it is byte-identical across runs, so this is the longest length at which the
# cell means anything today. `wave/fix-glm-determinism` owns the root cause; when it lands, the
# number here goes up and this comment gets a dated correction.
#
# THE CONTROL ARM IS FIRST AND IS NOT OPTIONAL. Without it a red cannot distinguish "--mtp
# changed the ids" from "the engine changed the ids", which is exactly the ambiguity that cost
# a GPU session. off-vs-off must be identical BEFORE off-vs-on is asked.
cell "mtp: A-vs-A control — the engine reproduces itself at 32 tokens"
bench32 off
bench32 ctl
cmp -s "$SCRATCH/mtp-off.body" "$SCRATCH/mtp-ctl.body" ||
    red mtp-control "TWO RUNS OF THE SAME CONFIGURATION DIFFER at 32 tokens. The losslessness \
cell below is meaningless until this passes, and this is NOT an MTP defect — see \
docs/investigations/glm-nondeterminism.md. diff: \
$(diff "$SCRATCH/mtp-off.body" "$SCRATCH/mtp-ctl.body" | head -4 | tr '\n' ' ')"
ok "off-vs-off byte-identical — an ids-identity claim is meaningful at this length"

cell "mtp: greedy ids byte-identical with and without --mtp (32 tokens)"
bench32 on --mtp --mtp-min-conf 0.5
cmp -s "$SCRATCH/mtp-off.body" "$SCRATCH/mtp-on.body" ||
    red mtp "SPECULATIVE DECODE IS NOT LOSSLESS: ids differ with and without --mtp. \
diff: $(diff "$SCRATCH/mtp-off.body" "$SCRATCH/mtp-on.body" | head -5 | tr '\n' ' ')"
[ "$(wc -l <"$SCRATCH/mtp-on.body")" -ge 2 ] ||
    red mtp "the --mtp arm emitted <2 tokens, so 'identical' is vacuous"
ok "$(wc -l <"$SCRATCH/mtp-on.body") ids identical across --mtp off/on"
# The header is the one line that must DIFFER, and nothing else checks it: the losslessness
# cell strips it precisely so it can differ, which would let the field rot into a constant
# and make two dump files silently comparable when they are not.
grep -q '^# .*mtp=off' "$SCRATCH/mtp-off.ids" && grep -q '^# .*mtp=0.5' "$SCRATCH/mtp-on.ids" ||
    red mtp "the --dump-ids headers do not record the arm: \
off=[$(head -1 "$SCRATCH/mtp-off.ids")] on=[$(head -1 "$SCRATCH/mtp-on.ids")]"
ok "the two dump headers name their arms (mtp=off / mtp=0.5)"

# ANTI-VACUITY for the cell above. Identical ids prove nothing if the head never drafted:
# a `--mtp` run that silently fell back to sequential decode would pass `cmp` perfectly.
# The stats line is what says speculation actually ran, and the histogram is what says the
# gate read a real signal rather than an all-zero column.
cell "mtp: the run actually speculated"
grep -q "MTP: .* drafts accepted" "$SCRATCH/mtp-on.err" ||
    red mtp-stats "no MTP stats line — the run did not draft, so the losslessness cell is vacuous"
grep -q "MTP accept by draft confidence:.*n=" "$SCRATCH/mtp-on.err" ||
    red mtp-stats "the confidence histogram has no populated bin (every bin printed '-')"
# 0.5 and NOT the default 0.8: an assertion that the run used the default would stay
# green with --mtp-min-conf ignored entirely, which is a cell that cannot fail.
grep -q "MTP gate: .* at min_conf 0.5" "$SCRATCH/mtp-on.err" ||
    red mtp-stats "the gate line does not report min_conf 0.5 — --mtp-min-conf was not spent"
# THE VERIFY PASS RAN AT ALL. The three greps above all pass on a run where the gate never
# opened — `MTP gate: 0/32 drafts speculated` matches every one of them, drafts are still
# computed and binned, and `cmp` passes trivially because that run decoded sequentially. The
# feature can be entirely dead and every cell above stays green (review 2026-08-17). The
# leading digit is what rules it out.
grep -qE "MTP gate: [1-9][0-9]*/" "$SCRATCH/mtp-on.err" ||
    red mtp-stats "0 drafts were SPECULATED — every draft was gated out, so the two-row \
verify pass never ran and the losslessness cell above compared two sequential decodes"
# Both arms of the verify pass, not just one. An all-accept run never exercises the reject
# path — the pos+1 non-advance, the stale KV row the next pass overwrites, the single-row
# re-draft — and an all-reject run never exercises the two-token emission. `cmp` is blind to
# both. An `if`, not `grep && red`: under `set -e` an AND-list whose first command fails is
# the usual idiom, but this file's job is being trusted when it says green, and an idiom that
# leans on the shell's -e cornercase is not worth the saved lines.
ACC=$(grep -o 'MTP: [0-9]*/[0-9]*' "$SCRATCH/mtp-on.err" | head -1)
HIT=${ACC#MTP: }; SEEN=${HIT#*/}; HIT=${HIT%%/*}
if [ "$HIT" -eq 0 ]; then
    red mtp-stats "0 of $SEEN drafts accepted — the head is drafting garbage. The reference \
engine measured 53.5% with the eh_proj concat in [embedding ‖ hidden] order and 0.0% swapped, \
so that order is the first thing to check."
fi
if [ "$HIT" -eq "$SEEN" ]; then
    red mtp-stats "$HIT of $SEEN drafts accepted — every one. The REJECT arm never ran, so \
this run cannot say whether rejecting is lossless. Lengthen --bench or lower --mtp-min-conf."
fi
ok "$ACC — both verify arms exercised"

# --- mtp x context ceiling: the accept arm needs one KV row MORE than the pass that fed it --
# `--ctx` set to exactly prompt + ngen is the value the CLI's own refusal message teaches a
# user to compute, and on the final ACCEPTED step the head's two-row draft lands at
# pos+1..pos+3 — one past the slabs. `next_draft` declines instead, and the run must finish
# normally. Short (24 tokens) because the bug is at the boundary, not in the middle.
cell "mtp at an exactly-sized --ctx"
# The prompt length is READ from the arm that just ran, not guessed: the door refuses
# `prompt + ngen > --ctx`, so a guessed ctx that is one too small reds this cell for the
# arithmetic rather than for the engine — the "red with the wrong failure" trap this file's
# own red-proof record already paid for once.
PROMPT=$(sed -n 's/^BENCH .*| \([0-9]*\) prompt .*/\1/p' "$SCRATCH/mtp-off.err" | head -1)
[ -n "$PROMPT" ] || red mtp-edge "could not read the prompt length off the BENCH line"
CTX=$((PROMPT + 24))
# min_conf 0.0 verifies EVERY draft, which is the maximum exposure of the two-row path and
# the only setting that makes the final step reliably an accept-or-reject rather than a
# gated-out one.
flock "$LOCK" "$BIN" "$ARTIFACT" --mode int3-vq --attn dense --max-mem "$MEM" \
    --prompt "Hi" --bench 24 --ctx "$CTX" --mtp --mtp-min-conf 0.0 \
    --dump-ids "$SCRATCH/mtp-edge.ids" \
    >"$SCRATCH/mtp-edge.out" 2>"$SCRATCH/mtp-edge.err" ||
    red mtp-edge "a --mtp run at --ctx $CTX (= prompt $PROMPT + 24) failed rc=$? — if the \
message names 'exceeds engine capacity', the accept arm drafted past the KV slabs. See \
mtp-edge.err"
GOTN=$(grep -cvE '^#' "$SCRATCH/mtp-edge.ids")
[ "$GOTN" -eq 24 ] || red mtp-edge "expected 24 ids at the ceiling, got $GOTN"
ok "24/24 tokens at --ctx $CTX (exact fit), every draft verified"

# --- dsa cells (M13) ----------------------------------------------------------------
# THREE claims, and they need three different setups because the feature has a fast path.
#
#   1. On the REAL artifact at 32 tokens, `--attn dsa` is byte-identical to `--attn dense`.
#      That is NOT "selection is lossless" — index_topk is 2048, so every row here is under
#      the threshold and takes the exact dense fast path. What it DOES prove is the M13 entry
#      risk: placing 209 MB of indexer weights and running the key projection every token
#      perturbs the dense arithmetic nowhere.
#   2. On a SHADOW artifact with index_topk lowered to 8, selection actually engages — and the
#      engine says so, which is the only thing that distinguishes claim 1 from vacuous.
#   3. Over that shadow, `--mtp --attn dsa` is byte-identical to `--attn dsa`: speculation is
#      lossless over a SELECTED row set too, which is the interaction that panicked the
#      reference engine and is why selection is batched per row.
#
# Every one runs its A-vs-A control first, and every one states its token count. A GLM
# byte-identity claim without both is not a gate (see the M12 record).
dsa_bench() { # $1 artifact, $2 arm name, rest = extra args
    local art=$1 arm=$2
    shift 2
    local rc=0
    flock "$LOCK" "$BIN" "$art" --mode int3-vq --max-mem "$MEM" \
        --prompt "Hi" --bench 32 --dump-ids "$SCRATCH/dsa-$arm.ids" "$@" \
        >"$SCRATCH/dsa-$arm.out" 2>"$SCRATCH/dsa-$arm.err" || rc=$?
    [ "$rc" -eq 0 ] || red dsa "arm '$arm' failed rc=$rc — see dsa-$arm.err"
    grep -vE '^#' "$SCRATCH/dsa-$arm.ids" >"$SCRATCH/dsa-$arm.body"
}

cell "dsa: the indexer's presence does not perturb dense (32 tokens, real index_topk)"
dsa_bench "$ARTIFACT" dense-a --attn dense
dsa_bench "$ARTIFACT" dense-b --attn dense
cmp -s "$SCRATCH/dsa-dense-a.body" "$SCRATCH/dsa-dense-b.body" ||
    red dsa-control "two --attn dense runs differ at 32 tokens — every cell below is \
meaningless until this passes, and it is not a dsa defect"
dsa_bench "$ARTIFACT" dsa-real --attn dsa
cmp -s "$SCRATCH/dsa-dense-a.body" "$SCRATCH/dsa-real.body" ||
    red dsa "--attn dsa differs from --attn dense at 32 tokens, where index_topk 2048 makes \
every row take the EXACT dense fast path. Either the fast path is not being taken, or placing \
the indexer moved a resident address. diff: \
$(diff "$SCRATCH/dsa-dense-a.body" "$SCRATCH/dsa-real.body" | head -4 | tr '\n' ' ')"
ok "dsa == dense byte-identical at 32 tokens (the fast path is exact)"
# ...AND THE CELL ABOVE IS VACUOUS ON ITS OWN, which the engine is made to say out loud.
grep -q "DSA SELECTED NOTHING" "$SCRATCH/dsa-real.err" ||
    red dsa "expected the real-artifact run to select NOTHING at 32 tokens (index_topk 2048) \
and say so — if it scored rows, the threshold is not what this cell assumes and the identity \
above is a much stronger claim than it looks"
ok "the engine reports the identity above as fast-path-only, not as lossless selection"

cell "dsa: selection ENGAGES on a shadow artifact (index_topk 8, 32 tokens)"
SHADOW=$(bash "$(dirname "$0")/shadow-artifact.sh" "$ARTIFACT" index_topk 8 "$SCRATCH/shadow")
dsa_bench "$SHADOW" shadow-a --attn dsa
dsa_bench "$SHADOW" shadow-b --attn dsa
cmp -s "$SCRATCH/dsa-shadow-a.body" "$SCRATCH/dsa-shadow-b.body" ||
    red dsa-shadow-control "two identical --attn dsa runs over the shadow differ at 32 \
tokens — the cell below cannot attribute a diff, so it is not asked"
# The leading digit, exactly as the MTP gate learned to do: `DSA: 0 row-selections scored`
# matches any grep for the line itself.
grep -qE "DSA: [1-9][0-9]* row-selections scored" "$SCRATCH/dsa-shadow-a.err" ||
    red dsa-shadow "the shadow run scored NO selections, so index_topk was not actually \
lowered — check that shadow-artifact.sh rewrote manifest.json and that the engine read it: \
$(grep -o 'DSA: .*' "$SCRATCH/dsa-shadow-a.err" | head -1)"
ok "$(grep -o 'DSA: .*' "$SCRATCH/dsa-shadow-a.err" | head -1)"

cell "dsa x mtp: speculation is lossless over a SELECTED row set (shadow, 32 tokens)"
dsa_bench "$SHADOW" shadow-mtp --attn dsa --mtp --mtp-min-conf 0.5
cmp -s "$SCRATCH/dsa-shadow-a.body" "$SCRATCH/dsa-shadow-mtp.body" ||
    red dsa-mtp "--mtp --attn dsa differs from --attn dsa. The verify pass must select for its \
SECOND row at pos+1 exactly as a sequential pass at pos+1 would; a shared row set across the \
two rows is the defect this cell exists for. diff: \
$(diff "$SCRATCH/dsa-shadow-a.body" "$SCRATCH/dsa-shadow-mtp.body" | head -4 | tr '\n' ' ')"
grep -qE "MTP gate: [1-9][0-9]*/" "$SCRATCH/dsa-shadow-mtp.err" ||
    red dsa-mtp "the dsa x mtp arm speculated on nothing, so the identity above compared two \
sequential decodes"
grep -qE "DSA: [1-9][0-9]* row-selections scored" "$SCRATCH/dsa-shadow-mtp.err" ||
    red dsa-mtp "the dsa x mtp arm selected nothing, so the identity above is about the dense \
fast path and not about selection"
ok "mtp == no-mtp over a live selection, both arms demonstrably active"

# --- serve cell: readiness contract + all three endpoints over a live decode --------
cell "serve"
setsid flock "$LOCK" "$BIN" "$ARTIFACT" --mode int3-vq --attn dense --max-mem "$MEM" \
    --port "$PORT" --ctx 4096 >"$SCRATCH/serve.out" 2>"$SCRATCH/serve.err" &
SPID=$!
# Any red between here and the kill would otherwise orphan a server that holds BOTH the
# GPU and the flock, wedging every later flock on this machine (review 2026-08-16).
trap 'kill -- -"$SPID" 2>/dev/null || true' EXIT
# The port opens only once the model is loaded — that IS the readiness signal, so
# polling it is the contract under test, not a workaround. Dev-profile load takes
# minutes; 20 min is generous headroom, and a dead server ends the wait early.
up=""
for _ in $(seq 240); do
    kill -0 "$SPID" 2>/dev/null || red serve "server exited during load — see serve.err"
    if curl -sf --max-time 5 "http://127.0.0.1:$PORT/health" >"$SCRATCH/health.json" 2>/dev/null; then
        up=1; break
    fi
    sleep 5
done
[ -n "$up" ] || red serve "port never opened within 20 min"
ok "readiness: port opened after load, /health 200"

curl -sf --max-time 10 "http://127.0.0.1:$PORT/v1/models" >"$SCRATCH/models.json" ||
    red serve "/v1/models failed"
grep -q '"id"' "$SCRATCH/models.json" || red serve "/v1/models carries no model id"
ok "/v1/models lists the model"

curl -sf --max-time 1200 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4}' \
    >"$SCRATCH/chat.json" || red serve "non-stream completion failed"
python3 -c "
import json, sys
d = json.load(open('$SCRATCH/chat.json'))
c = d['choices'][0]['message']['content']
assert c, 'empty content'
print('   content:', repr(c))
" || red serve "non-stream body malformed — see chat.json"
ok "non-stream completion returned content"

curl -sfN --max-time 1200 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"stream":true}' \
    >"$SCRATCH/stream.sse" || red serve "stream completion failed"
grep -q '^data: ' "$SCRATCH/stream.sse" || red serve "no SSE data frames"
grep -q 'data: \[DONE\]' "$SCRATCH/stream.sse" || red serve "stream never sent [DONE]"
ok "stream: SSE frames + [DONE] terminator"

kill -- -"$SPID" 2>/dev/null || true
wait "$SPID" 2>/dev/null || true
ok "server shut down"

echo "SMOKE GREEN: $pass cells | evidence: $SCRATCH"
