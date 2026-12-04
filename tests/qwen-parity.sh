#!/usr/bin/env bash
# S7 parity: Qwen3.8-Flash-Next against four independent first-party sequential TF windows.
# Reference: tests/qwen-reference/sequential_golden.py, one input token per forward with
# use_cache=True, using the fixture headers' declared BF16-dequantized eager expert arithmetic.
#
#   tests/qwen-parity.sh [--expect-red[=FRAGMENT]] <artifact-dir> [max-mem-GiB]
#
# The gate scores four 256-token windows (1,020 positions). The engine implements the
# checkpoint's dynamic FP8 activation quantization while the first-party eager reference uses
# BF16-dequantized experts, so exact argmax / one-BF16-ULP comparison is not a valid equivalence
# predicate: reduction-order differences can flip a router or logit near-tie. The gate therefore
# uses paired per-position dNLL. The pooled 95% CI must lie inside +/-ln(1.01), and its half-width
# must be smaller than that band (an underpowered sample is RED, never a pass). Engine ids/top-2
# are still recorded for diagnosis, but are not acceptance predicates. Missing references are RED.
#
# Red proof: copy the four fixture basenames into a scratch directory, perturb their NLLs, and run
#   QWEN_PARITY_FIXTURE_DIR=/path/to/copy tests/qwen-parity.sh --expect-red=dNLL DIR
# QWEN_PARITY_WINDOWS may name a space-separated subset for debugging; a subset that leaves the
# interval underpowered is RED. This gate NEVER builds. GPU arms use flock + KFD/GTT witnessing
# through tests/gpu-witness.sh. Exit: 0 green (or confirmed red), 1 RED, 2 setup error,
# 3 witness discard, 4 wrong red, 66 no lock.
set -euo pipefail

EXPECT_RED="" EXPECT_FRAG=""
case "${1:-}" in
    --expect-red=*) EXPECT_RED=1 EXPECT_FRAG=${1#--expect-red=}; shift ;;
    --expect-red) EXPECT_RED=1; shift ;;
esac
HERE=$(cd "$(dirname "$0")" && pwd)
BIN=${PARITY_BIN:-${CARGO_TARGET_DIR:-$HERE/../target}/release/rivoli}
ARTIFACT=${1:?usage: qwen-parity.sh [--expect-red[=FRAGMENT]] <artifact-dir> [max-mem-GiB]}
MEM=${2:-100}
LOCK=/var/run/sys-gpu.lock
FIXTURE_DIR=${QWEN_PARITY_FIXTURE_DIR:-$HERE}
read -r -a WINDOWS <<< "${QWEN_PARITY_WINDOWS:-qwen-reference-window-256 qwen-reference-code-256 qwen-reference-math-256 qwen-reference-narrative-256}"
source "$HERE/scratch.sh"
SCRATCH=$(scratch_dir qwen-parity)

[ -x "$BIN" ] || { echo "FAIL: rivoli binary missing: $BIN" >&2; exit 2; }
[ -e "$LOCK" ] || { echo "FAIL: GPU lock file missing: $LOCK" >&2; exit 66; }
[ -d "$ARTIFACT" ] || { echo "FAIL: artifact dir missing: $ARTIFACT" >&2; exit 2; }
[ "${#WINDOWS[@]}" -gt 0 ] || { echo "FAIL: no parity windows selected" >&2; exit 2; }
. "$HERE/gpu-witness.sh"

red() {
    if [ -n "$EXPECT_RED" ]; then
        if [ -n "$EXPECT_FRAG" ] && ! printf '%s' "$2" | grep -qF -- "$EXPECT_FRAG"; then
            echo "RED-PROOF FAILED: '$1' went red on '$2', not '$EXPECT_FRAG'" >&2
            exit 4
        fi
        echo "   RED (as the proof demanded) in '$1': $2"
        exit 0
    fi
    echo "PARITY RED in '$1': $2 — see $SCRATCH" >&2
    exit 1
}

for name in "${WINDOWS[@]}"; do
    for ext in txt ids nll; do
        f="$FIXTURE_DIR/$name.$ext"
        [ -f "$f" ] || red setup "reference file missing: $f — a missing oracle is never a skip"
    done
    for ext in ids nll; do
        f="$FIXTURE_DIR/$name.$ext"
        grep -qF '# execution=sequential use_cache=True past_key_values, one input token per forward' "$f" ||
            red setup "reference is not sequential-cache first-party execution: $f"
        grep -qF '# expert_arithmetic=bf16-dequantized eager F.linear; no FP8 activation emulation' "$f" ||
            red setup "reference does not declare its BF16 expert arithmetic: $f"
        grep -qF 'rev=236dfdf285828023ca3bcd3f37366c58a3469b13' "$f" ||
            red setup "reference does not carry the full pinned model revision: $f"
    done
done

for name in "${WINDOWS[@]}"; do
    echo "== cell: first-party sequential TF window $name"
    rc=0
    run_arm "qwen-parity-$name" "$SCRATCH/$name.out" "$SCRATCH/$name.err" \
        "$BIN" "$ARTIFACT" --max-mem "$MEM" --ctx 256 \
        --ppl "$FIXTURE_DIR/$name.txt" --ppl-out "$SCRATCH/$name.nll" \
        --ppl-ids-out "$SCRATCH/$name.ids" --ppl-top2-out "$SCRATCH/$name.top2" || rc=$?
    if [ "$rc" -ne 0 ]; then
        if grep -q 'TF_SCORING_NOT_BUILT' "$SCRATCH/$name.err" 2>/dev/null; then
            echo "FAIL: $BIN lacks teacher-forcing; build with --features teacher-forcing" >&2
            exit 2
        fi
        red parity "teacher-forced scoring failed rc=$rc for $name — see $name.err"
    fi
done

python3 - "$FIXTURE_DIR" "$SCRATCH" "${WINDOWS[@]}" <<'EOF' || red parity "dNLL equivalence failure — see pooled statistics above"
import math, pathlib, sys

fixture_dir = pathlib.Path(sys.argv[1])
scratch = pathlib.Path(sys.argv[2])
names = sys.argv[3:]
assert names and len(set(names)) == len(names), 'parity windows must be non-empty and unique'

def values(path):
    vals = [float(x) for x in open(path, encoding='utf-8') if x.strip() and not x.startswith('#')]
    assert all(math.isfinite(x) for x in vals), f'non-finite value in {path}'
    return vals

d = []
for name in names:
    ref_ids = values(fixture_dir / f'{name}.ids')
    got_ids = values(scratch / f'{name}.ids')
    ref = values(fixture_dir / f'{name}.nll')
    got = values(scratch / f'{name}.nll')
    assert len(ref_ids) == 256, f'{name}: reference ids={len(ref_ids)}, want 256'
    assert len(got_ids) == 255, f'{name}: engine ids={len(got_ids)}, want 255'
    assert len(ref) == len(got) == 255, f'{name}: scored positions ref={len(ref)} got={len(got)}, want 255'
    delta = [b - a for a, b in zip(ref, got)]
    mean = sum(delta) / len(delta)
    print(f'   {name}: N={len(delta)} mean dNLL={mean:+.8f}')
    d.extend(delta)

n = len(d)
assert n == 255 * len(names), f'scored positions={n}, want {255 * len(names)}'
mean = sum(d) / n
sd = (sum((x - mean) ** 2 for x in d) / (n - 1)) ** 0.5
half = 1.96 * sd / n ** 0.5
band = math.log(1.01)
lo, hi = mean - half, mean + half
print(f'   pooled: N={n} sd={sd:.8f} half-width={half:.8f} dNLL mean={mean:+.8f}, 95% CI=[{lo:+.8f},{hi:+.8f}]')
assert half < band, f'underpowered dNLL: N={n} half-width={half:.8f} >= +/-{band:.8f}'
assert lo >= -band and hi <= band, f'dNLL mean={mean:+.8f} CI=[{lo:+.8f},{hi:+.8f}] outside +/-{band:.8f}'
EOF

if [ -n "$EXPECT_RED" ]; then
    echo "RED-PROOF FAILED: parity stayed green" >&2
    exit 4
fi
echo "PARITY GREEN: ${#WINDOWS[@]} sequential windows | evidence: $SCRATCH"
