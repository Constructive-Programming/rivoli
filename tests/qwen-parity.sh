#!/usr/bin/env bash
# S7 parity window: Qwen3.8-Flash-Next against the pinned first-party 256-token TF window.
# Reference: tests/qwen-reference/sequential_golden.py, one input token per forward with
# use_cache=True, using the fixture headers' declared BF16-dequantized eager expert arithmetic.
#
#   tests/qwen-parity.sh [--expect-red[=FRAGMENT]] <artifact-dir> [max-mem-GiB]
#
# The gate scores EXACTLY tests/qwen-reference-window-256.txt, the powered extension of the
# original 64-token prefix after that window's dNLL interval proved underpowered. It requires
# exact argmax agreement except flips whose reference and engine top-2 SETS match and whose
# margins are each <= one bf16 ULP of their top logit (representation-level near-ties, not a
# tolerance). The paired dNLL 95% CI must lie inside +/-ln(1.01). A missing reference is RED,
# never a skip. The run must use a teacher-forcing release binary; TF_SCORING_NOT_BUILT is a
# setup error, not a model red.
#
# Red proof: corrupt one id in a copy of the reference and run
#   QWEN_PARITY_IDS=/path/to/wrong.ids tests/qwen-parity.sh --expect-red='argmax mismatch' DIR
# or perturb one reference NLL and expect 'dNLL'. The same red() classifier judges both modes.
# This gate NEVER builds. GPU arms use flock + KFD/GTT witnessing through tests/gpu-witness.sh.
# Exit: 0 green (or confirmed red), 1 RED, 2 setup error, 3 witness discard, 4 wrong red, 66 no lock.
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
CORPUS=${QWEN_PARITY_CORPUS:-$HERE/qwen-reference-window-256.txt}
REF_IDS=${QWEN_PARITY_IDS:-$HERE/qwen-reference-window-256.ids}
REF_NLL=${QWEN_PARITY_NLL:-$HERE/qwen-reference-window-256.nll}
REF_TOP2=${QWEN_PARITY_TOP2:-$HERE/qwen-reference-window-256.top2}
source "$HERE/scratch.sh"
SCRATCH=$(scratch_dir qwen-parity)

[ -x "$BIN" ] || { echo "FAIL: rivoli binary missing: $BIN" >&2; exit 2; }
[ -e "$LOCK" ] || { echo "FAIL: GPU lock file missing: $LOCK" >&2; exit 66; }
[ -d "$ARTIFACT" ] || { echo "FAIL: artifact dir missing: $ARTIFACT" >&2; exit 2; }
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

for f in "$CORPUS" "$REF_IDS" "$REF_NLL" "$REF_TOP2"; do
    [ -f "$f" ] || red setup "reference file missing: $f — a missing oracle is never a skip"
done
for f in "$REF_IDS" "$REF_NLL" "$REF_TOP2"; do
    grep -qF '# execution=sequential use_cache=True past_key_values, one input token per forward' "$f" ||
        red setup "reference is not sequential-cache first-party execution: $f"
    grep -qF '# expert_arithmetic=bf16-dequantized eager F.linear; no FP8 activation emulation' "$f" ||
        red setup "reference does not declare its BF16 expert arithmetic: $f"
    grep -qF 'rev=236dfdf285828023ca3bcd3f37366c58a3469b13' "$f" ||
        red setup "reference does not carry the full pinned model revision: $f"
done

echo "== cell: first-party 256-token TF parity window"
rc=0
run_arm qwen-parity "$SCRATCH/parity.out" "$SCRATCH/parity.err" \
    "$BIN" "$ARTIFACT" --max-mem "$MEM" --ctx 256 \
    --ppl "$CORPUS" --ppl-out "$SCRATCH/parity.nll" --ppl-ids-out "$SCRATCH/parity.ids" \
    --ppl-top2-out "$SCRATCH/parity.top2" || rc=$?
if [ "$rc" -ne 0 ]; then
    if grep -q 'TF_SCORING_NOT_BUILT' "$SCRATCH/parity.err" 2>/dev/null; then
        echo "FAIL: $BIN lacks teacher-forcing; build with --features teacher-forcing" >&2
        exit 2
    fi
    red parity "teacher-forced scoring failed rc=$rc — see parity.err"
fi

python3 - "$REF_IDS" "$REF_NLL" "$REF_TOP2" "$SCRATCH/parity.ids" "$SCRATCH/parity.nll" "$SCRATCH/parity.top2" <<'EOF' || red parity "non-near-tie argmax mismatch or dNLL outside the +/-ln(1.01) band"
import math, sys

def ids(path):
    return [int(x) for x in open(path, encoding='utf-8') if x.strip() and not x.startswith('#')]

def nlls(path):
    vals = [float(x) for x in open(path, encoding='utf-8') if x.strip() and not x.startswith('#')]
    assert all(math.isfinite(x) for x in vals), f'non-finite NLL in {path}'
    return vals

def top2(path):
    rows = [x.split() for x in open(path, encoding='utf-8') if x.strip() and not x.startswith('#')]
    out = []
    for pos, r in enumerate(rows):
        assert int(r[0]) == pos, f'{path}: position {r[0]} != {pos}'
        vals = [int(r[1]), float(r[2]), int(r[3]), float(r[4]), float(r[5])]
        assert all(math.isfinite(x) for x in (vals[1], vals[3], vals[4])), f'{path}: non-finite logit at {pos}'
        out.append(vals)
    return out

def bf16_ulp(x):
    x = abs(x)
    if x < 2.0 ** -126:
        return 2.0 ** -133
    return 2.0 ** (math.floor(math.log2(x)) - 7)

ref_ids, got_ids = ids(sys.argv[1]), ids(sys.argv[4])
assert len(ref_ids) == 256, f'reference ids={len(ref_ids)}, want 256'
ref_ids = ref_ids[:255]
assert len(got_ids) == 255, f'engine argmax ids={len(got_ids)}, want 255'
ref_top, got_top = top2(sys.argv[3]), top2(sys.argv[6])
assert len(ref_top) == len(got_top) == 255, 'top-2 rows must cover all 255 scored positions'
wrong = [(i, a, b) for i, (a, b) in enumerate(zip(ref_ids, got_ids)) if a != b]
bad = []
for i, ref_id, got_id in wrong:
    r, g = ref_top[i], got_top[i]
    same_pair = {r[0], r[2]} == {g[0], g[2]} == {ref_id, got_id}
    near = r[4] <= bf16_ulp(r[1]) and g[4] <= bf16_ulp(g[1])
    if not same_pair or not near:
        bad.append((i, ref_id, got_id, r, g))
assert not bad, f'non-near-tie argmax mismatch: {bad[:3]}'
ref, got = nlls(sys.argv[2]), nlls(sys.argv[5])
assert len(ref) == len(got) == 255, f'scored positions ref={len(ref)} got={len(got)}, want 255'
d = [b - a for a, b in zip(ref, got)]
mean = sum(d) / len(d)
sd = (sum((x - mean) ** 2 for x in d) / (len(d) - 1)) ** 0.5
half = 1.96 * sd / len(d) ** 0.5
band = math.log(1.01)
lo, hi = mean - half, mean + half
assert lo >= -band and hi <= band, f'dNLL mean={mean:+.8f} CI=[{lo:+.8f},{hi:+.8f}] outside +/-{band:.8f}'
print(f'   ok: {255-len(wrong)}/255 exact ids + {len(wrong)} near-tie flips; dNLL mean={mean:+.8f}, 95% CI=[{lo:+.8f},{hi:+.8f}]')
EOF

echo "PARITY GREEN: 1 cell | evidence: $SCRATCH"
