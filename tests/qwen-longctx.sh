#!/usr/bin/env bash
# S7/S8 long-context acceptance gate: Qwen3.8-Flash-Next at 1M context (`--ctx 1048576`).
#
#   tests/qwen-longctx.sh [--expect-red[=FRAGMENT]] [--red-proof-truncate-block] \
#       <artifact-dir> [max-mem-GiB]
#
# Overrides, for another member or a smaller window (tests/qwen4-moe-longctx.sh); the defaults are
# the 1M gate above: LONGCTX_CTX (the prompt length and prefill floor follow it),
# LONGCTX_SENTENCES, LONGCTX_NGEN, LONGCTX_THINKS=1 (the member thinks first: the thought must end,
# and the needle is read after `</think>`), LONGCTX_ARTIFACT (when no <artifact-dir> is given),
# LONGCTX_NAME (scratch).
#
# What this gate proves (and what it refuses to accept):
#   1. `--ctx 1048576` is accepted AND a real 1M-token prompt is prefilled — NEVER accepts a
#      green that only proves the door accepted the flag. The count comes ONLY from the seam
#      log's completed-prefill line (`PREFILL (<label>): N tokens in ... s | M expert reads`,
#      `crates/engine/src/qwen/decode.rs`, label-agnostic here) and is asserted
#      `N >= MIN_PREFILL` (default 1,000,000, <= 1,048,576 - NGEN). The CLI's `BENCH ... | N
#      prompt + M generated` line is NOT accepted: that N is `bench_input`'s framed prompt
#      length, computed before the engine runs, so it proves what the CLI intended to send, not
#      what the engine prefilled.
#   2. Decode past the 1M prefill produces finite tokens and retrieves a deterministic needle
#      planted deep in the 1M-token haystack (10% depth, ~921k tokens before the query, so a
#      sliding-window or truncated KV/indexer cannot reach it).
#   3. Memory witness: samples GTT pre-arm (via `tests/gpu-witness.sh`), peak GTT / KFD tenant
#      witness during the arm, and records the observed prefill wall time and decode wall time
#      WITHOUT making a tok/s claim. The peak must clear a floor DERIVED from the artifact's own
#      config — `qsa_layers x 2 x CTX x (num_key_value_heads x head_dim) x 4` bytes, the f32 K/V
#      slab `QsaDeviceState` holds for the `full_attention` layers (~48 GiB at 1M) — because
#      "some GTT grew" is satisfied by the weight residency alone.
#   4. `LONGCTX_PROGRESS=1` appends `--progress`, requiring a binary built with `--features
#      trace`; the engine then logs each completed chunk with cumulative elapsed time and ETA.
#      This is the required observability for a retry after the 24-hour 2026-12-02 attempt.
#   5. Optional paired-NLL check: when `QWEN_REF_NLL` is provided, `QWEN_REF_CTX` must ALSO be
#      provided and numerically equal `CTX` — the 1M run activates YaRN scaling, so a reference
#      scored at another window is a different configuration and a dNLL against it measures the
#      rope change rather than a defect. The cell then scores the corpus at `--ctx 1048576` and
#      requires both a pre-registered scored-position count (`>= MIN_PPL_POS`, default 512) and a
#      paired-dNLL 95% CI inside `+/-ln(1.01)` so tiny/zero-width CIs cannot pass vacuously.
#      NEEDS `LONGCTX_BIN` BUILT WITH `--features teacher-forcing` (not a default feature): a
#      stock build refuses `--ppl` at the door with `TF_SCORING_NOT_BUILT`, which this cell
#      reports as a setup error (exit 2) rather than a red.
#
# **Red proof (P7 — required by S7/S8):**
#   Truncate the positional/KV index by one QSA indexer block (`indexer_compress_ratio = 4`
#   tokens, i.e. 1 block) — either:
#     (a) in the engine/indexer source (plant: `num_complete_blocks.saturating_sub(1)` or drop
#         the needle's block from the QSA indexer/KV range), rebuild outside the lock, and run:
#           tests/qwen-longctx.sh --expect-red='needle' <artifact-dir>
#         or `--expect-red='band'` on the paired-NLL comparison; OR
#     (b) `--red-proof-truncate-block`, which exercises the gate's own red-classification path by
#         replacing the needle payload in the haystack with `[BLOCK_TRUNCATED]` and setting
#         `EXPECT_FRAG` to the needle-cell failure fragment (`needle-retrieval:`), requiring the
#         needle check itself to redden rather than any earlier setup/exec failure.
#   NOTE: (b) proves the script's classifier and needle guard are live; (a) is the full
#   engine-side device red proof to run once the Qwen engine arm is merged and built.
#
# **This gate NEVER builds.** The `rivoli` (and optional `ppl`) binaries must arrive prebuilt
# outside the lock. All GPU arms run serially under `flock /var/run/sys-gpu.lock` with KFD + GTT
# contention witnessing (`tests/gpu-witness.sh`). `LONGCTX_BIN` must be built with
# `--features teacher-forcing` for cell 3 to run at all (`default = ["rocm"]` in
# `crates/cli/Cargo.toml`); the `ppl` comparison tool is a separate binary and needs nothing.
#
# Exit codes:
#   0  all cells green (or confirmed red under --expect-red)
#   1  gate RED (or --expect-red failed to redden)
#   2  setup error (missing binary/artifact/reference, usage)
#   3  arm discarded (foreign GPU tenant witnessed) — rerun
#   4  --expect-red reddened for the WRONG reason (did not match FRAGMENT)
#   66 GPU lock file missing
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
# The classifier (`red`, `cell`, `ok`, under GATE) and the --expect-red argument are
# tests/smoke-lib.sh's.
source "$HERE/smoke-lib.sh"
GATE=LONGCTX EXPECT_RED="" EXPECT_FRAG=""
RED_TRUNCATE_BLOCK=""
while :; do
    if expect_red_arg "${1:-}"; then shift; continue; fi
    case "${1:-}" in
        --red-proof-truncate-block)
            RED_TRUNCATE_BLOCK=1
            EXPECT_RED=1
            EXPECT_FRAG=${EXPECT_FRAG:-"needle-retrieval:"}
            shift
            ;;
        *) break ;;
    esac
done

BIN=${LONGCTX_BIN:-${CARGO_TARGET_DIR:-$HERE/../target}/release/rivoli}
PPL_TOOL=${PPL_TOOL:-${CARGO_TARGET_DIR:-$HERE/../target}/release/ppl}
ARTIFACT=${1:-${LONGCTX_ARTIFACT:?usage: qwen-longctx.sh [--expect-red[=FRAGMENT]] [--red-proof-truncate-block] <artifact-dir> [max-mem-GiB]}}
MEM=${2:-100}
LOCK=/var/run/sys-gpu.lock
PROGRESS=()
if [ "${LONGCTX_PROGRESS:-0}" = 1 ]; then
    PROGRESS=(--progress)
fi

# The 1M contract, unless LONGCTX_CTX names a smaller window.
CTX=${LONGCTX_CTX:-1048576}
SIZE=1M WHY_REF="the 1M run activates YaRN, so "
[ "$CTX" -eq 1048576 ] || { SIZE=$((CTX / 1024))k WHY_REF=""; }
# QSA indexer block size (`indexer_compress_ratio` in config.json = 4 tokens/block).
QSA_BLOCK_TOKENS=4
# Minimum prefill token count required to prove a real 1M prefill happened (refuses flag-only).
MIN_PREFILL=${LONGCTX_MIN_PREFILL:-$((CTX * 1000000 / 1048576))}
# Filler sentences, 23 tokens each: the prompt scales with the window.
SENTENCES=${LONGCTX_SENTENCES:-$((CTX * 44500 / 1048576))}
NGEN=${LONGCTX_NGEN:-32}
# Pre-registered equivalence band for paired dNLL comparison: +/- ln(1.01) = 0.00995033 nats.
BAND_NATS="0.009950330853168083"
# Pre-registered minimum scored-position count for paired-NLL so a tiny sample or n=1 zero-width
# CI cannot pass vacuously (default 512; matches >=700 tokens on tests/ppl-corpus.txt).
MIN_PPL_POS=${LONGCTX_MIN_PPL_POS:-512}

# Optional reference NLL file for paired-dNLL comparison at the pre-registered band, and the
# `--ctx` it was scored at. Both are required together: the 1M run activates YaRN, so a
# reference from another window is a different configuration (header item 4).
REF_NLL=${QWEN_REF_NLL:-}
REF_CTX=${QWEN_REF_CTX:-}
# Deterministic needle planted deep inside the 1M-token haystack (at ~10% depth, well outside
# QSA's 2048-token dense window and any short sliding window).
NEEDLE_KEY="RIVOLI-QWEN-1M-PASSKEY"
NEEDLE_VAL="739184625"

source "$HERE/scratch.sh"  # never /tmp: tests/scratch.sh
SCRATCH=$(scratch_dir "${LONGCTX_NAME:-qwen-longctx}")

[ -x "$BIN" ] || { echo "FAIL: rivoli binary missing: $BIN (build release binary outside the lock first)" >&2; exit 2; }
[ -e "$LOCK" ] || { echo "FAIL: GPU lock file missing: $LOCK" >&2; exit 66; }
[ -d "$ARTIFACT" ] || { echo "FAIL: artifact dir missing: $ARTIFACT" >&2; exit 2; }

# shellcheck source=tests/gpu-witness.sh
. "$HERE/gpu-witness.sh"

pass=0

# Peak GTT sampler: records "<GTT before the arm> <peak>", so the 1M prefill+decode's memory is
# witnessed rather than inferred. run_arm first waits for other tenants to leave; it creates its
# witness file after that wait, and a sample taken earlier would be theirs.
sample_peak_gtt() { # $1 = out file, $2 = target pid, $3 = the arm's witness file
    local before peak=0 cur
    until [ -e "$3" ] || ! kill -0 "$2" 2>/dev/null; do sleep 0.1; done
    before=$(gtt_used || true)
    while kill -0 "$2" 2>/dev/null; do
        cur=$(gtt_used || true)
        if [ -n "$cur" ] && [ "$cur" -gt "$peak" ]; then
            peak=$cur
        fi
        sleep 2
    done
    printf '%s %s\n' "${before:-0}" "$peak" >"$1"
}

# --- cell 1: build deterministic 1M-token haystack with planted needle ---------------
# Target ~1,023,500 tokens (~5.2 MB of deterministic non-repeating prose), measured with the
# shipped Qwen tokenizer: each generated sentence averages 23 BPE tokens. This keeps the prompt
# >= MIN_PREFILL (1,000,000) and <= CTX - NGEN (1,048,544). Under
# --red-proof-truncate-block the needle's VALUE is replaced with `[BLOCK_TRUNCATED]` in the
# haystack — a substitution, not a 4-token cut (the block arithmetic is the engine-side plant in
# header recipe (a)) — so the payload is absent and the needle cell must redden.
cell "generate-${SIZE,,}-haystack"
HAYSTACK="$SCRATCH/haystack-${SIZE,,}.txt"
python3 - "$HAYSTACK" "$NEEDLE_KEY" "$NEEDLE_VAL" "${RED_TRUNCATE_BLOCK:-0}" "$SENTENCES" <<'EOF'
import sys

out_path, key, val, red_trunc = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"

# Measured with the shipped Qwen tokenizer: 23 BPE tokens per sentence on average, so 44,500
# sentences yield 1,023,557 tokens including the needle and final question. Deterministic, no RNG,
# no clock, and inside [1,000,000, 1,048,544].
topics = [
    "memory", "bandwidth", "latency", "cache", "expert", "block", "stream",
    "kernel", "budget", "window", "index", "score", "token", "layer",
    "delta", "state", "residual", "router", "prefix", "shard",
]
total_sentences = int(sys.argv[5])
needle_at = total_sentences // 10  # 10% depth: at 1M, ~921k tokens before the query

with open(out_path, "w", encoding="utf-8") as f:
    for i in range(total_sentences):
        if i == needle_at:
            if red_trunc:
                # The needle's value is amputated, as a >=1-block indexer truncation leaves it.
                f.write(f"Record note: {key} is [BLOCK_TRUNCATED].\n")
            else:
                f.write(f"Record note: {key} is {val}.\n")
        t0 = topics[i % len(topics)]
        t1 = topics[(i + 5) % len(topics)]
        t2 = topics[(i + 11) % len(topics)]
        f.write(
            f"Entry {i:05d}: the {t0} subsystem transfers {t1} state across {t2} "
            f"boundaries while maintaining causal alignment.\n"
        )
    f.write(
        f"\nQuestion: What exact numeric value was recorded for {key}? "
        f"Reply with the digits only.\n"
    )
EOF
HAY_BYTES=$(wc -c <"$HAYSTACK")
ok "generated deterministic $SIZE haystack ($HAY_BYTES bytes, needle at ~10% depth)"

# --- cell 2: 1M prefill + decode + needle retrieval + memory witness -----------------
# Runs under flock + KFD/GTT contention witness. Records wall times without making any tok/s
# claim. Refuses to pass unless the engine actually prefilled >= MIN_PREFILL tokens.
cell "longctx-${SIZE,,}-prefill-decode-needle"
PEAK_GTT_FILE="$SCRATCH/peak-gtt.bytes"

# The 1M KV floor, DERIVED from the artifact's own config rather than picked. Sparse attention
# over a latent cache (`deepseek_sparse_attention`): per token and layer a bf16 latent row, and per
# pooled block one f32 index key (`crates/engine/src/glm53/geometry.rs::state_bytes`).
# The recurrent layers' state does not grow with the context. Qwen's
# `full_attention` (QSA) layers keep K and V in `QsaDeviceState` as f32, so the slab `--ctx CTX`
# must allocate is `qsa_layers x 2 x CTX x (num_key_value_heads x head_dim) x 4` bytes (~48 GiB
# at 2 x 256 x 12 x 1M). Requiring that growth is what makes the witness an oracle: "some GTT
# moved" is already satisfied by the weight residency alone. Parsed with the SAME rule the
# artifact loader uses (`crates/artifact/src/schema.rs::config_path`: manifest.json when present,
# else config.json), so the gate reads the file the engine reads.
read -r KV_FLOOR KV_WHAT < <(python3 - "$ARTIFACT" "$CTX" <<'EOF'
import json, os, sys

art, ctx = sys.argv[1], int(sys.argv[2])
path = os.path.join(art, "manifest.json")
if not os.path.exists(path):
    path = os.path.join(art, "config.json")
d = json.load(open(path, encoding="utf-8"))
t = d.get("text_config", d)
kinds = t.get("layer_types") or []
sparse = kinds.count("deepseek_sparse_attention")
if sparse:
    pool = int(t["index_kpool"])
    block = int(t["index_head_dim"]) * 4
    print(sparse * (ctx * int(t["kv_lora_rank"]) * 2 + ctx // pool * block), "bf16 latent and index over the sparse layers")
else:
    qsa = kinds.count("full_attention")
    assert qsa, f"{path}: no full_attention layer_types — cannot derive the QSA K/V floor"
    kv_width = int(t["num_key_value_heads"]) * int(t["head_dim"])
    print(qsa * 2 * ctx * kv_width * 4, "f32 K/V over the full_attention layers")
EOF
) && [ -n "$KV_FLOOR" ] || { echo "FAIL: could not derive the $SIZE KV floor from $ARTIFACT's config (manifest.json/config.json)" >&2; exit 2; }
[ -n "$KV_FLOOR" ] && [ "$KV_FLOOR" -gt 0 ] ||
    { echo "FAIL: derived $SIZE KV floor is empty or zero — the memory witness would be vacuous" >&2; exit 2; }
echo "   derived $SIZE KV floor: $((KV_FLOOR >> 20)) MiB ($KV_WHAT)"
rc=0
(
    run_arm "longctx-${SIZE,,}" "$SCRATCH/longctx.out" "$SCRATCH/longctx.err" \
        "$BIN" "$ARTIFACT" --max-mem "$MEM" --ctx "$CTX" \
        --prompt-file "$HAYSTACK" "${PROGRESS[@]}" --bench "$NGEN" --dump-ids "$SCRATCH/longctx.ids"
) &
ARM_PID=$!
sample_peak_gtt "$PEAK_GTT_FILE" "$ARM_PID" "$SCRATCH/witness-longctx-${SIZE,,}" &
GTT_PID=$!
wait "$ARM_PID" || rc=$?
# Wait for the sampler to exit ON ITS OWN: its loop ends when ARM_PID dies, and it writes the
# peak only after that loop. A `kill` here lands inside its `sleep 2` and loses the file, which
# turns the memory witness into a red on the instrument rather than on the tree.
wait "$GTT_PID" 2>/dev/null || true

# Propagate witness discard (rc=3) or setup error (rc=2) directly without classifying as RED.
if [ "$rc" -eq 3 ] || [ "$rc" -eq 2 ]; then
    exit "$rc"
fi
[ "$rc" -eq 0 ] || red "longctx-${SIZE,,}" "$SIZE prefill+decode failed rc=$rc — see longctx.err"

# Parse the engine's OWN completed-prefill count from the seam log
# (`PREFILL (<label>): N tokens in ... s | M expert reads`,
# `crates/engine/src/qwen/decode.rs`), label-agnostic. The CLI's `BENCH ... | N prompt + M
# generated` line is deliberately NOT a fallback: that N is `bench_input`'s framed prompt length,
# computed before the engine runs, so it reports what the CLI intended rather than what the
# engine prefilled.
NTOK=$(grep -oE 'PREFILL( \([^)]*\))?: [0-9]+ tokens' "$SCRATCH/longctx.err" |
    grep -oE '[0-9]+ tokens' | awk '{print $1}' | head -1 || true)
[ -n "$NTOK" ] ||
    red "longctx-${SIZE,,}" "stderr reported no 'PREFILL (<label>): N tokens' line — the completed prefill cannot be proven, and the CLI's own prompt count is not a substitute"
[ "$NTOK" -ge "$MIN_PREFILL" ] ||
    red "longctx-${SIZE,,}" "prefilled only $NTOK tokens (< $MIN_PREFILL) — flag acceptance alone is not a $SIZE green"
grep -qE "BENCH .*\| $NTOK prompt \+ " "$SCRATCH/longctx.err" ||
    red "longctx-${SIZE,,}" "prefilled $NTOK tokens, not the prompt length the CLI reports — the prompt was cut"
[ "$NTOK" -le $((CTX - NGEN)) ] ||
    red "longctx-${SIZE,,}" "prefilled $NTOK tokens, exceeding CTX-NGEN ($((CTX - NGEN)))"

# Verify finite decoded ids.
DEC_IDS=$(grep -vE '^#' "$SCRATCH/longctx.ids" || true)
DEC_COUNT=$(printf '%s\n' "$DEC_IDS" | grep -cE '^[0-9]+$' || true)
[ "${DEC_COUNT:-0}" -ge 1 ] ||
    red "longctx-${SIZE,,}" "expected >= 1 decoded token id after $SIZE prefill, got ${DEC_COUNT:-0}"
if grep -qiE '\b(nan|inf|-inf)\b' "$SCRATCH/longctx.err"; then
    red "longctx-${SIZE,,}" "non-finite value logged during $SIZE prefill/decode — see longctx.err"
fi

# Extract prefill and decode timings for the record (no tok/s claim).
PREFILL_S=$(grep -oE 'PREFILL( \([^)]*\))?: [0-9]+ tokens in [0-9.]+ ?s' "$SCRATCH/longctx.err" | head -1 || true)
DECODE_S=$(grep -oE 'DECODE: [0-9]+ tokens in [0-9.]+ ?s' "$SCRATCH/longctx.err" | head -1 || true)
read -r GTT_BEFORE PEAK_GTT <"$PEAK_GTT_FILE"
echo "   timing (recorded, no tok/s claim): ${PREFILL_S:-prefill=?} | ${DECODE_S:-decode=?}"
echo "   memory witness: GTT pre-arm=$((GTT_BEFORE >> 20)) MiB, peak=$((PEAK_GTT >> 20)) MiB, derived $SIZE KV floor=$((KV_FLOOR >> 20)) MiB"
# Below 1M the weights alone can exceed the K/V floor, so the growth proves nothing there.
MEMORY="memory witnessed"
[ "$CTX" -eq 1048576 ] || MEMORY="memory NOT examined below 1M"
[ "$CTX" -ne 1048576 ] || [ "$PEAK_GTT" -ge $((GTT_BEFORE + KV_FLOOR)) ] ||
    red "longctx-${SIZE,,}" "memory witness saw $(( (PEAK_GTT - GTT_BEFORE) >> 20 )) MiB of GTT growth, below the derived $SIZE KV floor $((KV_FLOOR >> 20)) MiB (pre=$((GTT_BEFORE >> 20)) MiB, peak=$((PEAK_GTT >> 20)) MiB) — the device did not allocate the $SIZE cache ($KV_WHAT)"

# Needle check: normalize prompt trailing newlines consistently before stripping the prompt prefix,
# and require the trimmed completion to equal NEEDLE_VAL exactly (never a substring match).
python3 - "$SCRATCH/longctx.out" "$HAYSTACK" "$NEEDLE_VAL" "${LONGCTX_THINKS:-0}" <<'EOF' || red "longctx-${SIZE,,}" "needle-retrieval: needle $NEEDLE_VAL NOT retrieved exactly in completion after $SIZE prefill (possible KV/indexer truncation by >= 1 block)"
import sys

out_text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
prompt_text = open(sys.argv[2], encoding="utf-8", errors="replace").read()
needle = sys.argv[3]

# Normalize trailing newlines on the prompt and stdout consistently:
# bench.rs prints `println!("{}{}", b.text, completion)` where `b.text` is the exact file text.
norm_prompt = prompt_text.rstrip("\r\n")
norm_out = out_text.rstrip("\r\n")
if norm_out.startswith(prompt_text):
    completion = norm_out[len(prompt_text):]
elif norm_out.startswith(norm_prompt):
    completion = norm_out[len(norm_prompt):]
else:
    raise AssertionError("stdout does not start with the normalized prompt prefix")

if sys.argv[4] == "1":
    _, closed, completion = completion.rpartition("</think>")
    assert closed, "the thought did not end inside the token budget"
trimmed = completion.strip()
assert trimmed == needle, (
    f"exact needle mismatch: want {needle!r}, got {trimmed[:200]!r}"
)
print("   needle retrieved exactly:", repr(trimmed))
EOF
ok "$SIZE prefill ($NTOK tokens) + decode ($DEC_COUNT ids) + exact needle retrieved + $MEMORY"

# --- cell 3: optional paired NLL comparison within pre-registered band ---------------
# When QWEN_REF_NLL is provided, score the same corpus at `--ctx 1048576` and compare paired dNLL
# against the pre-registered +/-ln(1.01) band, requiring at least MIN_PPL_POS scored positions so
# tiny/zero-width CIs cannot pass vacuously.
# **QWEN_REF_CTX is REQUIRED and must equal CTX.** The 1M run activates YaRN scaling, so a
# reference scored at another window is a different configuration and a dNLL against it measures
# the rope change, not a defect — an unprovenanced comparison is refused rather than scored.
# The engine half needs `LONGCTX_BIN` built with `--features teacher-forcing` (not a default
# feature); a stock build refuses `--ppl` at the door, and that is a setup error here, not a red.
if [ -n "$REF_NLL" ]; then
    cell "longctx-paired-dnll-band"
    [ -f "$REF_NLL" ] || red longctx-band "QWEN_REF_NLL set but missing: $REF_NLL"
    case "${REF_CTX:-}" in
        '' | *[!0-9]*)
            echo "FAIL: QWEN_REF_NLL is set but QWEN_REF_CTX is '${REF_CTX:-}' — set QWEN_REF_CTX=$CTX, the window the reference was scored at; a reference at an unstated ctx is an unprovenanced comparison" >&2
            exit 2
            ;;
    esac
    [ "$REF_CTX" -eq "$CTX" ] || {
        echo "FAIL: QWEN_REF_CTX=$REF_CTX but this gate scores at --ctx $CTX — ${WHY_REF}a reference from another window is a different configuration, not a baseline" >&2
        exit 2
    }
    [ -x "$PPL_TOOL" ] || { echo "FAIL: ppl tool missing: $PPL_TOOL" >&2; exit 2; }
    CORPUS=${LONGCTX_CORPUS:-$HERE/ppl-corpus.txt}
    [ -f "$CORPUS" ] || { echo "FAIL: corpus missing: $CORPUS" >&2; exit 2; }
    rc=0
    run_arm longctx-ppl "$SCRATCH/ppl.out" "$SCRATCH/ppl.err" \
        "$BIN" "$ARTIFACT" --max-mem "$MEM" --ctx "$CTX" \
        --ppl "$CORPUS" --ppl-out "$SCRATCH/longctx.nll" || rc=$?
    if [ "$rc" -ne 0 ] &&
        grep -qF "teacher-forced scoring (--ppl) is not in this" "$SCRATCH/ppl.err" 2>/dev/null; then
        echo "FAIL: $BIN was built without --features teacher-forcing, so --ppl refuses at the door (TF_SCORING_NOT_BUILT); rebuild LONGCTX_BIN with that feature" >&2
        exit 2
    fi
    [ "$rc" -eq 0 ] || red longctx-band "--ppl at --ctx $CTX failed rc=$rc — see ppl.err"
    "$PPL_TOOL" "$REF_NLL" "$SCRATCH/longctx.nll" >"$SCRATCH/ppl-report.txt" 2>&1 ||
        red longctx-band "ppl comparison failed — see ppl-report.txt"
    # Check scored-position count >= MIN_PPL_POS and paired dNLL 95% CI inside +/- BAND_NATS.
    python3 - "$REF_NLL" "$SCRATCH/longctx.nll" "$BAND_NATS" "$MIN_PPL_POS" <<'EOF' || red longctx-band "paired dNLL failed pre-registered count or +/-ln(1.01) band"
import math, sys

def load(p):
    vals = []
    for line in open(p):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        vals.append(float(s))
    return vals

ref = load(sys.argv[1])
got = load(sys.argv[2])
band = float(sys.argv[3])
min_pos = int(sys.argv[4])
assert len(ref) == len(got), f"length mismatch: ref={len(ref)} got={len(got)}"
n = len(ref)
assert n >= min_pos, f"scored positions n={n} < pre-registered minimum {min_pos}"
diffs = [g - r for g, r in zip(got, ref)]
mean = sum(diffs) / n
sd = math.sqrt(sum((d - mean) ** 2 for d in diffs) / (n - 1))
se = sd / math.sqrt(n)
lo, hi = mean - 1.96 * se, mean + 1.96 * se
print(f"   paired dNLL: n={n} (min={min_pos}) mean={mean:+.6f} 95% CI=[{lo:+.6f}, {hi:+.6f}] band=+/-{band:.6f}")
assert math.isfinite(lo) and math.isfinite(hi), f"non-finite CI [{lo}, {hi}]"
assert abs(lo) <= band and abs(hi) <= band, f"CI [{lo:+.6f}, {hi:+.6f}] outside +/-{band:.6f}"
EOF
    ok "paired dNLL at --ctx $CTX within +/-ln(1.01) band (>= $MIN_PPL_POS positions)"
fi
# Note the QSA block-truncation red-proof recipe in the output for auditability.
echo "   red-proof note: truncating QSA positional/KV index by 1 block ($QSA_BLOCK_TOKENS tokens) must redden longctx-${SIZE,,} or longctx-band"

if [ -n "$EXPECT_RED" ]; then
    echo "RED-PROOF FAILED: every cell came out green under --expect-red — the gate cannot see the planted defect." >&2
    exit 1
fi

echo "LONGCTX GREEN: $pass cells | ctx=$CTX prefill=$NTOK | evidence: $SCRATCH"
