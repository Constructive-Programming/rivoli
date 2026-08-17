#!/usr/bin/env bash
# A SHADOW ARTIFACT: every file of a real one, symlinked, except its CONFIG, which gets one field
# rewritten. Prints the shadow's path on stdout.
#
# The config is `manifest.json` on a converted artifact and `config.json` on a raw snapshot —
# exactly the precedence `rivoli_artifact::schema` uses, resolved here the same way so a shadow
# cannot end up rewriting the file the engine does not read.
#
#   tests/shadow-artifact.sh <artifact-dir> <json-field> <value> [dest-dir]
#
# WHY THIS EXISTS, and it is the whole reason M13's gates are not vacuous.
#
# `--attn dsa` has an exact DENSE FAST PATH below `index_topk`, which this checkpoint ships at
# 2048: at or under that many cached positions, selecting `index_topk` rows IS selecting all of
# them, so the engine attends the whole prefix and the arithmetic is bit-for-bit the dense
# arithmetic. Every short `dsa` run therefore measures the dense path, and every short
# `dsa == dense` comparison is green for free — the trap this repo has recorded twice.
#
# Reaching 2049 real positions is not the answer here. GLM decodes at a few tokens per second,
# so it is hours of sole-tenant GPU per arm — and worse, GLM decode does not currently reproduce
# itself run to run at 512 tokens, let alone 2049 (docs/investigations/feature-wave.md), so an
# ids-identity gate is unprovable at any length that long whatever the row set does. Lowering
# `index_topk` instead moves the THRESHOLD down to where the engine is reproducible, which makes
# selection real at 32 tokens.
#
# Symlinks and not copies: this artifact is 660 GB. Only the config is a real file, and only
# one field of it differs — so the shadow shares every weight byte, every slab and the tokenizer
# with the original, and `--dump-ids` from the two is comparable by construction.
#
# NOT a substitute for a long real run. It changes the model's own selection width, so quality
# numbers off a shadow are about the shadow. What it gates is MECHANISM: that selection engages,
# that it survives batching, and that MTP over it is lossless.
set -euo pipefail

SRC=${1:?usage: shadow-artifact.sh <artifact-dir> <json-field> <value> [dest-dir]}
FIELD=${2:?missing json field}
VALUE=${3:?missing value}
DEST=${4:-$(mktemp -d "${TMPDIR:-/tmp}/shadow-artifact.XXXXXX")}

[ -d "$SRC" ] || { echo "no such artifact: $SRC" >&2; exit 1; }
if [ -f "$SRC/manifest.json" ]; then
    CFG=manifest.json
elif [ -f "$SRC/config.json" ]; then
    CFG=config.json
else
    echo "$SRC has neither manifest.json nor config.json" >&2
    exit 1
fi

mkdir -p "$DEST"
# Absolute source paths, so the shadow keeps working from any cwd.
SRCABS=$(cd "$SRC" && pwd)
# `find -mindepth 1 -maxdepth 1` and not `"$SRCABS"/*`: an unquoted glob omits dotfiles (dotglob
# is off by default), so the header's "every file" would have been a lie the moment an artifact
# grew one — and a shadow missing a file the engine reads fails somewhere far from here.
find "$SRCABS" -mindepth 1 -maxdepth 1 -print0 | while IFS= read -r -d '' f; do
    b=$(basename "$f")
    # An `if`, not `[ ... ] && continue`: bash does not exit on a failing AND-list, but this
    # script's job is being trusted, and an idiom that leans on that cornercase is not worth two
    # saved lines (same call as `smoke-glm.sh` makes).
    if [ "$b" != "$CFG" ]; then
        ln -sfn "$f" "$DEST/$b"
    fi
done

# The rewrite is `json.load` -> assign -> `json.dump`, which REFUSES a field that is not already
# there: a typo'd name would otherwise produce a shadow identical to the original and a cell that
# passes while testing nothing.
python3 - "$SRCABS/$CFG" "$DEST/$CFG" "$FIELD" "$VALUE" <<'PY'
import json, sys
src, dst, field, value = sys.argv[1:5]
cfg = json.load(open(src))
if field not in cfg:
    sys.exit(f"{src} has no field {field!r} — nothing would change")
try:
    cfg[field] = json.loads(value)
except json.JSONDecodeError:
    cfg[field] = value
json.dump(cfg, open(dst, "w"), indent=2)
PY

echo "$DEST"
