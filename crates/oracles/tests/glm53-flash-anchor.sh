#!/usr/bin/env bash
# **Regenerate the GLM-5.3-Flash anchor and compare it with the vendored files**: three tiny
# snapshots, their goldens, and the tolerance table with its defect matrix.
# `docs/measurement/glm53-flash-reference/anchor.md` is the record.
#
# Not a `cargo test`: it needs torch 2.13.0+cpu and transformers 5.26.0 in a virtual environment
# WITHOUT the `kernels` package. It needs no GPU and no lock, and takes about two minutes.
#
#     GLM53_ANCHOR_VENV=<venv> crates/oracles/tests/glm53-flash-anchor.sh <empty output directory>
#
# The driver refuses another version, instruction set or thread count, a reachable Hub kernel, a
# precondition a weight draw misses, and a defect that does not redden where it is declared to. To
# re-pin, copy the output over the vendored files and update the table's pin in `glm53_flash_anchor.rs`.
# The fourth cell, `fp8-2`, feeds the floors and is pinned by the table, but is not vendored.
set -euo pipefail

PY=${GLM53_ANCHOR_VENV:?set GLM53_ANCHOR_VENV to the venv holding torch+transformers}/bin/python
OUT=${1:?usage: glm53-flash-anchor.sh <empty output directory>}
TESTS=$(cd "$(dirname "$0")" && pwd)
source "$TESTS/anchor-lib.sh"

mkdir -p "$OUT"
[ -z "$(ls -A "$OUT")" ] || { echo "$OUT is not empty"; exit 2; }
HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2 \
    "$PY" -B "$TESTS/glm53_flash_anchor_driver.py" --out "$OUT"

fail=0
for cell in bf16-1 bf16-2 fp8-1; do
    vendored_check "$cell golden" "$OUT/glm53-flash-anchor-$cell.bin" "$TESTS/glm53-flash-anchor-$cell.bin"
    for part in config.json model.safetensors.index.json model-00001-of-00001.safetensors; do
        vendored_check "$cell $part" "$OUT/$cell/$part" "$TESTS/glm53-flash-tiny/$cell/$part"
    done
done
table=glm53-flash-anchor-tolerance.json
vendored_check "$table" "$OUT/$table" "$TESTS/$table"
exit $fail
