#!/usr/bin/env bash
# Rebuild the environment of driver.py: the Qwen4 reference's lock with transformers 5.26.0 in place of 5.27.0. DOWNLOADS
# about 6.3 GiB (torch and triton-rocm from download.pytorch.org, the rest from PyPI): run it only with the user's consent.
# Needs no GPU: the sandbox has no device node and an empty home. preflight then holds every version to the lock.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=/var/cache/rivoli/scratch/glm53-flash/ref-capture
W=/var/cache/rivoli/scratch/qwen4-35b-w8a8 # uv and its CPython 3.12.13, as that reference used them
WHEEL=/var/cache/rivoli/scratch/qwen4-35b-work/tf-5.26.0/wheel/transformers-5.26.0-py3-none-any.whl
echo "2d004b7a9b721d2ce91cacdedc938215cdf5627a1cb4bf86a0e9c3d314a62dd1  $WHEEL" | sha256sum -c -
[ ! -e "$OUT/venv-t38" ] || { echo "FAIL: $OUT/venv-t38 exists" >&2; exit 2; }
mkdir -p "$OUT"/build/{home,tmp,uv-cache}
grep -v -E '^(torch|triton-rocm|transformers)==' "$HERE/t38-tf5260-freeze.txt" >"$OUT/build/rest.txt"
grep -E '^(torch|triton-rocm)==' "$HERE/t38-tf5260-freeze.txt" >"$OUT/build/rocm.txt"

boxed() {
    bwrap --die-with-parent --clearenv --ro-bind / / --dev /dev --proc /proc --tmpfs /home --bind "$OUT" "$OUT" --chdir "$OUT/build" \
        --setenv PATH /usr/bin:/bin --setenv HOME "$OUT/build/home" --setenv TMPDIR "$OUT/build/tmp" --setenv LANG C.UTF-8 \
        --setenv UV_CACHE_DIR "$OUT/build/uv-cache" --setenv UV_PYTHON_INSTALL_DIR "$W/uv-python" --setenv UV_NO_PROGRESS 1 \
        --setenv UV_PYTHON_PREFERENCE only-managed --setenv UV_LINK_MODE copy --setenv UV_PYTHON_DOWNLOADS never "$W/bin/uv" "$@"
}
boxed venv --python 3.12.13 "$OUT/venv-t38"
install=(pip install --python "$OUT/venv-t38/bin/python" --no-deps --only-binary ":all:")
boxed "${install[@]}" --index-url https://download.pytorch.org/whl/rocm7.2 -r "$OUT/build/rocm.txt"
boxed "${install[@]}" -r "$OUT/build/rest.txt"
boxed "${install[@]}" "$WHEEL"
boxed pip freeze --python "$OUT/venv-t38/bin/python" | sed 's/^transformers @ .*/transformers==5.26.0/' | diff "$HERE/t38-tf5260-freeze.txt" -
rm -rf "$OUT/build"
echo "environment equals the lock: $OUT/venv-t38"
