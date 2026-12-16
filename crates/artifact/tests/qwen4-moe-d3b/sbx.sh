#!/usr/bin/env bash
# D3b launcher: the bwrap form of docs/investigations/qwen4-35b-a3b-port.md section 5 ("D3:
# narrowed to one file", form item 3), the form the owner's D3b consent (2026-12-10) binds.
# Parameterised by paths and the reviewed hashes only; every other argument is fixed here.
#
#   sbx.sh <worktree> <venv> <driver-dir> <out-dir> <sha256 d3b_cases.py> <sha256 cases.json>
#
#   <worktree>    rivoli checkout holding the vendored reference dir and the D3a driver (bound ro)
#   <venv>        the coordinator-built venv, tiktoken only (form item 4); its interpreter must not
#                 resolve under /home, which the form's --tmpfs /home hides
#   <driver-dir>  directory of d3b_cases.py and cases.json (visible ro through / or the worktree)
#   <out-dir>     the ONE writable directory; may be a child of <driver-dir>, never equal to or a
#                 parent of <driver-dir>, <venv> or <worktree> (which would make them writable)
#   <sha256 ...>  the hashes the reviewer read (form item 1: pin-check before use)
#
# Order: every pin (encoder, driver, cases) is checked HERE before any interpreter starts; the
# driver checks the encoder again on the bytes it compiles. Inside: every namespace unshared (no
# network), / read-only, /tmp and /home empty tmpfs, the worktree re-bound read-only, the out-dir
# the only rw bind, the environment cleared to TIKTOKEN_CACHE_DIR= (form item 6) and LANG (bwrap
# adds PWD), cwd the out-dir (form item 5), python -I -B. The plan's line is kept literally;
# --clearenv/--setenv/--chdir are added, all narrowing.
set -euo pipefail

PIN=65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7

die() { echo "sbx.sh: $*" >&2; exit 2; }

[ "$#" -eq 6 ] || die "usage: sbx.sh <worktree> <venv> <driver-dir> <out-dir> <sha256 d3b_cases.py> <sha256 cases.json>"
wt=${1%/} venv=${2%/} drv=${3%/} out=${4%/} want_driver=$5 want_cases=$6
for p in "$wt" "$venv" "$drv" "$out"; do
    case $p in /*) ;; *) die "path must be absolute: $p" ;; esac
    [ -d "$p" ] || die "not a directory: $p"
done
for p in "$wt" "$venv" "$drv"; do
    case $p/ in "$out"/*) die "out-dir $out equals or contains $p: it would become writable" ;; esac
done
case $out/ in /tmp/*) die "out-dir under /tmp is a tmpfs inside the sandbox: $out" ;; esac
case $drv/ in "$wt"/*) ;; /tmp/*|/home/*) die "driver-dir under /tmp, or under /home outside the worktree, is hidden: $drv" ;; esac

ref=$wt/docs/measurement/qwen4-35b-a3b-reference
d3a=$wt/crates/artifact/tests/qwen4-moe-d3a
enc=$ref/encoding_qwen4.py.upstream
[ -x "$venv/bin/python" ] || die "no interpreter at $venv/bin/python"
pyreal=$(readlink -f -- "$venv/bin/python")
case $pyreal/ in /home/*|/tmp/*) die "interpreter resolves to $pyreal, hidden by the sandbox's tmpfs" ;; esac
[ -f "$d3a/d3a_ids.py" ] || die "D3a driver missing: $d3a/d3a_ids.py"

pin_check() {  # <file> <expected sha256>
    local sum
    sum=$(sha256sum -- "$1") || die "cannot hash $1"
    [ "${sum%% *}" = "$2" ] || die "$1: sha256 ${sum%% *} != pinned $2: refusing to launch"
}
pin_check "$enc" "$PIN"
pin_check "$drv/d3b_cases.py" "$want_driver"
pin_check "$drv/cases.json" "$want_cases"
echo "sbx.sh: pins OK (encoder $PIN, driver $want_driver, cases $want_cases); $(bwrap --version)"

exec bwrap --unshare-all --die-with-parent \
    --ro-bind / / --dev /dev --proc /proc --tmpfs /tmp --tmpfs /home \
    --ro-bind "$wt" "$wt" --bind "$out" "$out" \
    --clearenv --setenv TIKTOKEN_CACHE_DIR '' --setenv LANG C.UTF-8 --chdir "$out" \
    "$venv/bin/python" -I -B "$drv/d3b_cases.py" \
    --reference-dir "$ref" --d3a-dir "$d3a" --cases "$drv/cases.json" --out-dir "$out"
