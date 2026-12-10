#!/usr/bin/env bash
# The anchor regeneration scripts' shared steps: regenerating one (mode, salt) cell of the defect
# matrix, and the two verdicts glm's and glimmer's matrices print (k3 and qwen keep their own
# compare loops, which differ in shape). Sourced, never executed.
#
#   source "$(dirname "$0")/anchor-lib.sh"
#   begin_matrix <REPIN-variable-name> <the driver's preflight_env(…) call>
#   regen_cell <mode> <salt> <driver command up to --mode…>
#   vendored_check <label> <regenerated> <vendored>
#   defect_check <label> <clean> <defected>
#
# Extracted 2026-12-10: glm and glimmer each spelled the env check and both verdicts, k3 and qwen
# each spelled the regeneration loop.
#
# CONTRACT with the sourcing script: it has set PY and DRIVER (the python and the anchor driver),
# OUT (where the cells' goldens go) and, for regen_cell, the DEFECTS array. begin_matrix sets
# `fail=0`; a red verdict sets it to 1, and the script reports it and exits with it.

# The env is checked ONCE, up front, against the vendored goldens' recorded pins — and the
# script's REPIN variable skips the check entirely, because on a deliberate re-pin the vendored
# bytes are stale BY DEFINITION (per-cell preflight once exempted one cell of glimmer's matrix and
# left the rest to refuse the very run that would replace them). Then the matrix starts: `fail=0`.
begin_matrix() { # $1 the REPIN variable's NAME, $2 python calling the driver's preflight_env
    if [ -n "${!1:-}" ]; then
        echo "== $1 set: not checking this env against the vendored goldens"
    else
        "$PY" -c "
import sys; sys.path.insert(0, '$(dirname "$DRIVER")')
from $(basename "$DRIVER" .py) import preflight_env
$2"
    fi
    echo "== regenerating into $OUT"
    fail=0
}

regen_cell() { # $1 mode, $2 salt, rest = the driver command up to (not including) --mode
    local mode=$1 salt=$2 d
    shift 2
    for d in "${DEFECTS[@]}"; do
        "$@" --mode "$mode" --defect "$d" --salt "$salt" \
            --out "$OUT/gold-$mode-$salt-$d.bin" >/dev/null
    done
    echo "=== $mode $salt ==="
}

vendored_check() { # $1 label, $2 regenerated file, $3 its vendored twin
    if cmp -s "$2" "$3"; then
        echo "  $1  reproduces the vendored bytes"
    else
        echo "  $1  DIFFERS from $3 — find out why it moved before re-vendoring"
        fail=1
    fi
}

defect_check() { # $1 label, $2 clean golden, $3 the defect's golden; the driver's own verdict
    printf '  %-28s ' "$1"
    if "$PY" "$DRIVER" --compare "$2" "$3" 2>&1 | tr '\n' ' '; then
        echo
    else
        echo "  <== FAILED"
        fail=1
    fi
}
