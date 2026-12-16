#!/usr/bin/env bash
# The W8A8 operator anchor's device arms (port doc docs/investigations/qwen4-35b-a3b-port.md §14 O1,
# X1 arms 2-3, O3's device plants), in O1's run form: static consent preflight outside the lock, then
# `run_arm` (flock + KFD/GTT witness from tests/gpu-witness.sh) around a network-unshared, env-cleared
# bwrap that runs the stack of record. Never builds anything; Triton compiles inside the arm by
# necessity (its target is the live device). Every arm gets a FRESH run directory, so HF_HOME,
# KERNELS_CACHE and the Triton cache start empty and the cache census reads only this arm's compiles.
#
#   w8a8-anchor.sh preflight                      static preflight on a throwaway run dir, then the arm's own
#                                                 sandbox line minus the device binds, driver --preflight-only
#                                                 (closed-environment check in the sandbox; no torch, no lock)
#   w8a8-anchor.sh golden <arm>                   goldens into $W/run/<arm>/out (X1 arm 2; arm 3 = again)
#   w8a8-anchor.sh plant <arm> grouped_mm|eager   a path-gate plant (O3); writes no golden
#   w8a8-anchor.sh plant <arm> capability --owner-item-6
#                                                 the capability patch (OWNER ITEM 6): refused without
#                                                 the flag, so withholding it is the default
#   w8a8-anchor.sh repeat <armA> <armB>           deviceless: every .bin of A byte-identical to B's
#
# Exit codes: run_arm's (2 setup, 3 arm discarded by the witness) and the driver's (2 refusal, 5 an uncaught
# exception, 1 a plant judged wrong); 4 on a repeat mismatch or an arm repeat cannot vouch for; 143/130/129 a
# TERM/INT/HUP of the launcher. Exit 1 is NOT unique to a plant verdict (a bwrap setup failure or an import
# failure before the driver's try also exits 1): `$W/run/<arm>/plant-verdict.json` exists only for a judged plant.
# Every device arm leaves its exit code in $W/run/<arm>/rc (an EXIT trap: run_arm's witness_join exits the
# script). On TERM/INT/HUP the launcher first kills its children (flock; bwrap --die-with-parent then takes the
# sandbox down) and exits non-zero, because without a signal trap bash runs the EXIT trap with $? = 0 (measured
# 2026-12-16). On any non-zero code the trap renames $W/run/<arm>/out to out.discarded. What holds after a
# SIGKILL of the launcher, which no trap sees: rc is never written, so `repeat` refuses that arm.
# No -e: the arm's code is captured (`|| rc=$?`) and mapped to the table above; -e would exit unrecorded.
set -uo pipefail

W=/var/cache/rivoli/scratch/qwen4-35b-w8a8
SHA=3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8
KDIR=$W/hub-kernel/$SHA
LIST=$W/hub-kernel/sha256-$SHA.txt
DRV=$W/drivers
PY=$W/venv-t38/bin/python
VENV_LOCK=$W/venv-build/t38-freeze.txt
# LOCK and SCRATCH are run_arm's contract with the sourcing script (tests/gpu-witness.sh).
# shellcheck disable=SC2034
LOCK=/var/run/sys-gpu.lock
SCRATCH=$W/probes/out
# shellcheck source=../../../tests/gpu-witness.sh
source "$(dirname "$0")/../../../tests/gpu-witness.sh"

# O1's environment table, one NAME=VALUE per entry; the run-dir entries are filled per arm. The closed
# set the preflight enforces is exactly this list plus LANG.
arm_env() { # $1 run dir
    local r=$1
    ENV_KV=(HIP_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DISABLE_KERNEL_MAPPING=1
        TRITON_KERNEL_DUMP=1 TRITON_PRINT_AUTOTUNING=1 TRITON_CACHE_AUTOTUNING=1 CC=/usr/bin/gcc
        PATH=/usr/bin:/bin LANG=C.UTF-8 "LOCAL_KERNELS=kernels-community/finegrained-fp8=$KDIR"
        "HF_HOME=$r/hf-home" "KERNELS_CACHE=$r/kernels-cache" "TRITON_HOME=$r/triton-home"
        "TRITON_CACHE_DIR=$r/triton-cache" "TRITON_DUMP_DIR=$r/triton-dump" "TMPDIR=$r/tmp"
        "HOME=$r/home" "XDG_CACHE_HOME=$r/xdg-cache" "XDG_CONFIG_HOME=$r/xdg-config")
    SETENV=()
    local kv
    for kv in "${ENV_KV[@]}"; do SETENV+=(--setenv "${kv%%=*}" "${kv#*=}"); done
}

# An arm name becomes a path component and a bwrap bind: one safe token, nothing else.
check_arm_name() { # $1 arm name
    [[ $1 =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || {
        echo "FAIL: arm name '$1' is not ^[A-Za-z0-9][A-Za-z0-9._-]*\$" >&2
        exit 2
    }
}

fresh_run_dir() { # $1 arm name -> RUN
    check_arm_name "$1"
    RUN=$W/run/$1
    if [ -e "$RUN" ] || [ -e "$SCRATCH/witness-$1" ]; then
        echo "FAIL: arm '$1' already has $RUN or a witness receipt; arm names are single-use" >&2
        exit 2
    fi
    mkdir -p "$RUN"/{home,tmp,hf-home,kernels-cache,triton-home,triton-cache,triton-dump,xdg-cache,xdg-config}
    arm_env "$RUN"
}

static_preflight() { # O1 checks 1-3 in the arm's own environment, with the system stdlib python
    env -i "${ENV_KV[@]}" /usr/bin/python3 -I -B "$DRV/w8a8_preflight.py" \
        --kernel-dir "$KDIR" --list "$LIST" --run-dir "$RUN"
    local rc=$?
    [ "$rc" = 0 ] || { echo "FAIL: static consent preflight exit $rc; no lock taken" >&2; exit 2; }
}

# The EXIT trap of a device arm: rc file, discard of a non-zero arm's out, and the post-arm GTT beside the
# pre-arm figure (a Vulkan tenant is invisible to KFD; a rise is judged by hand).
arm_exit() { # $1 the script's exit status
    local rc=$1 post
    echo "$rc" >"$RUN/rc"
    if [ "$rc" != 0 ] && [ -d "$RUN/out" ]; then
        mv "$RUN/out" "$RUN/out.discarded"
        echo "arm rc=$rc: $RUN/out renamed to out.discarded" >&2
    fi
    post=$(gtt_used)
    echo "arm GTT: pre-arm ${ARM_GTT:-unread} B, post-arm ${post:-unread} B (judge a rise by hand)" >&2
}

# A signal during the arm: take the arm's processes down, wait for them, then exit with the signal's code so the
# EXIT trap sees a non-zero status (it would read 0 otherwise).
arm_signal() { # $1 exit code
    pkill -TERM -P "$$" 2>/dev/null
    wait 2>/dev/null
    exit "$1"
}

# The sandbox line every driver run shares; the arguments are the device binds (none for the deviceless check).
# bwrap exports PWD for --chdir after --clearenv (observed 2026-12-16: the first golden arm was refused by
# the in-sandbox closed-environment check on exactly that variable), so env -u drops it before the driver.
sandbox_argv() { # $@ device binds -> SANDBOX
    SANDBOX=(bwrap --die-with-parent --clearenv --unshare-net --ro-bind / / --dev /dev "$@" --proc /proc
        --bind "$RUN" "$RUN" --chdir "$RUN/home" "${SETENV[@]}"
        /usr/bin/env -u PWD "$PY" -I -B "$DRV/w8a8_golden.py" --kernel-dir "$KDIR" --list "$LIST" --run-dir "$RUN"
        --lock "$VENV_LOCK")
}

device_arm() { # $1 arm, rest = driver arguments after the common ones
    local arm=$1 rc=0
    shift
    sandbox_argv --dev-bind /dev/kfd /dev/kfd --dev-bind /dev/dri /dev/dri
    trap 'arm_exit $?' EXIT
    trap 'arm_signal 143' TERM
    trap 'arm_signal 130' INT
    trap 'arm_signal 129' HUP
    static_preflight
    run_arm "$arm" "$SCRATCH/$arm.out" "$SCRATCH/$arm.err" "${SANDBOX[@]}" "$@" || rc=$?
    echo "arm '$arm' rc=$rc witness=$([ -s "$SCRATCH/witness-$arm" ] && echo NONEMPTY || echo CLEAN)" \
        "stdout=$SCRATCH/$arm.out stderr=$SCRATCH/$arm.err"
    return "$rc"
}

# An arm repeat may compare: a witness receipt that exists and is empty, and a recorded exit code of 0.
arm_vouched() { # $1 arm name
    local w=$SCRATCH/witness-$1 rcf=$W/run/$1/rc
    check_arm_name "$1"
    if [ ! -e "$w" ] || [ -s "$w" ]; then
        echo "FAIL: arm '$1' has no witness receipt or a non-empty one ($w)" >&2
        exit 4
    fi
    if [ "$(cat "$rcf" 2>/dev/null)" != 0 ]; then
        echo "FAIL: arm '$1' did not record exit 0 ($rcf: '$(cat "$rcf" 2>/dev/null)')" >&2
        exit 4
    fi
}

repeat_check() { # $1 $2 arm names; deviceless
    arm_vouched "$1"
    arm_vouched "$2"
    local a=$W/run/$1/out b=$W/run/$2/out f n=0 bad=0
    for f in "$a"/*.bin; do
        [ -e "$f" ] || break
        n=$((n + 1))
        cmp -s "$f" "$b/$(basename "$f")" || { echo "DIFFERS $(basename "$f")"; bad=$((bad + 1)); }
    done
    local nb
    nb=$(find "$b" -maxdepth 1 -name '*.bin' | wc -l)
    echo "repeat: examined $n files of $1, $2 holds $nb, differing $bad"
    [ "$n" -gt 0 ] && [ "$n" = "$nb" ] && [ "$bad" = 0 ] || exit 4
}

case "${1:-}" in
preflight)
    fresh_run_dir "preflight-$(date +%s)"
    static_preflight
    sandbox_argv # no device binds: --dev /dev holds no kfd or dri, so no lock (the driver refuses if it sees one)
    "${SANDBOX[@]}" --preflight-only || exit 2
    ;;
golden)
    fresh_run_dir "${2:?arm name}"
    device_arm "$2" --out "$RUN/out"
    ;;
plant)
    [ "${3:-}" != capability ] || [ "${4:-}" = --owner-item-6 ] || {
        echo "FAIL: the capability plant patches torch.cuda.get_device_capability (owner item 6); pass --owner-item-6 only on the owner's word" >&2
        exit 2
    }
    fresh_run_dir "${2:?arm name}"
    device_arm "$2" --plant "${3:?grouped_mm|eager|capability}"
    ;;
repeat)
    repeat_check "${2:?arm A}" "${3:?arm B}"
    ;;
*)
    sed -n '9,17p' "$0"
    exit 2
    ;;
esac
