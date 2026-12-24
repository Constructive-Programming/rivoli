#!/usr/bin/env bash
# Launcher of w8a8_model.py: one cell per call, in the run form of crates/oracles/tests/w8a8-anchor.sh (deviceless
# preflight outside the lock, then run_arm = flock + KFD/GTT witness around an env-cleared, network-less bwrap).
#
#   w8a8-model.sh cell <arm> <cell> [--tap]   run one cell; the first call with a new arm name makes a fresh arm.
#                                             A complete, witnessed cell exits 0 without taking the lock.
#   w8a8-model.sh copy <new arm> <from arm>   deviceless: a new arm on a copy of another arm's Triton cache
#   w8a8-model.sh plant <arm> --owner-item-6  the capability plant (tiny checkpoint, no golden), in a fresh arm
#   w8a8-model.sh preflight <arm> <cell>      deviceless: only the checks before the lock
#   w8a8-model.sh compare replay|fresh <arm> <control arm> <cell>   deviceless: re-hash both cells, then compare the
#                                             data lines of .ids .nll .top2. replay: the control arm runs on a copy of
#                                             the first arm's cache; fresh (A'): each arm tuned its own.
#   w8a8-model.sh selftest                    deviceless: selftest.py; also makes the plant's tiny checkpoint
#
# Exit: the driver's (0, 1 plant wrong, 2 refusal, 5 uncaught), run_arm's (2 setup, 3 discarded), 4 compare differs,
# 143/130/129 a signal. A cell of a non-zero arm is renamed <cell>.discarded.<epoch>; a clean one gets witness.txt.
set -uo pipefail

T=$(cd "$(dirname "$0")" && pwd)
W=/var/cache/rivoli/scratch/qwen4-35b-w8a8
SHA=3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8
KDIR=$W/hub-kernel/$SHA
# w8a8_model.py NEED_CELL, which argues it and asks again under the lock; here it saves the wait.
NEED_KIB=$((85 << 20))
# shellcheck disable=SC2034  # LOCK and SCRATCH are run_arm's contract
LOCK=/var/run/sys-gpu.lock
SCRATCH=$T/out
# shellcheck source=/dev/null
source /home/rhansen/orca/workspaces/rivoli/noddy/tests/gpu-witness.sh

die() { echo "FAIL: $1" >&2; exit "${2:-2}"; }

arm_paths() { # $1 arm -> ARM RUN SETENV
    [[ $1 =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || die "arm name '$1'"
    ARM=$1 RUN=$T/run/$1
    local kv
    SETENV=()
    for kv in HIP_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DISABLE_KERNEL_MAPPING=1 \
        TRITON_KERNEL_DUMP=1 TRITON_PRINT_AUTOTUNING=1 TRITON_CACHE_AUTOTUNING=1 CC=/usr/bin/gcc PATH=/usr/bin:/bin \
        LANG=C.UTF-8 "LOCAL_KERNELS=kernels-community/finegrained-fp8=$KDIR" "HF_HOME=$RUN/hf-home" \
        "KERNELS_CACHE=$RUN/kernels-cache" "TRITON_HOME=$RUN/triton-home" "TRITON_CACHE_DIR=$RUN/triton-cache" \
        "TRITON_DUMP_DIR=$RUN/triton-dump" "TMPDIR=$RUN/tmp" "HOME=$RUN/home" "XDG_CACHE_HOME=$RUN/xdg-cache" \
        "XDG_CONFIG_HOME=$RUN/xdg-config"; do
        SETENV+=(--setenv "${kv%%=*}" "${kv#*=}")
    done
}

hold_arm() { # one launcher per arm, from before its first check until its last child is gone. The wait outlasts the
    # witness's `sleep 5`, which inherits the lock and outlives the previous cell by up to that.
    local fd # inherited on purpose: a sandbox that outlives a killed launcher still holds the arm
    mkdir -p "$T/run" || die "cannot make $T/run"
    exec {fd}>>"$T/run/$ARM.lock" || die "cannot open $T/run/$ARM.lock"
    /usr/bin/flock -w 10 "$fd" || die "arm $ARM is in use by another launcher (fuser -v $T/run/$ARM.lock)"
}

make_run_dir() {
    mkdir -p "$RUN"/{cells,home,tmp,hf-home,kernels-cache,triton-home,triton-cache,triton-dump,xdg-cache,xdg-config} \
        "$SCRATCH" || die "cannot make $RUN"
}

sandbox() { # $1 device|none, rest = driver arguments -> SANDBOX
    local binds=()
    [ "$1" = device ] && binds=(--dev-bind /dev/kfd /dev/kfd --dev-bind /dev/dri /dev/dri)
    SANDBOX=(bwrap --die-with-parent --clearenv --unshare-net --ro-bind / / --dev /dev "${binds[@]}" --proc /proc
        --bind "$RUN" "$RUN" --chdir "$RUN/home" "${SETENV[@]}"
        /usr/bin/env -u PWD "$W/venv-t38/bin/python" -I -B "$T/${SCRIPT:-w8a8_model.py}" --kernel-dir "$KDIR"
        --list "$W/hub-kernel/sha256-$SHA.txt" --lock "$W/venv-build/t38-freeze.txt" --run-dir "$RUN" --arm "$ARM"
        "${@:2}")
}

deviceless_checks() { # driver arguments -> 0 go on, 10 the cell is already complete, else exits
    local rc=0
    sandbox none "$@" --preflight-only
    "${SANDBOX[@]}" || rc=$?
    [ "$rc" = 0 ] || [ "$rc" = 10 ] || die "deviceless checks exit $rc; no lock taken" "$rc"
    return "$rc"
}

# EXIT trap of a device arm: a clean cell is vouched for and its cache manifest promoted, anything else set aside.
finish() { # $1 script status
    local rc=$1 done=$RUN/cells/$CELL
    if [ "$rc" = 0 ] && [ -f "$SCRATCH/witness-$NAME" ] && [ ! -s "$SCRATCH/witness-$NAME" ]; then
        [ ! -d "$done" ] || echo "witness CLEAN arm=$ARM cell=$CELL gtt_before=${ARM_GTT:-unread} loadavg=${ARM_LOAD_BEFORE:-?}->${ARM_LOAD_AFTER:-?}" >"$done/witness.txt"
        [ ! -f "$RUN/cache-manifest.json.new" ] || mv "$RUN/cache-manifest.json.new" "$RUN/cache-manifest.json"
    else
        rm -f "$RUN/cache-manifest.json.new"
        [ ! -d "$done" ] || mv "$done" "$done.discarded.$(date +%s)"
        [ ! -f "$RUN/plant-verdict.json" ] || mv "$RUN/plant-verdict.json" "$RUN/plant-verdict.json.discarded"
        echo "arm $ARM cell $CELL rc=$rc: nothing kept" >&2
    fi
    echo "$rc" >"$SCRATCH/$NAME.rc"
}

on_signal() { # $1 exit code; bwrap --die-with-parent takes the sandbox down with its parent
    pkill -TERM -P "$$" 2>/dev/null
    wait 2>/dev/null
    exit "$1"
}

device_arm() { # driver arguments
    local rc=0 avail
    # Wait for the turn first: the arm before this one holds the memory the next line reads.
    source /var/cache/rivoli/scratch/qwen4-35b-work/gpu-turn.sh
    avail=$(awk '/^MemAvailable/{print $2}' /proc/meminfo)
    [ "$avail" -ge "$NEED_KIB" ] || die "MemAvailable $((avail >> 20)) GiB < $((NEED_KIB >> 20)) GiB; no lock taken"
    sandbox device "$@"
    trap 'finish $?' EXIT
    trap 'on_signal 143' TERM
    trap 'on_signal 130' INT
    trap 'on_signal 129' HUP
    run_arm "$NAME" "$SCRATCH/$NAME.out" "$SCRATCH/$NAME.err" "${SANDBOX[@]}" || rc=$?
    grep -E '^(TIMING|REFUSED|PEAKS|CELL COMPLETE|E6.1|plant|FAIL)' "$SCRATCH/$NAME.out" || true
    echo "rc=$rc stdout=$SCRATCH/$NAME.out stderr=$SCRATCH/$NAME.err"
    exit "$rc"
}

case "${1:-}" in
cell | preflight)
    arm_paths "${2:?arm}"
    CELL=${3:?cell} NAME=$ARM.$CELL
    [[ $CELL =~ ^[a-z0-9-]+$ ]] || die "cell name '$CELL'"
    hold_arm
    [ -d "$RUN" ] || make_run_dir
    if [ -d "$RUN/cells/$CELL" ] && [ ! -f "$RUN/cells/$CELL/witness.txt" ]; then
        die "$RUN/cells/$CELL has no witness.txt: the launcher died before it could vouch for it. Move it away by hand"
    fi
    deviceless_checks --cell "$CELL" "${@:4}"
    [ $? = 10 ] && exit 0
    [ "$1" = preflight ] || device_arm --cell "$CELL" "${@:4}"
    ;;
copy)
    arm_paths "${3:?from arm}"
    from=$RUN
    hold_arm
    [ -f "$from/cache-manifest.json" ] || die "$from has no cache manifest"
    arm_paths "${2:?new arm}"
    hold_arm
    [ ! -e "$RUN" ] || die "$RUN exists"
    make_run_dir
    cp -a "$from/triton-cache/." "$RUN/triton-cache/" || die "copy failed"
    cp "$from/cache-manifest.json" "$RUN/" || die "copy failed"
    echo "arm $ARM: Triton cache copied from $from; the driver holds it to the manifest"
    ;;
plant)
    [ "${3:-}" = --owner-item-6 ] || die "the plant patches torch.cuda.get_device_capability; pass --owner-item-6"
    arm_paths "${2:?arm}"
    hold_arm
    [ ! -e "$RUN" ] || die "$RUN exists; a plant arm is single-use"
    make_run_dir
    CELL=plant-capability NAME=$ARM.plant-capability NEED_KIB=$((8 << 20))
    deviceless_checks --plant-capability "$T/tiny-fp8"
    device_arm --plant-capability "$T/tiny-fp8"
    ;;
compare)
    control=${2:?replay or fresh}
    arm_paths "${4:?control arm}"
    other=$RUN
    arm_paths "${3:?first arm}"
    [ -d "$RUN" ] && [ -d "$other" ] || die "no such arm: $RUN or $other"
    sandbox none --cell "${5:?cell}" --compare-with "$control" "$other"
    "${SANDBOX[@]}"
    ;;
selftest) # no device node in the sandbox, no lock
    arm_paths selftest
    hold_arm
    rm -rf "${RUN:?}"
    make_run_dir
    SCRIPT=selftest.py
    sandbox none
    "${SANDBOX[@]}" || exit $?
    [ -d "$T/tiny-fp8" ] || cp -r "$RUN/tiny-fp8" "$T/tiny-fp8"
    ;;
*)
    sed -n '5,15p' "$0"
    exit 2
    ;;
esac
