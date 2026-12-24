#!/usr/bin/env bash
# Launcher of driver.py, the scoring reference, in the run form of ../w8a8-model.sh: deviceless preflight outside the
# lock, gpu-turn.sh, then run_arm (flock + witness) around an env-cleared, network-less bwrap. Never builds.
#
#   launch.sh run <arm> <cells sha256>         every cell of cells.json that ../run-ref/<arm>/ does not hold, in one load;
#                                              the same command again does only what is missing. All held: exit 0, no lock.
#   launch.sh preflight <arm> <cells sha256>   deviceless: only the checks before the lock; leaves nothing
#   launch.sh selftest                         deviceless: make_cells.py, the merge below, driver.py; leaves nothing
#
# Exit: the driver's (0, 2 refusal, 3 tenant, 5 uncaught), run_arm's (2 setup, 3 discarded), 143/130/129 a signal.
# The device process writes only <arm>.run.<epoch>. With a clean witness its finished cells move into the arm, whatever
# ended the run; with a witnessed tenant (exit 3) nothing does. A run that did not end with 0 stays as <run>.rc<exit>.
set -uo pipefail

T=$(cd "$(dirname "$0")/.." && pwd)
W=/var/cache/rivoli/scratch/qwen4-35b-w8a8
SHA=3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8
KDIR=$W/hub-kernel/$SHA
NEED_KIB=$((109 << 20)) # driver.py NEED, which argues it and asks again under the lock
# shellcheck disable=SC2034  # LOCK and SCRATCH are run_arm's contract
LOCK=/var/run/sys-gpu.lock
SCRATCH=$T/run-ref/logs
# shellcheck source=/dev/null
source /home/rhansen/orca/workspaces/rivoli/noddy/tests/gpu-witness.sh

die() { echo "FAIL: $1" >&2; exit "${2:-2}"; }

new_run() { # $1 arm -> ARM ARMDIR RUN NAME SETENV; one launcher per arm, until its last child is gone
    [[ $1 =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ && $1 != logs ]] || die "arm name '$1'"
    ARM=$1 ARMDIR=$T/run-ref/$1
    NAME=$ARM.run.$(date +%s)
    RUN=$T/run-ref/$NAME
    local fd kv # fd is inherited on purpose: a sandbox that outlives a killed launcher still holds the arm
    mkdir -p "$SCRATCH" || die "cannot make $SCRATCH"
    exec {fd}>>"$ARMDIR.lock" || die "cannot open $ARMDIR.lock"
    /usr/bin/flock -w 10 "$fd" || die "arm $ARM is in use by another launcher (fuser -v $ARMDIR.lock)"
    mkdir "$RUN" && mkdir "$RUN"/{cells,home,tmp,hf-home,kernels-cache,triton-home,triton-cache,triton-dump,xdg-cache,xdg-config} ||
        die "cannot make $RUN"
    if [ -f "$ARMDIR/cache-manifest.json" ]; then # the driver holds the copy to the manifest
        cp -a "$ARMDIR/triton-cache/." "$RUN/triton-cache/" && cp "$ARMDIR/cache-manifest.json" "$RUN/" || die "cache copy failed"
    fi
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

sandbox() { # $1 device|none, $2 cells sha256, rest = driver arguments -> SANDBOX
    local binds=()
    [ "$1" = device ] && binds=(--dev-bind /dev/kfd /dev/kfd --dev-bind /dev/dri /dev/dri)
    SANDBOX=(bwrap --die-with-parent --clearenv --unshare-net --ro-bind / / --dev /dev "${binds[@]}" --proc /proc
        --bind "$RUN" "$RUN" --chdir "$RUN/home" "${SETENV[@]}"
        /usr/bin/env -u PWD "$W/venv-t38/bin/python" -I -B "$T/ref/driver.py" --kernel-dir "$KDIR"
        --list "$W/hub-kernel/sha256-$SHA.txt" --lock "$W/venv-build/t38-freeze.txt" --run-dir "$RUN" --arm "$ARM"
        --arm-dir "$ARMDIR" --cells-sha256 "$2" "${@:3}")
}

merge() { # the run's finished cells -> the arm, sets MERGED. The cache goes first, so an arm with cells has its manifest
    local c
    MERGED=0
    [ -f "$RUN/cache-manifest.json.new" ] || return 0 # written before the first cell
    mkdir -p "$ARMDIR/cells" || return 1
    if [ ! -f "$ARMDIR/cache-manifest.json" ]; then
        rm -rf "$ARMDIR/triton-cache"
        cp -a "$RUN/triton-cache" "$ARMDIR/triton-cache" && cp "$RUN/cache-manifest.json.new" "$ARMDIR/manifest.tmp" &&
            mv "$ARMDIR/manifest.tmp" "$ARMDIR/cache-manifest.json" || return 1
    fi
    for c in "$RUN"/cells/*/; do
        c=${c%/}
        [[ -f $c/cell.json && $c != *.partial ]] || continue
        echo "witness CLEAN arm=$ARM run=$NAME pipeline=fp32 gtt_before=${ARM_GTT:-unread} loadavg=${ARM_LOAD_BEFORE:-?}->${ARM_LOAD_AFTER:-?}" >"$c/witness.txt" &&
            mv -T "$c" "$ARMDIR/cells/${c##*/}" || return 1
        MERGED=$((MERGED + 1))
    done
}

settle() { # $1 exit status of the run -> RC, MERGED; the arm gains the run's cells or nothing
    RC=$1 MERGED=0
    local w=$SCRATCH/witness-$NAME
    [ ! -s "$w" ] || RC=3
    if [ "$RC" != 3 ] && [ -f "$w" ]; then # no witness file: the device was never reached
        merge || { echo "FAIL: merging $RUN into $ARMDIR stopped; what is left is in the run" >&2; [ "$RC" != 0 ] || RC=2; }
    fi
    if [ "$RC" = 0 ]; then rm -rf "$RUN"; else mv "$RUN" "$RUN.rc$RC"; fi
}

finish() { # EXIT trap of `run`
    settle "$1"
    echo "arm $ARM rc=$RC: $MERGED cells kept from this run, $(find "$ARMDIR/cells" -mindepth 1 -maxdepth 1 | wc -l) in $ARMDIR/cells"
    echo "$RC" >"$SCRATCH/$NAME.rc"
    exit "$RC"
}

on_signal() { # $1 exit code; bwrap --die-with-parent takes the sandbox down with its parent
    pkill -TERM -P "$$" 2>/dev/null
    wait 2>/dev/null
    exit "$1"
}

merge_selftest() { # merge() and settle() on made-up runs; runs in a subshell with its own directories
    local T SCRATCH ARM=M ARMDIR RUN NAME RC MERGED
    T=$(mktemp -d "$1/merge.XXXX") || return 1
    SCRATCH=$T ARMDIR=$T/M
    fake() { # $1 run name, $2 foreign tenant or '', rest = finished cells
        local c
        NAME=$1 RUN=$T/$1
        mkdir -p "$ARMDIR/cells" "$RUN/triton-cache/k" "$RUN/cells/w09-x.partial"
        echo "$1" >"$RUN/triton-cache/k/a"
        echo "manifest $1" >"$RUN/cache-manifest.json.new"
        printf '%s' "$2" >"$SCRATCH/witness-$1"
        for c in "${@:3}"; do mkdir "$RUN/cells/$c" && echo "$1" >"$RUN/cells/$c/cell.json"; done
    }
    arm_is() { # $1 what, $2 wanted "cells|manifest"
        local got
        got="$(ls "$ARMDIR/cells" | tr '\n' ' ')|$(cat "$ARMDIR/cache-manifest.json" 2>/dev/null)"
        [ "$got" = "$2" ] || { echo "MERGE SELF-TEST RED: $1: '$got', want '$2'" >&2; exit 1; }
        echo "merge: $1"
    }
    fake r1 'pid=1 cmd=foreign' w01-a && settle 0
    arm_is "witnessed tenant, nothing kept (rc $RC)" "|"
    [ "$RC" = 3 ] || exit 1
    fake r2 '' w01-a && settle 3
    arm_is "driver's tenant exit, nothing kept" "|"
    fake r3 '' w01-a && rm "$SCRATCH/witness-r3" && settle 2
    arm_is "no witness file, nothing kept" "|"
    fake r4 '' w01-a w02-b && settle 5
    arm_is "crash with a clean witness, finished cells and the cache kept" "w01-a w02-b |manifest r4"
    [ -s "$ARMDIR/cells/w01-a/witness.txt" ] && [ -d "$RUN.rc5" ] || exit 1
    fake r5 'pid=1 cmd=foreign' p1-c && settle 5
    arm_is "witnessed second run, the arm is untouched" "w01-a w02-b |manifest r4"
    fake r6 '' p1-c && settle 0
    arm_is "clean second run, its cell joins and the first cache stays" "p1-c w01-a w02-b |manifest r4"
    [ "$(cat "$ARMDIR/triton-cache/k/a")" = r4 ] && [ ! -e "$RUN" ] || exit 1
    rm -rf "${T:?}"
}

case "${1:-}" in
run | preflight)
    [[ ${3:-} =~ ^[0-9a-f]{64}$ ]] || die "want: $1 <arm> <sha256 of cells.json, as make_cells.py build printed it>"
    new_run "${2:?arm}"
    trap 'rm -rf "${RUN:?}"' EXIT # nothing worth keeping before the device
    mkdir -p "$ARMDIR/cells" || die "cannot make $ARMDIR"
    [ "$1" = run ] || trap 'rm -rf "${RUN:?}"; rmdir "$ARMDIR/cells" "$ARMDIR" 2>/dev/null' EXIT
    sandbox none "$3" --preflight-only
    rc=0
    "${SANDBOX[@]}" || rc=$?
    [ "$rc" != 10 ] || exit 0
    [ "$rc" = 0 ] || die "deviceless checks exit $rc; no lock taken" "$rc"
    [ "$1" = run ] || exit 0
    trap 'finish $?' EXIT
    trap 'on_signal 143' TERM
    trap 'on_signal 130' INT
    trap 'on_signal 129' HUP
    # Wait for the turn first: the arm before this one holds the memory the next line reads.
    source /var/cache/rivoli/scratch/qwen4-35b-work/gpu-turn.sh
    avail=$(awk '/^MemAvailable/{print $2}' /proc/meminfo)
    [ "$avail" -ge "$NEED_KIB" ] || die "MemAvailable $((avail >> 20)) GiB < $((NEED_KIB >> 20)) GiB; no lock taken"
    sandbox device "$3"
    run_arm "$NAME" "$SCRATCH/$NAME.out" "$SCRATCH/$NAME.err" "${SANDBOX[@]}" || rc=$?
    grep -E '^(TIMING (load|probe)|REFUSED|PEAKS|cast|module outputs|REFERENCE COMPLETE|FAIL|UNCAUGHT)' "$SCRATCH/$NAME.out" || true
    echo "rc=$rc stdout=$SCRATCH/$NAME.out stderr=$SCRATCH/$NAME.err"
    exit "$rc"
    ;;
selftest) # no device node in the sandbox, no lock
    env -i PATH=/usr/bin:/bin LANG=C.UTF-8 "TMPDIR=$T/ref" "$T/../d3a/venv/bin/python" -I -B "$T/ref/make_cells.py" selftest || exit $?
    new_run selftest
    trap 'rm -rf "${RUN:?}"' EXIT
    (merge_selftest "$RUN") || die "merge self-test" 1
    sandbox none selftest --self-test
    "${SANDBOX[@]}"
    ;;
*)
    sed -n '5,9p' "$0"
    exit 2
    ;;
esac
