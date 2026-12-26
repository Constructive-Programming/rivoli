#!/usr/bin/env bash
# Launcher of driver.py, in the run form of the Qwen4-35B-A3B reference: a deviceless preflight outside the lock (it hashes
# the 328 GB checkpoint), then run_arm (flock + tenant witness) around an env-cleared, network-less bwrap. Never builds.
#
#   launch.sh tap                    one short text, every operator of the first layers. Run it first: it also measures
#   launch.sh tap <warps>x<stages>   the same with another launch configuration of the batched kernel, to compare
#   launch.sh windows                the 40 texts
#   launch.sh greedy <dir>           the engine's --dump-ids files in <dir> (absolute path), <name>.ids each
#   launch.sh preflight <mode> [dir] the checks before the lock only
#
# Exit: the driver's (0, 2 refusal, 5 uncaught) or run_arm's (2 setup, 3 foreign tenant). Files are kept in $OUT/<mode>.<epoch>
# after exit 0 with a clean witness; any other run stays as <run>.rc<exit>.
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
OUT=/var/cache/rivoli/scratch/glm53-flash/ref-capture/runs
VENV=/var/cache/rivoli/scratch/glm53-flash/ref-capture/venv-t38
W=/var/cache/rivoli/scratch/qwen4-35b-w8a8
SHA=3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8
KDIR=$W/hub-kernel/$SHA
# shellcheck disable=SC2034  # LOCK and SCRATCH are run_arm's contract
LOCK=/var/run/sys-gpu.lock
SCRATCH=$OUT/logs
# shellcheck source=/dev/null
source /home/rhansen/orca/workspaces/rivoli/noddy/tests/gpu-witness.sh

die() { echo "FAIL: $1" >&2; exit "${2:-2}"; }

new_run() { # $1 mode -> NAME, RUN, SETENV. The compiled kernels and tuning of the last clean run are reused.
    local kv
    NAME=$1.$(date +%s)
    RUN=$OUT/$NAME
    mkdir -p "$SCRATCH" "$RUN"/{home,tmp,hf-home,kernels-cache,triton-home,triton-cache,triton-dump,xdg-cache,xdg-config} ||
        die "cannot make $RUN"
    [ ! -d "$OUT/triton-cache" ] || cp -a "$OUT/triton-cache/." "$RUN/triton-cache/" || die "cache copy failed"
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

sandbox() { # $1 device|none, rest = driver arguments -> SANDBOX
    local binds=()
    [ "$1" = device ] && binds=(--dev-bind /dev/kfd /dev/kfd --dev-bind /dev/dri /dev/dri)
    SANDBOX=(bwrap --die-with-parent --clearenv --unshare-net --ro-bind / / --dev /dev "${binds[@]}" --proc /proc
        --bind "$RUN" "$RUN" --chdir "$RUN/home" "${SETENV[@]}"
        /usr/bin/env -u PWD "$VENV/bin/python" -I -B "$HERE/driver.py" "${@:2}" --kernel-dir "$KDIR"
        --list "$W/hub-kernel/sha256-$SHA.txt" --lock "$HERE/stack/t38-tf5260-freeze.txt" --run-dir "$RUN")
}

# shellcheck disable=SC2329  # the EXIT trap calls it
settle() { # $1 exit code of the run: keep a clean run's files and its kernels, set any other aside
    local cell
    if [ "$1" != 0 ]; then
        mv "$RUN" "$RUN.rc$1"
        return
    fi
    for cell in "$RUN"/cells/*/; do
        echo "witness CLEAN run=$NAME pipeline=fp32 gtt_before=${ARM_GTT:-unread} loadavg=${ARM_LOAD_BEFORE:-?}->${ARM_LOAD_AFTER:-?}" >"$cell/witness.txt"
    done
    rm -rf "$OUT/triton-cache" && cp -a "$RUN/triton-cache" "$OUT/triton-cache"
    find "$RUN" -mindepth 1 -maxdepth 1 ! -name cells -exec rm -rf {} +
}

only=
[ "${1:-}" != preflight ] || { only=1; shift; }
case "${1:-}:$#" in
tap:1 | windows:1) args=("$1") ;;
tap:2) args=(tap --batched-launch "$2") ;;
greedy:2) args=(greedy --engine-ids "$2") ;;
*) sed -n '5,9p' "$0"; exit 2 ;;
esac
[ -x "$VENV/bin/python" ] || die "no $VENV: stack/build-env.sh makes it, and it downloads, so ask the user first"
new_run "$1"
rc=0
sandbox none "${args[@]}" --preflight-only
"${SANDBOX[@]}" || rc=$?
if [ "$rc" != 0 ] || [ -n "$only" ]; then
    rm -rf "${RUN:?}"
    exit "$rc"
fi
sandbox device "${args[@]}"
trap 'settle $?' EXIT # run_arm exits by itself on a setup error or a foreign tenant
trap 'pkill -TERM -P $$; wait; exit 143' TERM INT HUP # bwrap --die-with-parent takes the sandbox down
run_arm "$NAME" "$SCRATCH/$NAME.out" "$SCRATCH/$NAME.err" "${SANDBOX[@]}" || rc=$?
grep -E '^(TIMING|PEAKS|plan:|REFUSED|REFERENCE COMPLETE|UNCAUGHT)' "$SCRATCH/$NAME.out"
echo "rc=$rc files=$RUN/cells stdout=$SCRATCH/$NAME.out stderr=$SCRATCH/$NAME.err"
exit "$rc"
