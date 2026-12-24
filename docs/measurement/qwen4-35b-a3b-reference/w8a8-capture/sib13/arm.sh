#!/usr/bin/env bash
# One device arm of sib_w8a8_golden.py --arith w8a8, in the run form of crates/oracles/tests/w8a8-anchor.sh (closed
# environment, no network, fresh Triton/HF caches per arm) under run_arm (flock + witness). Never builds.
#   arm.sh preflight                                    static consent checks only: no torch, no lock, no device
#   arm.sh run <arm> <window> <bf16|fp32> <A:B> [CKPT]  arm names are single-use; output in golden/<w8a8-dtype>/
# Resume state changed by an arm the witness did not vouch for is put back (<window>.state.pre.pt).
set -uo pipefail
S=/var/cache/rivoli/scratch/qwen4-35b-work/sib13
W=/var/cache/rivoli/scratch/qwen4-35b-w8a8
REPO=/home/rhansen/orca/workspaces/rivoli/noddy
SHA=3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8
KDIR=$W/hub-kernel/$SHA; LIST=$W/hub-kernel/sha256-$SHA.txt
LOCK=/var/run/sys-gpu.lock; SCRATCH=$S/receipts   # run_arm's contract
source "$REPO/tests/gpu-witness.sh"
mkdir -p "$SCRATCH"

fresh() { # $1 arm -> RUN, KV
    [[ $1 =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "FAIL: arm name '$1'" >&2; exit 2; }
    RUN=$S/run/$1
    [ ! -e "$RUN" ] && [ ! -e "$SCRATCH/witness-$1" ] || { echo "FAIL: arm '$1' was used; names are single-use" >&2; exit 2; }
    mkdir -p "$RUN"/{home,tmp,hf-home,kernels-cache,triton-home,triton-cache,triton-dump,xdg-cache,xdg-config}
    KV=(HIP_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DISABLE_KERNEL_MAPPING=1 TRITON_KERNEL_DUMP=1
        TRITON_PRINT_AUTOTUNING=1 TRITON_CACHE_AUTOTUNING=1 CC=/usr/bin/gcc PATH=/usr/bin:/bin LANG=C.UTF-8
        "LOCAL_KERNELS=kernels-community/finegrained-fp8=$KDIR" "HF_HOME=$RUN/hf-home" "KERNELS_CACHE=$RUN/kernels-cache"
        "TRITON_HOME=$RUN/triton-home" "TRITON_CACHE_DIR=$RUN/triton-cache" "TRITON_DUMP_DIR=$RUN/triton-dump"
        "TMPDIR=$RUN/tmp" "HOME=$RUN/home" "XDG_CACHE_HOME=$RUN/xdg-cache" "XDG_CONFIG_HOME=$RUN/xdg-config")
    env -i "${KV[@]}" /usr/bin/python3 -I -B "$W/drivers/w8a8_preflight.py" --kernel-dir "$KDIR" --list "$LIST" --run-dir "$RUN" \
        || { echo "FAIL: static consent preflight; no lock taken" >&2; exit 2; }
}

case "${1:-}" in
preflight) fresh "preflight-$(date +%s)" ;;
run)
    arm=${2:?arm} win=${3:?window} dt=${4:?bf16|fp32} pos=${5:?A:B} ckpt=${6:-/swarm/storage/ai/rivoli/qwen38-flash-next-src}
    text=$REPO/tests/qwen-parity/$win.txt; [ -f "$text" ] || text=$REPO/tests/qwen-reference-$win-256.txt
    fresh "$arm"
    out=$S/golden/w8a8-$dt; st=$out/$win.state.pt; pre=$out/$win.state.pre.pt; none=$out/$win.state.pre.none
    mkdir -p "$out"
    restore() { # an unvouched arm leaves nothing behind
        if [ -e "$pre" ]; then mv -f "$pre" "$st"; elif [ -e "$none" ]; then rm -f "$st"; else return 0; fi
        rm -f "$none" "$out/$win".{ids,nll,top2,json,partial.nll}
        echo "state of $win put back to before the unvouched arm" >&2
    }
    restore # a launcher that was SIGKILLed
    if [ -e "$st" ]; then cp "$st" "$pre"; else : >"$none"; fi
    trap 'rc=$?; restore; echo "$rc" >"$RUN/rc"' EXIT
    trap 'pkill -TERM -P $$; wait; exit 143' TERM INT HUP
    setenv=(); for kv in "${KV[@]}"; do setenv+=(--setenv "${kv%%=*}" "${kv#*=}"); done
    rc=0
    source /var/cache/rivoli/scratch/qwen4-35b-work/gpu-turn.sh
    run_arm "$arm" "$SCRATCH/$arm.out" "$SCRATCH/$arm.err" bwrap --die-with-parent --clearenv --unshare-net --ro-bind / / \
        --dev /dev --dev-bind /dev/kfd /dev/kfd --dev-bind /dev/dri /dev/dri --proc /proc --bind "$RUN" "$RUN" --bind "$out" "$out" \
        --chdir "$RUN/home" "${setenv[@]}" /usr/bin/env -u PWD "$W/venv-t38/bin/python" -I -B "$S/sib_w8a8_golden.py" \
        --arith w8a8 --dtype "$dt" --ckpt "$ckpt" --corpus "$text" --out-dir "$out" --name "$win" \
        --positions "$pos" --kernel-dir "$KDIR" --list "$LIST" --run-dir "$RUN" || rc=$?
    rm -f "$pre" "$none" # run_arm returned: the witness was empty, so every saved position stands, a crash included
    echo "arm '$arm' rc=$rc witness CLEAN; stdout $SCRATCH/$arm.out stderr $SCRATCH/$arm.err"
    exit "$rc" ;;
*) sed -n 2,7p "$0"; exit 2 ;;
esac
