#!/usr/bin/env bash
# The --prompt-store device gate: a prompt state restored from the database must continue
# exactly as the in-memory snapshot it was taken from. Never builds (§12); on-demand (GPU).
#
#   tests/prompt-store.sh <rivoli-binary> <url-file> <scratch-dir> [--expect-red]
#
# Each arm is one server lifetime under the flock with the contention witness
# (tests/gpu-witness.sh). R1 is a ~770-token prompt; R4 extends it by a reply and a question.
#   ctl  no store: R1 then R4. R4 takes the IN-MEMORY restore of R1's snapshot (reference).
#   a    store: R1 (fresh prefill; stores S1). a.R1 == ctl.R1 is the A-vs-A control.
#   b    store, new process: R4 must restore S1 FROM THE DATABASE, then prefill the suffix.
#   c    store, new process: R1 is an exact restore (saved token, no rows).
# GREEN: b.R4 == ctl.R4, c.R1 == ctl.R1, and both b and c logged a restore. --expect-red
# judges a planted binary (one that breaks the import): ctl still runs storeless and so stays
# the reference, and b or c must DIFFER from it.
# The binary's sha256 is part of the row key, so the gate runs a copy with 16 random bytes
# appended (an ELF ignores trailing bytes): every run starts from an empty key, and a row a
# previous run left can neither satisfy nor poison this one. Those rows age out of the
# model's LRU.
# Replies are compared as text, a lower bound on id divergence.
# Preconditions, neither checked up front: (1) the URL's database host resolves from where this
# runs. From rh-anine's host shell the cluster name does not, every store operation fails, and
# the gate ends VACUOUS after all four arms; port-forward instead (e.g. `kubectl -n ai
# port-forward svc/db 15432:5432`) and point a 0600 copy of the URL file at 127.0.0.1:15432.
# (2) RIVOLI_V41_ART, if set, names a hot copy: from NFS one 774-token prefill took 849 s
# (2026-12-19), past any window's timeout.
set -uo pipefail
bin=${1:?usage: prompt-store.sh <bin> <url-file> <scratch> [--expect-red]}
url=${2:?url file} SCRATCH=${3:?scratch dir} red=${4:-}
LOCK=/var/run/sys-gpu.lock
mkdir -p "$SCRATCH"
cp "$bin" "$SCRATCH/rivoli" && head -c 16 /dev/urandom >>"$SCRATCH/rivoli" || exit 2
bin=$SCRATCH/rivoli
# shellcheck source=tests/gpu-witness.sh
source "$(dirname "$0")/gpu-witness.sh"
# shellcheck source=tests/v41-snapshot.sh
source "$(dirname "$0")/v41-snapshot.sh"
model=$V41_SNAPSHOT port=18931
drafter=$model

python3 - "$SCRATCH" "$(dirname "$0")/../docs/00-orientation/TOUR.md" <<'PY'
import json, sys
d, tour = sys.argv[1], sys.argv[2]
s = {"role": "system", "content": open(tour).read()[:3000]}
q = {"role": "user", "content": "Summarize this tour in one sentence."}
a = {"role": "assistant", "content": "It describes a decode engine for models bigger than memory."}
q2 = {"role": "user", "content": "Name one of its design principles."}
json.dump({"messages": [s, q], "max_tokens": 32}, open(f"{d}/r1.json", "w"))
json.dump({"messages": [s, q, a, q2], "max_tokens": 32}, open(f"{d}/r4.json", "w"))
PY

# A server must never outlive the run: one holds ~86 GiB of GTT. serve's RETURN trap stops it on
# any return, but a TERM or INT sent to this script alone (a kill of its pid, a driver's
# `timeout --foreground`) never reaches serve's shell. So serve's shell (under flock) and the
# server (under serve) each die with their parent (`setpriv --pdeathsig`), and on exit this
# script kills its own children (flock and the witness loop), never the driver's process group.
# The server is still exiting when the script returns; it holds the lock until it is gone, so a
# driver should wait on the lock, not the script. Red-proofed deviceless 2026-12-19
# (gate-red-proofs.md §36).
trap 'pkill -P $$' EXIT

# serve <out-prefix> <url-file|none> <puts> <req>... : one server lifetime; waits for <puts>
# store writes (the writer is a background thread) before stopping the server.
serve() {
    local out=$1 u=$2 puts=$3 store=() srv i=0 r
    shift 3
    [ "$u" = none ] || store=(--prompt-store "$u")
    setpriv --pdeathsig TERM "$bin" "$model" --dspark "$drafter" --ctx 4096 --max-mem 84 --port $port "${store[@]}" \
        >"$out.server.log" 2>&1 &
    srv=$!
    trap 'kill $srv 2>/dev/null; wait $srv 2>/dev/null' RETURN
    for _ in $(seq 900); do
        curl -sf localhost:$port/v1/models >/dev/null && break
        kill -0 $srv 2>/dev/null || { echo "server died"; return 1; }
        sleep 1
    done
    for r in "$@"; do
        i=$((i + 1))
        curl -sf -m 1800 localhost:$port/v1/chat/completions -H 'content-type: application/json' \
            -d @"$r" >"$out.$i.json" || { echo "request $i failed"; return 1; }
    done
    for _ in $(seq 300); do
        [ "$(grep -c 'prompt store: kept\|prompt store: dropped' "$out.server.log")" -ge "$puts" ] && break
        sleep 1
    done
}
export -f serve
export bin model drafter port

# A just-stopped server's GTT is reclaimed a few seconds late; wait it out rather than
# discard the next arm as a ghost tenant (measured 2026-12-10: 89799 MiB still held at once).
arm() {
    local name=$1
    shift
    for _ in $(seq 120); do [ "$(gtt_used)" -lt $((1 << 30)) ] && break; sleep 1; done
    echo "== arm $name"
    run_arm "$name" "$SCRATCH/$name.out" "$SCRATCH/$name.err" setpriv --pdeathsig TERM bash -c 'serve "$@"' _ "$SCRATCH/$name" "$@" ||
        { echo "arm $name failed"; cat "$SCRATCH/$name.out"; exit 1; }
}
msg() { python3 -c 'import json,sys; m=json.load(open(sys.argv[1]))["choices"][0]["message"]; print(json.dumps([m.get("reasoning_content"), m.get("content")]))' "$1"; }
same() { [ "$(msg "$1")" = "$(msg "$2")" ] && echo "SAME   $1" || { echo "DIFFER $1"; msg "$1"; msg "$2"; return 1; }; }
restored() { grep -q "prompt store: restored" "$1" || { echo "VACUOUS: $1 never restored"; exit 1; }; }

arm ctl none 0 "$SCRATCH/r1.json" "$SCRATCH/r4.json"
arm a "$url" 1 "$SCRATCH/r1.json"
arm b "$url" 1 "$SCRATCH/r4.json"
arm c "$url" 0 "$SCRATCH/r1.json"
grep -h "PREFILL\|prompt store" "$SCRATCH"/{ctl,a,b,c}.server.log | sed -E 's/\x1b\[[0-9;]*m//g'
grep -q "start Fresh" "$SCRATCH/a.server.log" || { echo "VACUOUS: arm a did not prefill fresh"; exit 1; }
restored "$SCRATCH/b.server.log"
restored "$SCRATCH/c.server.log"
same "$SCRATCH/a.1.json" "$SCRATCH/ctl.1.json" || { echo "UNCALIBRATED: fresh runs disagree"; exit 1; }
ok=0
same "$SCRATCH/b.1.json" "$SCRATCH/ctl.2.json" || ok=1
same "$SCRATCH/c.1.json" "$SCRATCH/ctl.1.json" || ok=1
if [ "$red" = --expect-red ]; then
    [ $ok = 1 ] && { echo "RED as expected"; exit 0; }
    echo "PLANT NOT CAUGHT"; exit 1
fi
[ $ok = 0 ] && echo GREEN || echo RED
exit $ok
