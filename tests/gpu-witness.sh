#!/usr/bin/env bash
# Shared GPU-arm discipline for the on-demand device gates: the flock, the contention
# witness, and the GTT baseline. Sourced, never executed.
#
#   source "$(dirname "$0")/gpu-witness.sh"
#   run_arm <name> <stdout-file> <stderr-file> <cmd...>   # returns the arm's rc
#
# **Extracted from parity-glm.sh on 2026-08-16, when ppl-gates.sh needed the same three
# functions.**
#
# CONTRACT with the sourcing script: it must have set `LOCK` (the flock path) and
# `SCRATCH` (a writable dir for the per-arm witness files) before calling `run_arm`, and
# it inherits these exit codes:
#   2  setup error   3  arm discarded (foreign GPU tenant witnessed) — rerun
# Both are parity-glm.sh's own numbering, kept so the two gates classify alike.

# The flock is advisory and other tenants skip it, so every arm carries a witness: KFD
# tenants sampled every 5 s while the arm runs. Ours is identified by DESCENT from the
# arm's own pid — never by binary path, because on this shared machine a peer agent may
# run the identical binary, and a path whitelist would wave it through (the exact
# false-green the witness exists to prevent). Each entry is resolved against /proc before
# being believed (the empty-dir/phantom trap: `ls` on an empty KFD dir returned the
# literal string "(empty)" and was twice read as a stale holder).
descends_from() { # $1 = candidate pid, $2 = ancestor pid
    local p=$1
    while [ "$p" -gt 1 ] 2>/dev/null; do
        [ "$p" = "$2" ] && return 0
        p=$(awk '/^PPid:/{print $2}' "/proc/$p/status" 2>/dev/null) || return 1
        [ -n "$p" ] || return 1
    done
    return 1
}

witness() { # $1 = out-file, $2 = arm pid; runs until killed
    # The arm creates the file once it holds the lock. Until then the tenant on the device is the
    # lock's rightful holder (2026-12-25: such a holder had discarded three arms queued behind it).
    until [ -e "$1" ]; do sleep 0.1; done
    while :; do
        find /sys/class/kfd/kfd/proc/ -mindepth 1 -maxdepth 1 -printf '%f\n' 2>/dev/null |
            while read -r p; do
                [ -d "/proc/$p" ] || continue
                descends_from "$p" "$2" && continue
                cmd=$(tr '\0' ' ' <"/proc/$p/cmdline" 2>/dev/null) || true
                echo "pid=$p cmd=${cmd:-?}" >>"$1"
            done
        sleep 5
    done
}

gtt_used() { # KFD is blind to Vulkan tenants (llama-swap once held 1.6 GB with zero KFD
    # entries), so the pre-arm baseline reads the allocator itself.
    #
    # **Prints nothing when no sysfs file matched, and that is the point.** The glob
    # summed with `awk '{s+=$1} END {print s+0}'` yields a bare `0` for "no tenant" AND
    # for "the path is wrong" — an unarmed guard that reads as a clean box. It has
    # already been read that way once: `docs/measurement/baseline-2026-08-16.md` records
    # two arms taken with "the GTT sysfs read was empty on this kernel (the card index
    # moved)", i.e. against a guard that could not fire. (Re-checked 2026-08-16 on this
    # box: `/sys/class/drm/card0/device/mem_info_gtt_used` exists and reads 18673664
    # idle, so whatever was seen then is not the state now — which is exactly why the
    # distinction must be structural rather than remembered.) `run_arm` turns the empty
    # answer into a setup refusal.
    local f n=0 s=0 v
    for f in /sys/class/drm/card*/device/mem_info_gtt_used; do
        [ -r "$f" ] || continue
        v=$(cat "$f" 2>/dev/null) || continue
        case $v in '' | *[!0-9]*) continue ;; esac
        s=$((s + v))
        n=$((n + 1))
    done
    [ "$n" -gt 0 ] && echo "$s"
}

host_load() { # 1-minute loadavg, the HOST-tenant witness.
    # **The KFD witness is blind to everything that is not on the GPU, and this box's
    # decode is heavily host-bound** — routing, pool submit and staging run on the decode
    # thread and the fetch reaper is its own thread on io_uring, so a CPU/NFS tenant steals
    # from the critical path without ever appearing in /sys/class/kfd. Measured 2026-08-17:
    # a `convert_k3` repack held two processes at ~240% CPU each (loadavg 7.31 on 32 cores)
    # while an arm of this gate reported 1.84 tok/s against a 2.58 baseline. Nothing in the
    # GPU witness saw it, and the arm passed its (ratio-based) gate while producing an
    # absolute number that cannot be compared to anything.
    #
    # Recorded, never DISCARDED: on a shared box a long repack is legitimate work that must
    # not veto every measurement, and the honest response is to make the number carry the
    # conditions it was taken under. Linux loadavg counts uninterruptible-sleep tasks, so
    # I/O contention shows here too, which is the kind this actually catches.
    awk '{print $1}' /proc/loadavg 2>/dev/null || echo "?"
}

# The pre-arm refusals every witnessed arm owes. It waits for the lock but does not keep it, so an
# unarmed box costs no device time. Sets ARM_GTT (bytes) for the caller's report.
arm_guards() { # $1 = arm name
    # The witness half gets the same refusal the GTT half has, for the same reason: `witness`
    # silences `find`'s failure, so a missing/renamed KFD node records nothing and the arm
    # passes with an empty witness file — an unarmed guard that reads exactly like a clean box
    # (see `gtt_used`'s note).
    if [ ! -d /sys/class/kfd/kfd/proc ]; then
        echo "FAIL: /sys/class/kfd/kfd/proc is not a directory — the KFD contention witness is UNARMED, and an unarmed guard reads exactly like a clean box. Find the KFD node before taking any number." >&2
        exit 2
    fi
    # The driver frees an arm's memory some time after that arm's lock is released (89,799 MiB still
    # held at once 2026-12-10, 36,941 MiB 2026-12-22). So wait for the lock, then up to two minutes for
    # the memory; what stays longer belongs to a tenant.
    /usr/bin/flock "$LOCK" true
    local tries=120
    while ARM_GTT=$(gtt_used) && [ "$ARM_GTT" -gt $((1 << 30)) ] && [ "$((tries--))" -gt 0 ]; do sleep 1; done
    [ "$tries" -eq 120 ] || echo "   arm '$1': waited about $((120 - tries)) s for the last tenant's GTT"
    if [ -z "$ARM_GTT" ]; then
        echo "FAIL: no readable mem_info_gtt_used under /sys/class/drm/card*/device — the ghost-tenant guard is UNARMED, and an unarmed guard reads exactly like a clean box. Find the node (the card index moves) before taking any number." >&2
        exit 2
    fi
    # 1 GiB. **Was 2 GiB, inherited from parity-glm.sh, and it sat ABOVE the incident it
    # cites** (both reviews, 2026-08-16): the comment on `gtt_used` argues the guard from
    # llama-swap holding 1.6 GB with zero KFD entries, and 1.6e9 < 2^31 — a repeat of the
    # exact event this exists for would have passed. Derivation of the replacement: idle on
    # this box reads 18,673,664 B (~17.8 MiB, measured 2026-08-16), so 1 GiB is 57x idle —
    # loose enough that a just-exited arm's un-reclaimed teardown does not flap the gate
    # into a rerun — and it is below the one ghost tenant on record, which is the bound
    # that matters.
    if [ "$ARM_GTT" -gt $((1 << 30)) ]; then
        echo "DISCARD arm '$1': $((ARM_GTT >> 20)) MiB GTT still held after a wait of two minutes — a ghost tenant (Vulkan/llama-swap?) KFD cannot see" >&2
        exit 3
    fi
}

# A foreign tenant at ANY point in the arm's life voids the arm: a rerun (exit 3), not a verdict.
witness_join() { # $1 = arm name, $2 = witness file
    if [ -s "$2" ]; then
        echo "DISCARD arm '$1': foreign GPU tenant witnessed:" >&2
        sort -u "$2" >&2
        exit 3
    fi
}

run_arm() { # $1 = arm name, $2 = stdout file, $3 = stderr file, rest = command.
    # The arm's streams are redirected HERE, on the flock'd command only, so DISCARD
    # diagnostics reach the terminal instead of being buried in the arm's log.
    local wfile="$SCRATCH/witness-$1" wpid apid rc=0
    arm_guards "$1"
    rm -f "$wfile"
    ARM_LOAD_BEFORE=$(host_load)
    # The REAL binary: the agent harness also has an in-process `flock` builtin whose synthetic
    # job id is not an OS pid, and this witness's /proc ancestry check depends on the real one.
    /usr/bin/flock "$LOCK" sh -c ': >"$0"; exec "$@"' "$wfile" "${@:4}" >"$2" 2>"$3" &
    apid=$!
    witness "$wfile" "$apid" &
    wpid=$!
    wait "$apid" || rc=$?
    kill "$wpid" 2>/dev/null || true
    wait "$wpid" 2>/dev/null || true
    ARM_LOAD_AFTER=$(host_load)
    echo "   arm '$1': host loadavg ${ARM_LOAD_BEFORE} -> ${ARM_LOAD_AFTER} (32 cores), GTT $((ARM_GTT >> 20)) MiB pre-arm"
    witness_join "$1" "$wfile"
    return "$rc"
}
