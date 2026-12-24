# Sourced by this port's device launchers before run_arm: one waiter at a time, so an arm's witness starts on a free lock.
# The queue lock is held until the sourcing shell and its children exit.
exec {GPU_TURN}>>/var/cache/rivoli/scratch/qwen4-35b-work/gpu-turn.lock
/usr/bin/flock "$GPU_TURN"
/usr/bin/flock "${LOCK:?}" true
# The driver frees the last arm's memory after that arm's lock is released (57 GiB seen, 2026-12-22): wait up to 2 minutes
# for it. A tenant that stays is run_arm's discard.
for _ in $(seq 60); do [ "$(cat /sys/class/drm/card*/device/mem_info_gtt_used | sort -n | tail -1)" -gt $((1 << 30)) ] || break; sleep 2; done
