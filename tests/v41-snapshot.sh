# The DeepSeek-V4.1-1214 snapshot the V4.1 gates read. Sourced, never executed; RIVOLI_V41_ART
# overrides. The default lives in tests/v41-snapshot.path, a bare path that
# crates/engine/tests/v41_dspark.rs embeds too. It is the hot NVMe copy, because a cold NFS read
# is too slow for a gate: one 774-token prefill took 849 s from it (2026-12-19).
V41_SNAPSHOT=${RIVOLI_V41_ART:-$(<"$(dirname "${BASH_SOURCE[0]}")/v41-snapshot.path")}
[ -n "$V41_SNAPSHOT" ] || { echo "FAIL: no default snapshot in tests/v41-snapshot.path" >&2; exit 2; }
