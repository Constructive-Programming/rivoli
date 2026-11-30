---
status: live
scope: engine
verdict: AMD Loom / hrx-system (tech preview, hrx-loom 0.3.0) is NOT a replacement for rivoli — loom-serve keeps weights resident in a budget and documents no streaming overlapped with compute. Experiment 1 (2026-11-30, rh-anine) ran the stock rivoli build under libhrx's libamdhip64.so via LD_PRELOAD — CORRECT but SLOW: 304/305 engine device tests and the pinned V4 decode ids byte-identical to tests/v4-bench32-ctx2048.ids, but 3.85 vs 6.46 tok/s and 4.8 vs 2.0 s prefill on identical cache traffic; the one red is h2d_ordering's standing red proof seeing ZERO stale reads, consistent with libhrx serialising streams (hypothesis, unproven). Not usable as a drop-in. Experiment 2 (libamdf beneath the waist) is open.
---

# AMD Loom and hrx-system against rivoli

Asked 2026-11-30 by the owner: what is AMD Loom (`https://rocm.github.io/hrx-system/loom/`)
and can rivoli use any of it. This file holds the research summary, experiment 1's measured
result, and the plan for experiment 2.

## What hrx-system is (as published, read 2026-11-30)

- Repo `ROCm/hrx-system`, Apache-2.0 WITH LLVM-exception, "Tech preview", "not an official
  component of the ROCm stack". PyPI `hrx-loom` 0.1.0 (2026-10-29), 0.2.0 (11-16), 0.3.0
  (11-21). Source read at `5fbb30ba` (2026-11-24).
- **Loom**: a language + its own compiler (no LLVM, no ROCm dependency) emitting HSACO,
  SPIR-V, ELF; a runtime grown from IREE; `loom-serve`, an OpenAI-shaped server. Targets page
  lists RDNA 3.5 `gfx1150`–`gfx1153` as primary: correctness "Broad", performance "Tuned".
- **libamdf**: small C library for native AMD GPU/NPU access, talking KFD and DRM directly
  with user-mode queues (AQL, PM4, SDMA on this box) — no ROCr, no `libamdhip64`. Requires
  Linux 6.15+ / KFD 1.18. `amdf-info` on rh-anine: `rdna://0 gfx1151, 40 CUs`, one 124.9 GiB
  `system` pool, and the NPU as `xdna://0 amd.xdna.strix_halo.17f0_11`.
- **libhrx**: experimental runtime over the same HAL, with a HIP binding exported as
  `libamdhip64.so` for `LD_PRELOAD` use.
- Quantization schemas are GGML only (`q4_0`, `q4_k`, `q5_k`, `q6_k`, `q8_0`) — none of
  rivoli's formats (vq3, int4, f4, mxfp8).

**Why Loom itself is not a fit (P1).** The serving docs describe weights that load on demand
into a managed budget and idle weights that are reclaimed; they describe no streaming
overlapped with compute, and no bigger-than-memory run. The runtime has an io_uring layer
(`runtime/src/iree/async`) but no page ties it to weight loading; NVMe→GPU loading appears
only in a table the page itself calls "not an inventory of implemented backends". Its
largest published Strix Halo card uses a 106 GB budget, under this box's RAM. Its published
model set has no GLM, DeepSeek or Kimi.

**Its published gfx1151 numbers** (loom-fun model cards, Loom / llama.cpp ROCm / Vulkan
decode tok/s; not reproduced here, so not citable as rivoli evidence): Qwen3.6-35B-A3B
Q4_K_M 91.0 / 57.1 / 50.7; Ornith-1.5-122B Q4_K_M 27.9 / 10.2 / 6.0. Ornith-122B and
gemma-4-31B fail Loom's own logits gate on Strix per the same cards.

## Experiment 1 — the stock rivoli build under libhrx (2026-11-30)

**Question.** Does the unchanged rivoli binary run correctly, and at what speed, when every
HIP call goes to libhrx instead of the ROCm runtime?

**Static check first.** rivoli imports 31 HIP functions (`crates/backend/src/hiprt.rs` and
peers). All 31 are exported by the built library and defined in libhrx's
`src/binding/hip/api.c`; none is a not-supported stub.

**Build.** The wheel ships no `libamdhip64.so`, so libhrx was built from source at
`5fbb30ba`: `dev.py cmake configure -DLIBHRX_BUILD=ON -DBUILD_SHARED_LIBS=OFF
-DLIBHRX_BUILD_CTS=OFF`, target `libhrx_src_binding_hip_amdhip64`. GCC 16.2.1 fails with
`-Werror=array-bounds` in `runtime/src/iree/async/util/continuation.h:75`; clang 23 builds
it. The result depends only on libc, libm, libstdc++, libgcc_s.

**Arms.** A = stock `/usr/lib64/libamdhip64.so`; B = libhrx via `LD_PRELOAD`. Arm B's
processes were checked to map the libhrx object and not the stock one. Every arm ran under
`flock /var/run/sys-gpu.lock` through `run_arm` (`tests/gpu-witness.sh`), dev profile,
`--test-threads=1`, binaries built before the first arm.

| cell | A (stock) | B (libhrx) |
|---|---|---|
| 56 `crates/engine/tests` suites | 305 passed, 0 failed | 304 passed, **1 failed** |
| summed suite wall | 751 s | 739 s |
| V4 pinned decode ids, `v4-f4-full --attn dsa --max-mem 100 --ctx 2048 --bench 32` | identical to `tests/v4-bench32-ctx2048.ids`, sha `431606e9…` | **identical**, same sha |
| V4 decode | **6.46 tok/s** | **3.85 tok/s** |
| V4 prefill, 9 tokens | 2.0 s | 4.8 s |
| expert hits / misses | 6217 / 1781 | 6217 / 1781 |
| witness | CLEAN, GTT 17 MiB pre-arm | CLEAN, GTT 17 MiB pre-arm |

Arm A's ids and hit/miss counts equal the ROCm 10 migration record
(`../measurement/rocm10-migration.md` cell 4), so arm A is the known baseline. Arm B ran
second with a warmer page cache and identical expert traffic, so its slowdown is not cache.
One run per arm; the speed gap is large against the A-vs-A spread on record (6.32 / 6.43).

**The one red.** `h2d_ordering`'s standing red proof
(`async_upload_without_a_wait_is_seen_stale`) requires that an async null-stream copy, queued
behind a long null-stream kernel and never waited on, is read STALE by a kernel on a
`hipStreamNonBlocking` stream. Under libhrx it saw **0/256 stale reads at every size**. The
suite's real check (a blocking pageable upload lands before a non-blocking reader) passed.

**Reading (hypothesis, not proven).** Zero stale reads means the reader did not run ahead of
the null stream. Together with the 40% decode loss on identical traffic, this is consistent
with libhrx ordering or serialising work across HIP streams, which removes the
fetch/compute overlap P1 depends on. A per-stream timeline under libhrx would settle it;
that trace was not taken.

**Verdict.** Correct but not usable as a drop-in: correctness transfers, the overlap does
not.

**Departures from procedure, recorded so the result is read at its true strength.**
- `tests/parity-glm.sh` did not run: its artifact `glm52-vq3-shadow-topk64` links into
  `glm52-vq3-full`, which is only in cold storage (660 GB against 282 GB free on hot). The V4
  pinned-decode cell above stood in as the id-identity check.
- The first arm-A battery was discarded by the witness: KFD listed pid 8273, the session's
  own Orca host process (`orcad`), with 0 queues, 0 VRAM and no GPU library mapped. The arms
  then ran against a scratch copy of `gpu-witness.sh` that skips KFD entries with 0 queues
  AND 0 VRAM, logging each skip to `<witness>.inert`. That patch was never red-proofed
  against a real tenant. The entry vanished when Orca restarted, so both V4 arms ran with an
  empty KFD list.
- The GPU was freed for the window by the parking procedure in
  `../measurement/rocm10-migration.md`: Fleet bundle `hr-home-fleet-ai` paused, node label
  `hr-home.xyz/rocm=disabled`, `llama-swap-rh-anine` scaled to 0 (GTT 7.6 GB → 17.8 MiB);
  restored afterwards, bundle unpaused last, Fleet commit `fb7fe6c6` unchanged across the
  window.

Evidence on rh-anine: `/var/cache/rivoli/scratch/loom-hrx/` — `armA.log`, `armB.log`,
`v4A.log`, `v4B.log`, per-arm outputs and witness files under `arms/` and `v4/`, the patched
witness under `harness/`, the libhrx build under `src/build/cmake/`.

## Experiment 2 — libamdf beneath the waist (open)

The question is whether talking to the GPU through libamdf's user queues, instead of the
HIP runtime, buys decode time. P3 favours it: hipcc already left the build
(`rust-kernels.md`), so `libamdhip64` is the last ROCm runtime piece. Its cost is a rewrite
of the host half of `crates/backend` (31 HIP functions). Nothing here measures yet how much
of the decode wall the HIP runtime itself costs; that number decides whether the rewrite is
worth pricing at all.
