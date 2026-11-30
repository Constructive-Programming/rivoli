---
status: closed-negative
scope: engine
verdict: AMD Loom / hrx-system (tech preview, hrx-loom 0.3.0) is NOT a replacement for rivoli and its runtime is NOT worth adopting for decode speed, measured on the pinned V4 decode and on Inkling 2 Small and Mini (GLM, K3, Glimmer and Qwen not censused). Loom-serve keeps weights resident and documents no streaming overlapped with compute. Experiment 1 (stock rivoli under libhrx's libamdhip64.so via LD_PRELOAD) is correct but slow: V4 ids byte-identical, 304/305 device tests, 3.85 vs 6.46 tok/s, and h2d_ordering's red proof saw zero stale reads (stream serialisation suspected, unproven). Experiment 2 priced libamdf beneath the waist: everything HIP accounts for is about 9 ms of a 155 ms V4 token and about 15 of 219 ms on streaming Inkling Small, but up to about 8.6 of 36 ms (24 percent) on resident Inkling Mini, where about 2200 launches per token dominate; the libamdf-backed runtime measured only about 2 percent better even there, so the lever is fewer launches and blocking reads per token (an engine change), not a runtime swap.
---

# AMD Loom and hrx-system against rivoli

Asked 2026-11-30 by the owner: what is AMD Loom (`https://rocm.github.io/hrx-system/loom/`)
and can rivoli use any of it. This file holds the research summary and both experiments' measured
results.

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

## Experiment 2 — what libamdf beneath the waist could buy (2026-11-30, closed)

**Question.** Would replacing the HIP runtime with libamdf's user queues (P3: hipcc already
left the build in `rust-kernels.md`, so `libamdhip64` is the last ROCm runtime piece) make
decode faster? Rewriting the host half of `crates/backend` is only worth pricing if the HIP
runtime costs a real share of a token. So the experiment bounds that share first, and treats
any gain above the bound as impossible.

**Stage 1 — HIP census on the pinned V4 decode.** An `LD_PRELOAD` shim over the stock
runtime (`/var/cache/rivoli/scratch/loom-hrx/shim/hiptime.c`) counts calls and host
nanoseconds inside each HIP submission or wait call. Per-token figures are the difference
between a `--bench 32` and a `--bench 2` run (same prompt, deterministic), divided by 30.
Same cell as experiment 1 (`v4-f4-full --attn dsa --max-mem 100 --ctx 2048`), dev profile,
one window, no build between arms.

| arm | ids | decode |
|---|---|---|
| C32, no shim | identical to `tests/v4-bench32-ctx2048.ids` | 6.42 tok/s |
| T32, shim | identical | 6.60 tok/s |
| T2, shim | prefix of the reference | (2 tokens) |

The shim's overhead is below run-to-run spread (C32 is the slower of the two). Per token:

| call | calls/token | host ms/token | µs/call |
|---|---|---|---|
| `hipModuleLaunchKernel` | 1684.5 | 2.42 | 1.43 |
| `hipMemcpyAsync` | 99.2 | 0.99 | 9.97 |
| `hipStreamWaitValue64` / `hipStreamWriteValue64` | 56.2 / 56.2 | 0.17 / 0.16 | 3.0 / 2.9 |
| `hipMemcpy` (blocking) | 178.6 | 68.2 | 382 |
| `hipDeviceSynchronize` (blocking) | 130.0 | 83.4 | 641 |

Submission costs **3.7 ms of a 155 ms token (2.4%)**. The decode thread spends about 151 ms
of each token blocked in about 309 host↔GPU round trips. That blocked time is GPU work plus
each wait's wake latency, so stage 2 measures the latency.

**Stage 2a — round-trip floors on an idle device.** `ubench/hipround.c`: an empty gfx1151
kernel (OpenCL, compiled with clang 23, `-nogpulib`) on a `hipStreamNonBlocking` stream,
3000 samples per row. It ran against the stock runtime (A) and against libhrx (B), which
sits on libamdf's user queues and so stands in for a libamdf-backed runtime. Each arm ran
twice (A, B, A2, B2), all witness-clean; A2 started at 110 MiB GTT, a teardown residue under
the 1 GiB guard.

| p50 µs | A | A2 | B | B2 |
|---|---|---|---|---|
| launch + `hipDeviceSynchronize` | 6.95 | 7.33 | 6.64 | 3.99 |
| `hipMemcpy` D2H 4 B, idle | 5.92 | 6.90 | 3.68 | 3.73 |
| launch + `hipMemcpy` D2H 4 B | 7.66 | 8.09 | 7.85 | 7.81 |
| submit, 10 000 back-to-back launches (µs/launch) | 0.84 | 0.98 | 0.55 | 0.55 |
| drain-inclusive, same 10 000 (µs/launch) | 1.78 | 1.79 | 2.00 | 1.89 |

**The bound.** At stock floors, the round trips cost 130 × 7 µs + 179 × 8 µs ≈ **2.3 ms per
token**. GPU-side per-dispatch cost (empty-kernel drain, 1.8 µs) × 1684 ≈ **3.0 ms**. With
submission (3.7 ms), everything attributable to the runtime is about **9 ms of 155 ms**. If
the runtime cost nothing, decode would go from 6.46 to about 6.9 tok/s, **at most about 6%**.
The libamdf-backed runtime measured here removes about 0.6 ms of submission and about 0.3 ms
of sync wake per token, about **1 ms (0.6%)**. Its drain was no better than stock.

**Verdict.** Moving rivoli's waist onto libamdf is not worth the rewrite for decode speed on
this cell. The token is spent in GPU work and in the about 309 blocking round trips the
engine itself asks for per token. A runtime change cannot remove those; an engine change
(fewer blocking syncs per token) could. P3 does not change the answer: it trades
portability for efficiency, and the measured efficiency is not there.

**Not measured, so not ruled out.**
- Stage 2b, a raw libamdf AQL dispatch of a rivoli kernel with agent-scope fences, was not
  built. The bound above caps what it could buy (about 3 ms of GPU-side dispatch gap, part
  of the 9 ms), so it was not worth building to answer this question.
- Decode of GLM, K3, Glimmer and Qwen was not censused. (Corrected 2026-11-30: this bullet
  first listed Inkling too; Inkling 2 Small and Mini were censused afterwards, in the section
  below.)
- The NPU path (Loom's XDNA target) is a separate question this file does not touch.

## Census beyond V4 — Inkling 2 Small and Mini (2026-11-30)

**Why these two.** The follow-up asked whether V4's picture holds on other models. GLM was the
first choice, but its only valid artifact, `glm52-vq3-full`, is 660 GB and only in cold storage.
Hot has 298 GB free, and the cold mount reads at 64.5 MB/s (`dd` with `iflag=direct`), so its
100 GiB pin alone would take about 27 min per arm. Qwen3.8-Flash-Next is hot, but its port has
S6–S8 unbuilt. Inkling 2 Small (299 GB, routed set far past the 100 GiB budget, so it STREAMS)
and Inkling 2 Mini (15 GB, fully RESIDENT) are both hot and both shipped, so they cover the two
ends of P1.

**Cell.** The smoke scripts' bench form, `--max-mem 100 --ctx 512 --attn dense --prompt "Hi"`,
dev profile, the same shim and bench-difference method as stage 1, one window, all six arms
witness-clean (GTT 17–18 MiB pre-arm). Small reaches EOS after 13 generated tokens in both
32-token arms, so its per-token figures divide by 11; Mini's divide by 30. On both models the
shim arm's ids are identical to the no-shim arm's, and its speed is within spread (Small 4.79
vs 4.56 tok/s, Mini 27.24 vs 27.71).

| per token | V4 (stage 1) | Inkling Small | Inkling Mini |
|---|---|---|---|
| wall (no-shim arm) | 155 ms | 219 ms (4.56 tok/s) | 36 ms (27.71 tok/s) |
| `hipModuleLaunchKernel` calls (µs/call) | 1684 (1.43) | 1968 (2.92) | 2182 (1.27) |
| blocking `hipMemcpy` calls | 179 | 158 | 145 |
| `hipDeviceSynchronize` calls | 130 | 0 | 0 |
| submission host ms (launch, async copy, host func, stream values) | 3.7 | 10.5 | 3.5 |
| round-trip floor, blocking calls × 7–8 µs | 2.3 ms | 1.3 ms | 1.2 ms |
| GPU per-dispatch cost, launches × 1.8 µs | 3.0 ms | 3.5 ms | 3.9 ms |
| **runtime-attributable bound** | **about 9 ms (6%)** | **about 15 ms (7%)** | **about 8.6 ms (24%)** |

**Reading.** The bound is a ceiling, not a saving: it assumes a runtime that costs nothing and a
decode thread that cannot hide any of it. On the streaming models (V4, Inkling Small) it stays at
6–7%. On resident Mini it reaches 24%, because the token is short and about 2200 launches and
145 blocking reads per token are paid regardless of size. Even there, the libamdf-backed runtime
measured in stage 2a would recover only its submission edge (about 0.3 µs × 2182 ≈ 0.7 ms) plus
a sub-microsecond sync edge, about 2% of a Mini token. Its back-to-back drain was no better than
stock. On every model censused, the remaining runtime-attributable time scales with launches
and blocking reads per token, so kernel fusion and fewer device-to-host reads are the levers a
runtime swap cannot pull.

Small's launches cost 2.92 µs each against 1.27–1.43 µs on the other two. Small is the model
whose fetch threads are busiest, so contention on the submitting thread is the likely cause. That
is not measured.

**GLM stays open**, pending one of: room on hot for `glm52-vq3-full` (freeing hot copies of other
models needs the owner), or an hour-plus window run against cold storage with timings marked
not citable.

Evidence: `/var/cache/rivoli/scratch/loom-hrx/census/{small,mini}/{C32,T32,T2}/`, `window4.log`.

**Departure recorded.** The first stage-1 window failed at once: running the docs gate with
`--no-default-features` in the same `CARGO_TARGET_DIR` had replaced `debug/rivoli` with the
no-backend stub (`Error: rivoli was built with NO compute backend`). A rocm
`cargo build -p rivoli --bin rivoli` restored it and the window was rerun. Each window
parked and restored `llama-swap-rh-anine` through
`/var/cache/rivoli/scratch/loom-hrx/bin/gpu-window.sh` (rocm10-migration procedure, bundle
unpaused last only if the Fleet commit had not moved; it stayed `fb7fe6c6`).

Evidence on rh-anine, under `/var/cache/rivoli/scratch/loom-hrx/`: `hiptime/` (stage 1 per
arm), `round/` (stage 2a per arm), `window2.log`, `window3.log`, sources in `shim/` and
`ubench/`.
