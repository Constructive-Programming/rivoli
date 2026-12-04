---
status: data
scope: engine
verdict: Option 2 heterogeneous secondary-GPU offload is BUILT across all five live decode arms -- dual-arch gfx1151+gfx1010 code objects, per-device module dispatch, a pure plan_tail scheduler and an lm_head/tail tier with 4/4 bit-exact dual-GPU unit tests -- and witnessed on rh-anine release A/B: 64/64 BYTE-IDENTICAL greedy ids on Inkling-2-Mini FP8+F4, Muse Glimmer-30B FP8 (10 tail layers, 7.06 GiB freed, -6.4 to -7.1 ms/token over two repeats), DeepSeek-V4 FP4 (lm_head, +79 pinned experts) and Inkling-2-Small FP8+F4 (1.72 GiB freed, +109 pinned experts), with host-load caveats recorded in the body.
---

# Heterogeneous Option 2 — secondary-GPU pinned hot tail + `lm_head` offload

Measured 2026-12-04 on `rh-anine`, release binary, every arm under
`flock /var/run/sys-gpu.lock`, empty KFD contention witness, `card0` GTT 17.8 MiB and
`card1` VRAM 11.2 MiB pre-arm, 64 generated tokens on the default prompt
`"The sky is blue because"`. "Primary-only" is `--no-secondary-gpu`; secondary-offload is
the default auto-offload. Both cells of every pair were taken back to back on hot NVMe.

## Hardware

| device | GPU | arch | memory | peak read | link |
|---|---|---|---|---|---|
| primary (`dev 0`) | AMD Radeon 8060S | `gfx1151` | 124.5 GiB unified LPDDR5X GTT | 242 GB/s peak / ~215 GB/s GEMV | — |
| secondary (`dev 1`) | AMD Radeon RX 5700 | `gfx1010` | 8.0 GiB GDDR6 VRAM | 436 GB/s | USB4/TB5 PCIe 4.0 x4 host-staged peer, 3.5 GB/s, ~55 µs RTT |

The secondary's 436 GB/s is raw read bandwidth; what a decode step can spend is bounded by
the 3.5 GB/s peer link, which is why the offload plan is a **pinned** tail and `lm_head`
(one peer copy per token, no eviction) rather than a streaming tier.

Prerequisite, without which `gfx1010` could not hold resumable waves: the
`dev-libs/roct-thunk-interface-10.0.0` CWSR `get_num_waves()` fix
(`kryptt/gentoo-overlay@57a6634`).

## What is built

- **Dual-arch code objects.** `crates/backend/build/device.rs` embeds `gfx1151` and an
  optional `gfx1010` image in one Rust AMDGPU build. `crates/kernels/src/fwd.rs`'s
  `agent_xor` selects `global_atomic_xor_x2` under `gfx10`; the `gfx1151` bytes are
  unchanged by the second arch.
- **Per-device dispatch.** `crates/backend/src/module.rs` keeps `MAX_DEVICES = 4` per-device
  `hipModuleLoadData` + `hipModuleGetFunction` handles, so all 81 launchers gained device
  selection with **zero API changes**. `crates/backend/src/hiprt.rs` carries the multi-device
  FFI: `DeviceGuard`, `PeerDst`/`PeerSrc`, `memcpy_peer`.
- **Pure planner.** `crates/core/src/secondary.rs::plan_tail` is P6-monotone in free VRAM
  (more free memory only extends the plan), keeps `SECONDARY_HEADROOM = 512 MiB`, and emits a
  contiguous suffix plus `lm_head`. Seven unit tests.
- **Engine substrate.** `crates/engine/src/secondary.rs` implements `SecondaryBuf`,
  `SecondaryTier` and `SecondaryHead` over Bf16 GEMV/GEMM, Int8, optional softcap, argmax and
  logits D2H (for `--ppl`). `crates/engine/tests/secondary_gpu.rs` runs 4/4 GPU tests and each
  is **bit-exact** across `gemv_bf16`, `gemm_bf16` and `gemv_i8`: 1024-element logits
  identical between `gfx1151` and `gfx1010`.
- **Opt-out.** `--no-secondary-gpu` (`crates/cli/src/args.rs`, `OpenSpec::secondary_gpu`)
  restores the single-device path for every arm.
- **All five live decode arms wired.** Muse Glimmer-30B (`glimmer/{tail,layer,place}.rs`)
  offloads `lm_head` + `final_norm` + contiguous trailing layers and their KV caches
  (10 layers `[42..52)` on FP8, one peer copy per token). Inkling-2-Mini, Inkling-2-Small,
  DeepSeek-V4, GLM-5.2 and Kimi-K3 offload `lm_head` (+ `final_norm`, except V4, which keeps
  `final_norm` on the primary to preserve `launch_rmsnorm_batch` bit-identity). In every arm
  the bytes freed on the primary are subtracted from the primary floor **before**
  `PoolPlan::decide`, so the primary GTT pins extra routed experts instead of idling.

## Witnessed A/B (release, 64 tokens)

| model (hot NVMe, budget) | offloaded to RX 5700 | primary GTT freed / extra pinned | primary-only wall (tok/s, head ms) | secondary-offload wall (tok/s, head ms) | Δ wall (Δ head) | greedy 64-tok ids |
|---|---|---|---|---|---|---|
| Inkling-2-Mini FP8+F4 (`--max-mem 64`) | `lm_head` + `final_norm` | 0.86 GiB (3072/3072 pinned) | 38.34 ms (26.08 tok/s, head 4.26 ms) | **36.43 ms (27.45 tok/s, head 3.34 ms)** | **−1.91 ms (+5.3%)** (head −0.92 ms) | **64/64 BYTE-IDENTICAL** |
| Muse Glimmer-30B FP8 (`--max-mem 64`, 2 repeats) | `lm_head` + `final_norm` + **10 tail layers `[42..52)`** | **7.06 GiB** (tier 28.5 → 21.4 GiB) | 150.51 / 150.53 ms (6.64 / 6.64 tok/s) | **143.37 / 144.15 ms (6.97 / 6.94 tok/s)** | **−6.4 to −7.1 ms (+4.5–5.0%)** | **64/64 BYTE-IDENTICAL** |
| DeepSeek-V4 FP4 (`--max-mem 100 --ctx 2048`, 2 repeats) | `lm_head` | 0.99 GiB (**+79 pinned experts**: 7309 → 7388) | 199.77 / 218.98 ms (5.01 / 4.57 tok/s, head 8.16 / 8.20 ms) | **150.06 / 213.16 ms (6.66 / 4.69 tok/s, head 5.89 / 6.34 ms)** | **head −1.86 to −2.27 ms** (wall noisy under host load 2.5–4.0) | **64/64 BYTE-IDENTICAL** |
| Inkling-2-Small FP8+F4 (`--max-mem 100`) | `lm_head` + `final_norm` | **1.72 GiB** (**+109 pinned experts**: 5722 → 5831) | 158.24 ms (6.32 tok/s, head 8.63 ms, fw 77.18 ms) | **157.80 ms (6.34 tok/s, head 6.91 ms, fw 70.80 ms)** | **head −1.73 ms, fw −6.38 ms** (ffn +7.87 ms load variance at load 3.5) | **64/64 BYTE-IDENTICAL** |

Every arm's witness was clean (no `/dev/kfd` holders beyond the arm, GTT back to baseline at
exit). GLM-5.2 and Kimi-K3 are wired and compile/gate clean but their live checkpoints sit on
NFS cold storage (`/swarm/storage/ai/rivoli`), so **no hot-NVMe throughput number is claimed
for them here**; GLM's pin partition was verified loading 5822/19200 on primary-only at
100 GiB.

## Caveats — read these before citing a wall number

- **Host loadavg 2.0–4.0 during the arms** (sibling background activity). Per-phase
  `head`-ms deltas are GPU-bound and repeatable (Mini −0.92, Small −1.73, V4 −1.86…−2.27) and
  Glimmer's wall delta repeated at −6.4…−7.1 ms across two clean runs; streaming-MoE **total
  wall** carries host-load variance (V4's 199.77 vs 218.98 ms primary-only pair is the same
  effect, not the offload).
- **Glimmer's ~6.8 ms gain is below the ~14.7 ms naive bandwidth estimate.** `lm_head` runs
  `gemm_bf16` at `m = 1` — a scalar GEMM, not the 128-bit vectorized `gemv_bf16` — and
  `gfx1010`'s older FP8 LUT decode runs below the RX 5700's 436 GB/s raw ceiling, so the
  effective ratio is ~1.4× over the 8060S rather than 1.79×. Moving Glimmer/V4/K3 `lm_head`
  from `gemm_bf16` to `gemv_bf16` is a separate, orthogonal optimization; it is kept on
  `gemm_bf16` here because that is what preserves P4 bit-identity.
- **Bit-identity is a property of the split, not of the link.** The 64/64 identical ids in
  every row say the same computation reached the same argmax through a second GPU; they do not
  say the secondary is faster for values that differ — a difference of one id would be the
  finding, and none appeared.

The registered architecture summary lives in
[architecture.md](../reference/architecture.md) §3; the money question ("does a second GPU
pay for itself on a host-staged link?") is answered **yes for `lm_head` and a small contiguous
tail**, where one peer copy per token replaces a per-token primary read of the same bytes, and
**no for anything that streams** — the 3.5 GB/s link is far below both GPUs' read bandwidth.
