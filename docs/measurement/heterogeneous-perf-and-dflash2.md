---
status: data
scope: engine
verdict: Three follow-up heterogeneous optimizations landed and were witnessed on rh-anine (8060S gfx1151 + RX 5700 gfx1010, flocked, clean KFD witness): (1) Track 1 pinned host staging (`PeerStage`), gfx1010 pair-prefetched FP8 GEMV, and switching Glimmer/V4/K3 `lm_head` to `gemv_bf16` lifted Glimmer Option 2 from 6.94–6.97 to 7.23 tok/s (-11.05 ms/tok over primary-only, 64/64 byte-identical) and cut V4/Small heads by -1.21/-2.37 ms; (2) Track 2 concurrent `SecondaryMoETier` uses the idle ~6 GiB of RX 5700 VRAM to pin 508 V4 experts (+6.3 GiB) and 355 Inkling-Small experts (+5.6 GiB) with bit-exact u64 fixed-point merge, lifting V4 +8.4% (4.19 -> 4.54 tok/s, 32/32 identical) and Inkling-Small +6.7% (5.23 -> 5.58 tok/s, fetch-wait -14.4 ms, 32/32 identical); (3) Track 3 DFlash2 speculative decoding (`--mtp`) on Muse Glimmer-30B FP8 with RX 5700 hosting the FP8 drafter (3.06 GiB) + `lm_head` (2.50 GiB) and bit-exact 8-row `gemv_{fp8,bf16}_r8` verification reached 7.49 tok/s on default prompt (64/64 byte-identical), 9.99 tok/s on Rust code (3.92 draft tok/step), and 12.15 tok/s on GSM8K math (5.10 draft tok/step = +76% over 6.89 tok/s autoregressive, 128/128 byte-identical).
---

# Heterogeneous Follow-Up — Kernel/Staging, Concurrent MoE Tier, and DFlash2 Speculative Decoding

Measured 2026-12-05 on `rh-anine` (AMD Radeon 8060S `gfx1151` + AMD Radeon RX 5700 `gfx1010`),
release binary, every arm under `flock /var/run/sys-gpu.lock` with empty `/dev/kfd` contention
witness and baseline `card0` GTT (~18 MiB) / `card1` VRAM (~11.2 MiB) pre- and post-arm.

## 1. Track 1 — Pinned Host Staging, `gfx1010` FP8 Pair-Prefetch, and `gemv_bf16` Heads

Root-cause microbenchmarks on Option 2 (`docs/measurement/heterogeneous-option2.md`) identified
three overhead sources:
- **Cold peer-copy wake-up cliff:** after >50 ms idle on `card1`, blocking `hipMemcpyPeer`
  jumped from 0.23 ms to 1.70 ms (up to 10.99 ms cold) due to KFD/SDMA wake-up. Replacing
  blocking `hipMemcpyPeer` with a pre-allocated pinned host bounce (`PeerStage` over
  `PinnedHostBuf`) drains the source null stream via blocking D2H and H2Ds directly to `card1`.
- **Scalar `gemm_bf16` on `lm_head`:** Glimmer, V4, and K3 ran `lm_head` at `m = 1` through
  scalar `gemm_bf16` (175 GB/s on `gfx1151`, 251 GB/s on `gfx1010`) instead of 128-bit
  vectorized `gemv_bf16` (235 GB/s on `gfx1151`, 346–358 GB/s on `gfx1010`). Switching both
  primary and secondary heads to `gemv_bf16` preserves primary↔secondary bit-identity while
  recovering ~4 ms/tok on Glimmer and ~1.5–2.5 ms/tok on V4.
- **`gfx1010` GEMV tuning:** pair-prefetching two dwords in `dot_fp8.rs` under
  `#[cfg(feature = "gfx10")]` lifted `gemv_fp8` from 309 → 340–355 GB/s at 33 VGPRs (leaving
  `gfx1151` ELF byte-unchanged). Manual 2-step hoisting in `gemv_bf16` regressed `gfx1010`
  (30 → 46 VGPRs cut occupancy 16 → 10 waves/SIMD, 346.5 → 325.8 GB/s) and was reverted.

## 2. Track 2 — Concurrent Secondary-GPU MoE Expert Tier (`SecondaryMoETier`)

On streaming MoE models, `lm_head` only uses 0.99–1.72 GiB of RX 5700's 7.48 GiB usable VRAM.
`rivoli_core::secondary::plan_expert_tier` (P6-monotone) and `crates/engine/src/secondary_moe.rs`
pin a static round-robin slice of streamed routed experts across every layer in the remaining
~6 GiB of VRAM and execute any routed hit on `dev 1` concurrently with `dev 0`'s resident
experts and NVMe misses. `dev 1` accumulates into a `u64` fixed-point row copied into
`MOE_ACC_ROWS = 3` (`SECONDARY_ACC_ROW = 2`) before `launch_moe_acc_drain`, preserving
**bitwise (`to_bits`) identity** with single-GPU execution (`crates/engine/tests/secondary_moe.rs`,
2/2 pass for both V4 SwiGLU and Inkling SiTU-GLU).

| model (hot NVMe, 32 tok, `--max-mem 100`) | secondary VRAM used | primary-only | secondary + `SecondaryMoETier` | Δ wall (Δ hits / misses) | greedy 32-tok ids |
|---|---|---|---|---|---|
| DeepSeek-V4 FP4 (`--ctx 2048`) | 0.99 GiB head + **508 experts (6.33 GiB)** | 238.83 ms (4.19 tok/s, head 5.85 ms, 6217/1781) | **220.45 ms (4.54 tok/s, head 4.63 ms, 6295/1703)** | **−18.37 ms (+8.4%)**, head −1.21 ms, −78 misses | **32/32 BYTE-IDENTICAL** |
| Inkling-2-Small FP8+F4 | 1.72 GiB head + **355 experts (5.60 GiB)** | 191.25 ms (5.23 tok/s, head 8.59 ms, fw 112.09 ms, 9336/2568) | **179.30 ms (5.58 tok/s, head 6.22 ms, fw 97.73 ms, 9381/2523)** | **−11.94 ms (+6.7%)**, head −2.37 ms, fw −14.36 ms | **32/32 BYTE-IDENTICAL** |

## 3. Track 3 — DFlash2 Speculative Decoding (`--mtp`) on Muse Glimmer-30B FP8

`incoai/Muse-Glimmer-30B-DFlash2` (81 BF16 tensors, 5.544 GB) is converted with
`convert_glimmer_drafter --fp8` (45 projections quantized to FP8 block-128 → **3.10 GB**
`resident.safetensors`, keeping the 207 MB selector codebooks host-resident). On `rh-anine`,
`GlimmerDrafter` (3.06 GiB) and Glimmer's `lm_head` (2.50 GiB) fit together inside RX 5700's
7.46 GiB usable VRAM while all 52 target layers stay resident on the 8060S.

Target verification uses bit-exact 8-row batched GEMVs (`gemv_fp8_r8`, `gemv_fp8_splitk_r8`,
`gemv_bf16_r8`; `crates/engine/tests/kernel_gemv_r4.rs` 5/5 bitwise pass) at runtime verify
width 8 (`SPEC_VERIFY_MAX = 8`, one weight read per step), with a sliding-window ring boundary
guard at position 2048 so rejected rows never overwrite live ring slots.

> **CORRECTED 2026-12-10:** `kernel_gemv_r4.rs` was folded into `crates/engine/tests/kernel_rows_gemv.rs`
> (every shape and guard kept); cite that suite for the 8-row bitwise check now.

| Muse Glimmer-30B FP8 (`--max-mem 64`) | autoregressive (no-sec) | autoregressive (Option 2) | DFlash2 `--mtp` (RX 5700, R=8) | acceptance (draft tok/step) | speedup vs AR | greedy ids |
|---|---|---|---|---|---|---|
| Default prompt (64 tok) | 149.45 ms (6.69 tok/s) | 138.40 ms (7.23 tok/s) | **133.51 ms (7.49 tok/s)** | 2.50 (45/120, 18 steps) | **+12.0%** vs no-sec | **64/64 BYTE-IDENTICAL** |
| GSM8K math prompt (128 tok) | — | 145.22 ms (6.89 tok/s) | **82.29 ms (12.15 tok/s)** | **5.10** (107/141, 21 steps) | **1.76× (+76%)** | **128/128 BYTE-IDENTICAL** |
| Rust quicksort prompt (128 tok) | — | ~145 ms (~6.9 tok/s) | **100.13 ms (9.99 tok/s)** | **3.92** (102/179, 26 steps) | **~1.45×** | lossless greedy verify |

## Caveats & Next Ceiling

- **Verify bandwidth vs. compute on `gfx1151`:** at `R = 8`, `gemv_fp8_splitk_r8` runs at
  ~360 ms per 8-row target verify (~72 GB/s effective weight BW vs 215 GB/s peak) because
  `gemv_fp8_splitk` keeps the bit-exact LDS LUT + 1-dword/lane schedule. A future WMMA/register-decode
  verify kernel (paired-dNLL gated rather than bit-exact) can cut verify latency from ~360 ms
  toward ~150–180 ms, doubling the DFlash2 speedup again to ~20–25 tok/s.
- **Host loadavg:** Track 2 A/B ran under host loadavg 11–17; Track 3 DFlash2 ran under loadavg
  2.3–3.1. Both pairs were run back-to-back on hot NVMe with clean KFD witnesses and exact
  token-ID identity.
