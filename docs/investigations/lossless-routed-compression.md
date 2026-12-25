---
status: closed-mixed
scope: engine
verdict: Four lossless routed-expert codecs are BUILT, GATED, and BIT-EXACT: ExpertHeader v2 (CPU chunked zstd), ExpertHeader v3 (RAN4: 11-bit 4x-ILP GPU Wave32 rANS with LDS double-buffered stream ring, 96-105.5 GB/s raw / 174 GB/s R+W DRAM, 16.90 GB/s arena_repro +24% vs v1 raw, 8.20 tok/s Mini --max-mem 8), and ExpertHeader v4 (FMX8 + LDS ring: fused 11-bit 4x-ILP rANS + global_load_b128 LDS stream ring directly inside MXFP8 MoE GEMV, zero scratch VMM, 188.5 GB/s Mini-8exp / 215.1 GB/s Small-8exp = 98% of raw v1). On Inkling-2-Mini MXFP8 --max-mem 8, v4 FMX8+ring BEATS v1 raw by +20-25% (11.31 vs 9.05-9.49 tok/s, 540 vs 457 slots, 64/64 bit-identical; 20.94 tok/s all-resident = 95% of v1 raw). On Inkling-2-Small MXFP8 (483 vs 577 GiB on disk, -16.3%, 3,345 vs 2,806 slots), v4 FMX8+ring reaches 3.51 tok/s on 64-tok --max-mem 100 (+15-19% vs v1 raw 2.96-3.05 tok/s; ffn 116.0 ms, fetch-wait 157.7 ms vs 205.5 ms raw, 79.2% hit rate) and 2.74 tok/s at --max-mem 64, 2.48x faster than v2 CPU zstd, 32/32 bit-identical across A/B/64G/v3. ExpertHeader v6 (FFP8, 2026-12-25) is the same fused record for block-128 FP8 e4m3: on GLM-5.3-Flash 81.5-82.3% of raw and +23% decode at 110 GiB, +28% at 90 GiB, ids identical.
---

# Lossless CPU-Decompressed Routed-Expert Streaming (`ExpertHeader v2`)

**Date:** 2026-12-17  
**Machine:** `rh-anine` (AMD Ryzen AI MAX+ 395, 16-core/32-thread Zen 5 AVX-512, Radeon 8060S `gfx1151`, PCIe 5.0 NVMe Samsung 9100 PRO ~13.6 GB/s O_DIRECT QD≥4).

## 1. Entropy Census on Real Checkpoints

Order-0 Shannon entropy, scale-conditioned entropy, and chunked `zstd -1` (with `ZSTD_c_checksumFlag = 1`) measured directly on real checkpoints on `rh-anine`:

| Model / Format | Raw expert size | Order-0 Shannon | Scale-cond. | `zstd -1` (32 chunks) | Disk savings |
|---|---:|---:|---:|---:|---:|
| DeepSeek V4.1 MXFP4 (`.f4`) | 18.80 MB | 92.3% | 89.9% | 92.9% | 7.1% |
| Kimi-K3 MXFP4 (`.f4`) | 17.55 MB | 89.0% | 87.6% | 89.8% | 10.2% |
| Qwen3.8-Flash-Next FP8 | 4.92 MB | 82.2% | — | 83.1% | 16.9% |
| Inkling-2-Small MXFP8 (`.mxfp8`) | 32.85 MB | 79.4% | 78.6% | 80.7% | **19.3%** |
| Inkling-2-Mini MXFP8 (`.mxfp8`, L00–L19 NVFP4→MXFP8 / L20–L23 native) | 8.21 MB | — | — | 74.5% / 80.7% | **24.4%** |
| Glimmer BF16 (dense, reference) | — | 65.8% | — | 68.1% (exp-split) | 31.9% |

`zstd -1` hits within 0.6–1.3% of the order-0 Shannon bound on both `.f4` and `.mxfp8` without format-specific bit-plane transforms, and splitting each expert into 16 or 32 independent chunks costs <0.02% ratio.

## 2. What Was Built

- **Codec (`crates/artifact/src/zstd.rs`):** bundled `zstd-sys` (CI `--locked` safe), balanced non-empty chunk partitioning (`Partition`), mandatory `ZSTD_c_checksumFlag = 1` verified via `ZSTD_getFrameHeader` + exact decoded byte count + `ZSTD_findFrameCompressedSize` (no trailing/concatenated frames), and a persistent `LazyLock<WorkerPool>` with reusable per-thread `ZSTD_DCtx` and barrier-enforced unconditional quiescence on error.
- **Container (`crates/artifact/src/format/{header,compressed,set}.rs`):** backward-compatible `ExpertHeader v2` (40-byte header with `chunks_per_block` in `reserved` low byte, 16-byte/block strictly ordered non-overlapping 4 KiB-aligned index table, automatic raw fallback when compressed ≥ raw), single `ExpertReadSpec` and `ExpertSet::read_expert_into` shared across `RoutedPool`, `preload_all`, `secondary_moe`, `dspark/pin`, and `shared_block`. (CORRECTED 2026-12-19, merge with the standard-formats branch: `ExpertReadSpec` is gone, and reading and decoding now live in `format/{regions,layer_file,compressed}.rs`. A block is a `ReadRegion` whose `DiskSpan` carries its codec, every host reader decodes through `format::read_regions_into` and `BlockCodec::decode_into`, and the ring's `Streamer::queue` takes the same `DiskSpan`.)
- **Engine fetch path (`crates/engine/src/fetch/{stream,asyncfetch}.rs`, `routed/`):** `Streamer::reap` separates pure `uring_wait_ns` from `decode_ns`, decodes compressed records directly into the VMM pool slot, skips `--arena-refresh` only on CPU-decoded records, and sizes `corruption-probe` `bh`/`sc` folds to disk vs raw lengths respectively.
- **CLI (`crates/cli/src/bin/compress_routed.rs`):** atomic `.part`+rename v1→v2 compressor with `VerifyFlags` (`--verify` / `--verify-only`) and byte-exact verification.

## 3. Witnessed GPU Measurements (`rh-anine`, flocked, llama-swap paused, GTT 31 MiB pre-arm)

All arms were built outside the lock (`CARGO_TARGET_DIR=/var/cache/rivoli/target/coho`), run through `tests/gpu-witness.sh`'s `run_arm` with empty KFD witnesses, and verified bit-exact.

### 3.1 Device correctness gates
- `vmm_cpu_decode_visibility`: **1/1 passed** (`0.32 s`, loadavg 2.26→2.26, GTT 31 MiB, witness CLEAN) — pre-enqueues `Timeline::wait` + `launch_hash_rows` on a consumer stream BEFORE worker-thread CPU decodes alternate payloads into the same reused `VmmBuf` slot (64/64 iterations byte-identical).
- `secondary_moe`: **2/2 passed** (`0.12 s`, witness CLEAN).
- `rivoli-engine --lib`: **116/116 passed** (`0.07 s`, witness CLEAN).

### 3.2 Arm 1 — `arena_repro` on Inkling-2-Small `L00.mxfp8` (32.85 MB/expert, 512 O_DIRECT reads = 16.82 GB raw, A–B–A–B)

| Arm | Variant | Reads/s | Wall | `uring_wait` | `decode` | Effective raw GB/s | Mismatches | Witness |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `r2-v1-a` | v1 raw (SDMA copy) | 414 | 1.2 s | — | — | **13.60 GB/s** | 0/512 | CLEAN (GTT 31 MiB, load 2.52→2.56) |
| `r-v1-cpu` | v1 raw (`--copy-via-cpu`) | 400 | 1.3 s | — | — | 13.14 GB/s | 0/512 | CLEAN (GTT 31 MiB, load 2.96→3.04) |
| `r2-v2-b` | v2 zstd 32-chunk (persistent pool) | 337 | 1.5 s | 87.3 ms | 1310.0 ms | 11.06 GB/s | 0/512 | CLEAN (GTT 31 MiB, load 2.56→2.56) |
| `r2-v1-a2` | v1 raw (SDMA copy) | 400 | 1.3 s | — | — | 13.14 GB/s | 0/512 | CLEAN (GTT 31 MiB, load 2.56→2.51) |
| `r2-v2-b2` | v2 zstd 32-chunk (persistent pool) | 357 | 1.4 s | 75.8 ms | 1321.4 ms | **11.72 GB/s** | 0/512 | CLEAN (GTT 31 MiB, load 2.51→2.51) |

*(An intermediate test staging each chunk through a private L2 scratch buffer before copying to VMM was slower — `decode=1486–1541 ms`, 10.03–10.45 GB/s — proving Strix Halo `VmmBuf` is cacheable to CPU and the extra copy hurts by +0.34 ms/expert. Reverted.)*

### 3.2b Arm 1b — Full End-to-End GPU Decode on Inkling-2-Small MXFP8 v2 (`/var/db/rivoli/inkling-2-small-mxfp8-v2`, `--bench 32 --max-mem 100 --no-secondary-gpu`)

All 48 layers compressed to v2 on hot NVMe (**468 GiB** total vs 577 GiB uncompressed, 80.7% on every layer, 18,432/18,432 experts compressed, 0 raw fallbacks):

- `small-v2-100`: **1.28 tok/s** (`32 tokens in 25.0 s`, `wall 782.339 ms = attend 4.308 + ffn 131.833 + fetch-wait 635.777 + head 9.896 + other 0.524`, `2806/18432` experts pinned, `8669 hits / 3235 misses` = 101.1 misses/tok, `501 MiB cacheable host` bounce arena, witness: CLEAN — 0 foreign KFD, GTT 31 MiB pre-arm, loadavg 13.83→44.07 from 32-thread zstd workers).
- Effective `fetch-wait` per miss: `635.777 ms / 101.1 misses = 6.29 ms/miss` (vs `~2.4 ms/miss` raw NVMe in `arena_repro`), confirming that under real 48-layer streaming on PCIe 5.0 NVMe, synchronous 32-thread CPU zstd decode + unified LPDDR5 contention remains compute/memory-bound rather than NVMe-bound.

### 3.3 Arm 2 — End-to-End GPU Decode on Inkling-2-Mini MXFP8 (`--bench 64 --max-mem 8 --no-secondary-gpu`, 449/3072 experts pinned)

| Arm | Variant | On-disk size | Decode tok/s | `fetch-wait`/tok | Misses (64 tok) | Greedy IDs vs v1 | Witness |
|---|---|---:|---:|---:|---:|---|---|
| `m2-v1-a` | v1 raw | 27 GiB | **9.29 tok/s** | 62.5 ms | 6779 | ref | CLEAN (GTT 31 MiB, load 2.51→2.59) |
| `mini-v2-b` | v2 zstd 16-chunk (per-expert `thread::scope`) | 21 GiB | 7.01 tok/s | 98.6 ms | 6782 | 64/64 BIT-IDENTICAL | CLEAN (GTT 31 MiB, load 4.07→4.59) |
| `m2-v2-b` | v2 zstd 32-chunk (persistent `WorkerPool`) | 21 GiB | 7.65 tok/s | 86.1 ms | 6787 | 64/64 BIT-IDENTICAL | CLEAN (GTT 31 MiB, load 2.59→2.74) |
| `m2-v1-a2` | v1 raw | 27 GiB | **9.28 tok/s** | 62.5 ms | 6779 | 64/64 BIT-IDENTICAL | CLEAN (GTT 31 MiB, load 2.74→2.62) |
| `m2-v2-b2` | v2 zstd 32-chunk (persistent `WorkerPool`) | 21 GiB | **7.86 tok/s** | 82.8 ms | 6787 | 64/64 BIT-IDENTICAL | CLEAN (GTT 31 MiB, load 2.62→3.68) |

## 4. Diagnosis & Next Levers

1. **Why v2 is slower than v1 on PCIe 5.0 NVMe:**
   - Pure host-RAM 32-thread bundled `zstd-sys` decodes Small MXFP8 at **18.54 GB/s** (`1.77 ms/expert`) and Mini MXFP8 at **20.75 GB/s** (`0.40 ms/expert`).
   - Inside `arena_repro`, the same 32-thread decode takes **2.56–2.59 ms/expert** (`12.7–12.8 GB/s`) — **even after switching the bounce arena to cacheable `mlock`ed host RAM** (`FetchKnobs::cpu_bounce`, measured 2026-12-17: `c-v2-b` = 351 reads/s, `decode=1327.5 ms`, 11.52 GB/s; `c-v2-b2` = 353 reads/s, `decode=1324.7 ms`, 11.59 GB/s, 0/512 mismatches, witness CLEAN, GTT 31 MiB — ruling out `hipHostMalloc` uncached bounce reads as the bottleneck!).
   - The remaining ~0.8 ms/expert gap is **concurrent LPDDR5 bandwidth contention** (13.6 GB/s NVMe DMA + 32-thread zstd reads/writes + GPU `launch_hash_rows` sharing the same unified LPDDR5 controller) plus **per-expert `std::sync::Barrier` wakeup jitter** and **synchronous full-expert decode inside `Streamer::reap`** sitting on the ticket-publication critical path.
   - Because PCIe 5.0 NVMe delivers **13.6 GB/s** uncompressed on `rh-anine`, a ~20% byte reduction saves ~0.48 ms/expert on Small (~0.15 ms on Mini), which is smaller than the ~2.58 ms (~0.82 ms) decode latency on the critical path.
2. **Where CPU lossless decompression DOES win today:**
   - **Storage capacity:** 19.3% smaller MXFP8 (Inkling-2-Small: ~467 GiB → ~379 GiB, saving ~88 GiB on hot NVMe) and 24.4% smaller Mini MXFP8, strictly bit-exact, with zero GPU-pinned bounce RAM needed (`cpu_bounce` uses plain `mlock`ed host RAM).
   - **Slower storage tiers** (PCIe 3.0/4.0 NVMe at 3–7 GB/s, or NFS): at ≤7 GB/s disk bandwidth, 11.7 GB/s CPU decode is completely hidden behind disk I/O and yields the full ~19–24% traffic win.
3. **What would make v2 beat v1 on PCIe 5.0 NVMe (~13.6 GB/s):**
   - **GPU-side rANS/Huffman decompression** (implemented below as `ExpertHeader v3`) directly in `gfx1151` CUs, or **async multi-expert decode pipelining**.

## 5. GPU Wave32 rANS (`ExpertHeader v3`) + Compressed-in-RAM `RoutedPool` (2026-12-18)

Following the v2 CPU-zstd diagnosis, we implemented a GPU-native lossless codec (`ExpertHeader v3`, Wave32 12-bit rANS in 256 KiB tiles, 32 interleaved streams/wavefront) plus compressed-in-RAM `RoutedPool` residency (`crates/engine/src/routed/compressed.rs`, decoding hits and misses on demand into a `max_batch * raw_stride` GPU scratch VMM):

- **Codec & Rust GPU kernel:** `crates/artifact/src/rans.rs` (`RANS_TILE_BYTES = 256 KiB`, `RANS_M = 4096`, `BlockCodec::Rans = 2`), `crates/kernels/src/rans.rs` (`rivoli_rans_decode`), `crates/backend/src/hip_activation.rs` (`launch_rans_decode`), `crates/cli/src/bin/compress_routed.rs --codec rans`.
- **Gate coverage:** `kernel_rans_decode` (**6/6 passed**, bit-exact + guard codes), `compressed_pool_rans` (**1/1 passed**, misses + cache hits + eviction/relocation bit-exact), `kernel_coverage`, `docs`, `invariants`, `line_limit`, `matrix`, `hook_guard`, `jscpd` (0 clones), CodeScene **10.0/10** on all new/modified files.
- **On-disk compression (Inkling-2-Small MXFP8, all 48 layers):** 577 GiB → **466 GiB** (80.4–80.5%, 18,432/18,432 experts compressed, 0 raw fallbacks).

### 5.1 Witnessed GPU Measurements (`rh-anine`, flocked, llama-swap paused, GTT 31 MiB pre-arm)

| Benchmark | Variant | Storage / Slots | Throughput | `ffn` / `fetch-wait` (per tok) | Correctness | Witness |
|---|---|---|---:|---|---|---|
| `arena_repro` Small `L00.mxfp8` (512 reads = 16.82 GB raw) | v1 raw (SDMA) | 32.85 MB/expert | 13.14–13.60 GB/s | — | 0/512 mismatches | CLEAN |
| `arena_repro` Small `L00.mxfp8` (512 reads = 16.82 GB raw) | v2 CPU zstd | 26.51 MB/expert | 11.06–11.72 GB/s | — | 0/512 mismatches | CLEAN |
| `arena_repro` Small `L00.mxfp8` (512 reads = 16.82 GB raw) | **v3 GPU rANS** | 26.42 MB/expert | **15.17 GB/s** (**+12–15% vs v1**) | 0 ms CPU decode | 0/512 mismatches | CLEAN |
| `rivoli` Small MXFP8 `--bench 32 --max-mem 100` | v2 CPU zstd | 468 GiB / 2,806 slots | 1.28 tok/s | 131.8 / 635.8 ms (3,235 misses) | — | CLEAN |
| `rivoli` Small MXFP8 `--bench 32 --max-mem 100` | **v3 GPU rANS compressed-in-RAM** | **466 GiB / 3,451 slots (+23%)** | **2.22 tok/s (+73% vs v2)** | **343.9 / 95.9 ms** (2,939 misses) | 32/32 A=B BIT-IDENTICAL | CLEAN (load 2.18→4.54 / 3.38→3.36) |
| `rivoli` Small MXFP8 `--bench 32 --max-mem 64` | v3 GPU rANS compressed-in-RAM | 466 GiB / 2,003 slots (+23%) | 2.19 tok/s | 347.6 / 99.1 ms (3,775 misses) | 32/32 BIT-IDENTICAL to `--max-mem 100` | CLEAN (load 2.77→3.93) |
| `rivoli` Mini MXFP8 `--bench 64 --max-mem 8` | v1 raw | 27 GiB / 457 slots | **9.49 tok/s** | 38.3 / 60.7 ms (6,779 misses) | ref | CLEAN |
| `rivoli` Mini MXFP8 `--bench 64 --max-mem 8` | v3 GPU rANS compressed-in-RAM | 21 GiB / 554 slots (+21%) | 5.20 tok/s | 170.1 / 15.9 ms (5,666 misses) | **64/64 BIT-IDENTICAL to v1** | CLEAN |

### 5.2 Key Findings & Next Step

1. **GPU rANS beats raw PCIe 5.0 NVMe on pure streaming:** `arena_repro` reached **15.17 GB/s** effective raw throughput (+12–15% over 13.14–13.60 GB/s raw NVMe) with 0 CPU load, and on Inkling-2-Small MXFP8 (`--max-mem 100`) `fetch-wait` dropped **6.6×** vs v2 CPU zstd (635.8 ms → **95.9 ms/tok**) while fitting **+23% more resident experts** (3,451 vs 2,806 slots) and cutting misses by 9.1%.
2. **Why compressed-in-RAM still loses to v1 raw on hit-heavy workloads:** Our Wave32 rANS kernel runs at ~31 GB/s (vs ~215 GB/s LPDDR5 peak) because each lane decodes 1 byte/iteration with serialized `u16` state renormalization and LUT lookup. Re-decoding every cache *hit* on demand costs ~0.75 ms/hit on Small (280 hits/tok × ~0.75 ms ≈ +210 ms/tok added to `ffn`, 343.9 ms vs ~132 ms) and ~0.45 ms/hit on Mini (289 hits/tok → +132 ms/tok in `ffn`, 170.1 ms vs 38.3 ms), outweighing the 44.8 ms/tok saved in `fetch-wait` on Mini.
3. **Clear winning path forward:** Both follow-up paths were implemented and merged below (§6).

## 6. Approach 1 (`RAN4` 4×-ILP) & Approach 2 (`FMX8` Fused MXFP8 MoE GEMV, `ExpertHeader v4`) (2026-12-18)

Two complementary GPU rANS accelerations were built in parallel worktrees and merged:

1. **Approach 1 — `RAN4` 4×-ILP standalone `rivoli_rans_decode` (`4bec52d`):**
   - Upgraded `ExpertHeader v3` to 11-bit `M=2048`, 4 independent rANS states/lane, 12 KiB LDS with 512-`u16` per-wave double-buffered stream ring refilled via coalesced `global_load_b128`, parallel CDF prefix sum, `v_readfirstlane_b32` scalar wave pointers, and branchless `v_cndmask_b32` renorm (37 VGPRs, 0 spills).
   - Standalone kernel throughput jumped **3.1×** (~31 → **96.0–96.7 GB/s** on Small L00 / **105.5 GB/s** warm on Mini L00; **174.1 GB/s R+W DRAM**).
   - `arena_repro` Small `L00.mxfp8`: **16.90 GB/s** (**+24% vs v1 raw**, 0/512 mismatches).
   - Mini MXFP8 `--max-mem 8` E2E: **8.20 tok/s** (up from 5.20 tok/s `RAN3`; `ffn` 73.4 vs 170.1 ms).
2. **Approach 2 — `FMX8` fused rANS → MXFP8 MoE GEMV (`e5e77b7`, `ExpertHeader v4`):**
   - Fuses 11-bit 4-state-ILP rANS directly into `moe_gateup_mxfp8_situ` and `moe_down_mxfp8_weighted` (`crates/artifact/src/rans_mxfp8.rs`, `crates/kernels/src/rans.rs`), eliminating the scratch VMM and 3× LPDDR5 round-trip (9,232 B LDS, 7 WGs/CU, raw `ue8m0` scales, exact `dot_mxfp8` accumulation order).
   - **Mini MXFP8 `--max-mem 8` E2E:** **9.23–9.43 tok/s** (**beats v1 raw** 9.05 tok/s; 540 vs 457 slots, `ffn` 62.7 ms, `fetch-wait` 39.3 ms vs 64.1 ms v1, **64/64 BIT-IDENTICAL**); all-resident `--max-mem 64`: **12.15–12.20 tok/s** (64/64 bit-identical).
   - **Small MXFP8 (`--codec rans-mxfp8`, all 48 layers: 577 → 483 GiB, -16.3%, 18,432/18,432 compressed, 0 raw fallbacks):**

| Arm (`rh-anine`, flocked, GTT 17 MiB) | Disk / Resident Slots | Throughput | `ffn` / `fetch-wait` per tok | Correctness | Witness |
|---|---|---|---:|---|---|
| Small `v4` `--bench 32 --max-mem 100` (run A) | 483 GiB / 3,345 slots (0 scratch) | **2.35 tok/s** | 202.7 / 210.7 ms (2,973 misses) | 32/32 BIT-IDENTICAL to v3 | CLEAN (load 4.50→6.04) |
| Small `v4` `--bench 32 --max-mem 100` (run B) | 483 GiB / 3,345 slots (0 scratch) | **2.63 tok/s** | 204.6 / 163.3 ms (2,973 misses) | 32/32 BIT-IDENTICAL to run A | CLEAN (load 6.04→8.64) |
| Small `v4` `--bench 32 --max-mem 64` | 483 GiB / 1,946 slots (0 scratch) | **2.39 tok/s** | 196.9 / 210.9 ms (3,888 misses) | 32/32 BIT-IDENTICAL to 100G | CLEAN (load 8.64→6.78) |
| Small `v4 + LDS ring` `--bench 32 --max-mem 100` (A/B) | 483 GiB / 3,345 slots (0 scratch) | **3.12–3.17 tok/s** | **110.0–110.8 / 193.5–199.3 ms** (2,973–2,975 misses) | **32/32 BIT-IDENTICAL** (A=B=old v4) | CLEAN (load 3.10→5.09) |
| Small `v4 + LDS ring` `--bench 32 --max-mem 64` | 483 GiB / 1,945 slots (0 scratch) | **2.74 tok/s** | **109.7 / 244.0 ms** (3,896 misses) | **32/32 BIT-IDENTICAL** to 100G | CLEAN (load 5.09→5.40) |
| Small `v4 + LDS ring` `--bench 64 --max-mem 100` | 483 GiB / 3,345 slots (0 scratch) | **3.51 tok/s** (+15–19% vs v1 raw 2.96–3.05) | **116.0 / 157.7 ms** (5,043 misses, 19,149 hits = 79.2%) | prefix 32/32 BIT-IDENTICAL to 32-tok A | CLEAN (GTT 17 MiB, load 1.62→3.00) |

3. **Combined `FMX8 + RAN4 LDS ring` (`4d920ca`):**
   - Wiring `RAN4`'s 512-`u16` per-wave LDS double-buffered stream ring (`global_load_b128` + `v_readfirstlane_b32` + branchless `v_cndmask_b32` renorm) into `FMX8` boosted fused kernel throughput **3.1–3.4×**: Mini-8exp **60.7 → 188.5 GB/s** (87% of raw v1), Small-8exp **63.0 → 215.1 GB/s** (**98% of raw v1** 219.1 GB/s).
   - Mini MXFP8 E2E: `--max-mem 8` **11.31 tok/s** (**+20–25%** vs 9.05–9.49 tok/s v1 raw; `ffn` 39.9 vs 38.3 ms), `--max-mem 64` all-resident **20.94 tok/s** (95% of v1 raw), **64/64 BIT-IDENTICAL**.
   - Small MXFP8 E2E: `--max-mem 100` **3.12–3.17 tok/s** at 32 tok (`ffn` **110.0–110.8 ms** vs 202.7–204.6 ms before ring and 343.9 ms `RAN3`; **2.48×** vs 1.28 tok/s v2 CPU zstd), `--max-mem 64` **2.74 tok/s**, **32/32 BIT-IDENTICAL**. On the matched 64-tok, `--max-mem 100`, `2q` arm vs `inkling2-port.md` v1 raw (2.96–3.05 tok/s, wall 327.7 ms = ffn 111.4 + fetch-wait 205.5): **3.51 tok/s**, wall **284.7 ms** = attend 2.3 + **ffn 116.0** + **fetch-wait 157.7 (-23.3%)** + head 8.7 ms, 19,149 hits / 5,043 misses (**79.2% hit rate**, +539 resident slots), prefix 32/32 bit-identical to the verified 32-tok run, witness CLEAN.

## 7. `FFP8`: block-128 FP8 e4m3 experts (`ExpertHeader v6`) (2026-12-25)

The `FMX8` record with an f32 scale per 128x128 block in place of the `ue8m0` scales, and its quads in the order the FP8 dot
product reads its words (`crates/artifact/src/rans_fp8.rs`, `crates/kernels/src/rans_fp8.rs`; both formats share
`rans_fused.rs`). First user: GLM-5.3-Flash, whose experts are read from the upstream snapshot, so `pack_snapshot` writes only
a second copy of the experts and the snapshot stays the source (`--expert-copy DIR`).

- Order-0 entropy of six real experts is 80.2%; conditioning on the row, the column or the matrix gains under 0.1 point. The
  records are 81.5 to 82.3% of raw, layer by layer, all 12,384 byte-identical when unpacked.
- Fused products over eight experts: gate and up 190 GB/s against 188 raw, down 148 against 207. Plain unpacking 84 GB/s.
- Decode, 160 tokens, same ids: 4.25 against 3.45 tok/s at 110 GiB, 3.72 against 2.90 at 90 GiB (`glm53-flash-port.md` §4).
