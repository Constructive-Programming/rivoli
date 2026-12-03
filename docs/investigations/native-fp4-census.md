---
status: live
scope: engine
verdict: CENSUS AND PLAN (2026-12-03, deviceless; read from checkpoint headers and Hub metadata, nothing run on the device). Of the models rivoli serves or ports, ONE has a first-party NVFP4 checkpoint it does not yet serve natively, Inkling 2 Small (main repo NVFP4 on layers 0-39 and MXFP8 on 40-47; rivoli converts from the vendor's secondary all-MXFP8 repo to `.f4`). Kimi-K3 and DeepSeek-V4 ship MXFP4 that `.f4` already holds, Qwen3.8-Flash-Next and GLM-5.2 ship FP8, Muse Glimmer ships bf16, and the NVFP4 repos for those are NVIDIA or third-party PTQ, not the vendors' own; Flint was not censused (no checkpoint). Small is a priced hypothesis, not a win: the Mini machinery reuses, but Small streams, so NVFP4's 5.9% larger experts cost pinned slots and fetch bandwidth (estimated 3-6% tok/s with an f4 tail on layers 40-47) against a fidelity gain that is only ONE f4 hop (measured +0.70 to +0.77% PPL, inconclusive), not Mini's two. Six stages, each able to end in a measured "not worth it".
---

# Native FP4 beyond Mini: census, ranking, and a plan for Inkling 2 Small

**LIVE, 2026-12-03, branch `kryptt/inkling-nvfp4`. Deviceless, plan only.** No checkpoint was copied
and nothing ran on the GPU. Scripts and the saved headers, `hf_quant_config.json`, README and index are
in `/var/cache/rivoli/scratch/inkling-nvfp4-models/` (`small-nvfp4/`). Mini's record is
`inkling-nvfp4.md`; this asks where else it applies. A hypothesis, not a spec.

## 1. Census

"First-party" = the model's own vendor publishes the FP4 bytes. A quantizer's PTQ (NVIDIA ModelOpt,
community) adds a lossy step to the vendor's values and is not that.

Read: on-disk `config.json`/`hf_quant_config.json` under `/swarm/storage/ai/rivoli` and
`/var/db/rivoli`; safetensors headers only (first `8 + header` bytes); Hub metadata by API. Hub
revisions read: `thinkingmachines/Inkling-2-Small` 885d78bfca61, `-MXFP8` 14f2cb29a5d0,
`moonshotai/Kimi-K3` 0352df43ab9a, `deepseek-ai/DeepSeek-V4-Flash-0731` 7872f01b1d1f,
`Qwen/Qwen3.8-Flash-Next-FP8` 7fb48d708ca6, `zai-org/GLM-5.2-FP8` f33c6dc501ee,
`meta-models/Muse-Glimmer-30B` 1297fd7dfeac.

| model | first-party checkpoint | rivoli stores | native FP4 gap |
|---|---|---|---|
| Inkling 2 Mini | NVFP4 L0-19 + MXFP8 L20-23 | `.nvfp4` + `.mxfp8`/`.f4` (this branch) | closed on branch |
| **Inkling 2 Small** (48 layers, 384 experts, top-8) | **main repo NVFP4 L0-39 + MXFP8 L40-47**; secondary `-MXFP8` repo MXFP8 L0-47 | `.f4` from the MXFP8 repo (`inkling-2-small-fp8-f4-art`, 290.5 GiB routed) or `.mxfp8` (564 GiB) | **open** |
| Kimi-K3 (93 layers, 896 experts) | `mxfp4-pack-quantized`: e2m1, group 32, uint8 (e8m0) scale, routed experts only | `.f4`; "e2m1 nibbles with e8m0 group scales at 32 — exactly what `.f4` holds" (`k3-first-checkpoint.md:100`) | none |
| DeepSeek-V4-Flash-0731 (43 layers, 256 experts) | routed experts I8-packed e2m1 + `F8_E8M0` per 32 (scale count = 1/32 of unpacked); the rest FP8 e4m3, ue8m0 block scales | `.f4` (`v4-f4-full`) | none by layout; byte-verbatim of the repack not re-verified here |
| Qwen3.8-Flash-Next (48 layers, 512 experts) | FP8 e4m3, block [128,128]; Qwen's only quantized repo is `-FP8` | rivoli's own re-quantization | none: no vendor FP4 |
| GLM-5.2 (78 layers, 256 experts) | FP8 block 128, bf16 | int3-vq / int4 | none: no vendor FP4 |
| Muse Glimmer 30B | bf16 (every tensor BF16); no NVFP4 of Glimmer from Meta | `glimmer-30b-fp8` (rivoli's) | none |
| Flint | no checkpoint on disk or in the docs | - | not censused |

Third-party NVFP4 (not first-party): `nvidia/{Kimi-K3,DeepSeek-V4-Flash-0731,GLM-5.2}-NVFP4` (cards:
"quantized with Model Optimizer", "not owned or developed by NVIDIA"); `RadixArk`, `Inferact`,
`primitive-ai` for Qwen. For FP8 sources they add a step; for V4/K3 they swap a native 4-bit grid for
another. Using them as a GLM target also raises streamed bytes (4.5 bpw against int3-vq), which P5 prices
as a loss before fidelity is asked. Not planned. Two unverified asides: `meta-models/Muse-Spark-Open-816B-A42B-NVFP4`
exists (a model rivoli neither serves nor ports; its card was not read, the Hub rate-limited it), and
`thinkingmachines/Inkling-Small-NVFP4` is the first-generation model (42 layers, 256 experts), not Small 2.

### Inkling 2 Small's NVFP4

From `hf_quant_config.json` (NVFP4 expert tensors: layers 0-39; MXFP8: 40-47, contiguous), the headers of
shards 1 and 20 and the index (390,056,448,320 B, 24 shards + `mtp.safetensors`). Same schema as Mini's:

| family (E = 384) | dtype, shape |
|---|---|
| `layers.{0..39}.mlp.experts.w13_weight` | U8 `[E, 4608, 2304]` (2·inter gate/up rows interleaved, hidden/2 bytes) |
| `w13_weight_scale` / `w2_weight_scale` | F8_E4M3 `[E, 4608, 288]` / `[E, 4608, 144]`, one e4m3 per 16 values |
| `w2_weight` | U8 `[E, 4608, 1152]` |
| `w13_weight_amax`, `w2_weight_amax` | F32 `[E]` |
| `*_weight_outer_scale_denominator` | F32 `[1]`; `weight_scale_format: amax_denominator`, factor = amax / denominator |
| `layers.{40..47}` experts | F8_E4M3 weights, U8 ue8m0 scales per 32 |

Attention, router, `unembed` are bf16/f32, as rivoli reads them. The vendor's reference also quantizes
activations to NVFP4 per token; rivoli keeps fp32 activations, the position Mini's N0 took. The README
says the model "was pretrained, midtrained and post-trained in NVFP4, so this is the native precision",
recommends the NVFP4 checkpoint, and puts the MXFP8 at "a very marginal 1-2 percentage points gain over
the NVFP4 checkpoint over evals".

Per expert (3·4608·2304 = 31,850,496 weights): `.f4` 16,920,576 B (4.25 bpw, stride = block);
`.nvfp4` block 17,915,904 + 16 B tail = 17,915,920, **stride 17,920,000** (4.5 bpw); `.mxfp8` 32,845,824.
Mini's "the tail fits in padding the stride already had" does not hold here: Small's block is exactly
4374 · 4096 B, so the tail adds one 4096 B alignment step (+0.023%). `nvfp4_expert_stride` already
pads after adding the tail, so no code changes, but the comment at `quant/nvfp4.rs:15-16` states the
Mini property as universal and should be qualified when S3 touches the file.

## 2. Benefit the Mini result predicts

Mini (`inkling-nvfp4.md`): two re-quantizations cost +0.01606 nats (≈1.6% PPL, 95% CI
[+0.00791, +0.02421]) against the vendor's values; native beats the f4 tail by 0.00253 nats
[−0.00500, −0.00006]. Resident speed: f4 28.42 tok/s, native 27.86 (−2% on +13.2% routed bytes); the
f4-tail arm's speed was never measured (window 15 predicted, window 17 only gave ffn +0.29 ms).

**Fidelity, Small: one hop, not two, and unresolved.** Small's source is the vendor's MXFP8 repo, so
rivoli does ONE re-quantization (MXFP8 to f4). Measured cost: +0.00701 (bf16-latent) / +0.00764
(fp32-latent) nats, +0.70 to +0.77% PPL, 95% CI [−0.00007, +0.01534] on the fp32 arm at 2,991 tokens
(`inkling2-port.md:475`), inconclusive against the 1% bar. The vendor says its MXFP8 is 1-2 points
BETTER than its NVFP4, so the reference "vendor values" that native would restore is not clearly better
than the MXFP8 baseline: the gain is anywhere from nothing (or slightly negative) to the top of that
interval, about 1.5% PPL.

**Bytes a token, Small (P5).** 8 experts × 48 layers, block bytes:

| artifact | routed bytes a token | vs `.f4` | routed set |
|---|---|---|---|
| `.f4` everywhere (today) | 6.498 GB | - | 290.5 GiB |
| NVFP4 L0-39 + `.f4` L40-47 | 6.816 GB | +4.9% | 304.7 GiB |
| NVFP4 L0-39 + verbatim MXFP8 L40-47 | 7.835 GB | +20.6% | 350.3 GiB |

Small streams, so the extra bytes cost at two points. Estimates from the Wave 3 measurement (FP8 +
`.f4`, 100 GiB, `2q`: 5,722 of 18,432 experts pinned, 83.8-89.6% hit, 156.4 / 132.6 ms a token cold /
warmed, fetch-wait 72.6 / 47.8 ms; `inkling2-port.md:475`):
1. **Pinned slots.** The planner pins a layer-major prefix (`residency.rs`, `plan_pools`, `chain_charge`),
   so with a 5,722 · 16,920,576 B budget every pinned expert sits in the NVFP4 pool: 5,722 · 16.92 / 17.92 ≈
   **5,403** (29.3% against 31.0%), for either tail. The tail only changes the streaming pool's batch
   reserve, about 7 slots.
2. **Miss traffic.** A miss on L0-39 reads +5.9%; layers 40-47 are unchanged with the f4 tail. With the hit
   rate held, fetch-wait rises about 4.5-5.9% (72.6 → ~76-77 ms cold); if the hit rate falls one point,
   about +12% (→ ~81 ms). **6.39 → ~6.0-6.2 tok/s cold, 7.54 → ~7.2-7.4 warmed: −3 to −6%.**

Verbatim MXFP8 on L40-47 doubles the miss bytes of eight layers that always stream: about −11% before any
hit-rate loss. It is dominated by the f4-tail arm and is not carried in the plan; if the owner wants
the vendor's bytes whole, S3's converter flag is the Mini one (`--nvfp4-tail`). Mini's resident figures are
compute-bound and should not be expected to transfer to a fetch-bound member.

**Ranking.** (1) Inkling 2 Small. Nothing else qualifies (§1).

## 3. Plan: native NVFP4 experts for Inkling 2 Small

Every stage can end in a measured "not worth it". Each gate ships with a recorded red proof; each
tolerance carries provenance measured before the kernel is scored (CLAUDE.md).

**Reuses as-is:** the Nv4 nibble format and kernels (`moe_gateup_nvfp4_situ`, `moe_down_nvfp4_weighted`,
which read `hidden` and `inter` from the launch span, `moe_mxfp8.rs:124-136`); `Nvfp4Layout`
(`hidden`, `inter`), `RoutedFmt::Nvfp4`, the `NV4\0` magic, `pack`/`unpack`/`census_mismatches`,
`nvfp4_source` in the manifest; the two-pool pin (`plan_pools`, `chain_charge`, `pool_for`);
census gates g1-g2, the kernel census rows, `inkling_draws.rs`; the converter pass `nvfp4_pass.rs`
(`Pass`, `split`, `Tail`).

**New:**
1. **The source**, 390 GB, belongs on cold (`/swarm/storage/ai/rivoli/inkling-2-small-nvfp4-src`, 3.2 TiB
   free), pinned by Hub revision (885d78bfca61 at census) and per-shard hash. Owner's GO.
2. **A tolerance at Small's shape.** `NVFP4_EXPERT_REL_TOL = 1.60e-6` was measured at 2304/1152 columns;
   an fp32 dot's floor depends on its length, so it is re-measured, not inherited.
3. **The kernel at 4608/2304 columns** (288/144 scale groups a row against Mini's 144/72): the lane split
   and unroll are re-scored, not assumed.
4. **`convert_inkling_small` native mode.** `Pass` holds one `&Safetensors` and scans every layer through
   it, while Small opens shards per layer (`open_indexed`, `convert_inkling_small.rs:387,477`), so the pass
   is made callable from there, not copied (jscpd is zero budget).
5. **A streaming multi-pool.** Mini pins everything (`preload_all`); its "partial-residency P4 ids on the
   multi-pool artifact" is OWED. Small is the first multi-pool that streams, so the pool chain's "no later
   unit pins while an earlier one streams" decodes under pressure here for the first time.

**Stages**
- **S0, source (host; owner GO).** Fetch to cold; a census test asserts §1's table (40 + 8 layers, every
  dtype and shape), skips without the source, fails under `RIVOLI_INKLING_REQUIRED`; red on a planted
  dtype swap. Optional free cross-check: the vendor's MXFP8 L40-47 bytes in both repos; if they differ, the
  MXFP8 repo is an independent quantization and S4's comparator needs a sentence.
- **S1, oracle and tolerance at Small's shape (deviceless).** Small draws in `inkling_draws.rs` (real
  expert bytes via the shard mmap): fp32 floors (sequential, wave32 strided, wave32 ×16 fma; folded and
  hoisted) on ≥ 2 draws, e.g. L00 and L39; the tolerance is the worst cell with headroom stated, refused
  below the floor or more than 1% above it; the N0 defect matrix shown adversarial on Small's bytes first.
- **S2, kernel at Small's width (device; owner GO, flock, witness).** Suite at the S1 tolerance; the per-32
  and factor plants must redden BOTH draws. If the dot length breaks the lane layout or the tolerance,
  the stage ends there.
- **S3, container, converter, multi-pool pin.** Stride 17,920,000; native mode; g1 (hash per vendor
  tensor, 40 layers) and g2 over 0..48; g3-g4 as Mini's; a new streaming-P4 gate: identical ids at two
  budgets, one where pool 0 streams and pool 1 does not, and the reverse.
- **S4, quality (device; owner GO).** Paired dNLL by `bin/ppl` on Small FP8-trunk artifacts that differ
  only in experts: served `.f4` and NVFP4 + `.f4` tail, A-vs-A control on the native arm first.
  Pre-registered: ship on quality only if the interval against served `.f4` excludes zero on the
  favourable side with a point estimate ≥ 0.0025 nats (≈ the smallest effect Mini resolved, 0.00253);
  straddling zero is inconclusive. Sizing: the 2,991-token run's half-width was ±0.0077, so
  resolving 0.0025-0.003 needs about (0.0077/0.003)² ≈ 6.6× the tokens, **~20,000**, a teacher-forcing
  job of hours at 6-7 tok/s. Tell the owner the budget before running it.
- **S5, speed (device; owner GO).** Interleaved `--bench 64` at 100 GiB, `2q`: served `.f4` on the
  regression-control binary, then `.f4` and NVFP4 + `.f4` tail, printing fetch-wait, pinned count, hit
  rate beside tok/s. Predictions written before the arms run: **~5,403 pinned; 6.0-6.2 tok/s cold.**
  The owner prices quality against speed; the report gives both side by side.

### What would make this wrong
1. **The f4 hop costs nothing at Small** (S4's interval straddles zero or leans the other way at ~20k
   tokens): the 3-6% buys nothing and "not worth it" is the result; Mini's 1.6% was then the first hop alone.
2. **Streaming costs more than the owner prices the fidelity.**
3. **S1's floor at 4608 columns is outside what the shipped dot meets** (Mini: the wave32 cells sat 4.8×
   under the sequential floor, `inkling-nvfp4.md:85`): the lane layout is wrong for Small.
4. **A multi-pool streaming P4 break at S3** ends the effort until fixed, whatever the quality.
5. **Space.** NVFP4 + `.f4` tail is ≈ 327 GB of experts plus the FP8 trunk against 338 GB free on
   `/var/db/rivoli` (btrfs, 1.7 TB, 81% used, `df` 2026-12-03, fluctuating); performance tests need hot
   storage, and cold must hold a copy before any hot copy goes. Freeing space is the owner's call.
