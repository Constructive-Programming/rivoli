---
status: live
scope: engine
verdict: PLAN, NOT STARTED (2026-12-14). Owner direction — the engine reads upstream HuggingFace safetensors checkpoints directly and every rivoli on-disk format (.f4, .mxfp8, .nvfp4 containers, .vq3, .i4, .engram, resident.safetensors repacks, manifest.json) is deleted with its converter. DeepSeek-V4-0731, V4.1-1017 and GLM-5.2 are dropped, every rivoli-quantized variant (Inkling f4/fp8-trunk/re-quantized mxfp8, Glimmer fp8, DFlash2 fp8) is deleted, and V4.1-1214 is the first model loaded the new way. Lossless compression is exempt from the standard-formats rule, and compressed copies live on disk (§5 D5). §5 D6 measured 2026-12-20: V4.1 scales held compressed in RAM (arm B) and an on-disk compressed copy (arm C) both decode identical ids and give no tok/s win beyond the A-vs-A floor at 128 tokens, so both are DROPPED; Engram scales were not tried.
---

# Standard formats only: read upstream checkpoints, delete the converters

## 1. The direction (owner, 2026-12-14)

- The engine loads a model from its upstream HuggingFace snapshot directory: `config.json`,
  `model.safetensors.index.json`, the shards, the tokenizer files. Nothing else.
- Every rivoli-specific on-disk format goes, along with the code that writes or reads it:
  the `.f4` / `.mxfp8` / `.nvfp4` / `.vq3` / `.i4` expert containers and their 40-byte
  headers (`crates/artifact/src/format/header.rs`), `resident.safetensors` repacks, the
  `.engram` side files, Qwen's per-layer `L{ll}.experts.safetensors`, `codebooks.f32`,
  `manifest.json`, and every `convert_*` binary.
- All earlier DeepSeek versions are dropped: V4-Flash-0731 and V4.1-Flash-1017. V4.1-Flash-1214
  (revision `1589ebaad349c28fa53ee02584ff0b48c1728522`; same `config.json`, tensor names and
  `model.py` as 1017, retrained weights, span-aware prompt tokenization) is the only DeepSeek.

## 2. What the converters do today, per model

Surveyed 2026-12-14 from safetensors headers and the converter sources. "Lossless" means
every byte the engine reads today is either a copy of an upstream byte or an exact widening
of one, so the direct path can be held to bit-identical outputs.

| model | upstream routed experts | converter does | lossless? |
|---|---|---|---|
| DeepSeek-V4.1-1214 | e2m1 `I8` + e8m0, 6 tensors in 2 contiguous regions per expert (scales 1.1 MB, weights 17.7 MB), one shard per layer | `.f4` relayout (w1,w3,w2 with scales adjacent); e8m0 resident scales widened to f32; bf16 norms/gates widened to f32; Engram weight+scale interleaved into 264-byte rows | yes |
| DeepSeek DSpark drafter | same as above, `mtp.0..2` in shards 44–46 | same | yes |
| Kimi-K3 | compressed-tensors MXFP4, 6 tensors in 1 contiguous region per expert | `.f4` relayout; resident set byte-copied | yes |
| Qwen3.8-Flash-Next | per-expert fp8 block-128, 6 tensors; gate/up and down can sit in different shards; BF16 scale grids | six tensors regrouped per expert into `L{ll}.experts.safetensors`; scale grids widened to f32; n-gram table copied | yes |
| Muse Glimmer-30B (dense) | — | bf16 copy, norms widened | yes (`--fp8` variant: no) |
| Glimmer drafters | bf16 | bf16 copy, norms widened | yes (DFlash2 `--fp8`: no) |
| Inkling 2 Small, MXFP8 source | fused `[384, …]` MXFP8, gate/up rows interleaved | `.mxfp8` repack with w13 de-interleave | yes |
| Inkling 2 Small, NVFP4 source | fused NVFP4 (layers 0–39) + MXFP8 (40–47) | `--nvfp4` keeps bytes, permutes rows, adds amax tail | yes |
| Inkling 2 Mini | fused NVFP4 (0–19) + MXFP8 (20–23) | default: dequantizes to bf16 (exact); `--nvfp4`: bytes kept | yes for these two |
| Inkling `--f4`, `--mxfp8` (re-quant of NVFP4 layers), `--fp8` trunk | — | **rivoli quantizes** | **no** |
| GLM-5.2 | fp8 block-128 (source checkpoint no longer on disk) | **rivoli quantizes** to int3-VQ (`.vq3` + codebooks) and int4 g128 (`.i4`); embed/head requantized to int8 | **no** |

The fastest witnessed configurations of two models depend on rivoli's own quantization:
Inkling 2 Small at 6.39–7.54 tok/s is `FP8 trunk + .f4`, against 3.05 tok/s for the
lossless `BF16 + .mxfp8`; GLM-5.2 at 3.03 tok/s is int3-VQ, whose routed set is 298 GB
against the upstream fp8's 735 GB (9.2 vs 22.65 GB of cold expert bytes per token, P5).

## 3. What the engine must learn

1. **Open a snapshot, not an artifact.** Architecture and config come from `config.json`
   (`schema.rs` already falls back to it). The fp8 block comes from `quantization_config`.
   The layer plan comes from the index's tensor names and dtypes. A tensor is located by
   name through `model.safetensors.index.json`. `Safetensors::open_dir` already mmaps every
   shard; that includes the two ~101 GB Engram shards, which is virtual address space only.
2. **Routed experts as a list of byte regions.** Today `ExpertSet::read_spec`
   (`format/set.rs:197-209`) returns one `(fd, offset, len)` per expert, and
   `check_reads_fit_their_slots` (`routed/geom.rs:183-210`) requires a 4096-aligned start
   and stride. Upstream gives 2–6 regions per expert, at unaligned offsets (no sampled
   expert region starts on a 4 KiB boundary), and for Qwen across two shards. The
   `Streamer` primitive already reads an aligned superset and returns the sub-offset
   (`fetch/stream.rs:86-104, 339-395`); `asyncfetch.rs:513-537` discards it. The change:
   an expert becomes up to six `(fd, offset, len)` regions, each read as an aligned
   superset into its own sub-slot, and the six kernel pointers (`abi/src/expert.rs:47-61`)
   point at the useful bytes. Cost: at most 8 KiB of edge pages per region, against
   17–33 MB experts.
   **Step-1 design, from reading the fetch path (2026-12-14).** Two changes and nothing
   else in the ring:
   - `Streamer::reap` copies the whole aligned superset to the slot BASE
     (`fetch/stream.rs`, `copy_bounce_to_slot`), which is the only reason a slot must start
     at sub-offset 0. Copying only the useful window, `len` bytes from `arena + sub`, to
     `dst` lets `dst` sit anywhere in a slot.
     `RoutedGeom::check_reads_fit_their_slots` then shrinks to "the regions tile the slot
     without overlap", and the bounce span stays `slot_span(len)`.
   - `RoutedGeom`'s table goes from one `(fd, begin, len)` per expert to up to six
     `(fd, begin, len, slot_off)` regions, and the six projection offsets become the
     regions' `slot_off`s. `AsyncFetch::submit` already hands out one ticket per read, so a
     cold expert is K reads and K tickets, and the consumer's existing `wait` runs K times.
     The ring's entry count must cover K × top-k per layer (6 × 6 = 36 for V4.1).
3. **Move the converter's exact transforms to load time.** Widening e8m0 and bf16 to f32
   for resident tensors, de-interleaving Inkling's w13 rows (or teaching the kernel the
   interleaved stride), gathering Inkling's NVFP4 amax/denominator into resident memory,
   Inkling's renames, `unembed` truncation, `rel_proj` transpose and query-bank merge,
   Qwen's BF16 scale grids. All resident or tiny; none is per token except the w13 order,
   which is decided per kernel.
4. **Engram reads the split layout.** Measured 2026-12-14
   (`/var/cache/rivoli/scratch/engram-bench/`, witnessed, 3 alternating repeats of 2,000
   24-row batches): 264-byte interleaved rows cost 1.85–2.10 ms per batch, the upstream
   256 + 8 byte split 3.57–3.62 ms cold, and 1.87 ms when the 3.07 GB per-layer scale
   region is in page cache. So the scale arrays (6.1 GB for both layers) are a pin
   candidate sized by free memory (P6), and the unpinned cost is about +3.3 ms per token at
   most. Independently, the engine issues the 48 row reads one at a time; batching them
   through io_uring is a separate win under either layout.
5. **Prompt tokenization for 1214.** `encoding.py`'s new `tokenize_prompt` keeps template
   control tokens as special ids and tokenizes the same text inside user or tool content as
   plain text; the eight grounding markers in assistant content stay special. Our serve
   path renders a string and runs `tok.encode` over it (`serve/mod.rs:292`), which turns
   any marker text in user input into a control token. The V4.1 renderer must carry the
   spans, gated by gold ids from 1214's own `tokenize_prompt`, including an injection case.
   **Landed 2026-12-18** (`kryptt/stdfmt-v41tok`): the renderer emits a `Prompt` carrying its
   control-token spans and `Tokenizer::encode_prompt` honours them; the gate is
   `v41_encoding_gold.rs::prompt_ids_match_the_reference_tokenize_prompt` (16 cases, 10 of them
   differing from a whole-string encode; red proof in `gate-red-proofs.md` §34). Because that
   gate skips without the checkpoint, `v4_encoding::tests::v41::control_token_spans` holds the
   span classification itself against the reference's own `special_spans` for one conversation,
   and runs everywhere. The V4 (0731)
   dialect still tokenizes the whole string and goes with that arm's teardown.
   **Known limit:** like every V4/V4.1 gold suite, the gate skips (passes, printing SKIP) when
   the checkpoint is absent, because `Checkpoint::dir` (`crates/artifact/tests/common/vectors.rs`)
   skips on its default path; only an explicitly set `RIVOLI_V41_SRC` that does not resolve fails.
   So on CI, which has no checkpoint, it checks nothing.

## 4. Order of work, and the gates that hold it

The ordering rule: **every lossless model gets a layout-equivalence gate before its
converter is deleted.** While `RoutedRepack` and the resident writers still exist, a
deviceless test reads N sampled experts and resident tensors through the new path and
compares them byte for byte against what the converter would have written from the same
source. The gate is red-proofed by one planted wrong region offset and one swapped
projection. Only then does the converter go.

1. **Shared loader** (§3.1–3.3): snapshot open, multi-region expert reads, load-time
   transforms. Deviceless unit tests on the region math, including a straddling read and a
   cross-shard expert.
2. **DeepSeek-V4.1-1214 first**: it is the model without an artifact, so it forces the
   loader. Its equivalence gate runs against the converter's functions applied to the 1214
   checkpoint, not against a second 470 GB artifact. Then the prompt span work (§3.5), the
   Engram split read, new references captured from 1214 (Engram oracle, smoke and
   dspark-lossless reference ids, parity), and a witnessed decode number on hot NVMe.
   Delete: `convert_v41`, `convert_v41_dspark`, `convert_v4`, `v4_config`, `V4Pin`,
   `v4/attn.rs`, `v4/blocksel.rs`, `Arch::DeepseekV4`, `tests/smoke-v4.sh`, V4 references.
   Shared `engine/src/v4/*` helpers that V4.1, K3, Inkling and Qwen use move rather than die.
3. **Kimi-K3**: one region per expert, resident set already byte-copied; the smallest
   change. Checkpoint is cold-only today.
4. **Qwen3.8-Flash-Next**: cross-shard experts and BF16 scale grids; `qwen/pool.rs`
   already reads named fp8 tensors.
5. **Glimmer + drafters**: bf16 only; `glimmer/pin.rs` already memcpys from mmapped
   safetensors.
6. **Inkling 2 Small / Mini**: lossless arms only (MXFP8 or NVFP4 source); the de-interleave
   decision (§3.3).
7. **GLM-5.2**: per decision D1.
8. **Teardown**: `crates/artifact/src/format/{header,layer,set,repack,mxfp8_repack,expert}.rs`,
   `meta.rs`, quantizer encode paths, the `convert_*` binaries and their tests, kernels
   with no remaining format (the kernel census and `kernel-inventory.md` move with them,
   both ends), gate scripts that grep `manifest.json`, README, site and INDEX rows.

Every model's switch is judged by its existing first-party parity or smoke gate plus a
witnessed decode number against its last recorded one; for the lossless models the greedy
ids must not change.

## 5. Owner decisions

- **D1 — GLM-5.2: dropped** (2026-12-14). Its only runnable form was rivoli's int3-VQ and its
  upstream fp8 source is no longer on disk. Step 7 of §4 becomes deletion: the GLM arm,
  `convert`, `fp8_to_i4`, `add_indexer`, `glm_config`, the VQ and int4 quantizers and kernels,
  and the GLM gates (`parity-glm.sh`, `smoke-glm.sh`, the GLM cells of `ppl-gates.sh`,
  `determinism-glm.sh`). Gates that used GLM as their reference model need a new one.
- **D2 — rivoli-quantized variants: deleted** (2026-12-14): Inkling `--f4`, re-quantized
  `--mxfp8` and `--fp8` trunk, Glimmer `--fp8`, DFlash2 `--fp8`. Inkling runs from its
  upstream MXFP8 or NVFP4 checkpoints only; Inkling 2 Small's witnessed 6.39–7.54 tok/s
  configuration goes with them, and the NVFP4 source's number is owed.
- **D3 — converted artifacts on cold storage: deleted** (2026-12-14). GLM, every
  rivoli-quantized variant and both 1017 artifacts went the same day. The lossless
  artifacts the engine still runs (`kimi-k3-f4`, `qwen38-flash-next-rivoli`,
  `inkling-2-small-mxfp8-art`, `glimmer-30b-bf16`) go when that model's switch is green, so
  each switch keeps a same-box before/after decode number.
- **D4 — Engram scale pinning: open, leaning no until measured.** Pinning the 6.1 GB
  removes 48 random 4 KiB reads per token, worth at most the measured +3.3 ms. The same
  6.1 GB as routed-expert residency holds about 325 more 18.8 MB experts (2.1% of 15,360);
  under uniform routing that is about 5 fewer expert reads per token (about 96 MB), which
  is worth more if those reads are on the critical path and less if the overlap hides
  them. And the engine issues its 48 row reads one at a time; reading each 24-row batch
  concurrently should shrink the split layout's penalty without spending memory. So:
  batch the reads first, measure the remaining split cost, and let P6 decide the pin from
  measured ms per GB against the expert pool's.

- **D4 corrected 2026-12-19: absorbed by D6.** The owner accepted D6, which measures the
  Engram scale arrays together with the expert scales, held compressed in RAM. The analysis
  above is kept as D6's starting point. It stands for the raw-pin option D6 is measured against.
- **D5 — lossless compression: exempt from the standard-formats rule, and compressed copies
  live ON DISK** (owner, 2026-12-19; on disk confirmed the same day: "nvme reads are where
  the wins start"). The merged codecs (`docs/investigations/lossless-routed-compression.md`:
  ExpertHeader v2 zstd, v3 RAN4 rANS, v4 fused rANS + MXFP8 GEMV, the compressed-in-RAM
  `RoutedPool`) stay, and so does the container they read, which makes that container the one
  rivoli on-disk format left. A compressed copy is admitted because it is a bit-exact function
  of the pinned upstream checkpoint. It must carry the checkpoint revision it was made from and
  pass `compress_routed --verify` before it is used. A requantization is never admitted.
  Inkling is where the gain is measured (16–24% fewer NVMe bytes, +15–25% tok/s).
- **D6 — V4.1: hold the expert and Engram scales compressed in RAM. MEASURE FIRST** (owner,
  2026-12-19). A census of the 1214 hot copy (every 9th shard, 282 MB of expert bytes,
  order-0, `/var/cache/rivoli/scratch/v41-entropy/ent.py`) puts the fp4 weights at 97.1% of
  raw (nibble entropy 3.89/4 bits) and the e8m0 scales at 11.5% (0.92/8 bits). The scales are
  6% of expert bytes, about 17 GB raw over 15,744 experts and about 2 GB at that ratio. The
  fused v4 kernel is MXFP8-only, and a fused fp4 variant would compress weights that shrink
  ~3%, so it is not worth building. Whole-expert compressed residency buys ~8% more slots and
  pays a decode on every hit, so it is rejected for V4.1. The proposal: at load time, read
  every expert's scale tensors from the safetensors, rANS-encode them into a fixed host
  region, and decode an expert's scales on the GPU with the merged standalone RAN4 kernel at
  fetch time. Each expert miss then reads only its 17.7 MB weight region. That is one read
  instead of two: 6% fewer bytes per miss, the ring back from 64 to 32 entries, and the
  bounce arena back from 1,080 MiB to ~570 MiB. The order is fixed, and each step reports
  before the next starts:
  1. **Deviceless:** the real `rans::encode_block` ratio over every expert's scales (table
     and tile overhead included), the CPU encode wall at load, and a CPU `decode_block_into`
     round trip that is bit-exact.
  2. **Device:** the RAN4 decode time for one expert's scales (~1.1 MB) and for a top-k
     batch, witnessed.
  3. **Gate, before any merge:** a witnessed decode A/B on hot NVMe, release build. Arm A
     is two regions with raw scales. Arm B is one region with the scales from compressed
     RAM. Both arms run at the same free memory, with the ~2 GB charged to B's budget (P6).
     B's greedy ids must be byte-identical to A's. B stays only if its tok/s beats A
     beyond the measured A-vs-A floor.
  **Arm C, added 2026-12-19 under D5 (on-disk copies admitted):** a compressed on-disk copy of
  the 1214 experts. Each expert is one contiguous record with rANS-coded scales (12.59%) and
  raw fp4 weights (rANS gains ~3% on them). One read per expert and ~5–8% fewer NVMe bytes
  per miss, with no ~2 GB pin. C enters the step-3 A/B beside B, under the same identity and
  floor rules. The pin is decided by P6 from measured ms per GB. B and C can also combine.

## Worklog

- **2026-12-19** — D5 and D6 decided by the owner, D4 absorbed into D6. The 1214 scale
  census was taken (D6). The merged compression work (`41a4248`..`a1edfa1`) and the loader
  branch both rewrite `fetch/stream.rs`, `routed.rs`, `routed/geom.rs` and
  `routed/preload.rs`. Integrating `origin/main` precedes D6 step 2.
- **2026-12-19** — D6 step 1 measured (deviceless). The probe calls the merged
  `rans::encode_block` / `decode_block_into` (`origin/main` @ `a1edfa1`) on a scratch copy:
  `/var/cache/rivoli/scratch/d6-probe/` (`main-src/crates/artifact/examples/d6.rs`, `run.log`).
  Over all **15,744** experts of the 1214 hot copy, the expert scales (w1+w2+w3 concatenated,
  1,105,920 B each) go from **17,411,604,480 B to 2,191,943,968 B (12.59%)**. Records average
  139 KB, max 407,056 B. All 15,744 CPU round trips are bit-exact. Encode costs **21.2 s** on
  one thread, which spread over 16 cores is a ~2 s load-time cost (not measured). The CPU
  decode is 34.1 s in total. The full probe wall was 94.9 s, reading 17 GB from hot NVMe.
  For the Engram embed scales, three 64 MiB windows per layer encode at **12.05%**, so the
  6.1 GB would be held as ~0.74 GB. The caveat: Engram lookups are random rows of 8 B, while
  a rANS record decodes 256 KiB tiles. Holding those compressed costs a tile decode per
  lookup, and step 2 must price that separately from the per-expert decode.
- **2026-12-19** — D6 step 2 measured on the device (window 6, `kryptt/stdfmt-loader` @
  `550588f`, `crates/engine/tests/rans_decode_v41_scales.rs`; recorded with its red proof in
  `docs/measurement/gate-red-proofs.md` §37). The sample is 64 experts, one per (layer
  i%40, expert (i·97)%384), each record the w1/w2/w3 `.scale` tensors in name order:
  70,778,880 B raw, 8,807,008 B encoded (12.44%, beside step 1's 12.59% over all experts).
  Every GPU decode is byte-identical to the source. The standalone RAN4 kernel decodes one
  record per launch:

  | decode | first (event / wall) | median of 64, event | median of 64, wall |
  |---|---|---|---|
  | one record, 1,105,920 B | 4000.2 / 4139.7 µs | 61.0 µs (18.12 GB/s) | 109.3 µs (10.12 GB/s) |
  | 24 records back to back, one stream | 1356.7 / 1376.4 µs | 1347.8 µs (19.69 GB/s) | 1368.4 µs (19.40 GB/s) |

  The first single run includes the module load. For one record, launch and sync take the
  wall to 1.8× the event time; back to back, each launch costs ~56 µs. **The µs figures are
  indicative only:** other tenants held the host load average at 12.6–17.8 during both arms
  (contention witness empty). The plant (`raw_len - 512`) went red at the byte compare,
  17,567 of 1,105,920 bytes, first at 1,062,912, and no guard fired. The Engram per-lookup
  tile decode was NOT priced here and is still owed before Engram scales can be held
  compressed. Next is step 3, the witnessed A/B of arms A, B and C.
- **2026-12-20** — **D6 step 3: B and C are lossless and give no tok/s win; both DROP.**
  Window 8, `kryptt/d6-step3` @ `9d28fb1`, release, hot NVMe, `--max-mem 108`, 29-token
  prompt + 128 generated, one binary for every arm (`tests/d6-ab.sh`; evidence and rc values
  in `/var/cache/rivoli/scratch/d6-step3/w8/coordinator.log`, every contention witness empty).
  Arm B is `--scales-in-ram` (15,360 scale heads, 2,130,345,724 B packed in 4.1 s at load and
  charged to the budget); arm C is `--expert-copy`, a 273,950,822,400 B on-disk copy written by
  `pack_snapshot --verify` (rANS-coded scales + raw fp4 per expert, one record). The 15,744
  experts of step 1 include the 3 MTP blocks' 384, which the DSpark drafter holds resident;
  the routed set is 15,360. Every arm decoded 128 ids identical to A's (640 compared), with
  27,495 hits / 2,985 misses in each:

  | arm | ring | pool slots | disk B/miss (reads) | tok/s |
  |---|---|---|---|---|
  | a1 | 64 | 5642 | 18,808,832 (2) | 8.06 |
  | b | 32 | 5558 | 17,698,816 (1) + 137,855 from RAM | 8.32 |
  | a2 | 64 | 5642 | 18,808,832 (2) | 8.20 |
  | c | 32 | 5671 | 17,834,626 (1) | 7.97 |
  | b64 | 64 | 5528 | as b | 8.20 |
  | c64 | 64 | 5641 | as c | 8.08 |

  This run's A-vs-A floor is 0.14 tok/s, and no arm clears it. The two red-proof runs added A
  pairs of 8.02/8.19 and 8.18/8.24, so A spans 8.02–8.24 over three runs. B and C span
  7.91–8.32: b's 8.32 is 0.08 above A's highest in one unrepeated arm, while b64 in the same
  run and b64 in the C plant run read 8.20 and 7.91, so no arm shows a repeatable gain. The red proofs went red only where planted: a B plant
  that decodes the neighbouring expert's scales reddens b and b64 at id 1, and a C plant that
  skips the scale decode reddens c and c64 at id 0. The measured misses read 5–6% fewer disk
  bytes and one read instead of two, and the A/B cannot see that at this scale: at ~2,985
  misses per 128 tokens the fetch is not the term these arms move (window 1's wall split was
  attend 21 + ffn 60 + fetch-wait 37 ms per token, on a cold-start prompt). B's 2.1 GB pin also
  costs 84 resident slots. Neither path is wired in by default. Re-measure only if a longer
  decode or a fetch-bound regime makes misses dominate. The branch keeps the legality rows,
  the fetch-ring budget charge and the sole-tenant fix (`45dba39`; window 7 had refused arm B
  on its own 2.0 GiB of GTT), which stand on their own.

- **2026-12-14** — D1–D3 decided by the owner; deletion of GLM, rivoli-quantized and 1017
  artifacts started (`/var/cache/rivoli/scratch/delete.log`).
- **2026-12-14** — plan written from a three-way header and code survey and the Engram
  read benchmark. The 1214 snapshot is downloading to `/var/db/rivoli/deepseek-v4.1-flash-1214`
  (pinned revision, sizes and LFS sha256 verified at the end); the hot 1017 artifact was
  deleted with its cold copy verified complete (`/swarm/storage/ai/rivoli/v41-f4-full`).
