---
status: live
scope: engine
verdict: IN PROGRESS (2026-12-18) — step 1's shared loader and 1214's layout-equivalence gate landed deviceless and green (crates/cli/tests/v41_snapshot_equiv.rs); step 2's deletions landed 2026-12-19 (the V4-0731 arm, convert_v4, convert_v41, convert_v41_dspark, v4_config, the V4-0731 prompt dialect); first GPU arms paid 2026-12-19 (gate-red-proofs.md §36), tests/prompt-store.sh green on hot storage, and the rest of the converter teardown is next. Lossless compression is exempt from the standard-formats rule, and compressed copies live on disk (§5 D5). §5 D6 measured 2026-12-20: V4.1 scales held compressed in RAM (arm B) and an on-disk compressed copy (arm C) both decode identical ids and give no tok/s win beyond the A-vs-A floor at 128 tokens, so both are DROPPED; Engram scales measured 2026-12-21: not worth it with today's rANS launcher, 2.7 ms of decode per token against at most ~1.0 ms saved (gate-red-proofs.md §39). PLAN (2026-12-14). Owner direction — the engine reads upstream HuggingFace safetensors checkpoints directly and every rivoli on-disk format (.f4, .mxfp8, .nvfp4 containers, .vq3, .i4, .engram, resident.safetensors repacks, manifest.json) is deleted with its converter. DeepSeek-V4-0731, V4.1-1017 and GLM-5.2 are dropped, every rivoli-quantized variant (Inkling f4/fp8-trunk/re-quantized mxfp8, Glimmer fp8, DFlash2 fp8) is deleted, and V4.1-1214 is the first model loaded the new way.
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
   **CORRECTED 2026-12-18** (step 1 as built, `kryptt/stdfmt-loader`), four ways:
   - *K is 2 on 1214, and the ring is 64, not 36.* Over the snapshot's whole index
     (15,744 experts: 15,360 routed + 384 MTP, `/var/cache/rivoli/scratch/stdfmt-loader/regions.py`) every
     expert is exactly two contiguous runs — its three e8m0 scale grids (1,105,920 B), then
     its three e2m1 matrices (17,694,720 B), w1/w2/w3 in that order in both — no expert spans
     two shards, 0 of 31,488 runs start on a 4 KiB boundary, and 43 end inside their shard's
     last 4 KiB. The ring is sized for a whole BATCH, not top-k: `(max_batch × K + 4)` rounded
     to a power of two, with `max_batch` = top-6 × `MOE_BATCH_ROWS` 4 = 24, so 64 entries and a
     64 × 17.7 MB = 1.13 GB bounce arena, against 32 × 18.8 MB = 0.60 GB for one-region `.f4`.
     Whether that half-GB is worth a separate small-slot ring for the scale reads is to be
     decided from a witnessed decode number, not here.
   - *Tickets.* A miss's expert ticket is its FIRST read's; `AsyncFetch` signals all of an
     expert's tickets only after its LAST read's copy is enqueued (`GroupGate`), and the fetch
     stream is in order, so waiting on the first ticket waits on the whole expert.
   - *Three more consumers read regions*, not just the ring: the routed preload, the second
     device's expert tier and the DSpark drafter's resident slab. All three go through one
     host path, `format::read_regions_into`: a region whose aligned window starts at its own
     bytes (a layer file's) is read straight into the slot as before, any other through a
     caller-owned staging buffer and a copy of its useful window. The staged copy's startup
     cost is unmeasured.
   - *The slot-fit rule* (`RoutedGeom::check_reads_fit_their_slots`, now
     `format::check_slot_fit`) no longer asks for aligned file offsets; it asks that every
     region sit inside the slot at a block-aligned slot offset, disjoint from the others, and
     it is unit-tested against all three violations.
   - *One slot layout per pool.* The six projection offsets are the pool's, not the expert's,
     so `ExpertSet::open_snapshot` refuses a set whose experts' region layouts differ, by name.
   **CORRECTED 2026-12-19** (merge with main's lossless compression): `ExpertSet::read_spec`
   above is now `ExpertSet::read_regions`, and a region's source is a `DiskSpan` — begin, disk
   length, raw length, codec — so an indexed (v2/v3/v4) layer file's compressed block is one
   region like any other: `read_regions_into` decodes it into the slot, the ring's `queue`
   takes the same span, and `RoutedGeom::check_reads_fit_their_slots` additionally holds every
   compressed record to a block-aligned start, the pool slot, and a shrink.
   The e8m0 NaN code (`0xff`) gets no load-path check: the routed scales DMA straight into the
   pool and the host never sees them. Instead the equivalence gate scans every e8m0 byte of
   1214 once (§4).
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

1214's gate is `crates/cli/tests/v41_snapshot_equiv.rs`, on demand and deviceless:

```text
RIVOLI_V41_ART=/var/db/rivoli/deepseek-v4.1-flash-1214 \
  CARGO_TARGET_DIR=/var/cache/rivoli/target/<checkout> \
  cargo test -p rivoli --no-default-features --test v41_snapshot_equiv \
  -- --ignored --test-threads=1 --nocapture
```

*Corrected 2026-12-19:* the command named the cold copy, from when the hot NVMe had no room
for the snapshot. 1214 is back on hot storage, and the device gates now default to it through
`tests/v41-snapshot.sh`; the cold copy still works here, only slower.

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
   *(2026-12-19: the deletions are done — see the worklog.)*
3. **Kimi-K3**: one region per expert, resident set already byte-copied; the smallest
   change. Checkpoint is cold-only today.
4. **Qwen3.8-Flash-Next**: cross-shard experts and BF16 scale grids; `qwen/pool.rs`
   already reads named fp8 tensors. *(2026-12-26: `ExpertSet::open_fp8_files` does, and the file
   is deleted.)*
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
- **D6 OUTCOME 2026-12-20: arms B and C measured lossless, DROP under the step-3 rule (B
  borderline, see the worklog); Engram scales not tried, so that half of D6 stays open.**
  **Corrected 2026-12-21:** the Engram half is measured (worklog, 2026-12-21): with today's
  launcher a token's 48 tile decodes cost 2.7 ms against an estimated saving of at most ~1.0 ms, so
  it is not worth doing. Only a multi-record grid launcher, which is not built, could change that.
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
  `routed/preload.rs`. Integrating `origin/main` precedes D6 step 2 (done: `3a6939b`).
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
  prompt + 128 generated, one binary for every arm (`tests/d6-ab.sh`; `docs/measurement/gate-red-proofs.md` §38; evidence and rc values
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
  skips the scale decode reddens c and c64 at id 0. Per-token wall splits from each arm's
  own log (`w8/ab-run/<arm>.log`, ms): fetch-wait is a quarter of the wall and B does move it.

  | arm | wall | attend | ffn | fetch-wait |
  |---|---|---|---|---|
  | a1 | 124.0 | 20.7 | 61.4 | 33.7 |
  | b | 120.2 | 20.6 | 63.0 | 28.3 |
  | a2 | 122.0 | 20.4 | 61.5 | 31.8 |
  | c | 125.5 | 20.5 | 61.3 | 34.8 |
  | b64 | 122.0 | 20.5 | 62.7 | 31.0 |
  | c64 | 123.8 | 20.4 | 61.0 | 34.6 |

  B's fetch-wait is 3.5–5.4 ms under the two A arms, and A's own varies by 1.9 ms between
  runs; ~1.5 ms of the saving reappears in ffn (the scale decode runs on the GPU before the
  GEMV). C reads 5% fewer bytes in one read yet waits as long as A or longer, so a single
  larger read buys nothing here. B's 2.1 GB pin also costs 84 resident slots. **The verdict
  under the pre-registered rule is DROP for both, but B is not a clean negative:** a ~3% wall
  gain from fetch-wait is plausible and sits at the edge of this run's floor. Settling it
  needs repeated B/A pairs or a longer decode, not this one 128-token run. Neither path is
  wired in by default. The branch keeps the legality rows,
  the fetch-ring budget charge and the sole-tenant fix (`45dba39`; window 7 had refused arm B
  on its own 2.0 GiB of GTT), which stand on their own.

- **2026-12-21** — **D6's Engram half measured: NOT worth doing with today's launcher.**
  Window 10, `kryptt/d6-step3` @ `f8a355d`, release, `crates/engine/tests/engram_tile_decode.rs`
  (verdict rule pre-registered in its header before the run; `docs/measurement/gate-red-proofs.md`
  §39; evidence in `/var/cache/rivoli/scratch/engram-probe/w/coordinator.log`, witnesses empty).
  The shipped launcher decodes whole `RAN4` records only, so a coded table that serves single
  lookups must hold every 256 KiB tile (32,768 rows of scales) as its own record. That layout
  codes at 12.43% on token 0's tiles (~0.76 GB for both tables). The lookups are the real hash
  ids of window 8's 127 decode steps: every token touches 48 distinct tiles, and only 16.4% of
  the run's 6,096 lookups land on a tile an earlier token touched. Every decode was byte-exact;
  the plant (each record encodes the neighbouring tile) went red at 94,227 of 262,144 bytes,
  first at 0, as the CPU plant had predicted.

  | per token | median event | median wall |
  |---|---|---|
  | (a) one cold tile | 59.7 µs | 68.4 µs |
  | (b) 48 tiles back to back | 2669.0 µs | 2683.9 µs |
  | (c) today's host gather, both tables | — | 5565.4 µs |

  (b) is about 48 × (a) (2,669 against 2,866 µs of event time), about 56 µs per launch, which is
  step 2's per-launch figure again. So the cost is per-launch serialization in the shipped
  launcher, not the decode itself. The verdict under the pre-registered rule is BORDERLINE (1,000 /
  3,300 µs), but read against its own arithmetic it is a negative. Holding the scales coded
  instead of raw frees ~5.4 GB, ~287 slots, worth at most ~1.0 ms/token of fetch-wait under
  uniform routing, and that is an upper bound because the pool already holds the hot experts. The
  decode costs 2.7 ms, and part of it sits before layer 1's join. Against today's unpinned path
  coded scales also charge ~0.76 GB. A multi-record grid launcher would cost about one tile's
  latency, near (a)'s ~60 µs per token, and is the only route that could change this; it is not
  built and nothing here credits it. A host decode is no route either: 464 µs per tile in release,
  22 ms per token on one thread.

  (c) is **not comparable** to §3.4's 1.85–3.62 ms per 24-row batch, and it is not today's
  exposed cost. The probe runs both tables' prefetch threads concurrently, as the engine does, but
  spawns, dequantizes and joins them with nothing to overlap, one token after another. The engine
  hides table 1's reads behind layers 0..13 and table 0's behind layer 0. §3.4 timed one 24-row
  batch at a time without the dequant. The page cache also differs between runs: the plant arm,
  run second over the same rows, read 3,852.1 µs. So 5.6 ms is the latency of one token's gather in
  this process, and no claim about the engine's per-token Engram cost follows from it.

- **2026-12-19** — origin/main `a1edfa1` merged (`3a6939b`) and the first device halves
  paid (`gate-red-proofs.md` §36). Hot 1214 greedy A-vs-A on the pre-merge `89c8beb` binary,
  `--max-mem 84 --no-secondary-gpu`: 7.80/8.06 tok/s, 128/128 ids identical, witnesses empty
  (`/var/cache/rivoli/scratch/park-2026-12-19/step8/`). `tests/dspark-lossless.sh` green at
  108 on `40e8771`; the one earlier hang there is unexplained (§36).
  `tests/prompt-store.sh` green on hot storage with `40e8771` (§36).

- **2026-12-19** — step 2's deletions (`kryptt/stdfmt-loader`, deviceless): the V4-0731
  engine arm (`V4Pin`, `v4/attn.rs`, `v4/blocksel.rs`, `v4/moe.rs`, `Arch::DeepseekV4` and its
  legality row, which V4.1 keeps as its own), `v4_config.rs`, the three converters and their
  tests, `tests/smoke-v4.sh` with its ids, and the V4-0731 prompt dialect with
  `Tokenizer::encode_dsv4`. `crates/engine/src/v4/` stays, under its old name, as the shared
  helpers V4.1 instantiates (geometry, rope, select, the rope tables, the fp8 GEMV, the HC
  macro). The snapshot gate's frozen converter modules lost their writer halves.
  `qk_norm` and `act_quant_f8` lost their only callers and are classified superseded in
  `kernel-inventory.md`'s uncalled table; no kernel was deleted. The engine kernel tests that
  read the V4-0731 checkpoint (in neither storage tier, so they could only skip) went too,
  with the compressor harness only they used; the toy-fixture tests in those files stay. The
  V4-0731 dialect's hermetic encoder and parser tests were ported to V4.1 bytes from 1214's
  `encoding.py`.

- **2026-12-18** — step 1 and 1214's loading, deviceless (`kryptt/stdfmt-loader`): routed
  experts as regions through the ring, the preload, the second-device tier and the DSpark slab;
  the resident views widen bf16 and e8m0 at load; Engram reads its split arrays in place
  (`engram::EngramRows`, two preads per row, still one row at a time — batching is not done);
  V4.1 and the DSpark drafter open the snapshot. The equivalence gate (§4) is green on the cold
  copy with its plants (`gate-red-proofs.md` §35). The hot copy of 1214 is gone and the hot
  NVMe has 358 GB free against its 425 GB, so the witnessed decode number waits on space.
  Review before the first commit found the gate blind to which view a placer calls: the head
  offload typed the snapshot's BF16 `norm.weight` as F32, which would have refused every V4.1
  build on the device. Fixed; the gate's header now says what it does not score, and the GPU
  smoke is what scores the placers.

- **2026-12-14** — D1–D3 decided by the owner; deletion of GLM, rivoli-quantized and 1017
  artifacts started (`/var/cache/rivoli/scratch/delete.log`).
- **2026-12-14** — plan written from a three-way header and code survey and the Engram
  read benchmark. The 1214 snapshot is downloading to `/var/db/rivoli/deepseek-v4.1-flash-1214`
  (pinned revision, sizes and LFS sha256 verified at the end); the hot 1017 artifact was
  deleted with its cold copy verified complete (`/swarm/storage/ai/rivoli/v41-f4-full`).
