---
status: live
scope: inkling
verdict: COMPLETE ON BRANCH, MERGE PENDING (kryptt/inkling-nvfp4, written 2026-12-03). Native NVFP4 routed experts for Inkling 2 Mini: layers 0–19 store the vendor's NVFP4 bytes verbatim (hash-census-proven per vendor tensor), and layers 20–23 store native MXFP8 or f4, by converter choice. QUALITY: served f4's double re-quantization costs +0.01606 nats (≈1.6% PPL, 95% CI [+0.00791, +0.02421]) against the vendor's values in bf16; native (−0.00157) and NVFP4 + f4 tail (+0.00096) are indistinguishable from them. Native beats the f4 tail by 0.00253 nats [−0.00500, −0.00006], an interval that only just excludes zero. SPEED (window 17, flat load): served f4 28.42 tok/s, native 27.86; ffn medians are +0.29 ms (f4 tail) and +0.80 ms (native) over served f4, consistent with window 15's per-launch kernel times. The kernel's e4m3 scale decode was found and fixed (279.8 → 202.9 µs a launch), with numerics bit-identical. The owner decides the merge and the default Mini artifact; the coordinator recommends NVFP4 + f4 tail. Owed: partial-residency P4 ids on the multi-pool artifact, both Inkling smoke scripts, and the f4-tail artifact on the final kernel, none run on the device; window 14's spread stays unexplained.
---

# Native NVFP4 experts for Inkling 2 Mini

**Status: COMPLETE ON BRANCH, MERGE PENDING (2026-12-03).** N0–N3 built and measured; see the
closing summary. A hypothesis to test, not a spec to satisfy.

## Why

The vendor ships Mini's routed experts as NVFP4 (layers 0–19: packed e2m1, an e4m3 block scale
per 16 values, one amax-derived factor per expert) and MXFP8 (layers 20–23). rivoli's converter
decodes the NVFP4 layers and re-quantizes them row-wise to MXFP8 (`convert_inkling.rs`,
`requantize_nvfp4`), and the served `inkling-2-mini-fp8-f4-art` then re-quantizes MXFP8 to fp4
(`f4_source.chain`: "mxfp8 -> fp4 (quantize)"). halogen serves the vendor's values verbatim
(`docs/reference/halogen-flash-server.md`). Two lossy steps sit between the vendor's weights and
rivoli's arithmetic; this removes them.

**What it is not:** a speed lever. NVFP4 carries about 4.5 bits a weight against the f4
container's about 4.25, so the routed bytes a token reads go UP (P5). **Corrected 2026-12-01:**
"slightly" priced only the NVFP4 layers. The plan's own layers 20–23 as verbatim MXFP8 are 8.25 bits
a weight, and they carry most of the increase: +13.2% routed bytes a token in all (N1, "the byte
cost"). The case for it is
fidelity, and it must be measured, not assumed — if the double re-quantization costs nothing
measurable, that is the result.

## What exists

- `rivoli_artifact::inkling_dequant::{Nvfp4, Mxfp8}`: the converter's decoders, gated against the
  first-party dequant at S2 (`inkling2-port.md`).
- `nvfp4_dequant` kernel (`crates/backend/src/launch/activation.rs`), oracle-validated, no C twin
  (`kernel_inkling_dequant.rs`) — a dequant, not a GEMV.
- The routed expert range kernels the engine runs today: `moe_expert_range_mxfp8_situ` and
  `moe_expert_range_f4_situ_f32` (`inkling/moe_mxfp8.rs`), and the pool's per-ARTIFACT format
  (`RoutedFmt`), not per-layer.

## Stages

### N0 — the oracle and its tolerance (runs first)

A CPU reference for an NVFP4 expert GEMV (gate_up with the SiTU-GLU softcaps, then down, weighted
accumulate) built from the first-party dequant semantics the S2 gate already pins, scored against
the first-party reference stack on real Mini expert bytes. Tolerance measured from fp32 floors on
≥ 2 weight draws BEFORE the kernel exists. A defect matrix: scale applied per 32 instead of 16,
the per-expert factor dropped, the e4m3 scale read as ue8m0, the nibble order swapped — each must
redden, and the inputs must be shown adversarial first (a plant whose data cannot distinguish the
versions proves nothing).

#### N0 as built (2026-12-01, deviceless)

- **The oracle** is `rivoli_oracles::inkling::expert_range_fixed44`. It composes
  `Inkling2LoopExperts.forward` (MOD:787–806 at transformers `d8f10a82`): `F.linear` over gate_up,
  `chunk(2)` (gate is the first half), `softcap_swiglu`, `F.linear` over down, times the routing
  weight. It accumulates into the engine's `moe_fixed` at 2^-44, keeping `h` in f32 or f64 between
  the passes and never in bf16. An `Arith` knob selects f64 (the reference, `EXACT`) or fp32
  rounding at every product and sum. The fp32 dot can be sequential, wave32 with strided lanes, or
  the lane layout `dot_mxfp8_wave` ships: 16 contiguous columns a lane, `fmuladd`, and
  `wave_sum`'s `shfl_down` tree. The fp32 activation
  is the pinned `softcap_swiglu` body itself.
- **The decode is not re-derived.** The planes come from `rivoli_artifact::inkling_dequant::Nvfp4`.
  `crates/artifact/tests/inkling_dequant.rs::the_rust_dequant_matches_the_first_party_golden`
  bit-compares that decoder against the transformers op `Inkling2LoopDequantizeExperts` (LOAD:772–816,
  `dequant-golden.json`) on layer 0, experts 0 and 1, both projections. Draw A below uses exactly
  those bytes. The w13 de-interleave is the S2-gated `deinterleave_rows`.
- **The gate** is `crates/oracles/tests/inkling_nvfp4_expert.rs`. It reads real Mini expert bytes
  through the shard's mmap, so only the named experts' pages (about 4.5 MB an expert) cross NFS. It
  runs on the deviceless arm and skips without the shard unless `RIVOLI_INKLING_REQUIRED` is set.
  It passed 4/4 (`/var/cache/rivoli/scratch/inkling-nvfp4/n0-green.log`).

**The tolerance**, `NVFP4_EXPERT_REL_TOL = 1.60e-6`, uses the metric `max|got − want| / max|want|`
(`common::assert_rel`'s). It was measured before any kernel exists, as the worst fp32 arm against
the f64 arm. Each draw is a two-expert range with its own activation:

| draw | factor | seq | wave32 strided | wave32 ×16 fma (shipped dot's lane layout) |
|---|---|---|---|---|
| A: L00 e0+e1 | folded | 1.099807e-6 | 2.440906e-7 | 2.118784e-7 |
| A: L00 e0+e1 | hoisted | 1.102646e-6 | 2.327313e-7 | 2.287837e-7 |
| B: L19 e77+e126 | folded | 1.396455e-6 | 3.280125e-7 | 3.174787e-7 |
| B: L19 e77+e126 | hoisted | 1.598068e-6 | 2.721771e-7 | 3.350372e-7 |

The worst cell is the sequential sum, so a kernel with the shipped dot's lane layout has about
4.8× headroom. Two things are not modelled here, and the N2 device suite measures them: the
device's `exp`/`tanh`, and `dot16`'s association. `dot16` sums 16 terms and THEN applies one fma by
the scale. That is exact for MXFP8's power-of-two scale, but adds a rounding for NVFP4's e4m3 one.
(Corrected 2026-12-01, after review: the first measurement combined the lanes in order rather than
by the tree, and had no fma arm. The worst cell is unchanged.)

"Folded" puts the factor `amax/denom` inside the decoded planes. "Hoisted" decodes at factor 1 and
multiplies the factor onto the dot, a re-association a kernel may take. In exact arithmetic,
hoisted and folded differ by 3.5e-8 and 4.2e-8, the f32 rounding of the decoded weight; the gate
holds that difference under a tenth of the tolerance.
The gate refuses a constant that is below the floor or more than 1% above it. For comparison, the
derived bound the MXFP8 and f4 suites use, `(inter + hidden)·ε`, is 4.1e-4 at Mini's shape: 258×
looser than this floor.

**The defect matrix** works per decoded value, on every value of both projections of both draws'
experts (15,925,248 values a draw). For each plant, the gate asserts that the plant changes a value
**if and only if** an independent predicate on the raw bytes says the defect acts there. It also
asserts that both sets are non-empty. The non-empty acting set shows the bytes are adversarial; the
non-empty inert set shows the plant agrees wherever the defect has nothing to act on. At the
expert's output, every plant then separates from the oracle by far more than the tolerance.

| plant | how it is planted | acts on (A / B) | output rel err (A / B) |
|---|---|---|---|
| scale per 32, not 16 | odd block takes its even neighbour's scale byte | 6,627,230 / 6,610,792 (41.6%: real scales do vary inside a 32-group) | 0.322 / 0.495 |
| per-expert factor dropped | `amax := denom` | 14,829,460 / 14,834,782 | 5.2e4 / 7.4e4 (the real factors are 4.5e-5 to 1.5e-4) |
| e4m3 scale read as ue8m0 | gated decode at scale 1.0, then × 2^(byte−127) | 14,829,460 / 14,834,782 (every non-zero code: no e4m3 byte equals its ue8m0 reading) | 1.000 / 1.000 |
| nibbles swapped | every byte's nibbles rotated | 14,850,810 / 14,850,404 | 1.10 / 1.53 |

Every plant except the scale-type one is a perturbation of the gated decoder's input bytes, so
none of them is a second decoder. The e4m3-as-ue8m0 plant cannot be written as a byte edit, so it
reuses the gated decode and swaps only the scale value.

**Red proofs of the gate** (each planted, observed red with the stated message, then restored by
`cp` from a scratch copy; re-run on the final files after review, `red2-*.log` beside the green log):
(a) a tolerance of 1.50e-6 gives "is not the measured floor 1.598068377237668e-6";
(b) a tolerance of 1.70e-6 gives the same refusal;
(c) an identity scale-per-32 plant fails the iff at value 16, and the separation at 0e0;
(d) scales flattened across each 32-group at read time (the non-adversarial data the brief warned
of) give "scale per 32: the bytes cannot tell it apart".
(e) an fp32 arm planted as f64 (`fp32: false` on the strided arm). The first form of the assert,
`floor > 0`, REFUSED to go red: the re-ordered f64 sum differs from the reference by about 1e-16.
The assert now demands more than f32's unit roundoff (2^-24; the smallest measured cell is
2.12e-7), and the same plant gives "fp32 folded wave32 strided at 9.09e-14 is not an fp32 arm";
(f) the hoisted-vs-folded bound tightened to TOL/1000 gives the 3.5e-8 failure, so that assert can
fail.

**Two things N2 and N3 inherit from N0:**
- The first-party model runs on **bf16** weights: the transformers dequant emits the model dtype.
  A native kernel decoding in f32 computes `code·scale·factor` more exactly than the reference it
  is compared against, by up to 2^-9 relative a weight. N3's "bf16-dequantized vendor" comparator
  is therefore a rounding of the vendor's values, not the values themselves.
- The tolerance is priced against f32 dots, as is the f4 suite's. A bf16 `h` store would sit far
  outside it, which is correct here because Inkling keeps `h` in fp32.

### N1 — the container

The converter emits layers 0–19 as NVFP4 bytes verbatim and layers 20–23 as MXFP8 bytes verbatim,
each layer naming its own format; manifest and pin plumbing; census gates that the bytes on disk
equal the vendor's bytes (a hash per tensor, not a decode-and-compare). The open design question:
the routed pool's format is per artifact today — per-layer formats need either a per-layer
`RoutedFmt` or two pools. Pick the smaller change that keeps the pool's slot arithmetic exact.

#### N1 design (2026-12-01; written, not built)

**What exists.** `RoutedGeom` (`crates/engine/src/routed/geom.rs:86`) holds ONE `fmt`, ONE set of
six projection offsets and ONE `stride`, all taken from one `ExpertSet`. Its read table is already
per `(layer − first_layer, expert)`, with one fd per layer file. `RoutedPool` sizes its arena,
bounce span, relocation copy and poison fill from that single stride (`routed.rs:203–407`).
`build_pooled` (`inkling/pin/mxfp8.rs:81`) runs both members: Small streams, and Mini at 64 GiB
pins everything and calls `preload_all`. `open_routed_set` (:129) refuses a set that does not span
`0..num_hidden_layers`. `plan_routed_pool` (:153) prices every unit at `units.first()`. The
manifest names a format by its provenance block (`f4_source` / `mxfp8_source`, each with
`layers: [from, to]`, `format/set.rs:387–432`), whose reader already accepts a partial range.

**Rejected: one pool with per-layer formats at the larger stride.** Pointer arithmetic stays exact,
but every NVFP4 slot then pads to MXFP8's 8,212,480 B. That is +9.55 GB of slots that hold nothing,
on a member whose point is fitting in 64 GiB (P2: space is a first-class cost). **Rejected: the
arena's two strides** (`core/arena.rs` cold/hot). That substrate binds a stride to a residency
TIER, which is exactly the residency-selects-format coupling `routed.rs:4–13` records as removed
(P4).

**Chosen: two layer-ranged pools, each single-format and single-stride.**

1. **Artifact.** Add `RoutedFmt::Nvfp4` (`format/header.rs`: ext `nvfp4`, its own magic, and the
   span in a new `quant/nvfp4.rs` beside `quant/f4.rs` and `quant/mxfp8.rs`). Add an
   `nvfp4_source { layers: [0, 20] }` provenance block beside `mxfp8_source { layers: [20, 24] }`.
   Files stay one per layer (`L{ll}.nvfp4`, `L{ll}.mxfp8`), each block at a fixed stride, so every
   existing per-file check (exact length; header magic, layer, dims, stride) applies unchanged.
   - The NVFP4 block is `gate‖gscale‖up‖uscale‖down‖dscale‖tail`, where gate, gscale, up and
     uscale take the vendor's w13 rows de-interleaved: a ROW permutation, bytes unchanged.
   - The 16-byte tail is the vendor's `w13_amax[e]`, `w13_denom`, `w2_amax[e]` and `w2_denom`,
     verbatim f32. It fits inside the existing padding: the block is 4,478,976 B, the stride is
     4,481,024 B, so 2,048 B were free.
   - Keeping the factors in the slot keeps `ExpertDescF4` (48 B, six pointers) and the shared
     14-argument `RangeLaunch` unchanged. The kernel finds the tail at `down_scale + H·I/16`.
   - The w2 factor alone could ride `wexpert` (it is linear in pass 2's output), but the w13
     factor sits under the softcaps and cannot, so both live in one place.
2. **Converter.** `convert_inkling` gets a native mode. Layers 0–19 are a byte repack of the NVFP4
   tensors (row permutation plus tail, no arithmetic). Layers 20–23 use the existing bit-exact
   F8E4M3 branch of `Mxfp8Layers::layer` (`convert_inkling.rs:373`). The manifest carries both
   blocks.
3. **Pin.** `open_routed_set` becomes "the format blocks' ranges are disjoint and tile
   `0..num_hidden_layers`", which yields one `ExpertSet` per block. The backend holds a list of
   `(layer range, ExpertSet, RoutedPool)` ordered by layer, with `pool_for(layer)` and
   `fmt_for(layer)` in place of `routed()` and `routed_fmt()`.
   - Small's artifact has one block, so it gets a list of one, built by the same `RoutedGeom::new`
     over the same set: the same pool, stride and reads.
   - The pinned prefix stays layer-major across the list, so P6 is unchanged in form. Pool 0 takes
     `min(p, 20·128)` pinned slots plus its batch reserve; pool 1 takes the rest plus its own. A
     second `top_k` reserve costs 8 × 8.2 MB.
4. **Dispatch.** `moe_mxfp8` reads `fmt` and the pool per layer rather than once per artifact
   (`moe_mxfp8.rs:115`). Each layer belongs to exactly one pool, so the resident/miss split, the
   tickets, the two streams and the accumulator rows are unchanged. N2 adds the `Nvfp4` launcher
   arm.

**Census gates that would hold N1:**
- **(g1) Bytes equal the vendor's, by hash, per vendor tensor.** Each NVFP4 layer has 8 vendor
  tensors: w13/w2 × weight, scale, amax, denominator. Each MXFP8 layer has 4. For each tensor, the
  gate gathers the artifact's corresponding regions across the 128 blocks in VENDOR order (gate
  row j is vendor row 2j, up row j is vendor row 2j+1; the amax tail fields in expert order; the
  denominator read once). It then compares fnv1a64 of that gather against fnv1a64 of the vendor
  tensor's bytes.
  - The gate hashes, it does not decode-and-compare, so it holds even where a decoder is wrong.
  - Red proofs: one flipped scale byte; gate and up rows taken in the wrong parity; two experts'
    amax tails swapped. The swap is the one a decoded spot check at expert 0 would miss.
- **(g2) The format blocks tile the layers exactly.** A gap, an overlap, or a layer file whose
  header magic disagrees with its block is refused at open. Red-proof each.
- **(g3) Small is unchanged.** `inkling_small_mxfp8.rs`, `tests/smoke-inkling-small.sh` and Small's
  P4 invariance run unchanged and stay green on the list-of-one backend.
- **(g4) P4 position.** Format is bound to layer identity by the artifact, never chosen by
  residency, so `--max-mem` moves which slots are pinned and never which arithmetic a layer runs.
  The same P4 64/64 ids check on Mini, run at two budgets, holds it.

**Files N1 would touch:**
- `crates/artifact/src/format/{header.rs,set.rs}`, a new `crates/artifact/src/quant/nvfp4.rs`.
- `crates/cli/src/bin/convert_inkling.rs` (or a module under `bin/convert_inkling/`).
- `crates/engine/src/inkling/{pin.rs,pin/mxfp8.rs,moe_mxfp8.rs}` and `crates/engine/src/seam.rs`
  (artifact detection).
- A census test for g1/g2 under `crates/cli/tests/`.
- The core `PoolPlan` split, if it cannot already be given two unit sizes. **Open question O1**
  below.

**The byte cost**, from the real shapes: hidden 2304, intermediate 1152, 8 of 128 experts. The 48
layer passes are layers 0–5 once, 6–17 three times (the loop) and 18–23 once, so 44 passes land on
NVFP4 layers 0–19 and 4 on MXFP8 layers 20–23. Bytes an expert, as the kernel reads them:

| container | bits/weight | bytes an expert | stride |
|---|---|---|---|
| f4 (MXFP4 e2m1 + e8m0/32), today | 4.25 | 4,230,144 | 4,231,168 |
| NVFP4 (e2m1 + e4m3/16) + 16 B tail | 4.5 | 4,478,992 | 4,481,024 |
| MXFP8 (e4m3 + ue8m0/32) | 8.25 | 8,211,456 | 8,212,480 |

| artifact | routed bytes a token | vs f4 | resident routed set |
|---|---|---|---|
| f4 everywhere (today) | 48·8·4,230,144 = 1,624,375,296 | — | 13.0 GB |
| NVFP4 0–19 + MXFP8 20–23 (this plan) | 44·8·4,478,992 + 4·8·8,211,456 = 1,839,371,776 | **+13.2%** | 15.7 GB |
| NVFP4 0–19 + f4 20–23 | 44·8·4,478,992 + 4·8·4,230,144 = 1,711,969,792 | +5.4% | 13.6 GB |
| MXFP8 everywhere (one hop on 0–19, the 24.19 tok/s artifact) | 48·8·8,211,456 = 3,153,199,104 | +94.1% | 25.2 GB |

**What is already measured (`inkling2-port.md`, Wave 3 table).** The FP8-trunk + f4
artifact costs **+0.01210 nats (+1.22% PPL), 95% CI [+0.00396, +0.02024]**, which excludes zero. It
was measured at 5,471 tokens against the BF16-trunk + MXFP8 baseline, which is itself one hop
(NVFP4 to MXFP8) from the vendor on layers 0–19. That arm changes two things: the FP8 trunk and the
second hop. The FP8 trunk alone (FP8 + MXFP8) measured −0.00013 nats, 95% CI [−0.00443, +0.00416].
So most of the +1.22% is attributable to the second hop, but that is not a measured split. Either
way, there is established fidelity to recover. The
first hop has never been measured against the vendor's own values, and N3 must measure it.

The native artifact sits between the two served containers: 42% fewer routed bytes than the MXFP8
artifact, which removes one hop, and 13% more than f4, which removes two. N3's speed comparison
therefore has both neighbours: f4 at 27.04 tok/s and MXFP8 at 24.19 tok/s, both FP8 trunk, 64 GiB,
fully resident.

Most of the increase is the four MXFP8 layers. Today's f4 Mini reads about 1.62 GB of routed experts a
token. At the current FP8+F4 release figure in the INDEX, 27.04 tok/s, that is about 44 GB/s. That
leaves room under the box's bandwidth, so the tok/s cost may be smaller than the byte ratio. N3
measures it rather than assuming it.

**Open questions:**
- **O1.** Does `PoolPlan::decide` (`core/resident.rs`) accept two unit sizes and two pools, or does
  the split live in the Inkling pin? This is not read to the end yet.
- **O2.** Layers 20–23: verbatim MXFP8 (+7.8 points of the +13.2%) or keep f4 there, leaving one
  lossy step on 4 of the 48 passes? N3 can build both artifacts and attribute the dNLL.
- **O3.** De-interleaved rows (the f4 kernel's row stride, which the hash gate un-permutes) or the
  vendor's interleaved order (a stride-2 row read in a new kernel)? This design takes the
  de-interleave; N2 decides whether the f4 kernel generalises.
- **O4.** Does the factor tail hold raw `amax`/`denom` (verbatim, hashable; the kernel divides once
  a launch, LOAD:804's association), or the precomputed `amax/denom` (one f32 fewer, but no longer
  vendor bytes)? This design takes raw. The N0 tolerance already covers a kernel that hoists the
  factor onto the dot.

### N2 — the kernel

`moe_expert_range_nvfp4_situ` (or the f4 kernel generalised, if the scale-per-16 and per-expert
factor fit its shape without a cost to the f4 path), scored by N0's oracle; kernel census and
inventory rows (`kernel_coverage.rs`, `docs/reference/kernel-inventory.md`); the launcher census's
production-caller row.

#### N1 and N2 as built (2026-12-01; deviceless, the device half owed)

**The four open questions, answered:**
- **O1.** The pin holds the split, and shared code does not change. The pooled pin opens one
  `ExpertSet` and one `RoutedPool` per manifest block (`inkling/pin/mxfp8.rs::open_routed_sets`) and
  plans them with the UNCHANGED `PoolPlan::decide`, called in layer order (`plan_pools`). Pool k's
  floor charges the resident tier, the scratch, the budgets of pools `0..k`, and the batch reserve
  of every later pool. A PARTLY pinned pool charges every later pool all the room it had
  (`rivoli_core::residency::chain_charge`), so no later unit pins while an earlier one streams,
  whatever the unit sizes. **Corrected 2026-12-01 (review):** the first version charged only each
  pool's budget. That argument needs later units no smaller than earlier ones, which is false for
  the `.f4` tail (4,231,168 B slots after 4,481,024 B ones). `chain_charge`'s test pins that case,
  and shows it red under budget-only charging.
  Threading a second unit size through `PoolPlan` would have touched every routed arm.
  - Small and every single-format artifact take a list of one pool, built by the same
    `RoutedGeom::new` over the same set.
  - The backend became `ExpertBackend::MxFp8 { pools: Vec<LayerPool> }`, with
    `InklingPin::pool_for(layer)`. Residency and fetch counters sum across pools.
  - `--trace` is refused on a multi-pool artifact, because one sink would interleave two arenas.
- **O2.** This is the owner's call, so it is a converter flag and never a runtime one:
  `convert_inkling --nvfp4 [--nvfp4-tail mxfp8|f4]`, defaulting to `mxfp8` (verbatim). The `f4`
  tail reuses the existing `f4_pass` quantizer.
- **O3.** w13 rows are de-interleaved at conversion. Bytes are unchanged; the kernel reads
  contiguous rows.
- **O4.** The 16-byte tail holds the vendor's raw `w13_amax[e]`, `w13_denom`, `w2_amax[e]` and
  `w2_denom`. The factor is derived IN THE KERNEL (`moe_mxfp8.rs::nvfp4_factors`), with one f32
  division per wave per row, LOAD:804's own `amax / denom`.
  - Its time cost beside the 2304-column gate/up and 1152-column down dots is UNMEASURED until
    the device suite runs.
  - It needs no descriptor field and no host table rewritten per dispatch.
  - The bytes stay the vendor's.
  - The factor multiplies the dot. That is the hoisted association N0's tolerance covers.

**What was built:**
- **Artifact (`crates/artifact`).**
  - `quant/nvfp4.rs`: the geometry, plus ONE segment map that both `Nvfp4Layout::pack` (the
    converter) and `unpack`/`census_mismatches` (the census) walk.
  - `decode_block` and `decode_expert`: the two sides of the map's anchor.
  - `RoutedFmt::Nvfp4`, with its own magic `NV4\0`.
  - In `format/set.rs`: `nvfp4_source`, `has_nvfp4_source`, and `routed_layer_plan` (g2).
  - `inkling_draws.rs`: N0's two draws, their activation and the shard skip policy, now one
    definition shared by the oracle gate and the device suite.
- **Converter.** `convert_inkling --nvfp4` (`inkling/nvfp4_pass.rs`, shared with
  `convert_inkling_small` since 2026-12-05; was `convert_inkling/nvfp4_pass.rs`) writes through
  the shared windowed writer. `inkling/f4.rs::write_layer` is generalised from `write_f4_layer`.
- **The artifact** is `/var/db/rivoli/inkling-2-mini-nvfp4-art`, built with
  `--nvfp4 --fp8`. The FP8 trunk matches the served `inkling-2-mini-fp8-f4-art`, so the comparison
  isolates the expert container.
  - The conversion took 93 s (`/var/cache/rivoli/scratch/inkling-nvfp4/convert-native.log`).
  - L00–L19 are `.nvfp4`, 547.0 MiB each: exactly 4096 + 128 × 4,481,024 B.
  - L20–L23 are `.mxfp8`, verified "0 bytes differ".
  - The whole artifact is 18 GB.
- **Kernel.**
  - A third `NibFormat`, `Nv4`: e2m1 codes, e4m3 scale per 16 (`prelude/dot_nib.rs`). The f4
    instantiation is untouched.
  - `moe_gateup_nvfp4_situ` and `moe_down_nvfp4_weighted` on `moe.rs`'s skeleton.
  - The launcher `launch_moe_expert_range_nvfp4_situ`, with the shared ABI, `ExpertDescF4` and
    `situ_range` guards.
  - The production caller is `inkling/moe_mxfp8.rs::range`, now chosen per layer.
- **Kernel census.** `LAUNCHED_BY`, `ORACLE_VALIDATED` and the inventory row. Measured 82/82/0,
  with 67 production callers, 15 uncalled and 16 oracle-validated.
- **`fixed44` now has one home**, `rivoli_oracles::inkling::fixed44`. The K3, f4 and MXFP8 suites'
  copies were removed; each was the same clamp-then-round.

**Gates and their red proofs, all observed:**
- **g1, standing fixtures** (`crates/artifact/tests/nvfp4_container.rs`, 6/6 green). Each plant
  reddens exactly its own tensors:

  | plant | reddens |
  |---|---|
  | flipped gate-scale byte | `w13_weight_scale` alone |
  | gate/up spans swapped | `w13_weight` and `w13_weight_scale` |
  | two experts' amax tails swapped | both `*_amax` and no weight tensor |
  | disagreeing denominator | refused by name |

  A parity swap planted CONSISTENTLY in the shared segment map leaves all five hash cells green
  and reddens only the anchor (`decode_block` == `decode_expert`). That is the hole the anchor
  exists for (`red-n1-map-parity.log`).
- **g1, live** (`crates/cli/tests/inkling_nvfp4_census.rs`, 2/2, 90 s). All 20 `.nvfp4` layers
  hash back to all eight vendor tensors each, the 4 `.mxfp8` layers are byte-identical, and the
  real layer-0 expert-0 block decodes to the vendor's de-interleaved projections
  (`census-live.log`).
- **g2** (`set.rs`'s `the_routed_blocks_must_tile_every_layer`; `header.rs`'s NVFP4 magic test).
  A gap, an overlap, a short tiling and an empty manifest are each refused. An `.nvfp4` header is
  refused by every other magic-carrying reader (`.vq3`, `.f4`, `.mxfp8`; `.i4` carries no magic)
  and refuses theirs.
- **N0** re-measured on the shared draws: unchanged, worst floor 1.598068e-6.
- **The device half is OWED.** `crates/engine/tests/kernel_inkling_moe_nvfp4.rs` packs real Mini
  experts with the converter's own packer and scores the kernel at `NVFP4_EXPERT_REL_TOL`, on both
  draws and an offset window. Two planted builds of it are prebuilt, built outside the lock and
  cmp-restored, in `/var/cache/rivoli/target/inkling-nvfp4-plant-{per32,factor}`. Each must redden
  both draws:
  - `per32`: `NV4_GROUP_SHIFT = 5`. This is stronger than N0's in-row plant, because the scale row
    stride moves too.
  - `factor`: the factors forced to 1.

  *Paid in window 13 (below), except for the both-draw plant proof, which is owed to window 14.*

#### N2 on the device (window 13, 2026-12-01; witness clean, GTT 17–18 MiB pre-arm)

**The kernel suite** (`kernel_inkling_moe_nvfp4`) passed 2/2. Window 13's lines, with the tolerance
at `NVFP4_EXPERT_REL_TOL` times that draw's max output (`gpu/nvfp4.log`):

| arm | err | tol | max |
|---|---|---|---|
| L00 e0+e1 | 1.192e-7 | 1.001e-6 | 6.256e-1 |
| L19 e77+e126 | 1.043e-7 | 7.106e-7 | 4.442e-1 |
| window [1,2) | 4.470e-8 | 3.023e-7 | 1.889e-1 |

So the shipped kernel sits 6.8–8.4× inside the measured floor, consistent with N0's 4.8× headroom for
the shipped lane shape.

**Both plants reddened, but on L00 alone** (rc 101, 0/2; L19 was never scored, see below):
- per32: window err 1.393e-1, L00 err 1.645e4.
- factor: window err 1.638e4, L00 err 3.277e4.

**All other device suites were green:**
- `inkling_mini_mxfp8` 3/3, `inkling_engine_anchor` 3/3, `kernel_inkling_moe_mxfp8` 6/6;
- `kernel_inkling_dequant` 7/7, `vmm_overwrite` 2/2;
- `kernel_inkling_moe_f4_f32` 1/1, `kernel_k3_expert_f4` 6/6;
- `inkling_small_mxfp8` (teacher-forcing) 4/4.

**Decode ids** (greedy, 8 tokens on "Hi", 64 GiB): all three arms gave the first-party reference
ids `200001 200008 371 150409 150239 150330 196980 4896`:
- the served f4 artifact on the pre-change binary;
- the served f4 artifact on the new binary, which also shows the plan-driven pool path unchanged for
  a single-format artifact;
- the native artifact, which logged two pool lines.

**Three corrections the window forced:**
- **The plants were evaluated on only one draw.** The real-experts test panicked at L00, so L19 was
  never scored under either plant, and "fails on both draws" was a claim with no evidence. The test
  now scores EVERY draw (`report_rel`) and asserts once at the end. The rebuilt plants (window 14)
  must name both draws.
- **The per32 device plant was not N0's defect. It is two defects.**
  - `NV4_GROUP_SHIFT = 5` changes the scale ROW stride inside `nib_row` as well as the in-row group.
    Row r then reads `scale[r·(H/32) + c/32]`, scales that belong to other rows, instead of
    `scale[r·(H/16) + c/16]`.
  - The same constant also places `nvfp4_factors`' tail read at `down_scale + H·I/32`, the middle
    of down's e4m3 scales, so the factors are garbage too. Its L00 error (1.6e4) is about half the
    factor plant's (3.3e4), which suggests the factor read dominates.
  - It stays as a plant: a kernel copied from the MX grid would make exactly that mistake.
  - The faithful device twin of N0's plant is `per32-inrow`. It keeps the row stride and reads the
    even block's scale, `scale[(c >> 5) << 1]`, which is exactly N0's "odd block takes its even
    neighbour's scale". It PREDICTS the CPU plant's output error to about three digits: 0.322 (L00)
    and 0.495 (L19). Window 14 checks that agreement.
- **The pin lines over-reported resident memory.** The second pool read "13.1 GiB resident"
  because `plan_routed_pool` logged the whole floor: the tier (`resident.safetensors`, 2,473 MiB)
  plus the `.nvfp4` pool's 10.7 GiB budget, `(8 + 2560) × 4,481,024` B, charged ahead of it. The
  first pool's "2.5 GiB" likewise carried the `.mxfp8` batch reserve. The accounting was right;
  only the log was wrong. The line now prints resident tier and "charged to the artifact's other
  routed pools" separately.

#### N3 prepared (2026-12-01; owed to a witnessed window)

**Arms.** The served f4, native and tail-f4 artifacts have the same FP8 trunk: their residents are
tensor-identical (765 tensors, 0 differ). The bf16-vendor arm (`convert_inkling --fp8`, 48 GB, 13
min) holds the same 765 tensors (0 differ) plus its 48 bf16 expert slabs. So each pair differs in
exactly one place:

| pair | differs only in |
|---|---|
| served f4 vs `nvfp4-f4tail` | layers 0–19 experts (two-hop f4 vs native NVFP4); their `.f4` tails are byte-identical |
| `nvfp4-f4tail` vs native | layers 20–23 experts (f4 vs native MXFP8) |
| native vs bf16-vendor | the vendor's values kept in their own encodings vs decoded by the S2-gated dequant and rounded to bf16 (the precision the first-party model computes in) |

The artifacts:
- served f4: `/var/db/rivoli/inkling-2-mini-fp8-f4-art`
- native NVFP4 + MXFP8: `inkling-2-mini-nvfp4-art`
- NVFP4 + f4 tail: `inkling-2-mini-nvfp4-f4tail-art`. Its 20 `.nvfp4` layers are byte-identical to
  the native artifact's.
- bf16-vendor: `/var/cache/rivoli/scratch/inkling-nvfp4/mini-fp8-bf16-art`

**Quality.** Paired dNLL by `bin/ppl` over `tests/ppl-corpus-5000.txt` (5,471 scored positions,
Wave 3's corpus), at `--max-mem 64 --ctx 8192`, release with `teacher-forcing`. The A-vs-A control
on the native artifact runs FIRST. Rule 4 of `how-to-measure.md` applies: each interval is a lower
bound on its true width.

**Speed.** Release `--bench 64` on "The sky is blue because", interleaved over three rounds:
- served f4 on the PRE-change binary (the regression control);
- served f4, native and tail-f4 on the new binary.

#### Window 14 (2026-12-01): N3 measured; witness CLEAN on every arm

Every arm ran under `run_arm` with empty witness files. Logs are in
`/var/cache/rivoli/scratch/inkling-nvfp4/gpu14/`; the window log is
`/var/cache/rivoli/scratch/loom-hrx/window14.log`.

**A. Kernel suite and plants.** Both draws are now scored under every plant.

| arm | result | L00 err | L19 err | window err |
|---|---|---|---|---|
| green | 2/2 | — | — | — |
| per32-inrow | 0/2 | 2.012e-1 | 2.197e-1 | 8.048e-2 |
| MX grid | 0/2 | 1.645e4 | 1.638e4 | 1.393e-1 |
| factor | 0/2 | 3.277e4 | 3.277e4 | 1.638e4 |

The per32-inrow plant **confirmed the prediction made from N0's CPU plant** (≈0.201 / ≈0.220
absolute). So the CPU defect matrix and the device kernel agree on the defect they share.

**B. Quality: paired dNLL** over `tests/ppl-corpus-5000.txt` (5,471 positions, `--max-mem 64 --ctx
8192`, release with teacher-forcing). All five arms rc 0.
- **The A-vs-A control** (native-a vs native-b) gave mean dNLL +0.00000: this arm is deterministic,
  so its floor is 0. Rule 4 of `how-to-measure.md` (each interval is a lower bound on its true
  width) still applies to the intervals below.
- **Against the bf16-vendor arm** (the vendor's values in the first-party model's own precision):
  - native: −0.00157 (upper bound +0.00084);
  - tail-f4: +0.00096, 95% CI [−0.00245, +0.00437];
  - served f4: **+0.01606, 95% CI [+0.00791, +0.02421], COST ESTABLISHED**.
- **Against served f4:**
  - native: −0.01763;
  - tail-f4: −0.01510, 95% CI [−0.02302, −0.00718];
  - bf16-vendor: −0.01606.
- **Reading.** The double re-quantization costs ≈1.6% PPL against the vendor's values. Native and
  tail-f4 are both indistinguishable from the bf16-vendor arm on this corpus. So the fidelity
  hypothesis HOLDS: the gain is real and established, and nearly all of it comes from layers 0–19,
  since tail-f4 recovers almost all of what native does.

**C. Speed: release `--bench 64`, tok/s, three interleaved rounds** (r1 / r2 / r3):

| arm | r1 | r2 | r3 |
|---|---|---|---|
| served f4, pre-change binary | 28.64 | 28.70 | 28.61 |
| served f4, new binary | 28.62 | 28.69 | 28.70 |
| native | 25.12 | 23.30 | 25.49 |
| tail-f4 | 23.31 | 25.90 | 25.79 |

- **No regression** from the plan-driven pool path: served f4 is the same on both binaries.
- **The NVFP4 arms are 10–19% slower, entirely in ffn.** PROFILE/tok shows served f4 at ffn
  28.09–28.44 ms (both binaries) of ~34.9 wall; native at ffn 33.35 / 36.34 / 32.79; tail-f4 at
  35.67 / 32.44 / 32.46. (Corrected 2026-12-01, review: first written 11–19%, which missed tail-f4's
  best round, 25.90 tok/s, 9.7% below served f4's 28.67 mean.) Attend and head
  are unchanged.
- **The NVFP4 arms spread** by ±1.3 tok/s, where the f4 arms stay within 0.1.
- **All arms were fully resident:** 0 misses, fetch-wait 0, every pool preloaded.
- **The cost is not bytes.** Tail-f4 adds only 5.4% routed bytes against native's 13.2%, yet is no
  faster. So the slowdown sits in the NVFP4 path on layers 0–19 (44 of 48 passes): the NVFP4
  kernel, or the second pool.
- **Static evidence, a HYPOTHESIS until measured.** The code object's VGPR counts:
  `moe_down_nvfp4_weighted` 128 against `moe_down_f4_weighted_f32` 97 (an occupancy step), and
  `moe_gateup_nvfp4_situ` 134 against 129. NVFP4-only work also sits inside very short dots (9 dwords
  a lane for gate/up, 4.5 for down): the branchy `e4m3f` scale decode, and the per-row factor (four
  tail loads plus a precise f32 division).

#### Window 15, prepared (2026-12-01): where the ffn time goes

**Deviceless evidence, gathered first.** VGPR counts are from each build's embedded code object
(`llvm-readelf --notes`):

| build | `moe_down_*` | `moe_gateup_*` |
|---|---|---|
| f4 (fp32 latent) | 97 | 129 |
| NVFP4 as shipped | 128 | 134 |
| NVFP4, branch-free scale decode | 101 | 131 |
| NVFP4, factor removed | 128 | 132 |
| NVFP4, both | 100 | 129 |

The `e4m3f` decode (two branches and an `ldexp`, unrolled four deep) accounts for 27 of the down
kernel's 31 VGPRs over f4; the per-row factor barely moves them.

A scan of every `.nvfp4` scale byte in the native artifact (1,274,019,840 bytes) found **0 NaN
codes and 0 zero or subnormal codes**. So `dot_mxfp8`'s branch-free e4m3 decode (exact for every
finite code, ±480 for the two NaN codes) is exact on the shipped data, and the kernel's output
would be unchanged by it.

**The instruments:**
- **`crates/engine/tests/kernel_inkling_moe_timing.rs`** (`#[ignore]`, run by name). It times the
  NVFP4, f4 and MXFP8 range kernels at Mini's shape over 8 experts, in one arena each at the pool's
  real slot stride, interleaved block by block so every kernel sees the same clocks.
  - It also runs NVFP4 at a 6 MiB stride: a slot-placement effect would show as a difference
    between two otherwise identical arms.
  - Each arm cycles six independent expert sets (over 200 MB), so no container's experts stay
    in the Infinity Cache. Production reads different experts every layer.
  - Three planted kernel builds, each compiled with this suite, time the candidates: branch-free
    decode, factor removed, and both.
- **The two-pool diagnostic artifact** `/var/cache/rivoli/scratch/inkling-nvfp4/diag-f4-mxfp8tail-art`
  is built from symlinks, with no copied bytes. It has served f4's `L00–L19.f4` and native's
  `L20–L23.mxfp8`, so it runs the f4 kernel on layers 0–19 through the SAME two-pool path as native.
  - Against native it isolates the NVFP4 kernel.
  - Against served f4 it isolates the second pool (plus a four-layer `.mxfp8` tail).
- **Interleaved engine benches** carry a 10 Hz clock and thermal sampler (sysfs only), to explain
  the spread rather than average it. They include a release `rivoli` with the branch-free decode,
  which measures the candidate fix's real tok/s.

#### Window 15 (2026-12-01): the slowdown found and fixed; witness CLEAN on every arm

Logs are in `/var/cache/rivoli/scratch/inkling-nvfp4/gpu15/`; the timing lines are in the `A*.err`
files, because `run_arm` splits stderr. The window log is
`/var/cache/rivoli/scratch/loom-hrx/window15.log`.

**A. Kernel timing, median µs a launch** (Mini's shape, 8 experts, 6 cycled expert sets):

| build | NVFP4 | NVFP4 @ 6 MiB | f4 | MXFP8 |
|---|---|---|---|---|
| shipped (`e4m3f` decode) | 279.83 | 284.67 | 200.20 | 305.21 |
| branch-free decode | 202.87 | 204.69 | 198.92 | 302.19 |
| factor removed | 279.81 | 284.29 | 199.88 | 303.74 |
| both | 198.49 | 199.38 | 198.41 | 301.92 |
| shipped, repeated | 279.09 | 284.36 | 199.61 | 303.52 |

**The e4m3 scale decode is the entire NVFP4 kernel cost.** The per-row factor is noise, and slot
placement (the 6 MiB arena) is worth about +5 µs, not the story.

**A′.** The branch-free decode's NVFP4 suite passed 2/2, with errors identical to the shipped
kernel's: 1.192e-7, 1.043e-7, 4.470e-8.

**B. Release `--bench 64`, five interleaved rounds** (tok/s, ffn ms):

| arm | tok/s r1–r5 | ffn |
|---|---|---|
| served f4 | 28.63 / 28.59 / 28.52 / 28.59 / 28.65 | 28.34–28.62 |
| two-pool f4 diagnostic | 28.29 / 28.35 / 28.25 / 28.36 / 28.20 | 28.57–28.96 |
| native | 25.50 / 25.48 / 25.47 / 25.47 / 25.45 | 32.86–32.98 |
| native, branch-free decode | 27.94 / 27.94 / 27.93 / 27.57 / 27.76 | 28.91–29.36 |

**C.** The fix binary's decode ids equal the first-party reference.

**Reading the remaining gap.** It is accounted for by the per-launch times in A; nothing is left
unexplained:
- **The second pool costs about nothing, within the noise.** The two-pool diagnostic sits 1.1%
  under served f4, ffn +0.28 ms on the mean (per round +0.08 to +0.62). The MXFP8 tail alone
  predicts +0.41 ms (+103 µs a launch over f4 × 4 passes), so the pool's own cost is at or below
  zero within about ±0.15 ms. There is no A-vs-A control for ffn here, and served f4's own ffn
  moves 0.29 ms between rounds.
- **Native with the fix sits 2.7% under served f4** (27.83 vs 28.60 mean), ffn +0.66 ms on the mean
  (per round +0.46 to +0.89). The prediction is the same 0.41 ms plus fixed NVFP4's +3.9 µs a launch
  × 44 passes = 0.17 ms, about 0.58 ms in all.
- So the remainder is the bytes of the chosen formats, mostly the native-MXFP8 tail, which is the
  owner's open question O2. Neither part is an overhead worth chasing. The tail-f4 artifact should
  sit about 0.17 ms a token under served f4 (≈28.45 tok/s); the final window checks that.

**The spread.** In window 15 every arm ran at 2.41–2.48 GHz mean busy clock, 79–82 W and 50–55 °C
(the 10 Hz `sampler.sh` logs, `clk-*.log`), with no consistent relation to tok/s. The one hint: the
slowest native-fix round (r4, 27.57) also ran at the lowest clock (2.41 GHz). Native was steady at
25.45–25.50. Window 14 ran without the sampler, so **its ±1.3 tok/s spread stays UNEXPLAINED**: it
did not reproduce, and nothing recorded accounts for it.

**Adopted.** `Nv4::scale` now decodes branch-free, through `prelude/formats.rs::e4m3_byte`, the
decode the MXFP8 dot already used, now shared rather than copied. The shipped code object
(`/var/cache/rivoli/scratch/inkling-nvfp4/notes-shipped-final.txt`) reads NVFP4 down 101 / gate-up
131 VGPRs (was 128 / 134); MXFP8 is unchanged at 66 / 96.
- The decode is exact for every finite code. That includes subnormals, because gfx1151 keeps IEEE
  denormals, which the MXFP8 suite guards. It reads the two NaN codes as ±480.
- `quant::nvfp4::check_e4m3_scales` refuses the NaN codes, and also the subnormals, which no NVFP4
  suite has scored because Mini ships none. It runs at pack on both scale tensors, so the converter
  fails on a checkpoint carrying either.
- Standing red proof: `nvfp4_container.rs::a_nan_or_subnormal_scale_code_is_refused_at_pack`, which
  covers both scale tensors and both clauses. Observed red with the guard open, with the subnormal
  clause dropped, and with only down's scales checked: `red-scale-guard.log`,
  `red-guard-no-subnormal.log` and `red-guard-down-only.log` in
  `/var/cache/rivoli/scratch/inkling-nvfp4/`.
- The live census checks every vendor scale tensor the artifact hashes equal to.
- The timing-only kernel builds were scratch target dirs, now deleted. The timing suite stays,
  `#[ignore]`d.

#### Window 16 (2026-12-01): the final kernel correct and numerically unchanged; bench CONFOUNDED

Every arm ran under `run_arm` with a clean witness (21 empty witness files). Logs are in
`/var/cache/rivoli/scratch/inkling-nvfp4/gpu16/`; the window log is
`/var/cache/rivoli/scratch/loom-hrx/window16.log`. The binaries were built from 83cabef on a clean
tree, and their sha256 prefixes are in the READY note: suite `3c6d8456`, release `1f42e366`,
teacher-forcing `6ffa9cb4`. The correctness arms ran at host loadavg 4.0–4.2.

**Correctness, all green:**
1. **NVFP4 suite** 2/2, errors 1.192e-7 / 1.043e-7 / 4.470e-8, identical to window 13's.
2. **All eight device suites:** `inkling_mini_mxfp8` 3, `inkling_engine_anchor` 3,
   `kernel_inkling_moe_mxfp8` 6, `kernel_inkling_dequant` 7, `vmm_overwrite` 2,
   `kernel_inkling_moe_f4_f32` 1, `kernel_k3_expert_f4` 6, `inkling_small_mxfp8` 4. The MXFP8
   suite covers the moved shared `e4m3_byte`.
3. **Decode ids:** native and served f4 both give the first-party reference
   `200001 200008 371 150409 150239 150330 196980 4896`.
4. **The ppl arm** on the native artifact (rc 0) is **BIT-IDENTICAL to window 14's native-a**
   (`cmp`). So the branch-free decode changed no numerics, and window 14's quality result stands for
   the shipped kernel.

**5. The bench is CONFOUNDED and must not be cited.** tok/s by round:

| arm | r1 | r2 | r3 |
|---|---|---|---|
| served f4 | 27.24 | 22.96 | 28.19 |
| native | 27.75 | 28.01 | 28.05 |
| tail-f4 | 24.90 | 28.15 | 26.12 |

- **Host load:** the bench arms ran at loadavg 8.8–11.3 (window 15: 3.1–3.8). The coordinator
  observed a 634%-CPU java process that isn't ours and the drafting lane's deviceless tests; no log
  records either. On this APU the CPU and GPU share one package power budget.
- **Power and heat:** per-arm busy-sample (busy ≥ 50%) means were 70–125 W and 63–70 °C, against
  window 15's 79–82 W and 50–55 °C on the same basis. The per-arm busy clock means were 2.32–2.45
  GHz (individual samples 1.80–2.80 GHz).
- **The noise is not specific to NVFP4:** served f4 had the worst round (22.96).
- **But load is a confound here, not an established cause.** Within the window it does not track
  the spread: served f4 r2 got 22.96 at loadavg 11.0–11.3, while native r2 got 28.01 at 11.25–11.31.
- **Window 14's spread is not explained by load either.** Its bench arms ran at a flat 4.15–4.47,
  and it stays separately unexplained.
- A bench-only re-run (window 17, the same three interleaved rounds) is queued until the 1-min load
  is below 5.

**The measurement condition this adds.** `tests/gpu-witness.sh` already records host loadavg per
arm (`host_load`, "recorded, never discarded"); only GPU tenants discard an arm. The new rule is
comparability: a release bench is citable only when the host load is comparable across the arms
being compared, with window 15's 3.1–3.8 as the reference.

#### Window 17 (2026-12-01): the citable bench

A bench-only re-run of window 16's three interleaved rounds, which the coordinator ran with the
window-16 release binary (sha256 `1f42e366`, built from 83cabef); the log does not record the
binary. Every arm ran under `run_arm` with a clean witness (9 empty witness files), at a FLAT host
loadavg of 4.51–4.91. That is above window 15's 3.1–3.8 but comparable WITHIN this window, so these
arms are compared with each other only. Logs, with `clk-*.log`, are in
`/var/cache/rivoli/scratch/inkling-nvfp4/gpu17/`; the window log is
`/var/cache/rivoli/scratch/loom-hrx/window17.log`.

| arm | tok/s r1 / r2 / r3 | ffn ms r1 / r2 / r3 | ffn median |
|---|---|---|---|
| served f4 | 28.12 / 28.65 / 28.49 | 29.07 / 28.47 / 28.46 | 28.47 |
| native (NVFP4 + MXFP8 tail) | 27.95 / 27.88 / 27.75 | 29.11 / 29.35 / 29.26 | 29.26 |
| NVFP4 + f4 tail | 27.55 / 28.02 / 25.77 | 28.57 / 28.76 / 28.82 | 28.76 |

**Tail-f4's tok/s is not a format result.** Its r3 is an outlier OUTSIDE ffn: wall 38.80 ms = attend
4.763 (≈2.0–2.3 in the other arms) + ffn 28.819 + head 4.809 + other 0.407. Its r1 attend is also
elevated, at 2.838. The format-dependent term, ffn, is normal in both rounds. Served f4 has an outlier
too, its r1 ffn (29.07, 0.6 ms above its other rounds). So **ffn medians** are the figures compared.

**Against the window-15 predictions** (from per-launch kernel times):
- **Native ffn over served f4:** predicted +0.58 ms; measured **+0.80 ms** on medians (+0.57 on means).
- **Tail-f4 ffn over served f4:** predicted +0.17 ms; measured **+0.29 ms** on medians (+0.05 on means).
- **Native tok/s:** window 15 measured 27.83 (native with the fix) at its own load; window 17
  measures **27.86** mean.
- **Tail-f4 tok/s:** window 15 predicted ≈28.45. That can't be compared here, because of tail-f4's
  attend outliers (above).
- **Ordering:** served f4 < tail-f4 < native, as predicted. Both measured gaps sit within served f4's
  own 0.6 ms round spread of their predictions; three rounds do not resolve them more finely.

#### Closing summary: COMPLETE ON BRANCH, MERGE PENDING (written 2026-12-03)

**Verdict.** The hypothesis HOLDS. Removing the double re-quantization recovers a measured fidelity
loss, at a small speed cost that window 15's per-launch kernel times account for.

**Quality** (window 14, 5,471 positions). It stands for the shipped kernel because window 16's native
ppl run is BIT-IDENTICAL. Paired dNLL, normal-approximation 95% CI, deterministic A-vs-A control at 0,
recomputed from the `gpu14/*.nll` files:

| comparison | dNLL |
|---|---|
| served f4 − bf16-vendor | **+0.01606 [+0.00791, +0.02421]: COST ESTABLISHED (≈1.6% PPL)** |
| native − bf16-vendor | −0.00157 [−0.00398, +0.00084] (indistinguishable) |
| NVFP4 + f4 tail − bf16-vendor | +0.00096 [−0.00245, +0.00437] (indistinguishable) |
| native − NVFP4 + f4 tail | **−0.00253 [−0.00500, −0.00006]** |
| native − served f4 | −0.01763 [−0.02587, −0.00938] |
| NVFP4 + f4 tail − served f4 | −0.01510 [−0.02302, −0.00718] |

The f4 tail recovers about 86% of native's gain over served f4. The native MXFP8 tail buys a further
0.0025 nats (≈0.25% PPL), with an interval that only just excludes zero: a single comparison at
nominal 95%, and the intervals are lower bounds (rule 4 of `how-to-measure.md`).

**Speed** (window 17 above, comparable within its window): served f4 28.42 tok/s, native 27.86
(−2.0%). The costs match window 15's per-launch kernel times within the round spread:
- **The NVFP4 kernel's residual decode:** +3.9 µs a launch over f4, × 44 passes. This is after the
  scale-decode fix, which took 279.8 → 202.9 µs and was numerically exact.
- **The native MXFP8 tail's extra bytes:** +103 µs a launch over f4, × 4 passes.
- **The second pool:** bounded at about ±0.15 ms in window 15, and not resolved below that.

**The layer-20–23 trade, measured** (O2, the owner's call):

| tail | routed bytes a token vs f4 | ffn over served f4 (median) | dNLL vs the other tail |
|---|---|---|---|
| native MXFP8 (verbatim) | +13.2% | +0.80 ms | −0.00253 [−0.00500, −0.00006] |
| f4 (one lossy step, on 4 of 48 passes) | +5.4% | +0.29 ms | — |

The f4 tail costs less ffn than native (median +0.29 against +0.80 ms; the ratio is not resolved
within served f4's 0.6 ms round spread) and gives up 0.0025 nats. The coordinator recommends
**NVFP4 + f4 tail as the default Mini artifact**.

**What the owner needs to decide:**
1. **Merge** kryptt/inkling-nvfp4.
2. **The default Mini artifact:** served f4, native (`/var/db/rivoli/inkling-2-mini-nvfp4-art`), or
   NVFP4 + f4 tail (`/var/db/rivoli/inkling-2-mini-nvfp4-f4tail-art`). Nothing here flips a default.
3. **Whether the items below are owed before merge or after.**

**Not exercised on the device, and owed:**
- **Partial residency.** Every device run in this lane used `--max-mem 64`, and all 101 pin lines
  logged under `/var/cache/rivoli/scratch/inkling-nvfp4/` read 100.0% pinned.
  The multi-pool placement at PARTIAL residency (`chain_charge`, a partly pinned pool, misses
  streamed from two pools) has run only in its deviceless unit test. g4, the P4 ids at two budgets on
  the native artifact, was never run.
- **Smoke scripts.** Neither `tests/smoke-inkling.sh` (Mini) nor `tests/smoke-inkling-small.sh`
  (Small) ran on this branch, although the pooled pin and the seam sniff were restructured.
  `inkling_small_mxfp8` 4/4 and the served-f4 decode-id arms did run.
- **The tail-f4 artifact on the final kernel.** It has no decode-id or ppl run there. Its ppl
  (window 14) ran on the pre-fix kernel; bit-identity was shown for native only, and is inferred
  for tail-f4 because its NVFP4 layers run the same kernel.
- **Window 14's ±1.3 tok/s spread** stays unexplained. It did not reproduce in windows 15 or 17.

### N3 — the engine and the measurement

Per-layer dispatch in `moe_mxfp8.rs`. Gates and numbers:
- Inkling device suites, plus a cross-check against the bf16-dequantized vendor experts like
  `inkling_small_mxfp8.rs`'s (the only independent reference that path has, `loom-hrx.md` Step A).
- **Quality:** paired dNLL of the native artifact against the f4 artifact and against the
  bf16-dequantized vendor values, with an A-vs-A control first; an interval straddling zero is
  inconclusive, not a pass.
- **Speed:** release tok/s, interleaved, witnessed, against the f4 artifact; the expected sign is
  slightly negative, and the size of that cost is the number the owner trades against N3's
  quality figure.

## What would make this plan wrong

- The double re-quantization is already below the A-vs-A floor in paired dNLL: no fidelity to win.
- The NVFP4 kernel costs more than its bytes predict (scale-per-16 decode overhead), turning a
  small byte cost into a large time cost.
- Per-layer formats cannot be added to the pool without disturbing the streamed (Small) path.

## Ownership

Lanes: N0 (oracle), N1 (artifact), N2–N3 (kernel + engine). The coordinator holds the GPU lease
and the merge recommendation; the owner decides merges.
