---
status: live
scope: engine
verdict: Census of which other models can use the multi-row verify machinery built for Inkling Mini (2026-12-03; every end-to-end payoff is DERIVED; device data: window 28's Mini prefill baseline and V4 routing trace, window 29's Small prefill baseline and V4 `--max-mem` sweep, windows 30-34's W0 GPU GEMM and N0 NPU probes). FIRST, Muse Glimmer: dense, so one verify pass reads every weight once for any row count and no expert union exists; its vendor drafter (DFlash, 5 layers, block 16) is converted and its first-party reference already anchors on CPU; derived 1.8-2.0x at 3 tokens accepted a round and 2.4-2.7x at 4, break-even about 1.7, acceptance on rivoli numerics unmeasured; the existing fp8 gemv stops at 2 rows for any projection 4096 or wider, so Glimmer fp8 needs new split-K row kernels and no device drafter forward exists yet. SECOND, prefill on Inkling (a serial single-row loop today): wide layer-major prefill has a DERIVED ceiling of 12-47x on Mini by route (48 layer passes a token, about 8.7 GFLOP; hipBLASLt has bf16 but no fp8 on gfx1151; attention needs a new chunked kernel; Small's serial prefill MEASURED at 126-133 ms a token in window 29, and layer-major is DERIVED at about 1.4x at 512 rows and 4.6x at 2048 by bytes), 4-row chunks (2.48 serial steps on Mini) give about 1.6x for short prompts and 1.3-1.6x at 3.7k, and Mini prefill MEASURED in window 28 runs at 32.3 to 38.2 ms a token from 232 to 3,669 prompt tokens; Small is capped at 2 rows until the same kernels exist. W0 MEASURED the vendor bf16 GEMMs plus an f4 dequant every pass at 3.1-3.2 ms a token at 512 rows (about 10-12x over serial, attention, router, norms and lm_head excluded; 1.4-1.5 ms with a resident bf16 copy). N0: the NPU's stock bf16 GEMM costs 1.6-1.8x the GPU's energy and runs about 15x slower, so the NPU route fails at stock kernels. The streamed models do not pay on the derived fetch-bound model: GLM-5.2 reads 2.68 one-row expert sets for 4 rows (computed from its trace), ceiling 1.23x at k=2 and nondeterministic so the greedy-identity gate is inexpressible; DeepSeek-V4 ships first-party DSpark code but, if its token is dominated by routed-expert reads, needs about 3.75 of at most 6 tokens a round (its routing union MEASURED in window 28, 3.53 one-row sets at k=6; whether the token is fetch bound is UNRESOLVED: its fetch-wait bucket is structurally zero, and window 29's sweep was inconclusive); Kimi-K3 has no draft head; Qwen3.8-Flash-Next has no arm; Inkling Small rides on Mini. The launch-bound chain is a resident-model lever.
---

# Which models can use multi-row verify, and how much

**Status (2026-12-03): census, ranking and plan. Nothing built.** Every payoff is derived from a
header, a config, a committed doc, or a computation named below. Numbers computed from data: the
GLM expert union, and (CORRECTED 2026-12-03, from "no device touched") two measurements from
coordinator window 28: the Mini prefill baseline and the V4 routing union, each in a dated note
below. Window 29 (added 2026-12-03) measured the Small prefill baseline and a V4 `--max-mem` sweep:
seven arms (three Small, four V4), every witness empty, every arm rc=0, host load 5.8-11.6 on 32
cores, the same stock binary `d66af924…`; commands in
`/var/cache/rivoli/scratch/inkling-multirow-models/win29/payload.sh`, log
`/var/cache/rivoli/scratch/loom-hrx/window29.log`. Windows 30-34 (added 2026-12-03) ran the W0
and N0 probes, built in scratch and sha256-checked by each payload (`win30`..`win34/payload.sh`
beside `win29`); results are in the W0 and N0 blocks. The "does not pay" rows are derived verdicts,
each with what would overturn it.

Sources: `inkling-drafting.md` (Mini cost model, B1 ratios, Mini/Small unions, lookup replay),
`loom-hrx.md` (token walls, runtime share), `measurement/baseline-2026-08-16.md` (GLM 2.58 and
V4 tok/s, prompt unrecorded), `measurement/glimmer-reference/drafter-checkpoint.md` (Glimmer
5.28 / 2.45 tok/s, which that file flags as another track's unwitnessed figures),
`crates/core/src/legality.rs`, `crates/engine/src/glimmer.rs`, and each checkpoint's
`config.json` and safetensors headers under `/swarm/storage/ai/rivoli` and `/var/db/rivoli`.

## Cost model

Mini (resident): a serial token is 36 ms; an extra verify row costs about 17 ms (about 8 ms
k-row MoE, 9.8 ms per-row chain of small kernels); B1 measured 2 / 3 / 4 rows at 1.46 / 1.93 /
2.48 serial steps. **Bytes amortize, launches do not.** A **streamed** model's token is the
fetch of experts the pool lacks, so a k-row step costs about `u(k) / top_k` serial steps, `u(k)`
being mean distinct experts per layer visit over k consecutive tokens (that misses scale with
the union is argued in `inkling-drafting.md`, not measured). A **dense** model has no `u(k)`.

## Census

| | Inkling 2 Small | Qwen3.8-Flash-Next | GLM-5.2 | DeepSeek-V4-Flash-0731 | Kimi-K3 | Muse Glimmer 30B |
|---|---|---|---|---|---|---|
| draft head in source | `mtp_config` only (5 layers, hidden 4608, block 8); **no `mtp.safetensors` on this box** | 1 full-attention layer with its own 512-expert MoE, 2.607 B parameters | layer 78 (1,563 tensors match); `num_nextn_predict_layers` 1 | `mtp.0`-`mtp.2`, three DSpark stages of 3.6 GB each; `dspark_block_size` 5, taps [40, 41, 42] | **none** (`num_nextn_predict_layers` 0) | `muse-glimmer-30b-assistant`: DFlash, 5 layers, hidden 6656, block 16, 5.11 GB bf16 |
| in rivoli's artifact | no | excluded by name | not checked | not converted | n/a | **converted** (58 tensors, 4.761 GiB, M17b) |
| first-party reference | none public (D0) | transformers source; MTP forward not anchored | not located: owed | **in the checkpoint's own `inference/model.py`** (`DSparkBlock`, `forward_spec`, Markov and confidence heads) plus README recipes | n/a | **Meta's `assistant_modeling`, CPU anchor vendored** |
| decode today | streamed, 4.56 tok/s (219 ms) | no arm (S6-S8) | streamed, 2.58 tok/s (int3-vq, Aug) | streamed, 6.46 tok/s (155 ms, Aug baseline) | streamed, unmeasured | fp8 5.28, bf16 2.45, both fully pinned (cited, unwitnessed) |
| regime | fetch bound | would stream (172.8 GiB fp8) | fetch bound, nondeterministic | **unresolved** (V4 verdict) | fetch bound | **dense, bandwidth bound** |
| kernels for k rows | f4 expert range R<=4 (f4 artifact only; mxfp8 range R=1); **fp8 gemv R<=2 at its 4608-wide projections** | recurrent layers need a multi-token or per-row-sequential step plus state snapshot; expert range R=1 | VQ/int4 range takes 2 rows (`MAXROW` 2) | FP4 range R=1 only | MXFP4 range R=1 and no multi-token KDA | **fp8 gemv R<=2** (every projection is 4096+ wide: split-K); `gemv_bf16` nrow<=4; every launch `m = 1` today |

`launch_gemv_fp8` sends any input width >= 4096 (`GEMV_SPLITK_MIN_IDIM`) to a split-K kernel that
exists for R = 1 and 2 only (`crates/backend/src/launch/linalg.rs`); Mini's fp8 projections are
2304 wide so its verify reaches 4 rows, and `verify.rs` already refuses k > 2 where a projection
is split-K. Every `--mtp` cell refuses today (`legality.rs`); Inkling's text cites claim 2 as
argued wrong in `inkling-drafting.md` D1.

## Computed here: the GLM-5.2 expert union

Trace `/var/db/rivoli/glm52-vq3-full-int3vq-288pass.trace` (v2, `top_k=8`, 75 routed visits a
token, 288 token-forwards; from the int3-vq artifact, not the colibri-int4 checkpoint that
carries the MTP head; its prompt and run flags are not recorded in the tree). Method: slide a
window of k consecutive token-forwards, count distinct experts per visit, average, as
`trace_union` does (script in scratch, not durable; the method is the whole of it). First and
last 128 token-forwards agree within 1 percent.

| k | union per visit | in one-row sets | of k serial reads |
|---|---|---|---|
| 2 | 13.04 | 1.63 | 0.815 |
| 4 | 21.47 | 2.68 | 0.671 |
| 6 | 28.83 | 3.60 | 0.601 |
| 8 | 35.47 | 4.43 | 0.554 |

Mini (k=4: 2.43 sets) and Small (k=4: 2.80; k=8: 4.59) are from `inkling-drafting.md`. Three
unrelated routers (top-8 of 128, 256, 384) land at 0.61-0.70 of k at k=4. V4 (top-6 of 256) had
no trace on this box, so its value below was ASSUMED to be GLM's.

> **MEASURED 2026-12-03, coordinator window 28** (witness clean on every arm, host load 4.3-7.7;
> log `/var/cache/rivoli/scratch/loom-hrx/window28.log`; exact commands in
> `/var/cache/rivoli/scratch/inkling-multirow-models/win-dd367cc/payload.sh`; release stock binary
> from a clean archive of `dd367cc`, sha256 `d66af924…`; `/var/db/rivoli/v4-f4-full --attn dsa
> --max-mem 100 --ctx 2048 --bench 128 --trace`, `--mode` left at its default, which V4 ignores;
> 9 prompt + 128 generated at 7.48 tok/s; trace sha256 `222a68e3…`, in `win-dd367cc/out/`).
> 127 decoded tokens x 43 layer visits, the three hash-routed layers included; the 9 prompt
> tokens (387 layer-major lines) are skipped:
>
> | k | 2 | 4 | 6 | 8 |
> |---|---|---|---|---|
> | V4 one-row sets | 1.64 | 2.66 | 3.53 | 4.30 |
> | of k serial reads | 0.819 | 0.664 | 0.589 | 0.538 |
>
> Within 3 percent of GLM's at every k with all 43 layers counted (excluding the hash layers,
> 3.39 at k=6, 6 percent low). The assumption held. Computed by `python3 -I v4_union.py v4.trace 9`
> (sha256 `601f8d75…`, scratch), the GLM method; the committed `trace_union` was not run because
> the harness guard (rule R1) refused it, reading a binary under a cargo target dir as a device
> command.

## Verdicts

### Muse Glimmer 30B: rank 1

- **Shape.** Dense, 52 layers, hidden 6656. A fp8 step reads about 27.9 GB (25.2 GB fp8 layers,
  2.7 GB bf16 lm_head, `embed_tokens` excluded since a token reads one row) in 189 ms: about 147
  GB/s, 69 percent of the 215 GB/s lm_head peak measured on Mini. One verify pass reads each
  weight once for any k, so streaming (bf16 only) amortizes exactly. An extra row costs matrix
  arithmetic (about 53 GFLOP a token) plus the per-row chain; ASSUMED 8-15 ms, 4-8 percent of a
  step (Glimmer has no message gates or loop, so its chain is below Mini's 9.8 ms).
- **Round cost, derived.** k=8 verify 1.3-1.5 serial steps; drafter one 5.11 GB bf16 forward over
  16 rows, 35 ms, 0.18 step; round about **1.5-1.7 serial steps, break-even about 1.7 tokens
  committed a round.** At a = 3: 1.8-2.0x; a = 4: 2.4-2.7x. The vendor's own speedups (1.5x M4
  Max, 1.8x M5 Max, 3.1x RTX 5090, 4-bit weights, other engines) bound plausibility only.
  **Acceptance on rivoli numerics is the missing measurement**, and break-even depends on the
  target dtype (a cheaper fp8 target raises it against bf16).
- **Reused.** M17a-c (drafter oracle, converter, `gqa_block_attend`); `gemv_bf16` nrow<=4 with its
  bit-identity rows; the Mini verify's structure (k row slots, rows inner at every layer, typed
  rollback). The tap export is bf16 and the ring 260 MiB (decided 2026-08-17 in the drafter
  note: bf16 is reference-faithful).
- **New.** (1) fp8 split-K gemv kernels for R = 3..16 (or a gemm), each owing bit-identity rows
  and device plants; at bf16 the existing nrow<=4 covers k<=4 with no new gemv; (2) the k-row
  target forward (today "every launch stays `m = 1`"); (3) a device **drafter forward** (none
  exists in `crates/engine/src`: M17c delivered the attend kernel, the CPU oracle and the
  converter; the drafter's `gemv_bf16` also stops at 4 rows) and the tap export from the
  serial path; (4) target causal attend for k rows with a `q_offset` (check whether
  `gqa_block_attend` covers it); (5) the draft-verify-rollback loop with the greedy rule
  (longest agreeing prefix plus bonus); (6) `--mtp` legal behind the economics gate. Whether the
  sliding-window layers keep a linear KV or a ring, which decides if rollback needs a KV
  snapshot, is read from the arm in G2, not assumed.
- **Gate.** Glimmer decode is byte-identical to itself, so "ids equal serial greedy with and
  without drafting" is expressible here and is not on GLM.

### Chunked prefill, Inkling (rank 2b; needs no drafter)

`prefill_and_sample` is a loop of single-row steps, so Mini prefills at about its decode rate
(28 tok/s; a 4,000-token prompt is about 2.4 minutes). The k-row verify is a k-row prefill chunk
from a cached state. On Mini at the measured B1 cost, **4 rows take 2.48 serial steps: about 1.6x
prefill with no draft, no acceptance and no rollback**, a loop over code that exists. Small's
fp8 projections are 4608 wide, so its chunk is capped at 2 rows until the split-K R>=3 kernels
exist (the gain at k=2 is not derived: Small's k=2 union is not in the tree); its k=4 gain
would be about 1.4x from the 2.80-set union. Wider chunks are the next section. Glimmer has the same single-row prefill ("every launch stays
`m = 1`"); GLM and V4 already batch it. Gate: last-position logits and the continuation ids
bit-identical to the serial prefill, by the verify probe's FNV fold, with examined counts.

> **Baseline MEASURED 2026-12-03, coordinator window 28** (C0; witness clean, host load 4.3-5.7,
> same binary as the V4 note above, `/var/db/rivoli/inkling-2-mini-fp8-f4-art --ctx 8192 --bench
> 8`, synthetic prompts, one run each, the engine's PREFILL line at 0.1 s resolution):
>
> | prompt tokens | prefill | per token |
> |---|---|---|
> | 232 | 7.5 s | 32.3 ms |
> | 914 | 31.5 s | 34.5 ms |
> | 3,669 | 140.3 s | 38.2 ms (26.2 tok/s) |
>
> Prefill runs at decode speed (the 8 decode steps after each prompt ran at 31.07 / 27.16 /
> 25.34 tok/s). The growth of about 6 ms a token by 3.7k is UNATTRIBUTED. The same arms' decode
> PROFILE buckets put it in ffn (26.2, 31.0, 33.7 ms) with attend flat (1.98 to 1.81 ms), but on
> this arm attention's device time lands in ffn at the router's blocking readback
> (`inkling-drafting.md` D1), so the buckets cannot split it. If it is per-row attention, which a
> chunk repeats k times, a 4-row chunk at 3.7k is DERIVED at 89.8 ms + 4 x (2.1 to 6) ms against
> 4 x 38.2 ms: 1.3-1.6x, depending on whose serial step is the base (B1's 89.8 ms step was against a
> 36.1 ms serial step at P1's contexts of at most 172 tokens, window 27; window 28's short-prompt
> step is 32.3 ms). If it amortizes, about 1.6x at every length. One run per length, no A-vs-A
> control; C1's measured chunk settles it. Prompts are `p256/p1024/p4096.txt` beside the payload,
> run with `--dump-ids`. Small: window 29, below.

### Wide prefill, Inkling: the larger lever (rank 2; added 2026-12-03, owner request)

Today a Mini token is about 15 ms of small-kernel chain plus about 21 ms of weights re-read for
that token alone (trunk 11.2 ms plus one row's experts 7.56 ms at 215 GB/s,
`inkling-drafting.md:450`; chain, the launch-bound lever below). Prefill pays both per token.
Running each layer over a wide chunk reads each weight once per chunk and replaces the chain with
GEMMs. Every figure below is DERIVED, except the Small baseline block (MEASURED, window 29;
CORRECTED 2026-12-03 from "none is measured").

- **Passes:** Mini loops layers 6-17 three times (`loop_config` core 6..18, `num_passes` 3), so a
  token makes 48 layer passes, not 24.
- **Compute:** per pass, the experts (8 x 3 x 2304 x 1152 x 2) are 127 MFLOP and the attention
  block is 54 MFLOP (q, k, v, o, `o_proj.gate_proj` and the rel-bias linear, 26.8 M parameters
  from the safetensors header). That is 181 MFLOP x 48 = **8.7 GFLOP a token**. The lm_head runs
  on the last position only. At an ASSUMED 15 TFLOPS achieved bf16 (vendor peak about 59, unsourced,
  equal to 40 CU x 2.9 GHz x 512), that is 0.58 ms a token.
- **Bytes per chunk** that touches every expert (top-8 of 128: about 32 rows an expert at 512
  rows). Rates are the 215 GB/s measured on Mini (`inkling2-port.md:457`). There are three routes:

| route | bytes a chunk | ms a token at 512 rows | ceiling against 32-38 ms |
|---|---|---|---|
| hipBLASLt, dequant f4 to bf16 every pass | 48 x (0.54 + 2 x 2.04) GB, about 222 GB | 2.0 + 0.58 compute = 2.6 | 12-15x |
| hipBLASLt, resident bf16 expert copy (+49 GB, a P6 pin decision) | 48 x 2.04 GB, about 98 GB | 0.9 + 0.58 = 1.5 | 21-25x |
| own f4 WMMA kernel, dequant in LDS | 48 x 0.54 GB, about 26 GB | 0.24 + 0.58 = 0.8 | 40-47x |

  The f4 expert file is 541.6 MB a layer (516.5 MiB). Trunk bytes are left out because they are
  small at this width. A ceiling is a bandwidth and compute bound, not a forecast: W0 measures
  what a route actually achieves. A 232-token prompt is a single chunk of 232 rows, which about
  doubles the bytes term a token.

> **W0 MEASURED 2026-12-03, windows 33 and 34.** Four arms (w0-a, w0-b in each), rc=0,
> witnesses empty, host load 3.2-3.7. Vendor hipBLAS bf16 GEMM with fp32 accumulate on its default
> backend; which library served it (rocBLAS or hipBLASLt, both Tensile) was not instrumented, so
> the route table's "hipBLASLt" rows read as "vendor bf16 GEMM". One GEMM an expert at an even
> top-8 split (m = rows x 8 / 128), plus one e2m1-to-bf16 dequant of all 128 experts each pass.
> A host fp32 check of one output passed (rel. err. 8.5e-4). Window 34's figures (binary
> `e37d6012…`; random GEMM weights, while the dequant still ran on zero scales):
>
> | item, per pass | 512 rows | 2048 rows |
> |---|---|---|
> | dequant, all 128 experts | 18.16 ms | same |
> | grouped experts, gate_up + down | 14.32-15.37 ms (4.2-4.6 TFLOPS) | 14.69-14.73 ms (17.7-17.8 TFLOPS) |
> | attention projections (gate assumed equal to o, not timed) | 0.65-0.76 ms | 2.94-3.90 ms |
> | **ms a token over 48 passes, dequant every pass** | **3.12-3.20** | 0.84-0.86 |
> | ms a token, resident bf16 copy | 1.41-1.50 | 0.41-0.44 |
>
> Window 33's arms ran on all-zero weights (the probe's scale buffer was zero) and gave
> 3.11-3.14 and 1.41-1.43 ms: within window 34's spread. The expert GEMMs take the same time at
> 512 and 2048 rows, which fits a bandwidth bound: 2.04 GB of bf16 weights a pass at 133-143 GB/s,
> about 65 percent of the 215 GB/s the table assumed (256 launches a pass were not timed apart).
> The derived 1.5 ms for the resident route matches only because that lower rate and the
> overlapped compute offset each other. The dequant is the largest cost at 512 rows. **Excluded:**
> the chunked attention kernel (new), router, norms, the short convolution, the lm_head, and
> uneven expert loads. The probe read 0.64 GB of codes and fp32 scales a pass; the real file's
> 0.54 GB uses smaller scales. Only windows 33 and 34 are cited: earlier W0 arms ran a defective
> probe.

**Kernel census (checked 2026-12-03):**

- The tree has no tiled GEMM. `gemm_bf16` is one wave per output element
  (`crates/kernels/src/kvcompress.rs:34`), and no WMMA appears in `crates/kernels/src`.
- hipBLASLt for gfx1151 ships bf16, f16, f32, f64 and int8 Tensile libraries and **no fp8**
  (listing of `/usr/lib64/hipblaslt/library/gfx1151`, 2026-12-03). RDNA3.5 has no fp8 WMMA.
  Taking it on is a runtime library dependency, which is the owner's call.
- Attention: Inkling attends through `sink_attend` (`crates/kernels/src/activation.rs:376`), one
  block per head and one query row per launch, so even verify launches it once per row
  (`verify_layer.rs:191`). `gqa_attend` has no sink and no rel bias. A chunked attention kernel
  with sink, rel bias and KV tiles shared across rows is **new**.
- Router, norms, the short convolution (window 4) and the attn-res bank are elementwise or a short
  window. Each needs an R=N form.

**Small** is streamed: its f4 experts are 311.9 GB, 16.9 MB a bounce slot. Layer-major cuts the
per-token fetch to a per-chunk one; this is the old tree's GLM 2.15x mechanism (old:
`docs/measurement/benchmarks.md`, "Layer-major prefill", streamed and byte-identical), which
applies here and not to resident Mini.

> **Small baseline MEASURED 2026-12-03, window 29** (conditions in Status).
> `/var/db/rivoli/inkling-2-small-fp8-f4-art --max-mem 100 --ctx 2048 --bench 8`, prompts
> `p256`/`p1024` (232 and 914 tokens), one engine PREFILL line each, 5770 experts pinned:
>
> | prompt tokens | prefill | per token | fills / hits |
> |---|---|---|---|
> | 232 (run A) | 30.8 s | 133 ms | 9,953 / 79,135 |
> | 232 (run B, control) | 30.3 s | 131 ms | 9,953 / 79,135 |
> | 914 | 115.1 s | 126 ms | 27,868 / 323,108 |
>
> Fills x slot give the fetch the serial prefill achieved: 168 GB in 30.8 s (5.5 GB/s) and 472 GB
> in 115.1 s (4.1 GB/s). The window had just written the 320 GB artifact to hot storage, so
> page-cache state was not controlled. Runs A and B, first and last, agree.
> `inkling2-port.md` records 2849 experts pinned at `--max-mem 100` in its own configuration; that
> difference is not reconciled, so the derivation below uses this arm's pin.

**DERIVED for Small.** CORRECTED 2026-12-03, from "29-74 ms a token at 512 rows, 7-18 at 2048"
and then "1.2-4.7x": both priced a chunk at an assumed NVMe rate. The window-29 review showed most
of that range was rate, not bytes. Counted in bytes at an equal stream rate:

- Serial prefill already hits 89-92 percent, and its fills grow about 26.3 a token between the two
  prompts. Interpolated, 512 serial tokens fill about 17,300 experts (293 GB), and 2048 fill about
  57,700 (976 GB).
- One layer-major chunk streams at most the 12,662 unpinned experts: 214 GB.
- So at equal rate the gain is **about 1.4x at 512 rows and about 4.6x at 2048** (the latter
  extrapolated: no prompt near 2048 tokens was measured).

A faster stream rate from larger sequential reads would add to this, but it is unmeasured. The
4.1-5.5 GB/s above are wall averages that include compute, not stream rates. Two more costs sit on
top. GEMM compute is about 2.3 ms a token: 24.5 GFLOP of experts (8 x 3 x 4608 x 2304 x 2 x 48)
plus attention ASSUMED at Mini's 54/127 ratio, at the assumed 15 TFLOPS. And W2a over the row
kernels keeps the per-row chain; window 29's decode ffn bucket of 64-69 ms bounds it from above,
because attention also drains there. So on Small the gain needs W2b.

**Numerics:** layer-major order over the existing row kernels can stay bit-identical, as it did
on GLM. A GEMM reorders the reduction and cannot. **P4:** if the chunk width followed free memory,
the GEMM's tile choice could follow it too, and the text would move with the memory knob.
Therefore the width is fixed, the GEMM algorithm is pinned, and W2b gates ids equal across two
widths.

**NPU: fails its energy gate at stock kernels (scope inkling; N0 below).** CORRECTED 2026-12-03,
from "not pursued for prefill; reopens if wide prefill measures compute bound": the owner ruled
that a lower power profile with the matrix units needed makes it worth doing. CORRECTED again
2026-12-03, from "a candidate route, on energy", after N0.

- On this box, XRT and `/dev/accel/accel0` are present (old: `docs/investigations/npu-offload.md`,
  whose `closed-negative` covered GLM's DSA indexer only). The open AIE toolchain IS installed
  system-wide: `dev-util/mlir-aie-1.3.4` (`aiecc`, `aie-opt` under the Python 3.14
  site-packages), `dev-util/llvm-aie` (`/usr/lib/llvm-aie`) and XRT 2.21 with `pyxrt`.
  CORRECTED 2026-12-03, from "No AIE compiler toolchain is installed (OBSERVED: no `aiecc.py`,
  `xchesscc`, `peano` or `/opt/xilinx`)": that check looked only at pip and `/opt/xilinx`.
- PUBLISHED, for XDNA2 on Strix Point, not this box: native int8, bf16 and block-FP16 matrix units,
  and a BF16-INT4 GEMM (arXiv 2511.16041). One paper reports an end-to-end LLM forward at 3.62
  TFLOP/s, at 2K tokens or more, with 5.3-7.2x the iGPU's energy efficiency (arXiv 2611.00487).
  There is no native fp4, so expanding Inkling's f4 experts in the AIE cores is a new kernel.
- DERIVED for Mini, with the 3.62 TFLOP/s ASSUMED to transfer (another chip, measured at 2K
  tokens or more, not 512 rows): 8.7 GFLOP is 2.4 ms a token of compute. Bytes add 50.8 MB a token
  at 512 rows divided by the NPU's DRAM read bandwidth B, which is **unknown**. At B = 50 GB/s
  (ASSUMED, illustrative) the total is 3.4 ms, a 9-11x ceiling against 32-38 ms. Matching the first
  GPU route (2.6 ms) would need B of at least 50.8 MB / 0.2 ms = 254 GB/s, above the 215 GB/s
  measured on Mini. CORRECTED 2026-12-03: both assumptions are now measured by N0 for the stock
  kernels, 2.7 TFLOPS bf16 and B of at least 37 GB/s, so this ceiling is superseded.
- Known risk: every route reads the same DRAM, and splitting a pass across GPU and NPU would add a
  handoff each pass. N0 therefore times the NPU alone.

> **N0 MEASURED 2026-12-03, window 34** (repeat in window 32; DRAM rate and 1152-wide shapes in
> window 30). Probes are mlir-aie v1.3.4's stock `whole_array` GEMM (8 columns, tiles 64x64x32),
> bf16, and int8 in with int16 out, each passing its sampled host check; and the stock `memcpy`
> (64 MB of int32). The shape 512x2304x2304 is the fused gate_up over 512 dense rows; the GPU
> comparator is the W0 binary's dense loop at that shape (`--sustain 12 dense`), not W0's grouped
> form. Every witness empty.
>
> Energy: amdgpu hwmon `power1_average`, label PPT, sampled every 0.1 s. That it covers the NPU
> rail is ASSUMED; it rose 6-15 W over idle during the NPU arms. `energy.py` in the scratch
> directory scores every arm one way: the median of the middle 60 percent of the arm's work span,
> minus each idle file's median, times the time a GEMM. Window 34's idles were 41.6-42.5 W, and
> ranges run over them.
>
> | arm, 512x2304x2304, window 34 | load | time a GEMM | rate | energy a GEMM over idle |
> |---|---|---|---|---|
> | NPU bf16, a / b | 2.8-2.9 | 2.03 / 2.00 ms | 2.68 / 2.71 TFLOPS | 25.8-27.6 / 27.5-29.2 mJ |
> | NPU int8, a / b | 2.9-3.1 | 1.18 / 1.18 ms | 4.60 / 4.59 TOPS | 9.9-10.9 / 6.9-7.9 mJ |
> | GPU hipBLAS bf16, a / b | 3.1-3.3 | 0.137 / 0.137 ms | 39.7 / 39.7 TFLOPS | 16.0-16.1 / 15.9-16.0 mJ |
>
> Window 32's NPU arms repeat the timing within 1 percent; their energy (bf16 22.8-38.1, int8
> 6.2-11.6 mJ) is noisier: its bf16 pair differed by 5.5 W of arm power on identical work. Window 33's GPU energy is
> not cited: zero weights. The 1152-wide shapes ran at 2.31 TFLOPS bf16 and 4.11 TOPS int8 in
> window 30, at load 5-6 with a host check on every iteration, about 10 percent slow on its own
> 2304 control. The memcpy took 1.77-1.82 ms for 64 MiB each way: **B is at least about 37 GB/s**.
>
> **Verdict (scope inkling, the stock example harness):** the NPU's bf16 GEMM costs 1.6-1.8x the
> GPU's energy a GEMM and runs about 15x slower, so N0 FAILS its gate. Not separated: the NPU
> harness syncs the host on every iteration while the GPU loop syncs every 100, and the NPU
> re-reads its operands from DRAM while the GPU's 15 MB working set fits its cache (32 MB,
> ASSUMED from the vendor figure). To flip the verdict, these would have to account for about
> 11-15 mJ a GEMM (the gap plus the 1.7 mJ bf16 A-vs-A spread). int8 is 5.0-9.2 mJ below the
> GPU's bf16, more than its 3.0 mJ A-vs-A spread, but it is different arithmetic: reported, not
> scored. That spread is partly order: the PPT reading lags about 3 s, and int8 arm a, 6 s long,
> followed a bf16 arm. Not measured: the GPU's int8 GEMM, and the INT4-weight NPU GEMM (v1.3.4 has no example).
> **Reopens if** a non-stock NPU kernel at Mini's shapes passes the plan's energy gate, or an
> int8 route passes W1's dNLL band and beats a GPU int8 comparator. Window 31's NPU arms were
> discarded: the host check ran inside the sampled span.

### GLM-5.2: does not pay

Fetch-bound ratio `u(k)/8`: **1.63 / 2.18 / 2.68 serial steps at k = 2 / 3 / 4**. One MTP layer
makes k=2 the shape (the range kernel takes 2 rows). Ceiling 2/1.63 = **1.23x** at perfect
acceptance, before the head's step and rejected rows' misses; at a = 1.6-1.8 (borrowed from
Mini's lookup replay, 1.57-1.80 committed a round, ASSUMED to transfer) it is 0.98-1.10x. GLM does not
reproduce itself under greedy decoding (`glm-nondeterminism.md`), so the identity gate cannot
separate a broken verify from baseline noise: only a distributional gate remains. Revisit only
if that defect closes and measured MTP acceptance exceeds 1.8.

### DeepSeek-V4-Flash-0731: first-party drafter, regime unresolved (not now)

CORRECTED 2026-12-03: the heading said "fetch bound"; see Regime.

- **For.** DeepSeek's own DSpark code ships in the checkpoint repo, the only draft head here whose
  reference needs no ruling. The frozen Rust V4 oracle (`crates/oracles/src/v4oracle`) already
  names `sparse_attn` and `act_quant`, the kernel.py ops `DSparkAttention` calls; whether its
  forms cover DSpark's exact calls is not checked.
- **Regime, UNRESOLVED.** CORRECTED 2026-12-03: this said "155 ms a token of which HIP is 9 ms: a
  fetch". `loom-hrx.md`'s 9 ms is runtime-attributable time, not device time, so it does not show
  a fetch-bound token. V4's fetch-wait bucket is structurally 0.000 (`telemetry.rs:202`: expert
  waits are device-side and drain inside ffn), so window 28's profile (wall 133.6 ms = attend 28.0
  + ffn 97.5 + head 8.1, 11.8 percent of expert reads missed) cannot settle the question either.
  CORRECTED 2026-12-08: the bucket is no longer structural. The MoE's JOIN 2 now awaits the
  compute stream, then the miss stream, and stamps the second wait as fetch-wait. V4.1 with DSpark
  on the code prompt (64 tokens, 2005 misses, two witnessed arms) reads wall 129.7-130.9 ms =
  attend 15.9 + ffn 50.3-50.6 + fetch-wait 35.6-37.3 + head 4.8: about 28 percent of the token is
  exposed fetch.
- **Against, derived.** `forward_head` returns `block_size + 1` ids with `[0]` the anchor, so
  block 5 is **5 drafts and a 6-row verify**. The union prices routed-expert bytes whether they come
  from NVMe or DRAM; what it misses is the trunk, which a verify reads once: with a trunk share t
  of the token, a step costs about t + (1 - t) x u(k)/6, so the figures below are the t = 0
  bound. At t = 0: u(6)/6 = 3.53 sets (measured, window 28), plus the drafter (three stages, each
  the union of 5 rows' picks, 3 x 18.6 expert reads against a serial token's 258: about 0.22,
  ASSUMED) = **3.75 serial steps, break-even about 3.75 of at most 6 committed.** Ceiling
  6/3.75 = 1.60x; a = 3 gives 0.80x. (CORRECTED 2026-12-03 from 3.60 / 3.8 / 1.58x / 0.79x, which
  used GLM's union as a stand-in.) The README recipe says `num_speculative_tokens` 7 against config block 5:
  reconcile before any estimate relies on k.
- **Kernel.** V4's FP4 range is R=1; Mini's f4 range is R<=4 but a different kernel (V4 has
  `swiglu_limit` 10 and other dims): reuse is a port.
- **Flips if** the trunk share t is large. Settle by stamping V4's expert-stream wait apart from
  ffn (the split `telemetry.rs:202` defers), then repeat the sweep below with at least 2 runs an
  arm.

> **`--max-mem` sweep MEASURED 2026-12-03, window 29** (conditions in Status). `v4-f4-full --attn
> dsa --ctx 2048 --bench 64`, 9 prompt tokens, one run an arm except the 100 control:
>
> | `--max-mem` | ms a token | misses / reads |
> |---|---|---|
> | 100 (run A) | 148.1 | 2,750 / 16,254 |
> | 100 (run B, control) | 143.2 | 2,750 / 16,254 |
> | 70 | 139.7 | 2,750 / 16,254 |
> | 40 | 144.3 | 3,226 / 16,254 |
>
> **INCONCLUSIVE.** The misses at 70 equal those at 100, so the 70 arm did the same streaming work
> as a third run of 100. The three same-work walls are 148.1, 143.2 and 139.7 ms, a spread of
> 8.4 ms that also falls in run order (the first arm ran right after the 320 GB promote). At 40,
> 476 more misses (7.4 a token x a 13.4 MB slot) would cost 6.7-8.0 ms a token if read from NVMe
> at the old tree's expert-shape rate (old: `docs/investigations/glimmer-port.md`, itself
> unsourced there). That is less than the spread, and a page-cache hit would cost less still, so
> the sweep cannot tell hidden, cheap and noise apart. What dominates V4's token is not separated:
> its constant 43 misses a token, DRAM expert reads, or compute. Window 28's 11.8 percent miss
> share at 128 tokens and this 16.9 percent at 64 are consistent with partly compulsory misses.
> Window 29's Small decode (185-198 ms, 8 tokens, `--max-mem 100`) is a different configuration
> from the census's 219 ms.

### Inkling 2 Small, Qwen3.8-Flash-Next, Kimi-K3

- **Small** rides on Mini: union 2.80 sets at k=4 (4.59 at k=8), bytes break-even 2.28-3.17 with
  the vendor drafter (`inkling-drafting.md`), draft weights absent (3.3 GB bf16 derived). If a
  Mini drafter measures above 2.3 accepted, Small is a second arm of the same code; else stop.
- **Qwen** after S6-S8: no arm, draft layer excluded, 36 of 48 layers recurrent (verify needs a
  multi-token or per-row-sequential step and rollback of the recurrent state), streamed at fp8
  (top-10 of 512, union unmeasured). halogen's 1.6-2.4x is on an all-resident 4.16-bpw
  checkpoint, not rivoli's P1 configuration.
- **Kimi-K3**: no draft head; prompt lookup alone needs the MXFP4 range at R>1 and a multi-token
  KDA recurrence on a streamed 1.3 TiB model. Nothing to plan.

## Ranking

Ranked by evidence in hand against cost to the next measurement, not by payoff size: Glimmer's
anchor and drafter exist, while wide prefill needs new kernels before its first number.

| rank | candidate | derived payoff | acceptance risk | verdict |
|---|---|---|---|---|
| 1 | Muse Glimmer DFlash | 1.8-2.7x at a = 3-4 | yes: the missing number | plan below |
| 2 | Wide layer-major prefill, Inkling | Mini ceiling 12-47x by GPU route; W0 MEASURED 10-12x at 512 rows with dequant, attention, router, norms and lm_head excluded; NPU fails its energy gate at stock kernels (CORRECTED 2026-12-03 from "about 9-11x at an assumed bandwidth, judged on energy"); Small about 1.4x at 512 rows, 4.6x at 2048 by bytes (CORRECTED 2026-12-03 from 1.2-4.7x) | none | plan below; owner's chosen focus |
| 2b | 4-row chunked prefill, Inkling | Mini about 1.6x short prompts, 1.3-1.6x at 3.7k | none | superseded by 2 unless needed as a scaffold |
| 3 | Inkling Mini drafter | lookup 1.01-1.10x today; vendor drafter unmeasured | yes | in flight, `inkling-drafting.md` |
| 4 | DeepSeek-V4 DSpark | at most 1.60x at t = 0; regime unresolved | yes | not now; next, split the expert-stream wait out of ffn (CORRECTED 2026-12-03 from "`--max-mem` sweep first"; the sweep ran in window 29) |
| 5 | GLM-5.2 MTP | at most 1.23x; nondeterministic | yes | no |
| 6 | Inkling Small | rides on Mini | yes | wait |
| 7 | Qwen3.8-Flash-Next | unknown | yes | after S6-S8 |
| 8 | Kimi-K3 | none | n/a | no |

## Plan: Muse Glimmer DFlash (M17d, M17e)

Each stage names what ends it; a fail is a recorded result and the plan stops or reshapes.

**G1 — acceptance before any verify kernel.** Export the five tap hiddens from a serial Glimmer
decode (a small engine change on the serial path, bf16 as decided), run the drafter on them in
the CPU fp32 oracle at real width (slow, one-off, no new device code), and score proposals
against the serial continuation: greedy acceptance is the longest common prefix with the serial
ids. Print the accepted-length histogram with its count at the fp8 and bf16 targets, on a code
and a prose set. **Fails if** the mean accepted length is below about 1.7; the plan stops
there. This runs first because it prices the one unknown for the least work. One GPU window
for the capture.

**G0 — per-row chain census (before kernels).** `ktime`-shim a fp8 serial decode: launches a
token, per-kernel net time, share outside kernels. **Fails if** the chain exceeds about 22 ms
per extra row: then a k=8 round costs over 2 serial steps (1 + 0.18 + 7 x 22/189) and the
economics must be re-derived.

**G2 — k-row target forward.** bf16 target first at k <= 4 on existing kernels (byte identity by
the probe's FNV fold, rollback gate with forced rejections at every position class); then fp8
split-K R=3..16 with bit-identity rows and device plants. **Fails if** a k-row step costs more
than G0 bounds.

**G3 — loop and economics gate.** Draft, verify, accept, roll back. Gate: ids identical to
serial on a fixed set (copy-heavy, prose, tool-call) with accepted and scored counts printed;
release tok/s A/B interleaved and witnessed, fp8 and bf16. `--mtp` turns legal in the commit
that passes it; `MTP_DEFERRED` is rewritten for what is true.

## Plan: prefill (Inkling)

**C0** DONE for Mini (window 28) and for Small (window 29, 126-133 ms a token). CORRECTED
2026-12-03, from "Small owes a hot copy (the owner's call)": the owner chose to promote Small
inside window 29. **C1** (4-row
chunks through the verify forward) is optional scaffolding and not on the path to W.

- **W0, probe first.** Build outside the lock; one witnessed arm under flock with `run_arm`; the
  probe lives in scratch. It times hipBLASLt bf16 GEMM at Mini's real shapes (per expert
  2304x1152 and 1152x2304 at 16-256 rows; attention 2304x3072 at 512-2048 rows) and an f4-to-bf16
  dequant pass. **Fails if** GEMM plus dequant, summed over 48 passes at 512 rows, is over 20 ms
  a token: that is C1's derived cost (32.3 / 1.6), and above it wide prefill cannot beat the cheap
  path even before attention. The result informs the owner's dependency call. **DONE 2026-12-03,
  PASS** (W0 block above). CORRECTED 2026-12-03, from "times hipBLASLt": it ran through hipBLAS,
  backend not instrumented.
- **W1, oracle first.** On the CPU fp32 reference, measure the gap between a GEMM-order and a
  serial-order reduction for every position's logits, on at least 2 weight draws, before any
  kernel exists. That gives the dNLL band. Capture the serial prefill's per-position logits and
  the continuation ids on a fixed prompt set (copy-heavy, prose, tool-call; 0.2k, 1k and 4k
  tokens). Gate mode runs the lm_head on every row, so the dNLL is scored over all positions.
- **W2a, layer-major over the existing row kernels.** Gate: bit-identical to serial (FNV fold,
  examined counts). This proves the reordering before any numerics change.
- **W2b, GEMM, chunked attention, batched router.** Mini resident. Gate: dNLL inside W1's band,
  plus ids equal across two chunk widths.
- **W3, Small.** Fix the chunk width; it trades the activation buffer (rows x 4608 x 4 bytes)
  against NVMe reads. In the same window, run a paired serial baseline at the same prompt length,
  at least 2 runs an arm. **Fails if** the chunked prefill is not below serial by more than the
  larger of the two arms' run-to-run spreads.
- **N0, NPU probe. DONE 2026-12-03, FAIL at stock kernels** (N0 block above). Nothing went into
  the tree. CORRECTED 2026-12-03, from "install mlir-aie/IRON with llvm-aie into a scratch venv;
  build bf16, INT4-weight and DRAM-bandwidth probes": the toolchain was already installed, and
  the INT4-weight probe was not built (v1.3.4 has no example for it).
  - **Energy measurement.** amdgpu `power1_average` (PPT), each idle median subtracted, an A-vs-A
    pair per device in one window, host load logged per arm. CORRECTED 2026-12-03, from "score
    with `intel-rapl:0` energy deltas, `power1_average` as a cross-check": `energy_uj` is
    root-only here and perf's `power/energy-pkg` is not offered to the user.
  - **Fails if** the NPU's joules per GEMM at 512 rows are not below the GPU comparator's by more
    than the larger A-vs-A spread. Speed is reported, not gated: W0's 20 ms bar would fail the NPU
    only if B were under 2.9 GB/s, so it is not applied to N0.
- **Probes check their own inputs (rule for the next probe).** Added 2026-12-03: three defects in
  the W0 probe (an unallocated input, an undersized one, all-zero weights) cost windows 30-33. A
  new probe asserts, before timing, that its weights and scales are nonzero and in range and that
  every buffer covers its largest use. The W0 probe does not: its scales are still zero, so its
  grouped `--sustain` mode (unused so far) still runs on zero weights.

## The cross-model lever: the launch-bound chain

About 15 ms of a 36 ms Mini token is small-kernel work bytes do not explain (7.3 ms net kernel
time: attends 4.44, small projections 1.21, norms 0.95, rel logits 0.66; plus about 8 ms of gaps,
bank copies and readbacks, an unpaired estimate). Fusing it speeds every Mini token, verify rows
included, but shrinks the serial denominator too, so it does not by itself improve the verify
ratio. Share by model, on `loom-hrx.md`'s one basis (runtime-attributable time, which excludes
small-kernel compute): Mini 8.6 of 36 ms (24 percent), Small 15 of 219 (7), V4 9 of 155 (6); GLM,
Qwen, K3 and Glimmer were not censused (G0 measures Glimmer). Small's and V4's real chains are
larger than those bounds, so the claim is only that the chain is a **resident-model lever**:
largest on Mini today, and on any model whose experts become resident; on a fetch-bound token
fusing launches does not move the wall.

## What would make this wrong

- Glimmer's accepted length on rivoli numerics is under break-even (G1 measures it first).
- Glimmer's extra-row cost is dominated by something unmodelled (G0).
- Misses do not scale with the union on streamed models: a streamed verify measured on device
  overturns the "does not pay" rows if misses amortize better than `u(k)/top_k`.
- A large trunk share on V4 (its regime is unresolved; see its verdict).
- (CLOSED 2026-12-03, window 28: "a V4 union far below 0.6 of k moves V4 up" was measured; it is
  0.589 at k=6.)
