---
status: live
scope: engine
verdict: Census of which other models can use the multi-row verify machinery built for Inkling Mini (2026-12-03; every payoff is DERIVED; the only device data is coordinator window 28's Mini prefill baseline and V4 routing trace). FIRST, Muse Glimmer: dense, so one verify pass reads every weight once for any row count and no expert union exists; its vendor drafter (DFlash, 5 layers, block 16) is converted and its first-party reference already anchors on CPU; derived 1.8-2.0x at 3 tokens accepted a round and 2.4-2.7x at 4, break-even about 1.7, acceptance on rivoli numerics unmeasured; the existing fp8 gemv stops at 2 rows for any projection 4096 or wider, so Glimmer fp8 needs new split-K row kernels and no device drafter forward exists yet. SECOND, chunked prefill on Inkling (a serial single-row loop today): 4 rows cost 2.48 serial steps on Mini, so about 1.6x prefill with no draft and no acceptance risk for short prompts and 1.3-1.6x at 3.7k (Mini prefill MEASURED in window 28 at 32.3 to 38.2 ms a token from 232 to 3,669 prompt tokens; the growth is unattributed); Small is capped at 2 rows until the same kernels exist. The streamed models do not pay on the derived fetch-bound model: GLM-5.2 reads 2.68 one-row expert sets for 4 rows (computed from its trace), ceiling 1.23x at k=2 and nondeterministic so the greedy-identity gate is inexpressible; DeepSeek-V4 ships first-party DSpark code but, if its token is dominated by routed-expert reads, needs about 3.75 of at most 6 tokens a round (its routing union MEASURED in window 28, 3.53 one-row sets at k=6; whether the token is fetch bound is UNRESOLVED, its profile shows zero fetch-wait at 100 GiB); Kimi-K3 has no draft head; Qwen3.8-Flash-Next has no arm; Inkling Small rides on Mini. The launch-bound chain is a resident-model lever.
---

# Which models can use multi-row verify, and how much

**Status (2026-12-03): census, ranking and plan. Nothing built.** Every payoff is derived from a
header, a config, a committed doc, or a computation named below. Numbers computed from data: the
GLM expert union, and (CORRECTED 2026-12-03, from "no device touched") two measurements from
coordinator window 28: the Mini prefill baseline and the V4 routing union, each in a dated note
below. The "does not pay" rows are derived verdicts, each with what would overturn it.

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

### Chunked prefill, Inkling (rank 2; needs no drafter)

`prefill_and_sample` is a loop of single-row steps, so Mini prefills at about its decode rate
(28 tok/s; a 4,000-token prompt is about 2.4 minutes). The k-row verify is a k-row prefill chunk
from a cached state. On Mini at the measured B1 cost, **4 rows take 2.48 serial steps: about 1.6x
prefill with no draft, no acceptance and no rollback** (short prompts; 1.3-1.6x at 3.7k, below), a loop over code that exists. Small's
fp8 projections are 4608 wide, so its chunk is capped at 2 rows until the split-K R>=3 kernels
exist (the gain at k=2 is not derived: Small's k=2 union is not in the tree); its k=4 gain
would be about 1.4x from the 2.80-set union. Real prefill wants 16-64 rows and compute-bound
kernels, a separate kernel decision. Glimmer has the same single-row prefill ("every launch stays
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
> run with `--dump-ids`. Small was not measured (not in hot storage).

### GLM-5.2: does not pay

Fetch-bound ratio `u(k)/8`: **1.63 / 2.18 / 2.68 serial steps at k = 2 / 3 / 4**. One MTP layer
makes k=2 the shape (the range kernel takes 2 rows). Ceiling 2/1.63 = **1.23x** at perfect
acceptance, before the head's step and rejected rows' misses; at a = 1.6-1.8 (borrowed from
Mini's lookup replay, 1.57-1.80 committed a round, ASSUMED to transfer) it is 0.98-1.10x. GLM does not
reproduce itself under greedy decoding (`glm-nondeterminism.md`), so the identity gate cannot
separate a broken verify from baseline noise: only a distributional gate remains. Revisit only
if that defect closes and measured MTP acceptance exceeds 1.8.

### DeepSeek-V4-Flash-0731: first-party drafter, fetch bound (not now)

- **For.** DeepSeek's own DSpark code ships in the checkpoint repo, the only draft head here whose
  reference needs no ruling. The frozen Rust V4 oracle (`crates/oracles/src/v4oracle`) already
  names `sparse_attn` and `act_quant`, the kernel.py ops `DSparkAttention` calls; whether its
  forms cover DSpark's exact calls is not checked.
- **Regime, UNRESOLVED.** CORRECTED 2026-12-03: this said "155 ms a token of which HIP is 9 ms: a
  fetch". `loom-hrx.md`'s 9 ms is runtime-attributable time, not device time, so it does not show
  a fetch-bound token, and window 28's own profile reads wall 133.6 ms = attend 28.0 + ffn 97.5 +
  fetch-wait 0.000 + head 8.1 at `--max-mem 100` (11.8 percent of expert reads missed).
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
- **Flips if** the trunk share t is large. Settle with a witnessed V4 `--max-mem` sweep reading
  the profile buckets and whether the ffn bucket contains stream waits.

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

| rank | candidate | derived payoff | acceptance risk | verdict |
|---|---|---|---|---|
| 1 | Muse Glimmer DFlash | 1.8-2.7x at a = 3-4 | yes: the missing number | plan below |
| 2 | Chunked prefill, Inkling | Mini about 1.6x short prompts, 1.3-1.6x at 3.7k; Small capped at 2 rows | none | plan below, cheapest |
| 3 | Inkling Mini drafter | lookup 1.01-1.10x today; vendor drafter unmeasured | yes | in flight, `inkling-drafting.md` |
| 4 | DeepSeek-V4 DSpark | at most 1.60x at t = 0; regime unresolved | yes | not now; `--max-mem` sweep first |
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

## Plan: chunked prefill

**C0** DONE for Mini (window 28, above); Small owes a hot copy (the owner's call). **C1** feed 4-row chunks (2 on Small) through the existing
verify forward, tail as 1-3 rows; gate as above. **Fails if** a measured 4-row chunk is not
below 3 serial steps (then it is within noise of the loop).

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
