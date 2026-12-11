---
status: closed-negative
scope: v4
verdict: Two ways to hide more NVMe wait behind compute, both measured on DeepSeek V4.1-Flash (v41-f4-full, 468 GB on 124 GB RAM, --max-mem 108 --ctx 2048 --no-secondary-gpu, 128 tokens, clean KFD witness, 2026-12-11) and both closed for that arm. (1) Running streamed experts in ARRIVAL order instead of the fixed descriptor order saves at most 32.6 ms of a 17.3 s decode (0.19%): the miss stream spends 6347 ms (37%) waiting on its own expert's NVMe read and only 213 ms blocked while another expert's data had landed, which reordering can only fill with ~90 us kernels. (2) Deeper prefetch from a predicted routing: the --route-probe instrument (pred-probe feature) scored 5080 layer records, its own-input check matching the engine's top-6 on all of them. A pre-attention router catches 72% of misses at top-6 but has ~0.54 ms of lead against a ~2.5-3 ms read; a one-layer-ahead prediction has the lead but catches 54% of misses while wasting 0.70 reads per layer for 0.38 useful, about doubling drive traffic. The levers left are fewer bytes per expert read or a faster drive path, not ordering or prediction.
---

# Streamed-expert order and deeper prefetch on V4.1

Two questions about the streaming path, asked in order on 2026-12-11, each answered with a
witnessed arm on rh-anine (gfx1151, flocked, `tests/gpu-witness.sh`'s `run_arm`, llama-swap
paused through its registered `POST /api/models/pause` and resumed after —
`docs/reference/llama-swap.md`). Release builds of `5548ccf` and of the `--route-probe`
change. Traces, records and scripts were kept in `/var/cache/rivoli/scratch/hol/` (scratch:
not citable after it is cleaned; the numbers below are the record).

## 1. Does in-order consumption of streamed experts cost time?

**The mechanism.** The reaper publishes one ticket per expert read as it completes
(`crates/engine/src/fetch/asyncfetch.rs`, the reap loop). The miss stream carries one
device-side wait and one launch per streamed expert, enqueued in descriptor order before
any read lands (`launch_ranges` in `crates/engine/src/moe_shared.rs`; `launch_misses` in
`crates/engine/src/glm/mlp.rs`). The stream is in order, so an expert whose read lands
early still waits behind an earlier descriptor whose read has not. Reordering would be
bit-exact — the experts accumulate with integer atomics (`crates/kernels/src/moe.rs`) — so
the only question was whether it pays.

**The method.** `rocprofv3 --kernel-trace --memory-copy-trace --group-by-queue`. Streams are
identified by role: the fetch stream carries the `streamOpsWrite` signals (one per landed
expert), the miss stream the `streamOpsWait`s each followed by that expert's kernels.
Layers split where the miss stream idles past a gap (100, 300 and 1000 us give identical
results); on an Inkling trace the split matched the `moe_acc_drain_to` boundaries exactly.
Head-of-line time needs no read-to-expert mapping: if the wait for consumption slot `i`
passes after the `(i+1)`-th arrival of its layer, some expert's data was ready while the
stream sat blocked, and the overlap is counted (it includes the wait's poll latency, so it
is a ceiling). The arrival-order alternative is simulated per layer with the measured
kernel durations.

```
arm A  plain bench      7.54 tok/s  128 tok  26899 hits / 3581 misses  witness: CLEAN (GTT 31 MiB pre-arm, load 3.57→3.64)
arm B  rocprofv3 trace  7.42 tok/s  128 tok  26899 hits / 3581 misses  witness: CLEAN (GTT 31 MiB pre-arm, load 3.64→4.71)
```

Decode only: 2502 layers with at least one streamed expert, at most 6 per layer.

| quantity | ms | of the 17.3 s decode |
|---|---|---|
| miss stream busy | 6668 | 39% |
| waiting on its own expert's read | 6347 | 37% |
| blocked while another expert's data had landed | 213 | 1.2% |
| arrival-order simulated saving | 32.6 | 0.19% |

Reordering can only fill a blocked window with work that is ready, and a streamed expert's
kernels take ~90 us ((6668 − 6347) / 3581); the layer still ends on its last read. An
Inkling-2-Mini arm (`--max-mem 8`, which fits in RAM unforced) gave the same shape and less
of it: 0.57 ms blocked, 4.4 ms saving in 3.8 s. **Not pursued.**

## 2. Can a predicted routing prefetch earlier?

**Prior art and its scope.** `old:docs/investigations/cross-layer-prefetch.md` closed this
for GLM: recall was good (82.7% pre-attention) and the drive had idle time, but the idle
window per layer (1.13 ms) was shorter than one read (~2 ms), and unused prefetches cost
more drive time than the hits saved. It named the lever that would change the answer:
smaller experts or more compute per layer. V4.1 has the latter — ~3.4 ms of decode per
layer against an expert of 17.9 MiB (6.72 GiB per layer file / 384) — so recall was asked
again on this arm.

**The instrument.** `--route-probe PATH` (feature `pred-probe`, V4.1 only,
`crates/engine/src/v41/route_probe.rs`). For each decode layer it runs the target layer's
own `ffn_norm` and gate, with the kernels the router uses, over a candidate input, ranks
with the real `route_into` widened to 16, and snapshots residency:

- `pre` — at the layer's attention sublayer, the FFN's `pre_mix` over the pre-attention
  stream;
- `next1` / `next2` — at the FFN of one / two layers earlier, that FFN's real input;
- `own` — the layer's real FFN input. It must reproduce the engine's selection on every
  record; the scoring refuses a file where it does not. **It matched on all 5080 records.**

The decode's buffers are untouched: the probed run's text was byte-identical to arm A's.
Its tok/s (6.59) is perturbed by the read-backs and is not a measurement.

```
arm RP  --route-probe  6.59 tok/s (perturbed)  128 tok  26899 hits / 3581 misses  witness: CLEAN (GTT 31 MiB pre-arm, load 2.89→3.95)
```

"Misses caught" is recall on the experts that actually missed. Reads count predicted
experts not resident when predicted: useful if selected, wasted if not. Actual misses: 0.70
per layer (28 reads of 18 MiB per token).

| prediction | lead time | k | misses caught | wasted reads/layer | useful reads/layer |
|---|---|---|---|---|---|
| `pre` | ≈ attention, 0.54 ms (21.8 ms/token profiled ÷ 40) | 6 | 72.4% | 0.565 | 0.510 |
| | | 8 | 80.8% | 1.170 | 0.569 |
| | | 16 | 89.8% | 4.748 | 0.633 |
| `next1` | ≈ one layer, ~3.3 ms | 6 | 53.8% | 0.696 | 0.375 |
| | | 8 | 63.5% | 1.272 | 0.442 |
| | | 16 | 79.0% | 4.720 | 0.551 |
| `next2` | ≈ two layers | 6 | 46.3% | 0.839 | 0.319 |
| | | 16 | 70.1% | 4.938 | 0.483 |

**Why it closes.** The prediction accurate enough to pay arrives too late, and the one
early enough to cover a read is not accurate enough:

- `pre`'s 0.54 ms covers about a fifth of one 18 MiB read (~2.5–3 ms at an ASSUMED
  6–7 GB/s; the drive rate was not measured here).
- `next1` at k = 6 recovers at most 54% of the 43.5 ms/token profiled fetch-wait while
  adding ~28 wasted reads per token, about doubling drive traffic. At that assumed rate the
  current 28 reads already occupy ~80 ms of each ~134 ms token, so the doubled traffic would
  make the drive the bound. Wasted reads also evict pool slots, which these numbers do not
  charge.
- Widening k raises recall but grows waste faster than useful reads at every row.

The old GLM verdict's structure holds on V4.1 with the blockers redistributed: timing kills
the accurate predictor, waste kills the early one. **Not pursued.** What would reopen it: a
predictor with `next1`'s lead and `pre`'s precision, or an expert small enough that `pre`'s
lead covers its read — the P5 direction (fewer bytes per expert read), not prefetch.

## Reproducing

Build `-p rivoli --bin rivoli --release --features pred-probe`, then under the lock and
witness:

```
rivoli /var/db/rivoli/v41-f4-full --bench 128 --max-mem 108 --ctx 2048 --no-secondary-gpu \
  --prompt "Write a detailed, step-by-step explanation of how a B-tree insert works, including node splits, with a worked example." \
  --route-probe route-probe.jsonl
```

One JSON object per (decode step, layer): `act` (the engine's selection), `miss` (per `act`
entry, not resident just before the MoE ran), and for each candidate its ranked 16 and their
residency when predicted (`pre`/`pre_res`, `next1`, `next2`, `own`). The default prompt hits
EOS after 5 tokens on this model, which is why the long-form prompt is part of the command.
