---
status: live
scope: v4
verdict: OPEN 2026-12-22, main cause found, fixed and measured green at budget 84. RoutedPool::relocate's null-stream device-to-device hipMemcpy had not finished when it returned, so the next tenant of the vacated slot could overwrite the source first. Window 13: 171/171 bad expert transitions were the first use after an arena slot move, 0 same-slot. Window 14: the device test clobbers 16/16 copies unjoined and 0/16 joined; plain 1b4f380 at budget 84 is red on the default source (id 365) and on --scales-in-ram (id 85); the fixed c43be94 is green 3/3 (15 arms, one id stream), and costs 0.6 percent on the default source (three pairs, 0.2 to 1.5). dtod_ordering.rs tests the copy-and-join mechanism, not that admit_misses makes the join; the 512-token gate covers that. Still OPEN: the fix is not run at budget 108 (window 12's two default-source events), the B prefill event at pos 0 layer 2, and one window 13 event (layer 10 expert 186) whose wrong bytes do not match the vacated address's tenant.
---

# V4.1 greedy determinism

P4 says the greedy ids are a function of the prompt alone. `tests/determinism-v41.sh` runs five
512-token arms and demands every arm's ids equal a1's: a1 and a2 (the default source, `raw:`), b1
and b2 (`--scales-in-ram`), and lo (a1 at a smaller `--max-mem`). On 2026-12-21 (9d28fb1) the
default source differed from itself at 388 and B from the default source at 294, 230 and 158.

## 1. The cause found in window 13: an unjoined relocation copy (2026-12-22)

Evidence: `/var/cache/rivoli/scratch/v41-determinism/w13/coordinator.log` (1b4f380 corruption-probe
build, `DET_DIVLOG=ex`, witnesses empty), with `tenant.py` beside it. Measured:

- **budget 96 (try2):** b1 had 29 keys whose slot hash changed between uses; 29/29 were the first
  use after the slot MOVED, 0 of 85,602 same-slot uses changed.
- **budget 84 (main):** two runs (`2-ex`, scratch `determinism-v41.fqZX7E`; `3-xa`,
  `determinism-v41.izWgqZ`). In both, a2 and lo identical to a1, and b1 and b2 differ from a1 at
  id 85: four red B arms. Bad moved hits in `2-ex`: b1 42/613, b2 100/1445; the A arms 0/4910.
  29 + 42 + 100 = 171.
- In 24 checked events the regions and gaps equalled disk and the use, refold and CPU fold agreed;
  only the scale head `[0, 1105920)` was wrong, and the first 16 wrong bytes equal the head of the
  expert that landed at the address the moved expert VACATED. On its own that is weak: `tenant.py`
  picks the candidate at the vacated address (so the constant index sum, 4802 in try2 and 4116 in
  main, holds by construction), and scale bytes are low-entropy.
- **Re-check, 2026-12-22, CPU only** (`w13/rerun/tenant-b1.out`, `tenant-b2.out`, `tenant.py` over
  `fqZX7E`'s `b1.div.ex` and `b2.div.ex`, total 4117). It also lists EVERY expert that landed
  between the moved expert's good and bad use (43 to 2133 of them) whose head matches the wrong
  bytes. In 15 of 16 events exactly one matched, and it was the one at the vacated address. In
  the 16th (b2, layer 10 expert 186) two matched and neither was the first lander at the vacated
  address; that event is unexplained.

**Reading, inferred from the symptom.** `relocate` copied a slot with `memcpy_dtod` (`hipMemcpy`,
device to device, null stream) and returned. If the copy is still queued at that point, the new
tenant of the vacated slot is admitted next and `resolve` submits its reads: on B, a rANS decode
of the head from RAM on the `hipStreamNonBlocking` fetch stream, which starts at once and is not
ordered against the null stream. It overwrites the source before the copy reads it.
`crates/engine/tests/dtod_ordering.rs` tests this directly, and window 14 confirmed it (§6).

**This contradicts a claim made in four places in this tree:** `memcpy_dtod`'s doc said it
BLOCKS, `relocate`'s doc said "Synchronous", `ahead.rs` said "a synchronous device copy", and
`glm-nondeterminism.md` built its "arena relocation cannot do it" argument on the same
assumption. Each is corrected in place, dated. The agent's own code reading before window 13 said
the same, citing HIP's documentation of `hipMemcpy`; the symptom outranks the citation.

## 2. The fix (2026-12-22)

`relocate` enqueues its copy with `memcpy_dtod_async` on the null stream, and
`RoutedPool::admit_misses` calls `device_sync` (`hipDeviceSynchronize`) once, after the batch's
last relocation, when the batch relocated at all, also when a later admission errors.
`hipDeviceSynchronize` waits for every stream on the device, the null stream included, so it
retires the copies. `memcpy_dtod` is deleted: with its caller joining, it was `memcpy_dtod_async`
on the null stream under a second name, and its one documented difference was the false claim.

- **Enough once per batch, not per relocation.** Every writer of a vacated slot (the fetch
  stream's bounce copy and head decode, the `--copy-via-cpu` host store) and every reader of a
  new slot (the layer's kernels, prefill's `reslot` path) starts after `admit_misses` returns.
  Chained moves inside one batch (A to B, then C to A) need no join between them: all copies are
  on the null stream, which runs them in order.
- **The preload** (`preload.rs`) places every expert with zero relocations by its own
  precondition. Its join before the host fill, `trace`-only until now, is unconditional, so a
  relocation there would be joined too; it costs one sync at startup.
- **Expected cost (inferred, unmeasured).** Window 13's `3-xa` arms at budget 84 (`izWgqZ`)
  relocated 5.6 (a1), 2.8 and 5.2 (b1, b2) and 6.5 (lo) times per decode token; `2-ex`'s b2
  relocated 6.6. If each 18.8 MB copy runs
  near the memory bandwidth (0.15 to 0.3 ms), the copy time per token is about 0.4 to 0.8 ms for
  b1 and 0.8 to 2 ms for a1 and lo: 0.3 to 1.5 percent of a ~128 ms token (7.8 tok/s). That is an
  upper bound: decode's JOIN 1 (`moe_shared.rs`, after `dispatch`) already waited for the copies
  before compute, so what the new join costs is the copies' overlap with read submission plus
  one `hipDeviceSynchronize` call per relocating layer. Measured in window 14: 0.6 percent (§6).

## 3. Audit of the other device-to-device copies

- `memcpy_dtod`: one caller, `relocate`. Fixed above, and the function deleted. The raw
  `hiprt::rivoli_memcpy_dtod` stays public only for the device test's red arm; nothing in the
  engine calls it.
- `memcpy_dtod_async`: every caller enqueues on a stream and its readers are launches on the same
  stream (its contract says it returns when enqueued). Not this assumption.
- `memcpy_peer` (cross-device `hipMemcpyPeer`): its doc said it blocks until complete; that is
  not established and is corrected in place. Its one caller is `copy_from_primary`, used only by
  `tests/secondary_gpu.rs`, which reads the result with a blocking `copy_out`. Not fixed; a
  production caller must join.
- Host-to-device `hipMemcpy` (`DeviceBuf::copy_in_at`, `stage_batch`): a different direction,
  with its own green device tripwire (`h2d_ordering.rs`, `rust-kernels.md` §5). Nothing here
  voids that.

## 4. Still OPEN

- **Window 12's two A events (budget 108).** A uses the same `relocate`, but its new tenant's
  bytes arrive from NVMe, so the write to the vacated slot normally comes milliseconds after the
  copy. Window 13 saw 0/4910 bad moved hits on A at 84, but window 14's
  plain 1b4f380 went red on A at 84 (id 365), and the fixed build did not in three runs. Whether a fast read (page cache) can reach
  the vacated slot inside the copy's window is not shown. The fix would cover that case too, but
  no A event has been tied to it by its bytes, and the gate's new default budget (84) does not exercise 108.
- **The B prefill event at pos 0 layer 2.** Not explained by this cause; unexamined.
- **`glm-nondeterminism.md`.** Its fix candidate (`--copy-via-cpu`) and its arm without a bounce
  arena that still diverged are both compatible with a relocation race (both keep `relocate`),
  and so is `--arena-refresh` mitigating it. That is compatibility, not attribution: the GLM
  investigation is retired and nothing here was measured on GLM.

## 5. Gates

- `crates/engine/tests/dtod_ordering.rs` (rocm arm): two slots of one `VmmBuf`, the copy queued
  behind null-stream work, the source head overwritten from the fetch stream. Red arms (must be
  clobbered): the old relocation (`hipMemcpy`, no join) and the new copy with the join removed.
  Green arm (never clobbered): the new copy joined. It gates the mechanism, not the presence of
  the join in `admit_misses`. Run in window 14: both red arms clobbered 16/16, the joined arm 0/16.
  Had the `hipMemcpy` arm not been clobbered, §1's reading would have been falsified.
- `tests/determinism-v41.sh` at `DET_MAXMEM=84` (the default since 2026-12-22): B red at 85 twice
  on the 1b4f380 probe build, and the plain 1b4f380 red in window 14, are the red evidence; the
  plain c43be94 is green three times beside it (§6).
- `docs/measurement/gate-red-proofs.md` §40.

## 6. Window 14: the fix measured (2026-12-22)

Evidence: `/var/cache/rivoli/scratch/v41-determinism/w14/` (`rcs`, one `.out` per step,
`tokps/`). Plain release builds, budget 84, 512 tokens; every arm's
contention witness is empty.

| step | result |
|---|---|
| `dtod_ordering.rs` | `hipMemcpy` unjoined 16/16 clobbered; null-stream async unjoined 16/16; joined 0/16 |
| `h2d_ordering.rs` | green |
| gate, 1b4f380 | RED: a2 and lo differ from a1 at 365, b1 and b2 at 85 |
| gate, c43be94, three times | GREEN 3/3: every arm's 512 ids equal a1's |

In the red run a2 and lo hold the id stream the fixed build decodes, so a1 was the wrong arm: the
default source, production's path, is exposed at budget 84 too. The failure is intermittent there
(window 13's a1 and all three 9d28fb1 default-source speed arms were clean).

**Cost**, 9d28fb1 against c43be94, alternating, decode time per pair. Default source: +0.2, +1.5
and +0.3 percent, mean +0.6. `--scales-in-ram`: +10.6, +3.2 and +1.3 percent, NOT a like-for-like
comparison, because the base build decoded a different text in each run (8453, 11960 and 7547
misses against the fixed build's constant 10337).
