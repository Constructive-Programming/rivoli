---
status: data
scope: qwen
verdict: The Qwen4-35B-A3B tiny-config fp32 CPU anchor has 22 report-record tolerance rows (QWEN4_MOE in crates/oracles/tests/common/tolerance.rs), each 10x a floor measured as fp32 against a float64 twin with the twelve in-forward float32 casts lifted, on both vendored weight draws, prefill and decode; every row is Rel, the smallest margin to its weakest planted defect is router at 33,680x, and the measurement is pinned (qwen4-moe-anchor-tolerance.json) and gated deviceless, with a scorer matrix red-proofed in gate-red-proofs.md section 41-nonies. It scores the tiny CPU anchor only, not the FP8 checkpoint or the W8A8 GPU path, so the release-diff question stays OPEN; the routed-expert rows price fp32 expert arithmetic, not W8A8 experts.
---

# The Qwen4-35B-A3B CPU anchor: report-record tolerances (Q7)

Added 2026-12-16 for commit `3f94410`. The four vendored goldens and their reader are the
subject of `gate-red-proofs.md` §41-septies; this file is the tolerance slice on top of them.

**Release-diff verdict: OPEN.** Nothing below scores the pinned FP8 checkpoint or the W8A8 GPU
path. It scores the tiny-config fp32 CPU anchor's `report` records. The release-diff question
stays open until a device golden is vendored.

(Note 2026-12-16: W8A8 operator goldens are now vendored, see the W8A8 section below. They are operator-level taps, not a model-level golden of the FP8 checkpoint; this file's verdict is unchanged, and whether they close the release-diff question is not ruled here.)

## What is measured, and how

Script: `crates/oracles/tests/qwen4_moe_anchor_floors.py`, run from `crates/oracles/tests` under
the anchor venv's pinned environment (`HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO ATEN_CPU_CAPABILITY=avx2
MKL_CBWR=AVX2`, `python -I -B`; the pin records torch 2.13.0+cpu, transformers 5.27.0, one thread).
For each of the two vendored weight draws (`qwen4-moe-anchor-1`, `-2`), prefill and decode, it:

1. rebuilds the first-party transformers `qwen4_moe` model from the tiny config and recaptures, and
   holds every vendored record bit-equal to the recapture (the pin records 301 prefill and 2464
   decode records held per draw), so the floors are of the vendored bytes and of nothing else;
2. builds a float64 twin of the same weights and recaptures;
3. scores each kept report record as `max|fp32 - fp64| / max|fp32 golden|`, files it under its row
   through a role map from site to row (60 roles, 22 rows), and takes the row's floor as the MAX
   over draws and runs;
4. plants one plausible kernel defect per row into the first-party model (20 defects over 22 rows:
   `position_off_by_one` serves `rope_table` and `indexer`, `rope_interleaved` serves `rope` and
   `topk_mask`) and takes the row's weakest defect as the MIN over draws and runs of the largest
   targeted-record signal. A defect that leaves a targeted row bit-equal is refused.

The tolerance is 10x the floor (the shared `tolerance.rs` rule, admitted within 9.9x to 10.2x for
two-figure rounding); a row is Rel only if weakest/floor is at least 297x, else ExactOnly. Every
row is Rel; the smallest margin is `router` at 33,680x.

The pin, `crates/oracles/tests/qwen4-moe-anchor-tolerance.json` (sha256
`e91ac4a219da86a2b4c1c251150cb0b1e2892b857bda7c0467a834f2720a8bd8`, 38,045 B), stamps the script
(sha256 `43fe624c1e062c9b3bc07e7e8f25127de648d55aad5e42d7c3e0eae1ec8e805e`) and the four goldens:

| golden | sha256 |
|---|---|
| `qwen4-moe-anchor-decode-qwen4-moe-anchor-1.bin` | `35bdc8777fdd55444726b383431aba39812afae04ce7f557b38975fe929a90b0` |
| `qwen4-moe-anchor-decode-qwen4-moe-anchor-2.bin` | `89dfa3d49fc015b3fdba301cbe96f420cbb83d3bbd330b307f9ea75e54d5d1bd` |
| `qwen4-moe-anchor-prefill-qwen4-moe-anchor-1.bin` | `7e83896317cbee19b248b2e91217c98185bff5f822082b1245e406b08d7d3792` |
| `qwen4-moe-anchor-prefill-qwen4-moe-anchor-2.bin` | `0710479eba798f902e0c7d0443d323c97246c52b16aaac6c80f9008740202ba2` |

It also holds the draws' weight digests, the per-line lift census, every per-cell floor and signal,
and the row policy. An independent rerun of the script wrote a pin byte-identical to the vendored
one (receipt `q7/coord3` under `/var/cache/rivoli/scratch/qwen4-35b-work/`; checked again by `cmp`
when this file was written).

## Finding: a plain `model.double()` twin is not a float64 reference

`modeling_qwen4_moe.py` casts to float32 inside the forward at twelve lines (92, 95, 113, 118, 286,
411, 561, 719, 1085, 1348, 1359, 1394). A `.double()` twin runs those ops in float32, so the
"float64" side shares the fp32 side's rounding there. The script lifts them for the twin, recomputes
`inv_freq` in float64, and counts lifts per line; the census must equal the twelve-line set both
ways. Measured effect (receipt `q7/nolift.out`; the script's own docstring states the same):
whole-model floors move 0.8x to 1.3x, except `rope_table`, which a plain twin scores at exactly 0
(the table is an fp32 island end to end) and the lifted twin at 4.27e-7.

## Tolerances (both draws, both runs; floor = max, weakest = min)

Each row is the table value in `tolerance.rs` and the pin's own reduction; the Rust gate holds them
equal to five significant figures.

| row | floor | weakest defect | tolerance | defect |
|---|---|---|---|---|
| activation | 1.2253e-6 | 1.4084e0 | 1.23e-5 | silu_as_sigmoid |
| attention | 2.3048e-6 | 5.5330e-1 | 2.30e-5 | attention_scale_squared |
| attention_module | 2.0712e-6 | 9.3456e-1 | 2.07e-5 | attention_gate_dropped |
| compress_groups | 4.6326e-7 | 1.9894e0 | 4.63e-6 | group_slot_shifted |
| conv | 6.4362e-7 | 1.8296e0 | 6.44e-6 | conv_taps_reversed |
| decoder_layer | 1.1441e-6 | 9.8933e-1 | 1.14e-5 | attention_injection_dropped |
| experts | 3.0324e-6 | 3.8667e-1 | 3.03e-5 | expert_gate_up_swapped |
| gated_delta_rule | 1.1851e-6 | 1.0004e0 | 1.19e-5 | qk_l2norm_dropped |
| gdn | 1.1161e-6 | 1.1361e0 | 1.12e-5 | dt_bias_dropped |
| hyper_connection | 1.9159e-6 | 3.7493e0 | 1.92e-5 | stream_mean_as_sum |
| indexer | 1.0023e-6 | 9.5675e-1 | 1.00e-5 | position_off_by_one |
| moe_block | 1.9859e-6 | 7.3906e-1 | 1.99e-5 | shared_gate_dropped |
| ple | 6.0034e-7 | 2.5893e-1 | 6.00e-6 | ple_gate_dropped |
| projection | 7.5354e-6 | 2.1079e0 | 7.54e-5 | weight_axis_order |
| rmsnorm | 1.8394e-6 | 1.0589e0 | 1.84e-5 | norm_uncentered |
| rmsnorm_gated | 1.1851e-6 | 6.5621e-1 | 1.19e-5 | gate_activated_twice |
| rope | 1.8186e-6 | 1.5446e0 | 1.82e-5 | rope_interleaved |
| rope_table | 4.2736e-7 | 9.5675e-1 | 4.27e-6 | position_off_by_one |
| router | 2.3100e-6 | 7.7801e-2 | 2.31e-5 | renorm_dropped |
| select | 1.5517e-6 | 9.3777e-1 | 1.55e-5 | score_relu_dropped |
| shared_expert | 2.1222e-6 | 3.4568e-1 | 2.12e-5 | shared_gate_up_swapped |
| topk_mask | 1.1625e-6 | 1.1953e0 | 1.16e-5 | rope_interleaved |

## Caveats a kernel lane must read

- **projection's floor is one record.** It is set by the width-1 decode record
  `shared_expert_gate.out`, which sits near cancellation (max |y| 4.5e-4); the two prefill cells of
  the pin, set by other projections, read 1.3292e-6 and 1.4836e-6, so the row is about 5x looser than
  the prefill projections need. Stored as bf16, outputs stay inside the bound on exactly 4 of the
  row's 1764 records and on no record of any other row (`BF16_PASSES`, gated). Stored as fp16, measured
  once on the same goldens and NOT gated, they hold on 24 projection records (and one `router`, one
  `experts` record), all of 1 to 28 elements (the dated figures in `tolerance.rs`). A precision defect is
  therefore caught by a row's population, never by one record. Follow-up: split projection by role.
- **compress_groups is a byte rearrangement** of its input. A kernel fed golden inputs can be held
  bit-exact there; the Rel row is the whole-model bound, not the kernel's.
- **experts and moe_block price the tiny CPU model's fp32 expert arithmetic**, not this member's W8A8
  experts, whose tolerances are the device anchor's (plan §14 O5). Routing is pinned by the capture.
- **Eight report records are all zero**: `compress_groups` `out.1` and `in.tail` of layer 3's indexer
  at decode calls #2 and #6, in both draws (`ZERO_RECORDS`, gated; receipt `q7/fix/zeros.out`). A
  relative error is undefined there, so `Scored::score` holds an all-zero golden EXACTLY (0 for an
  exact match, infinity otherwise). The script's own scorer floors the scale at 1e-30, which the
  Rust scorer deliberately does not.

## Gates

- `crates/oracles/tests/qwen4_moe_anchor_tolerance.rs` (deviceless):
  - the pin names this script's sha256 and every vendored golden's;
  - every `QWEN4_MOE` row equals the pin's max floor and min signal to five significant figures,
    with the pin's policy and the 10x rule;
  - every report record of every golden has exactly one row through the pin's role map, every pinned
    role is some record's, and each row has its pinned per-golden count;
  - scoring refuses a non-report record, a report record under any row but its own, and a candidate
    one value short or long;
  - the oracle matrix over every report record, scored through `RowMap::report`
    (`common/qwen4_moe_report.rs`): the scorer's bound is first held equal to the table's. Holds:
    each record against itself, one ulp outward everywhere, and 0.9x the table bound on the largest
    element and on a non-largest one (the smallest-magnitude element, moved by that fraction of the
    bound times the record's scale). Reddens: 1.1x the table bound on either, a sign flip, a one-row
    shift along the last axis, a NaN, an infinity; bf16 storage reddens all but the pinned
    pass-throughs and somewhere in every row of every golden. The 0.9x and 1.1x moves sit a tenth of
    the bound either side of it, which is the matrix's resolution: a scorer loose or strict by under
    a tenth of the bound passes. All-zero records are held exactly and counted against their pin;
    every perturbation's examined count is printed and must be non-zero.
- The scorer is reachable only through `RowMap::report`, which refuses a non-report record and any
  row that is not the record's own; `Scored`'s fields are private and an empty candidate is refused.
- `crates/oracles/tests/qwen4_moe_anchor_golden.rs`: `Gaps::hold_derived`
  (`common/selection_gaps.rs`) holds a selection mask's five copied fields (`source`, `kind`, `unit`,
  `rows`, `boundary`) to its `derived_from` entry's, with five byte plants, each judged by its own
  message fragment. This closes the item `525f9b0` left owed.
- `crates/oracles/tests/test_qwen4_moe_anchor_floors.py`: the script's self-test. Hold column: both
  draws measured, every report family given one row, draw 1 measured twice to the same numbers. Red
  column: twelve plants (the `PLANTS` table), ALL PLANTS RED, CLEAN GREEN (receipt
  `q7/round6/selftest-O.out`; the pin written beside that run carries script sha256 `3423de9b...`,
  not the committed script's, so the self-test's own run on the committed bytes is not recorded).
- Evidence for the Rust half: deviceless battery `q7-b6` (all steps rc 0, 175 ok results) and the
  plants of `gate-red-proofs.md` §41-nonies.

## Owed

- Nothing checks that `RowMap::report` returns the named record's OWN values: a swap within a row
  would pass.
- The fp16 pass counts in `tolerance.rs` are dated measurements, not gated.
- The last small batch of fixes before commit was not re-reviewed.
- The release-diff question is OPEN (device golden not vendored).

## W8A8 operator anchor (added 2026-12-16)

Plan Round 12 reports the capture; the red proofs are `gate-red-proofs.md` §41-decies. This section
is the record of what is vendored and what the deviceless gate scores. It makes no claim beyond them.

**Capture.** Device rh-anine gfx1151, arms `w8a8-gold3-A` and `w8a8-gold3-B` through
`crates/oracles/tests/w8a8-anchor.sh` under flock and witness (each rc 0, witness CLEAN); stack
transformers v5.27.0 with the Hub kernel `kernels-community/finegrained-fp8` at
`3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8`, torch 2.14.1+rocm7.2, triton-rocm 3.8.0, in the bwrap
sandbox. The six goldens are byte-identical across the two arms (`repeat A B`: examined 6, holds 6,
differing 0). Not proven: that the loaded Triton `.so` is the compile of the admitted `driver.c`
(the `.so` bytes differ between arms).

**Vendored goldens** (magic `RIVQ4GLD`), in `crates/oracles/tests/`:

| golden (`w8a8-anchor-<kind>-w8a8-anchor-<n>.bin`) | sha256 |
|---|---|
| decode-1 | `e1e8180f6a40e33dc65ff50d34cc645663aede4252eeb0511cf1dec0ca90a8a0` |
| decode-2 | `e5935748758159b90ebac594150c965e52059ee41d4536f801cdbd7474861f27` |
| prefill-1 | `5c174df21d71f5bcc3f9b922643f410d516a03077eec37f19e9be0ed04a72ad1` |
| prefill-2 | `cf1c7d82f342e29306f1ecaf175cc119f9d1c0ae9e0e206a02647b8099c63322` |
| tables-1 | `d60f86f2ba7387891c99464d78626dd2aecfea64a169ed8a1817f859a080027b` |
| tables-2 | `d8220a5995743190d45ed24d5443f10c678a6554f75600efaaa4630e33189662` |

**What the deviceless gate scores** (`crates/oracles/tests/w8a8_anchor.rs` and `w8a8_anchor/`, model
in `crates/oracles/src/tileq.rs`; armed run 18 passed, 0 failed, 0 ignored in 73 s, `tileq` lib tests
15 passed):

- T0 pins the quantiser rule set bitwise against the taps (exactly one rule set survives).
- The qdq test holds the matmul-side qdq tap to 0 to 2 fp32 steps below fl(code x a_s), with pinned
  miss populations (salt 1: 21,426; salt 2: 21,407). This is a bound, not bitwise equality: the S0
  ruling, plan section 14 owner item 8. The qdq tap is a matmul output; the drift is position-dependent
  (6,613 of 22,165 same-tile same-code groups differ).
- T1 and T2 hold the accumulator within the analytic bound B and to the measured floor within a 0.01
  window (worst measured ratio 0.1217, so B is about 8.2x the floor; 10 `W8A8_ACC` rows in
  `common/tolerance.rs`).
- T3 holds the activation table twice rounded.
- Plus fixture, provenance-pin and census tests, with an empty ignore allow-list.

**Capturing again (added 2026-12-24).** `w8a8-capture/` beside this file holds the scripts, inputs and
launchers that made the W8A8 references, byte for byte as they ran. `w8a8_capture_scripts.rs` holds
them to the hashes the references carry, so they are not to be edited: a changed script is a new
producer and needs a new capture. They name absolute scratch paths, so restore them there first, with
`W=/var/cache/rivoli/scratch/qwen4-35b-w8a8` and `M=/var/cache/rivoli/scratch/qwen4-35b-work`:

| from `w8a8-capture/` | to | makes |
|---|---|---|
| `drivers/` | `$W/drivers/` | the operator goldens, through `crates/oracles/tests/w8a8-anchor.sh` |
| `t16/` | `$M/t16/` | `load32` and the real-weight rows (`w8a8-model.sh`); the member's parity cells (`ref/launch.sh`) |
| `sib13/` | `$M/sib13/` | the sibling's parity cells (`arm.sh`) |
| `gpu-turn.sh` | `$M/` | the device queue that the `t16/` and `sib13/` launchers source |
| `stack/t38-freeze.txt` | `$W/venv-build/`, and installed as `$W/venv-t38` | the package versions |
| `stack/sha256-*.txt` | `$W/hub-kernel/` | the pinned file list of the Hub kernel, whose tree goes in `$W/hub-kernel/<commit>/` |

They also expect this repository at `/home/rhansen/orca/workspaces/rivoli/noddy`: the launchers source
`tests/gpu-witness.sh` from it, and `sib_w8a8_golden.py` imports `tests/qwen-reference/qwen_ref_runner.py`
at a pinned hash. The input makers read `crates/artifact/tests/qwen4-moe-d3a/` as `$M/d3a/`, and run on an
environment at `$M/d3a/venv` made from its `venv-freeze.txt`. The environment `$W/venv-t38` was
deleted on 2026-12-24 to free disk space. From the vendored place the self-tests of the draws and of
the preflight pass on the system Python; those of the golden driver and the path gate need the
environment and were not run again. No capture has been run from a restored copy.

**Owed.** The qdq mechanism probe; the capability plant (withheld pending owner item 6); the unexplained post-arm GTT
rise (455,827,456 B after a 31 MiB start); the `.so` provenance; the last fix batch of the gate was
not re-reviewed.
