---
status: data
scope: engine
verdict: Every M0 gate and the M1 invariant registry were shown red before its green was believed — jscpd exit 7 on a planted 26-token clone, the docs registry FAILED on a one-sided verdict edit, the exemption ledger fired twice for real during the port, and RIVOLI_CS_REQUIRED turned CodeScene tool-absence into a panic naming the file; the CodeScene score-below-10 half is owed and standing, blocked only on CS_ACCESS_TOKEN. M7's anchor-decode gate is proven red in BOTH halves — deviceless (an absent capture name, a tolerance under its envelope) and on device (all four recipe rows executed 2026-08-16 with observed magnitudes matching old:'s, plus two recorded operator false-greens whose lesson is part of the record). M12 (2026-08-17) adds four more, two of them UNPLANTED — the pinned GLM legality row reddened the moment --mtp flipped to Support, and jscpd reported a 73-token clone the new CLI pairing tests had just created (plus -D warnings catching a mis-planted proof) — and two planted: a typo'd clap id disarming the --mtp-min-conf pairing rule, and the removed bin clamp in mtp_bin. M12's TWO DEVICE gates are OWED and named with their mutations: ids-byte-identical-with-and-without---mtp, and histogram non-vacuity; both are blocked behind a precondition control, because GLM teacher-forced scoring does not currently reproduce itself run to run (555/762 NLL positions differ) while Glimmer and V4 do. M12's REVIEW ROUND is recorded beside them as evidence of the same kind: three read-only reviewers reddened a HIGH context-ceiling abort in the accept arm (a faithful port of an unguarded call in old:), a comment claiming argmax_rows guarantees a finite logit row when it checks only the maximum, and an anti-vacuity cell that could not detect the gate never opening -- all three fixed, and the FIRST owed device recipe was itself re-specified because it reddened on the wrong assertion. A defect the M12 work itself introduced is recorded beside them: splitting main.rs's inline mod tests into its own file to get back under the 800-line soft cap silently DROPPED one test, and nothing failed -- libtest reports a deleted test exactly as it reports one that never existed, by saying nothing. M12's device gates were RUN 2026-08-17: the losslessness cell is green at 32 generated tokens and BLOCKED at 512 -- the control says two no-MTP runs at 512 differ from each other (496/512, first at position 13) with the speculation-OFF run as the outlier, so no ids-identity gate can pass there for any change; the gate is NOT weakened to make it pass. The economics gate is still owed on a quiet box (two identical timing runs returned 1.27 and 0.48 tok/s). STANDING LESSON, paid for with a GPU session: a GLM byte-identity gate must state its token count and run an A-vs-A control arm in the same cell, or it cannot tell 'the change moved the ids' from 'the engine moved the ids'. M13's gates are ALL device gates and ALL OWED, with the runbook and a reddening mutation written for each: the design half had to come first because dsa is EXACT below index_topk=2048, so a short dsa==dense cell is green for free, and running past 2049 is blocked both by cost and by GLM's own non-determinism. tests/shadow-artifact.sh moves the threshold instead of the length and was verified deviceless (one field differs, 158 entries both sides, a typo'd field exits 1). The quality half needs M10's --ppl and is reported blocked, not substituted. M13's review round caught a HIGH that was about a GATE rather than the code -- the new misa refusal cell grepped a phrase that exists only in the const's NAME and in a comment, so it would have failed a queued sole-tenant GPU suite in seconds on a correct tree; fixed and now gated by smoke_fragments.rs, which confronts every --attn/--mode smoke fragment with the message decide() emits, proven red on the exact defect and on its own anti-vacuity floor. Also caught: the indexer was documented as placed LAST and was in fact placed FIRST (Rust evaluates the let before the struct literal), which changed no output and so kept every gate green; and two invented justifications for an ordering that is the OPPOSITE of the reference's. slot_of is now extracted with three tests, closing the review's biggest gap -- by_pos was the load-bearing correctness argument of the shared-layer path and lived only in a comment.
---

# M0 gate red proofs

Run 2026-08-15 on `rw/main` at commit `e922a34`, per P7: a gate that has never been red is
not evidence. Each proof was planted, observed red, reverted, and observed green again in
the same session. The exact reddening output is quoted; everything else is reproduction.

## 1. jscpd (duplication, build error)

Planted: the body of `rivoli_core::hash::fnv1a` copied into `crates/artifact/src/glimmer.rs`
as `planted_clone` (26 tokens — above the 15-token floor).

```
npx --no -- jscpd -c .jscpd.json --exitCode 7 crates   → exit 7   (red)
git checkout crates/artifact/src/glimmer.rs
npx --no -- jscpd -c .jscpd.json --exitCode 7 crates   → exit 0   (green again)
```

This gate also fired **unplanted, twice, during the M0 port itself** — the CodeScene
gate's private `fnv1a` against the ported `golden_read.rs` copy — which is a stronger
proof than the synthetic one: it caught duplication nobody believed they had written.
The fix (one owner in `rivoli-core::hash`) is commit `e922a34`.

## 2. Docs registry (front matter ↔ INDEX agreement)

Planted: `TAMPERED ` prepended to `how-to-measure.md`'s front-matter verdict, INDEX row
left untouched — the exact "corrected in one place only" drift the gate exists for.

```
test the_index_lists_every_doc_with_a_matching_verdict ... FAILED   (red)
git checkout docs/measurement/how-to-measure.md
cargo test -p rivoli --test docs                        → 3 passed  (green again)
```

The derived exemption ledger (third test in the same file) also fired unplanted during
the port: the frozen V4 oracle brought 3 ignore-marker regions and the test refused
CLAUDE.md's stale `0` until the ledger line was updated.

## 2b. Invariant registry (added 2026-08-15, M1)

Planted: the §8b table's `INV-1` renamed to `INV-9`, which breaks BOTH directions at
once — INV-9 documented with no test, `inv_1_*` tested with no row.

```
INV-[9] documented in architecture.md §8b with no `inv_<n>_*` test. ...   FAILED  (red)
revert → 1 passed                                                          (green again)
```

## 3. CodeScene (10/10 code health)

Two halves, one still owed:

- **Required-mode half, proven:** with no `CS_ACCESS_TOKEN` in the environment,
  `RIVOLI_CS_REQUIRED=1 cargo test --test codescene` panics —
  `CodeScene gate REQUIRED but cs did not run (crates/artifact/src/glimmer.rs): not JSON
  (unlicensed cs prints PAT prose here)` — naming the file and the cause. So CI (which
  sets the variable) cannot silently skip; classification is by output, and exit codes
  were measured to be uninformative (unlicensed `cs review` exits 1 like any failure).
- **Score half, OWED:** the standing fixture (`codescene-redproof/bad.rs.txt` must score
  < 10) and a planted-unhealthy-function run both require a licensed `cs`. The dev box
  has a cached cloud license JWT (exp 2026-08-31) but `cs review` demands the
  `CS_ACCESS_TOKEN` PAT, which is not in this environment. **First licensed run must
  execute both proofs and correct this doc in place with the observed scores.** Until
  then every local `cargo test` runs this gate in warn-and-skip mode, and the skip is
  invisible under libtest capture — stated here so nobody reads local green as health.

## 4. Muse Glimmer anchor decode (added 2026-08-16, M7's exit gate)

`crates/engine/tests/glimmer_anchor_decode.rs` scores the engine against the reference's own
logits; `crates/engine/tests/glimmer_anchor_widths.rs` is its deviceless half. **Both halves
are proven** — the deviceless half in its authoring session, the device half the same day
(below), on the box, under the flock.

**Proven, no GPU.** Both planted, observed red, reverted, observed green again:

```
# a renamed capture — the way a golden gate silently stops scoring
BRANCH_CAP → "post_feedforward_layernorm2.out"
  t0.L0.post_feedforward_layernorm2.out is not in the golden; it holds 1099 float
  tensors, e.g. ["t0.embed_norm.out", "t0.rope.cos", "t0.rope.sin"]     FAILED   (red)
revert → 2 passed                                                                (green again)

# a bound dropped under the envelope it was measured from
TOL 2e-1 → 1e-1
  TOL is 1.47x its measured envelope 6.8e-2. Under ~2x it reddens on a correct
  engine …                                                              FAILED   (red)
revert → 2 passed                                                                (green again)
```

**PAID 2026-08-16, same day, first GPU session.** All four rows executed on gfx1151 under the
flock, each reverted byte-identical, green after (3/3 in 0.38–0.68 s per run):

| # | mutation | observed red | `old:` said |
|---|---|---|---|
| 4 | both budgets roomy | `tight budget pinned 8 and streamed 0 with 0 fills` FAILED | `streamed 0` |
| 1 | `qk_scales` → q clamped to 1.0 | logits **6.779e-1**, branch 3.182e-1; the P4 test rightly stayed green (both arms wrong identically is still bit-identical) | 6.7e-1 |
| 2 | `rotated` predicate inverted | logits **1.113e0**, branch 5.094e-1 | 1.1e0 |
| 3 | k/v handles swapped at the attend launch | **1.023e0** / 8.364e-1 | 1.3e0 |

This tree's own green worsts (`--nocapture` — libtest eats a passing test's prints): logits
**5.742e-2** (text-1) / **6.954e-2** (text-2) vs `TOL` 2e-1; branch **2.993e-2** at L6 vs
`TOL_BRANCH` 1e-1. Note 6.954e-2 sits 2% ABOVE `old:`'s truncation-measured envelope top of
6.8e-2 — the round-to-nearest prediction ("slightly under") was wrong in direction and right
in magnitude; the margin to the bound is 2.9×, and this line is now the envelope's owner.

**Two operator false-greens during the paying, both the same trap, both recorded:** rows 4 and
1 first "ran" against a STALE binary because the mutation orphaned a variable, `warnings =
deny` failed the rebuild, and the build's exit code had been eaten by `| tail` /
`echo $?`-after-pipeline. The tell was a red-proof that refused to go red (row 4) and a red
with the WRONG failure (row 1 reddened the partition test, not the logits). Debug the
harness before the tree: check the build's exit UNPIPED, and read WHICH test failed, not
just that one did.
## 7. M12 — GLM speculative decode (MTP), 2026-08-17

Run on `wave/m12-glm-chain`, base `rw/main` @ `264758c`, dev profile,
`CARGO_TARGET_DIR=/var/cache/users/rhansen/cargo-target-wave-m12`. **Four of the six gates
this milestone adds are proven red below; the two that need the device are OWED and named at
the bottom** — a gate whose red proof is owed is listed as owed, not implied.

Two of the four fired **unplanted**, during the work itself, which is the stronger form: they
caught something nobody believed they had written.

### 7a. The legality row pin — unplanted

`crates/core/src/legality/tests.rs` pins GLM's whole row cell by cell, so that flipping one is
an edit somebody has to make twice. Flipping `Flag::Mtp` from `Refuse` to `Support` in
`legality.rs` reddened it before the assertion was touched:

```
test legality::tests::glm_row_is_the_m6_truth ... FAILED
  panicked at crates/core/src/legality/tests.rs:137:5
test result: FAILED. 31 passed; 1 failed
```

The assertion then moved to `assert_eq!(glm(Flag::Mtp), Outcome::Support)` and the test was
renamed `glm_row_is_the_m12_truth`, in this commit. This is exactly the change-detector the
test's own doc describes, doing its job on the first cell to flip since M6.

### 7b. jscpd, zero-clone — unplanted

The new CLI pairing tests need the same `Explicit` set `main` derives, and deriving it a
second time is what the gate reported on the next `cargo test --no-run`:

```
jscpd found duplicated Rust. Duplicates are FORBIDDEN here, not budgeted
Clone found (rust):
 - crates/cli/src/main.rs [662:2 - 668:17] (6 lines, 73 tokens)
   crates/cli/src/main.rs [233:2 - 239:2]
Found 1 clones.
```

Fixed by factoring `explicit_of(&ArgMatches) -> Explicit`, which is also the honest answer: a
test that built the set by hand would be checking its own idea of the invocation rather than
clap's. Re-run: 0 clones.

### 7c. `-D warnings`, structurally — unplanted

The FIRST attempt at 7d below replaced the pairing predicate with a literal `true`, which left
`explicit` unread. The workspace lint denied it before the test could even be run:

```
error: unused variable: `explicit`
  --> crates/cli/src/main.rs:455:31
  = note: `-D warnings` implied by `-D unused-variables`
```

Recorded because it changed the proof: a defect that removes the gate's INPUT is caught by the
compiler, so the honest plant is one that keeps the input and misreads it — see 7d.

### 7d. The `--mtp-min-conf` / `--mtp` pairing — planted

`clap`'s `requires` is inert in this tree (measured on `--think`, clap 4.6.6), so the pairing
is hand-written in `check_flag_pairs` and is exactly the kind of rule that can rot to a no-op.
Planted: a one-character typo in the clap id it reads, `"mtp_minconf"` for `"mtp_min_conf"` —
the realistic defect, since a renamed field leaves the string behind.

```
--- tests::mtp_min_conf_needs_mtp_and_mtp_refuses_a_trace stdout ---
panicked at crates/cli/src/main.rs:699:13:
["rivoli", "DIR", "--bench", "4", "--mtp-min-conf", "0.5"] was accepted,
but it spends a flag nothing reads
test result: FAILED. 0 passed; 1 failed
```

Reverted → `test result: ok. 1 passed`.

### 7e. Confidence-bin totality — planted

`mtp_bin` maps a top-1 probability in `[0, 1]` onto five bins, and the closed top end is the
one value a bare `(conf * BINS) as usize` indexes past — which would panic mid-decode on the
first perfectly-confident draft. Planted: the `.min(MTP_BINS - 1)` clamp removed.

```
test glm::mtp::tests::every_confidence_in_the_closed_unit_interval_lands_in_a_bin ... FAILED
  panicked at crates/engine/src/glm/mtp.rs:322:13
test result: FAILED. 2 passed; 1 failed; 48 filtered out
```

Reverted → `test result: ok. 3 passed`.

**Note on where these three unit tests run.** They are pure host functions but they live inside
`crates/engine/src/glm/`, which is `rocm`-gated, so `cargo test --no-default-features` — the
arm CI builds — does not compile them. That is the status quo for the entire GLM arm and not a
regression introduced here; it is stated so the green above is not read as a CI green. The
command that runs them is
`cargo test -p rivoli-engine --lib glm::mtp::tests -- --test-threads=1`.

### 7e-bis. The head-fill schedule, the confidence default, and the value parser — planted

Three more gates that landed with the review round, each shown red.

**`head_fill_schedule`.** The head's element `i` reads `x` row `i`, the token at `i + 1`, and
lands at KV position `i + 1` — three indices that must agree, and an off-by-one between them
produces a head that still decodes and still drafts, just MIS-ALIGNED, visible only as a
quietly worse acceptance rate. Split out of `prefill_layer_major` on `layer_major_schedule`'s
precedent so it can be tested deviceless. Planted: `.min(n - 1)` widened to `.min(n)` at the
tail, i.e. one element too many.

```
test glm::forward::schedule_tests::the_head_fill_covers_every_element_but_the_last_once_in_order ... FAILED
  panicked at crates/engine/src/glm/forward.rs:513:17
test result: FAILED. 3 passed; 1 failed
```

**`--mtp-min-conf`'s default.** Planted: `default_value_t` moved 0.8 → 0.5.

```
test tests::the_confidence_gate_defaults_to_the_measured_operating_point ... FAILED
  assertion `left == right` failed
    left: 0.5
   right: 0.8
```

**And a defect the SPLIT introduced, caught by re-running rather than by a gate.** Moving
`main.rs`'s inline `mod tests` into `crates/cli/src/tests.rs` (to get back under the 800-line
soft cap, on `core/legality/tests.rs`'s precedent) silently DROPPED that default-pin test — the
extraction's replacement range swallowed it. Nothing failed; the count just went from 8 to 7.
It was found by looking for the test's name in the run output and not seeing it. There is no
census gate on this file, which is the standing hole: `libtest` reports a test that no longer
exists exactly the same way it reports one that never did — by saying nothing.

### 7e-ter. The three new refusals, verified LIVE and deviceless

Not a red proof — a green one, recorded because the smoke cells that assert these are fragment
matches and a fragment that never matched anything is the way a refusal cell rots. Run against
the real artifact with the dev binary, no GPU touched (all three fire before any allocation):

```
$ rivoli /var/db/rivoli/glm52-vq3-full --mtp-min-conf 0.5 --bench 1
Error: --mtp-min-conf 0.5 was given without --mtp, so nothing would read it. …

$ rivoli … --mtp --mtp-min-conf 1.5 --bench 1
error: invalid value '1.5' for '--mtp-min-conf <P>': 1.5 is outside [0, 1] — the gate
compares against a top-1 PROBABILITY, …

$ rivoli … --mtp --trace /tmp/x.trace --bench 1
Error: --mtp cannot be combined with --trace. A v2 trace is a record of the ROUTED-EXPERT
access stream …
```

Each smoke fragment (`was given without --mtp`, `outside \[0, 1\]`, `cannot be combined with
--trace`) was checked against the text above rather than against the source const, which is
the direction that catches a fragment nothing produces.

### 7f. Review round, 2026-08-17 — what the three reviewers reddened without running anything

Recorded here because a review that finds a real defect is the same evidence a red proof is,
and two of these were found by reading a claim against the code it described.

| finding | severity | disposition |
|---|---|---|
| The accept arm's two-row draft needs `pos + 3 <= max_ctx`, but the CLI admits `--ctx == prompt + ngen`. A run at an exactly-sized context aborts on its final accepted step, discarding a completed decode. `old:src/gpu.rs:3261` has the identical unguarded call. | HIGH | FIXED — `GlmEngine::next_draft` declines instead of failing, and a new smoke cell drives `--ctx` to exactly `prompt + ngen` from the measured prompt length. |
| `top1_prob`'s doc claimed `argmax_rows` guarantees a finite row. It checks the MAXIMUM element only, so a NaN elsewhere yields `conf = NaN`, and `NaN < min_conf` is FALSE — the gate OPENS on a poisoned draft. | MEDIUM | FIXED — comment corrected to say what the code does, an `ensure!` on `conf.is_finite()` added at the one call site, and a unit test with a finite max and a NaN beside it. |
| The anti-vacuity cell could not detect the gate never opening: `MTP gate: 0/32 … at min_conf 0.8` matched every grep in it, and `cmp` passes trivially on two sequential decodes. The feature could be entirely dead and the cell stay green. | HIGH (gate) | FIXED — `grep -qE "MTP gate: [1-9][0-9]*/"`, plus a `hit < seen` assertion so an all-accept run cannot pass without exercising the reject arm, plus the threshold moved off its default so the echo assertion can fail. |
| "Costs one memset of ~200 MB at startup" — it is 656 B per token of context, 2.6 MiB at `--ctx 4096`. Wrong by ~75x. | LOW | FIXED — replaced with the derivation and cross-checked against the CLI's own 51 KB/token figure. |
| "~465 MiB" of over-reservation was an estimate. | LOW | FIXED — summed from the artifact's safetensors header: 473,475,520 B = 451.5 MiB, of which `eh_proj` is 288.0 MiB. |
| Four module docs still said MTP was deferred, in the files that now implement it. | LOW | FIXED. |
| The pin/engine `Speculate` cross-check was a runtime test for a state the type could forbid. | — | REMOVED — `MtpPin` carries `min_conf`, so one `Option` answers both questions and `GlmEngine::new` lost a parameter. |

### 7g. PAID and BLOCKED — the device gates, run 2026-08-17 by the coordinator

**PAID, at 32 generated tokens:** the losslessness cell and its whole anti-vacuity block went
green — ids byte-identical with and without `--mtp`, headers `mtp=0.8` against `mtp=off`, and
the run demonstrably speculated (238/337 drafts accepted = 70.6%, 195/337 verified at
`min_conf 0.8`, every histogram bin populated). The anti-vacuity assertions this file's §7f
sharpened are the reason that green is worth anything: without them, `MTP gate: 0/337` would
have passed every one.

**BLOCKED at 512 generated tokens, and the block is not MTP's.** The 512-token pair differs.
The control was run before anything was concluded: **two no-MTP runs at 512 differ from each
other too** — 496 of 512 ids, first divergence at position 13 — and the OUTLIER of the three
is a run with speculation off. So the gate is unprovable at that length by construction, for
any change whatsoever. Not a rewrite regression (the old-tree binary diverges too: 247/512,
first at 265) and not the ROCm upgrade (a quiet box still gives 61/512, first at 452). The
owner has accepted GLM determinism as a hard blocking requirement; a dedicated agent owns the
root cause on `wave/fix-glm-determinism`.

**The gate is NOT being weakened to make it pass**, and it is not being averaged, majority-voted
or restated at 32 tokens as though 32 were the claim. It reads exactly as written, it is green
at 32, and it is blocked at 512 until decode reproduces itself there.

**THE STANDING LESSON, which cost a GPU session to learn:** a byte-identity claim about GLM
decode is only meaningful at a length where the engine reproduces itself, and *nothing in the
cell says which length that is*. Every such gate from here on states its token count and runs
an **A-vs-A control arm in the same cell** — two runs of the SAME configuration, compared first.
A cell that cannot tell "the change moved the ids" from "the engine moved the ids" is not a
gate. M13's `dsa ≡ dense` cell is written that way from the start.

### 7g-bis. STILL OWED — the economics gate

`--mtp` tok/s against no-`--mtp` tok/s, needing a quiet box. Every timing arm of the 2026-08-17
session was contaminated: two runs with identical flags returned **1.27 and 0.48 tok/s** under
CPU/NFS contention, a 2.6x spread on the axis being measured. Nothing is claimed from them.
`--mtp` therefore ships OPT-IN, and owner decision Q4's default flip waits on both halves —
this measurement, and the determinism fix the losslessness half needs.

The prediction to falsify, from the measured inputs plus one number that is `old:`'s and was
NOT re-measured (`c = 1.53`, the verify pass's cost multiplier): **≈1.12×**. Derivation is in
`docs/investigations/feature-wave.md`.

### 7g-ter. The red proofs those device gates still owe

Nothing was planted on device — the session's budget went to the control runs, which was the
right call. The recipes stand:

| gate | where | planted defect that must redden it |
|---|---|---|
| greedy ids byte-identical with and without `--mtp` | `tests/smoke-glm.sh`, cell `mtp` | drop the verify-mismatch truncation: take `t2` unconditionally in `GlmEngine::step`'s accept arm, i.e. force `let ok = true`. The ids must then diverge. |
| the run actually speculated | `tests/smoke-glm.sh`, cell `mtp: the run actually speculated` | force `ok = false` in the accept arm, which keeps the gate open and the histogram populated but sends `hit` to 0 — so the cell reddens on the accept-rate assertion, which is the assertion under test. **NOT `--mtp-min-conf 1.0`**: that was the first recipe written here and it reddens on the ECHOED THRESHOLD (`at min_conf 1` ≠ `at min_conf 0.5`), i.e. on a different assertion than the one it is supposed to prove — the "red with the WRONG failure" trap §6 of this file already paid for once. |
| the accept arm at an exactly-sized `--ctx` | `tests/smoke-glm.sh`, cell `mtp at an exactly-sized --ctx` | revert `next_draft`'s ceiling test to an unconditional `mtp_draft`. The run must then die with `pos … + 2 rows exceeds engine capacity`. |

### 7h. OWED — two claims with no gate at all

Named rather than left implicit, because "no gate" and "gate not yet proven red" are different
kinds of owing and only the second is in the table above.

- **The pin's two artifact-presence refusals** (`GlmPin::build`: `resident.safetensors` has no
  `eh_proj`; `L78.<ext>` is missing) have no test and no smoke cell. They are deviceless — both
  fire before any allocation — but reaching them needs an artifact WITHOUT the head, and this
  box has only the complete one. The cheap construction is a symlink farm mirroring
  `/var/db/rivoli/glm52-vq3-full` with `L78.vq3` omitted; a cell against it costs seconds and
  no GPU. Not built here because the same farm is the natural home for several M13 cells and
  building it twice is worse than building it once.
- **The head's routed experts resolve through `files[layer - first_layer]` in
  `ExpertSet::read_spec`, and that mapping is thinly covered on the GLM side** — `set.rs`'s own
  doc records it, and only `tests/f4_loading.rs` pins an fd to a FILENAME. A wrong file for
  layer 78 would stream the wrong expert bytes into the DRAFT only: output-neutral (the verify
  pass decides), acceptance-destroying, and therefore indistinguishable from "the head does not
  work on this artifact". If the first device run comes back with a low accept rate, check this
  before touching the concat order.

**And one PRECONDITION that is not a red proof but blocks believing any of those greens.** The
losslessness gate compares two runs' ids. It is meaningful only if plain greedy decode is
reproducible run to run, and on this artifact that is an open question: the M10 track measured
GLM teacher-forced scoring twice with identical flags and got 555 of 762 NLL positions
different (PPL 5.200080 vs 5.209284, hit 78.2643% vs 78.2352%), while the same harness on
Glimmer — fully resident, nothing streamed — came back byte-identical (PPL 7.008490 twice),
and DeepSeek-V4 at 97% hit produced byte-identical `--dump-ids`. So the kernels, the reduction
orders, the toolchain and the harness are reproducible, and the wobble is confined to what GLM
does and Glimmer does not: the expert-streaming path. The split between arena relocation and
the MoE kernels is NOT made by that evidence and is not claimed here.

The first device command of this milestone is therefore the control, not a measurement: two
`--bench 32 --dump-ids` runs at identical flags, at the same `--max-mem` the economics arms
will use, compared with `cmp`. If they differ, the losslessness gate needs re-specifying and
that is a coordinator decision.

## 8. M13 — GLM DSA row selection, 2026-08-17

Host-complete; **every gate is a device gate and all of them are OWED.** No selection has run on
silicon. What is recorded here is the design that makes each one able to fail, which is the half
that had to exist first.

### 8a. Why every cell needs a setup, not just a flag

`--attn dsa` is EXACT at or below `index_topk` (2048 on this checkpoint): selecting `topk` of
`nt <= topk` positions is every position, so the attend takes a null rows pointer and computes
bit-for-bit the dense arithmetic. **A short `dsa == dense` cell is therefore green for free**, and
that is not a hypothetical — it is the recorded trap this repo has now met twice (once as
"a dsa A/B under 2048 tokens covers nothing", once here).

Running past 2049 does not fix it. Two independent blocks: GLM decodes at a few tokens per
second, so it is hours of sole-tenant GPU per arm; and GLM decode does not reproduce itself run
to run at 512 tokens (§7g), so an ids-identity gate cannot pass at any length that long whatever
the row set does.

`tests/shadow-artifact.sh` moves the THRESHOLD instead of the length: all 158 entries of the
660 GB artifact symlinked, one manifest field rewritten (`index_topk` 2048 → 8). Selection then
engages at 32 tokens, which is a length where the engine reproduces itself. Verified deviceless
on 2026-08-17: exactly one field differs (`index_topk: 2048 → 8`), 158 entries on both sides, and
a typo'd field name (`index_topkk`) exits 1 with `has no field 'index_topkk' — nothing would
change` — because a shadow identical to its original is a cell that tests nothing.

### 8b. The runbook, and the mutation that must redden each cell

Order matters: cell 1 is the entry gate and the other two are pointless if it is red.

| # | cell | mutation that must redden it |
|---|---|---|
| 0 | `tests/parity-glm.sh`, `--attn dense`, indexer PLACED | (entry gate, no mutation) — it fails if placing the indexer moved a resident address, which is the M13 risk-4 the append-last ordering is supposed to prevent. |
| 1 | `dsa ≡ dense`, real artifact, 32 tok | invert the fast-path guard to `if nt < topk`, so the crossing row scores instead of taking the exact path. Ids must then diverge from dense. |
| 1b | the same cell's `DSA SELECTED NOTHING` assertion | lower `index_topk` on the REAL path (i.e. run cell 1 against the shadow): the sentence disappears and the cell reddens, proving it distinguishes fast-path identity from selection. |
| 2 | selection ENGAGES, shadow, 32 tok | point the shadow at a field the manifest does not carry — the script exits 1 before any GPU work, which is the cheap half; then, for the assertion itself, restore `index_topk` to 2048 in the shadow so `scored` is 0 and the leading-digit grep fails. |
| 3 | `--mtp --attn dsa ≡ --attn dsa`, shadow, 32 tok | make row 1 of a verify pass reuse row 0's selection (hoist `select_rows` out of the per-row loop). This is the reference engine's own historical defect and the reason selection is batched per row. |

### 8b-bis. Review round, 2026-08-17 — including one finding that was about a GATE, not the code

| finding | severity | disposition |
|---|---|---|
| The new `misa` refusal cell grepped `"next increment"` — a phrase that occurs in the const's NAME (`MISA_IS_THE_NEXT_INCREMENT`) and in a `//` comment beside it, and NOWHERE in the text it emits. The cell sits before every GPU cell, so a queued sole-tenant suite would have failed in seconds on a correct tree. | **HIGH** | FIXED (fragment → `head-router laid over`), and gated: `crates/cli/tests/smoke_fragments.rs` parses the `refuse` lines and confronts each `--attn`/`--mode` fragment with the message `decide` actually produces. Confirmed live before the fix: `NO MATCH for the smoke fragment`. |
| The sibling `streaming` fragment `"deferred for want"` matched only INSIDE the negation "is NOT deferred for want of code" — true today, and one rewording from false. | MEDIUM | FIXED → `skip permanently`. |
| "The indexer LAST in the layer's placement order, which keeps the M13 promise that no existing resident address moves" — the code placed it FIRST. Rust evaluates the `let indexer = …` statement before the struct literal's fields, and `DeviceTier::place` is a bump allocator, so on every full layer the indexer shifted all nine ordinary weights. | MEDIUM | FIXED (a `let mut lp = …` local, then the indexer, then the push). **No output ever changed** — a kernel result does not depend on a device address — which is exactly why it needed a reviewer: the guarantee was false and every gate stayed green. |
| Both reasons for selecting before `cache_and_absorb` were invented: it is the OPPOSITE of the reference's order (which selects after the whole of phase 1), and the "must not see an already-roped query" warning is impossible because the indexer reads `q_lora` and the rope hits `q`, a different buffer. | MEDIUM | FIXED — the behaviour is right and equivalent (the two write sets are disjoint), so the comment now says that instead, with a dated correction. A later port would have inherited the false reasons. |
| `dsa.rs` claimed "ONE event bracket per layer". The reference's event pair and mid-layer join were dropped and never named, leaving `ProfileSummary::idx_gpu_ms`/`idx_layers_per_tok` with no writer while `telemetry::report_indexer`'s doc still says it is silent only when nothing scored. | MEDIUM | Doc FIXED here and the omission named as the third one. The `report_indexer` doc is **reported, not edited**: `ProfileSummary` is M10's spine, across the track boundary. |
| `scored`/`fast` were engine-lifetime counters read raw, so under `serve` a fast-path-only request would print a previous request's `scored` — the misreading they exist to prevent, inverted. | MEDIUM | FIXED — `generate` takes a baseline and `report_dsa` reports the DELTA, exactly as `hits`/`misses` already did one line above. |
| The scratch is sized from `cfg.index_n_heads`/`index_head_dim` while the GEMVs launch at the TENSOR's extents — two authorities, nothing between them. A `wq_b` with more rows than `nh * hd` writes past `DeviceIndexer::q`. Faithful to the reference, which has the same gap. | LOW | FIXED — four `ensure!`s at placement, startup, once, in the same spirit as `place_fp8`'s scale-grid check. |
| `shadow-artifact.sh`'s `for f in "$SRCABS"/*` silently omits dotfiles while the header claims "every file". | LOW | FIXED (`find -mindepth 1 -maxdepth 1 -print0`), re-verified: 158 entries both sides, one field differs. |
| `ATTNS`' "there is deliberately no `auto`" argument rested on "only the dense path is built", which this milestone falsified. | LOW | FIXED — the reason is replaced, not deleted: the reference's `auto` resolved to dsa and then asked the MTP head to select, which panicked on DEFAULT flags. That is a better standing argument than the one it had. |

**Two new red proofs, both run:**

```
# the fragment gate, against the exact defect the reviewer found
test every_smoke_refusal_fragment_appears_in_the_message_it_claims ... FAILED
  smoke cell 'misa' greps "next increment", which does NOT occur in the message
  --attn misa produces. … and this cell runs before every GPU cell.

# its anti-vacuity floor (parse broken so no cells are found)
  parsed only 0 table-answered refuse cells from smoke-glm.sh — expected at least three
```

```
# slot_of, extracted so the shared-layer argument is testable deviceless, then broken
# to ignore by_pos:
test glm::dsa::slot_tests::a_shared_layer_reads_the_selection_written_for_its_own_token ... FAILED
  shared layer 1 at position 0 read slot 0, which was written by layer 0 for
  position 6 — a DIFFERENT token's rows
```

That last one closes the review's biggest testing gap. `by_pos` was the load-bearing correctness
argument of the whole shared-layer path and lived only in a doc comment; it now has three tests —
the property over the real `layer_major_schedule`, the mirror showing row-keying DOES collide (so
the first cannot pass for a `slot_of` that ignores its argument), and the token-major bound.

**Still owed, deviceless-impossible:** a red proof for the per-`generate` counter delta.
`DeviceIndexer` cannot be constructed without device allocations, so the assertion is device-bound;
the cheap version is a second `generate` on one engine in a smoke cell, and it is not built.

### 8c. Blocked, and NOT substituted

The quality half — paired dNLL over positions 2049+, `dsa` against `dense` — needs M10's `--ppl`
teacher-forcing path, which is not in this tree. It is reported blocked. A shadow-artifact dNLL
would be a number about a model with an 8-row selection width, and an ids comparison above the
real threshold would be measuring GLM's non-determinism; neither is the claim. **No quality
claim is made for `--attn dsa` in this milestone.**
