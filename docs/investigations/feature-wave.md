---
status: live
scope: engine
verdict: M12 GLM speculative decode WORKS AND IS MEASURED, and its headline gate is BLOCKED rather than failing. On device 2026-08-17 at --bench 512: 238/337 drafts accepted = 70.6% against a ~53% break-even, 1.519 tokens/pass, the confidence gate separating cleanly (p0.8+ accepts 89% of n=195, the bins below it 35-56%), draft cost 24.7 ms = 3.4% of a 720.9 ms pass. Losslessness is byte-identical AT 32 GENERATED TOKENS and UNPROVABLE AT 512 -- not because of MTP: two no-MTP runs at 512 also differ from each other (496/512, first at position 13) and the outlier is a speculation-OFF run, so no ids-identical gate can pass at that length; owner has accepted GLM determinism as a hard blocking requirement and a separate agent owns it. The >=1.05x half of owner decision Q4 is UNMEASURED (every timing arm was contaminated: two identical runs at 1.27 and 0.48 tok/s), so --mtp ships OPT-IN and the default flip is a named follow-up. Predicted ~1.12x from the measured g and d plus old:'s unverified c=1.53, written down to be falsified. The head rides checkpoint layer 78 through the ordinary MoE path and the two-row verify pass cost the MAXROW dimension nothing. Three port findings: the head's KV row 0 was uninitialised device memory in the reference and is now zeroed; --mtp with --trace is refused because a rejected draft's picks would enter the residency capture for a token never decoded; and the GLM pin over-reserves 451.5 MiB on EVERY run (eh_proj is 288.0 MiB of it), named here and deliberately not fixed inside a feature commit. Review caught a HIGH defect inherited verbatim from old: -- the accept arm's two-row draft needs one KV row more than the verify pass that fed it, so a run at --ctx == prompt+ngen aborted after a full decode. The standing lesson: a GLM byte-identity claim must state its token count and carry an A-vs-A control arm in the same cell. M13 GLM DSA sparse attention is HOST-COMPLETE the same day: the 209 MB indexer is placed per full layer (21 of 78) and appended LAST in each layer so no dense-run address moves, the budget's skip is conditional so a dense partition is unchanged, and selection is batched PER ROW from the start -- which is what M12-before-M13 bought, since a two-row verify pass has its rows one position apart and cannot share a row set. The gate design is the interesting part: dsa has an EXACT dense fast path below index_topk=2048, so every short dsa==dense comparison is green for free, and running past 2049 is closed twice (hours of GPU per arm, and GLM does not reproduce itself at 512). tests/shadow-artifact.sh symlinks all 158 entries of the 660 GB artifact and rewrites index_topk to 8, making selection real at a length where the engine IS reproducible; it refuses a field not already present, so a typo cannot yield a shadow identical to the original. Three cells at three setups, each with an A-vs-A control FIRST and its token count in its name, and a new scored/fast counter greps by LEADING DIGIT because 'DSA: 0 row-selections scored' matches any grep for the line. THE QUALITY HALF IS BLOCKED and is not substituted: paired dNLL over positions 2049+ needs M10's --ppl, so no quality claim is made for --attn dsa. SPARSE_ATTN_DEFERRED split three ways -- streaming is a PERMANENT refusal whose const now says why (vacuous below ~8.2k, and no run that long exists here), misa is a named next increment, and Glimmer's cell was never a deferral at all.
---

# Post-rewrite feature wave (M10-M19)

One section per milestone, appended by whichever track lands it. The plan is
`~/.claude/plans/let-s-start-from-the-buzzing-nova.md`; this file records what the tracks
actually FOUND, which is a different document.

## M12 — GLM speculative decode (MTP), landed 2026-08-17

**What it is.** `--mtp` draws a draft token from the checkpoint's multi-token-prediction head
and verifies it against the real model in ONE two-row pass. Row 0's logits give the true token
at `pos+1`; row 1's give the true token at `pos+2`, valid only if the draft row 1 was computed
from turns out to have been right — which is exactly what comparing row 0's answer to the
draft tests. So the verify pass DECIDES, and the emitted ids are the greedy ids either way.

### What was already there, and what was missing

Everything except the engine. The head is in the artifact in both formats (`L78.vq3`,
`L78.i4`, plus all twenty of its tensors in `resident.safetensors` — verified by reading the
safetensors header, not by trusting the manifest). `MAXROW = 2` and every scratch buffer,
`argmax_rows`, `Rows { pos, nrow }` and the pool's `slots = top_k * MAXROW + n_shared` were
already the two-row shape. **The rows dimension cost nothing to spend: not one buffer, kernel
or bound changed width in this milestone.** That was the bet M4 made and it paid.

### Three findings the port produced

**1. The head's KV row 0 was uninitialised device memory in the reference, and still would
have been here.** The head's element at position `p` consumes `(h_{p-1}, emb(t_p))`, so
position 0 has no element and nothing ever writes that row — yet `attend` reads `0..pos+1`
uniformly and therefore reads it on every single draft. `hipMalloc` does not zero. It could
never change OUTPUT (a draft is a proposal; the verify pass decides), which is why it survived
a shipped 1.108x in the old tree, but a non-finite value there reaches `top1_prob` through the
head's logits and `argmax_rows` would fail the whole run on it. Fixed by zeroing the head's
three KV slabs at allocation — a defined constant instead of the allocator's leftovers.

**2. `--mtp` with `--trace` is now refused, and it is a content argument rather than an
exclusivity one.** A v2 trace records the routed-expert access stream for the offline
residency sim. Under speculation the draft head's 8 picks appear in it as a real layer's, and
a REJECTED draft's picks are recorded for a token the run never decoded — a stream no
sequential decode can produce. The reference engine refused the pair too; the reason written
down here is the one that survives the question "why not just filter layer 78 out?".

**3. The GLM pin over-reserves ~465 MiB on every run, `--mtp` or not.** `resident_bytes` takes
the WHOLE of `resident.safetensors` as its total, and that file carries the MTP head's tensors
whether or not the run places them — `eh_proj` alone is `[6144, 12288]` f32. `DeviceTier::new`
allocates the total, so those bytes come out of the expert pool. NAMED AND NOT FIXED here:
making the total per-tensor would move the partition of every existing GLM run, which is a
baseline change and belongs in its own commit measured against
`docs/measurement/baseline-2026-08-16.md`.

**4. The accept arm drafts one KV row past the verify pass that fed it, and `old:` never
guarded it.** On an accepted draft the head must produce TWO elements — the filler at `pos+1`
that the accepted jump would otherwise leave as a hole, and the real next draft at `pos+2` —
so it is a two-row head pass at `pos+1` needing `pos + 3 <= max_ctx`, while the verify pass
that produced it needed only `pos + 2`. `--bench`'s door admits `--ctx == prompt + ngen`,
which is the value its own refusal message teaches a user to compute, so a run at an exact fit
aborted on its FINAL accepted step and threw away a completed decode. `old:src/gpu.rs:3261`
has the identical unguarded call and never met the case, because it had no door shaped like
this one. Found by review, not by running. `next_draft` now declines rather than failing —
correct rather than merely safe, because at that point the loop has at most one token left and
a draft that cannot be spent leaves no hole to fill.

### Two measured facts from the reference that this port preserves

- The head's entry is `x <- eh_proj·[enorm(emb(tok)) ‖ hnorm(h)]` with **the embedding half
  FIRST**. Not documented anywhere in the artifact; measured at 53.5% acceptance in that order
  and **0.0%** swapped, over 63 drafts. The 0% arm is what makes 53.5% readable as "the head
  works" rather than "the metric is loose".
- **R = 2, not 3.** Chained depth-2 drafts accept at 4.4% on this artifact (GLM-5.2 ships
  `num_nextn_predict_layers = 1`), so a three-row pass verifies 1.535 tokens against 1.559 for
  two — more rows for fewer tokens.

Both are the REFERENCE ENGINE's numbers. Neither has been re-measured in this tree.

### The economics, which are a hypothesis under test

A two-row verify pass launches the UNION of both rows' expert picks — ~14.5 against 9,
measured, so 1.61x the weight reads — and the blended verify cost is 1.53x, putting break-even
near **53% acceptance** against a measured 42–54%. That is why the confidence gate exists at
all: ungated, the reference measured **0.93–0.95x**, a LOSS. At `--mtp-min-conf 0.8` it
measured **1.108x** with byte-identical output. `--mtp` therefore ships OPT-IN in this commit;
the default flip is owner decision Q4's, behind a >=1.05x gate measured HERE.

### One thing that may move the reference's numbers

The head's KV row 0 is now a defined ZERO entry where the reference had allocator leftovers,
and `attend` reads it on every draft. Every draft therefore attends over a phantom position
whose key scores 0 and whose value is 0 — output-neutral, strictly better than reading
garbage, but a different head input distribution than either the reference had or a
contiguous packing would give. **Do not assume 53.5% acceptance or 1.108x reproduce
numerically.** That is one more reason the economics gate has to be measured in this tree.

### What the review round changed

Three read-only reviewers (correctness, simplicity, project-standards) read the diff before it
was offered. The record is `docs/measurement/gate-red-proofs.md` §7f; the summary is that the
two things they caught that the tests could not were **a claim** and **a boundary**:

- the HIGH context-ceiling abort above, which no existing cell reaches because the smoke runs
  32 tokens into a 4096-token context;
- `top1_prob`'s comment asserting a guarantee `argmax_rows` does not give — this repo's named
  most common finding, found by reading the claim against the code it described.

The simplicity pass removed a parameter and a runtime cross-check by making the pin's `mtp`
`Option` carry the gate threshold: "the head is placed" and "this run speculates" are one
startup answer, and holding them apart bought only something to check.

### MEASURED ON DEVICE 2026-08-17 (coordinator's run) — every number carries its token count

**The head works, and better than the plan's own hypothesis.** `--bench 512`, `--mode int3-vq`,
`--attn dense`, `--mtp --mtp-min-conf 0.8`:

| | measured, at 512 generated tokens |
|---|---|
| placement | `MTP head placed: layer 78 rides the routed pool like any other MoE layer` |
| acceptance | **238 / 337 drafts = 70.6%** |
| tokens per pass | **1.519** over 337 passes (= 512/337, so the count is self-consistent) |
| drafts speculated | 195 / 337 = 57.9% at `min_conf 0.8` |
| draft cost `d` | **24.7 ms/draft**, 3.4% of a 720.9 ms pass |

**The gate reads a real signal**, which is the question the histogram exists to answer, and the
separation is sharper than the reference engine's:

| bin | accept | n |
|---|---|---|
| `p0.8+` | **89%** | 195 |
| `p0.6+` | 56% | 61 |
| `p0.4+` | 40% | 48 |
| `p0.2+` | 35% | 31 |

70.6% overall against a ~53% break-even, and 89% in the bin the gate actually speculates on.
Note what that does to the plan's framing: the *risk register* listed "GLM MTP acceptance below
break-even on this artifact (42–54% vs 53%)" as risk 3. **On this artifact, at this length, it
is not below break-even.** The gate is still the shipped configuration, because the bins below
0.8 sit at 35–56% and would each be a loss.

**Losslessness: PASSES at 32 generated tokens. UNPROVABLE at 512.** The 32-token pair is
byte-identical with and without `--mtp`, headers correctly recording `mtp=0.8` against
`mtp=off`. The 512-token pair differs — and the control run says that is not MTP's doing: **two
no-MTP runs at 512 also differ from each other** (496 of 512 ids, first divergence at position
13), and the OUTLIER of the three is a run with speculation off. Both the `--mtp` run and the
second no-MTP run reproduce the 32-token ids at 0 of 32 differences. So GLM decode does not
reproduce itself at that length, and *no* "identical with and without `--mtp`" gate can pass
there, whatever `--mtp` does. Not a rewrite regression and not the ROCm upgrade: the old-tree
binary diverges too (247/512, first at 265), and a quiet box still gives 61/512 (first at 452).

**The 1.108×-class speedup is NOT measured.** Every timing arm of that session was contaminated
— two runs with identical flags came in at 1.27 and 0.48 tok/s under CPU/NFS contention — so
the quiet-box measurement is owed and `--mtp` stays OPT-IN. Owner decision Q4 conditions the
default flip on proven byte-losslessness AND ≥1.05×, and BOTH halves are currently open: the
first blocked on the determinism fix (`wave/fix-glm-determinism` owns the root cause; the record
is `glm-nondeterminism.md` on `wave/m10-spine`), the second simply unmeasured.

**What the measured inputs PREDICT, stated as a prediction.** With `g = 195/337 = 0.579` of
passes verifying, a draft costing 24.7 of 720.9 ms, and the reference engine's measured verify
multiplier `c = 1.53` — that last number is `old:`'s and was NOT re-measured here — a
sequential pass works out at 532.8 ms and an MTP pass at 474.6 ms/token, i.e. **≈1.12×**. That
lands on top of `old:`'s 1.108× from completely different intermediate numbers, which is
encouraging and is still not a measurement. It is written down so the quiet-box run has
something to falsify.

### The default-flip commit, prepared and NOT made

Owner decision Q4's flip is one line — `#[arg(long)] mtp: bool` becomes
`#[arg(long, default_value_t = true)]`, plus its `--no-mtp` counterpart and the legality/smoke
labels — and it is deliberately not in this branch. Both of its conditions are open (32-token
losslessness is not 512-token losslessness, and the speedup is unmeasured), and a flip that
landed on a prediction would make every subsequent recorded command line carry a default
nobody had evidence for. **The follow-up is named here rather than left implicit: `M12b —
default-on flip`, gated on (a) `wave/fix-glm-determinism` landing and the losslessness cell
passing at 512, and (b) a quiet-box tok/s pair showing >=1.05x.**

### Status: host-complete, one gate paid, two owed

See `docs/measurement/gate-red-proofs.md` §7 for the gates proven red. What remains owed:

1. **The 512-token losslessness gate — blocked, not failing.** It cannot pass until GLM decode
   reproduces itself at that length; the owner has accepted determinism as a hard blocking
   requirement and a dedicated agent owns the root cause. **The gate is deliberately NOT
   weakened to make it pass**, and the 32-token green is reported with its token count attached
   rather than as "losslessness holds".
2. **The economics gate — unmeasured**, needing a quiet box. `--mtp` ships opt-in until then.
3. **Two claims with no gate at all** (the pin's artifact-presence refusals, and the head's
   layer→file mapping in `read_spec`) — see §7h.

**The lesson for every later gate in this wave, cheap now:** a byte-identity claim about GLM
decode must state the token count it was measured at AND carry an A-vs-A control arm in the same
cell. This round spent a GPU session discovering that; M13's `dsa ≡ dense` cell is written that
way from the start.

## M13 — GLM DSA sparse attention, host-complete 2026-08-17

**What it is.** `--attn dsa` selects the rows attention reads using the checkpoint's own trained
lightning indexer, instead of reading the whole causal prefix. The weights were on disk the
whole time (`indexer.safetensors`, 209 MB, 147 tensors = 21 full layers x 7), the kernels
survived the rewrite oracle-scored, and `glm/pin.rs` deliberately `skip`ped them. The plug point
was one `std::ptr::null()` — the attend kernel's dense fast path — in `glm/attn.rs`.

### The one design decision worth arguing

**Selection is batched PER ROW inside one layer, and that is why M12 came first.** A two-row
speculative verify pass carries positions `pos` and `pos+1`, so the lower row can still be at or
below `index_topk` while the upper has just crossed it. They cannot share a row set. The
reference engine met this as a panic and fixed it by selecting per row; porting it in that form
means `--mtp --attn dsa` works the day dsa lands rather than after a second retrofit. The plan
predicted this ordering would pay and it did — nothing in `mtp.rs` changed for M13.

### The trap, and what was built to get around it

`--attn dsa` has an **exact** dense fast path at `nt <= index_topk`: selecting `topk` of
`nt <= topk` positions is every position, so the engine attends the whole prefix and the
arithmetic is bit-for-bit the dense arithmetic. `index_topk` is **2048** on this checkpoint.

So every short dsa run measures the dense path, and every short `dsa == dense` comparison is
green for free. And the obvious fix — run past 2049 — is closed twice over: GLM decodes at a few
tokens per second, so it is hours of sole-tenant GPU per arm, **and** GLM decode does not
reproduce itself run to run at 512 tokens (see M12 above), so an ids-identity gate is unprovable
at any length that long whatever the row set does.

`tests/shadow-artifact.sh` is the way through: symlink all 158 entries of the 660 GB artifact,
rewrite ONE manifest field (`index_topk` 2048 → 8), and selection becomes real at 32 tokens —
which is a length where the engine *is* reproducible. Both arms share every weight byte, so
their id dumps are comparable by construction. The script resolves `manifest.json`/`config.json`
with the same precedence the engine does, and **refuses a field that is not already present**:
a typo'd name would otherwise produce a shadow identical to the original and a cell that tests
nothing. Verified — only `index_topk` differs, and `index_topkk` exits 1.

What a shadow does NOT gate: quality. It changes the model's own selection width, so a dNLL off
a shadow is about the shadow. It gates MECHANISM — that selection engages, that it survives
batching, and that MTP over it is lossless.

### Three cells, three setups, each with its control and its token count

| cell | artifact | claim | what makes it non-vacuous |
|---|---|---|---|
| 1 | real (`topk` 2048) | `dsa ≡ dense` at 32 tokens | asserts the engine SAYS it selected nothing, so the identity cannot be misread as "selection is lossless" — it is the entry risk, that placing 209 MB and running the key projection every token perturbs the dense path nowhere |
| 2 | shadow (`topk` 8) | selection ENGAGES at 32 tokens | greps a LEADING DIGIT (`DSA: [1-9][0-9]* row-selections scored`), not the line — `DSA: 0 …` matches any grep for the line itself, which is the exact false-green M12's gate was caught on this round |
| 3 | shadow | `--mtp --attn dsa ≡ --attn dsa` at 32 tokens | both arms asserted demonstrably active: gate speculated > 0 AND selections scored > 0 |

Every one runs an **A-vs-A control first**. That is the M12 lesson applied before it could cost
anything: a cell that cannot tell "the change moved the ids" from "the engine moved the ids" is
not a gate.

### The quality gate, pre-registered now so it is not designed around its own result

M10's `--ppl` producer is merge-ready, so the shape is written down BEFORE the numbers exist —
copying the one the M10 track's own `p4` cell just ran green:

- **Paired dNLL, `dsa` against `dense`, WITH a control arm** (dense-vs-dense over the same
  corpus), and the CONFIDENCE INTERVAL reported rather than a point estimate. The precedent:
  budget CI [-0.00792, +0.00119] against control CI [-0.01017, +0.00167], both containing zero
  over 762 positions at a 0.00592-nat noise half-width. The control is what says the interval's
  width is the harness's noise floor and not the feature's effect.
- **Positions 2049+ only**, on the REAL artifact. A shadow-artifact dNLL is a number about a
  model with an 8-row selection width, so it cannot answer this; the shadow gates mechanism and
  says so.
- **An underpowered null is reported INCONCLUSIVE, not as a pass.** Also the M10 track's
  precedent, from the same session: its `tf` cell came back SE 0.02300 against a 0.00995-nat bar
  and correctly refused to call that green, naming the ~1074 tokens it would need. `dsa` is a
  row-selection approximation, so if its interval straddles zero at low power that is absence of
  evidence, and `tests/ppl-corpus-5000.txt` is the answer rather than a rounded claim.

Pre-registering it costs nothing today and removes the one degree of freedom that makes a quality
gate unfalsifiable — choosing the band after seeing the estimate.

### What is BLOCKED, and it is the quality half

`dsa` above `index_topk` is an approximation, so the honest gate there is **paired dNLL over
positions 2049+**, and that needs M10's `--ppl` teacher-forcing path, which is not in this tree.
Reported blocked rather than substituted: a shadow-artifact dNLL would be a number about a model
with an 8-row selection width, and an ids comparison above the threshold would be measuring
GLM's non-determinism. No quality claim is made for `--attn dsa` in this milestone.

### Also landed

`SPARSE_ATTN_DEFERRED` is gone, split three ways because it was one sentence describing three
different situations, and two of them became false the moment dsa landed. `--attn streaming`
stays **permanently refused** (owner Q3) and its const now says *why* it is permanent rather
than calling it deferred: the selection is vacuous below sinks+window (~8.2k tokens), so a
shorter run passes for free and a longer one does not exist on this box. `--attn misa` is an
ordinary next increment and says so. Glimmer got its own const: 39 of its 52 layers already
select with the model's own trained window, and both indexer selections score against weights
its checkpoint does not ship — so it was never a deferral at all.
