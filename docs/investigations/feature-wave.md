---
status: live
scope: engine
verdict: M12 GLM speculative decode WORKS AND IS MEASURED, and its headline gate is BLOCKED rather than failing. On device 2026-08-17 at --bench 512: 238/337 drafts accepted = 70.6% against a ~53% break-even, 1.519 tokens/pass, the confidence gate separating cleanly (p0.8+ accepts 89% of n=195, the bins below it 35-56%), draft cost 24.7 ms = 3.4% of a 720.9 ms pass. Losslessness is byte-identical AT 32 GENERATED TOKENS and UNPROVABLE AT 512 -- not because of MTP: two no-MTP runs at 512 also differ from each other (496/512, first at position 13) and the outlier is a speculation-OFF run, so no ids-identical gate can pass at that length; owner has accepted GLM determinism as a hard blocking requirement and a separate agent owns it. The >=1.05x half of owner decision Q4 is UNMEASURED (every timing arm was contaminated: two identical runs at 1.27 and 0.48 tok/s), so --mtp ships OPT-IN and the default flip is a named follow-up. Predicted ~1.12x from the measured g and d plus old:'s unverified c=1.53, written down to be falsified. The head rides checkpoint layer 78 through the ordinary MoE path and the two-row verify pass cost the MAXROW dimension nothing. Three port findings: the head's KV row 0 was uninitialised device memory in the reference and is now zeroed; --mtp with --trace is refused because a rejected draft's picks would enter the residency capture for a token never decoded; and the GLM pin over-reserves 451.5 MiB on EVERY run (eh_proj is 288.0 MiB of it), named here and deliberately not fixed inside a feature commit. Review caught a HIGH defect inherited verbatim from old: -- the accept arm's two-row draft needs one KV row more than the verify pass that fed it, so a run at --ctx == prompt+ngen aborted after a full decode. The standing lesson: a GLM byte-identity claim must state its token count and carry an A-vs-A control arm in the same cell.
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
