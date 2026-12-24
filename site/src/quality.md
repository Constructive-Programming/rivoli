# Quality gates

<div class="rv-card">

**Every claim is a gate that can go red, and a gate is proven able to fail before its
pass is believed.** A check that has never failed is not evidence. A check that can
silently examine zero items is not a check.

</div>

## Test-first, against first-party references

- **Anchors come first.** Golden outputs come from the model's own reference stack, never
  a transliteration. They are vendored with self-describing pins and gated by a defect
  matrix: every planted defect must turn the gate red where it should.
- **Tolerances carry provenance.** They are measured from fp32 floors on at least two
  weight draws *before* the kernel exists. A tolerance picked to make a kernel pass is not
  a tolerance.
- **Red proofs are recorded.** Every new gate ships with a run that shows it failing.

## What runs

| gate | checks |
|---|---|
| duplication (jscpd) | zero clones of five lines or more, in the Rust and the shell gate scripts, on every build |
| CodeScene | 10/10 across the whole tree |
| line caps | 1200 lines hard, 800 soft |
| clippy, warnings | denied as errors workspace-wide |
| feature matrix | each build cell has its pinned feature set, and the deviceless build pulls in no device code |
| parity | greedy token ids identical to the pinned first-party reference; for the Qwen models, scored windows inside the equivalence band instead, and for Qwen4-35B-A3B every greedy reply may leave the reference only at a near-tie |
| perplexity gates | paired per-token NLL inside a pre-registered equivalence band |
| smoke | per model, the CLI end to end: refusals, pinned decode ids, a live serve round trip with streaming |
| long context | for the Qwen models, a prompt of a million tokens is prefilled and a planted number returned exactly |
| lossless speculation | `--dspark` emits exactly the ids of plain greedy decoding |
| prompt store | a prompt state restored from Postgres continues exactly as the in-memory one |
| reference provenance | for the W8A8 references of the Qwen models, the scripts that made them are in the tree and match the hashes the references carry |
| bit-identity | every kernel ported from HIP C++ byte-identical to its predecessor |
| kernel census | every launcher has an oracle and a production caller |
| invariant registry | every documented invariant has a test, and the reverse |
| docs registry | every doc carries status, scope and verdict |

A duplication finding is fixed by factoring the code, and by nothing else. Renaming,
rewording or reordering code until the match breaks is a defect even when the build is
green, and an exemption marker is a project decision, not an author's: the number of
exempt regions is counted by a test. So is the number of comments that mention the
duplication gate. That count may only fall, because factored code needs no comment
explaining itself to the gate.

## Measurement discipline

- **The GPU is sole-tenant.** Every device run takes a lock and samples a contention
  witness. Any arm with another tenant present is discarded.
- **Quality is ranked on paired dNLL**, never on a perplexity column. An interval that
  straddles zero is inconclusive, not a pass.
- **Run the A-vs-A control.** Some streaming configurations are not bit-reproducible, so
  the noise floor is measured per arm. A difference below it is not a measurement.
- **An unwitnessed number is unciteable.**
