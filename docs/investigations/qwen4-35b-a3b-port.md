---
status: live
scope: qwen
verdict: BUILT, AND GREEN ON EVERY DEVICE GATE, THE 1M ONE INCLUDED; merged to main 2026-12-24 at cf88d82. Qwen4-35B-A3B (HF qwen4_moe, 40 layers = 10 x (3 gated-delta linear + 1 indexed sparse attention), 256 experts top-8, FP8 checkpoint Qwen/Qwen4-35B-A3B-FP8 @ 96ea0a8503cae69ab63ba4710bce595e50d2998e) runs on the Qwen3.8-Flash-Next arm as a second Arch variant. What is its own: a tiktoken vocabulary, a segment-wise chat encoder and reply parser, F32 scale grids, native 1M positions without YaRN, and the first-party W8A8 activation rule for the routed experts (fp32 amax/448 per row per 128-wide tile, two new kernels); the sibling keeps its own rule. On the tree synced with main: parity against first-party W8A8 with an fp32 pipeline (10,200 positions inside +-ln(1.01), and every greedy split at a near-tie of the reference; longer text is NOT id-identical, only the 32-token reference prompt is), smoke, determinism at 100, 40 and 20 GiB, P4 byte-identical between 20 and 100 GiB over 773 positions, long context at 32k and at 1M (1,035,079 tokens prefilled in 38,829 s, needle exact). Speed at 64 tokens, every expert resident: 25.6 tok/s, and 32.9 with --mtp, which drafts with the checkpoint's own extra layer and emits the same ids on every prompt tried; streaming at 20 GiB 20.7, and 26.1 with --mtp, since the experts moved to the shared evicting pool (13.7 and 13.5 before it; Round 28). The reference stack is torch 2.14.1+rocm7.2 with triton-rocm 3.8.0, because the pinned Hub kernel does not compile on triton-rocm 3.9.0. The scripts that made the references are vendored byte for byte and held to the stamps. Owed: the qdq mechanism probe. Open owner items are in section 14; the round log at the end holds the evidence.
---

# Qwen4-35B-A3B (`qwen4_moe`): the port plan

**Sections 1 to 14 are the plan as it was made, with dated corrections; the evidence is the round
log, §15.** (CORRECTED 2026-12-23: this said that nothing of the engine is built.)
A number carries a kind: READ (opened
in the primary file or on this box; scouting READs were reproduced by an independent skeptic,
later ones name their log, or the command and date), DERIVED (arithmetic shown or regenerable, source named), LEAD (not
a measurement of this box) or INHERITED (quoted from a registered doc, a fixture header or a
commit body, source named, not re-measured here). Each number is stated once, where it is
labelled: identity in §2, census in §3, fit, budgets and horizons in §4, and otherwise in the
one row that owns it. Elsewhere the text cites the section. Line counts are `wc -l` at the base
commit (§11). A number becomes citable when the gate named beside it recomputes it in tree.

Owner direction, 2026-12-09: Qwen4-35B-A3B is the next model, and its delivery uses the
experience of DeepSeek-V4.1-Flash-1017 (`v41-port.md`). That record is §9: V4.1 reached `main`
fast by building the arm first and the scoring gates never, and its defects were found one at
a time, by running the converter on the real checkpoint, the real artifact or a real client
(§9). This plan keeps the speed levers and puts the gates in front.

Provenance. Scouting pass, 2026-12-10, deviceless: `/var/cache/rivoli/scratch/qwen4-35b-work/`
(`understand/result.json`; the census regenerates with `python3 -I census.py` in `census/`;
the Hub's non-weight files are in `/var/cache/rivoli/scratch/qwen4-35b-ref/{bf16,fp8}/`).
Review of the first draft, same day: nine lenses, each finding re-checked by a skeptic, in
`review/findings-full.md`, with the coordinator's rulings in `review/rulings.md`. Paths below
that begin `q0/`, `review/`, `understand/` or `verify-math-attn/` are under that directory. No code and
no standing gate reads a scratch path; this doc cites scratch as provenance, and stage Q0b
vendors what the gates need. The one comparison that reads scratch is the sibling baseline
(G0 against G0', §11), whose kept files are identified by sha256 in the worklog.

The W8A8 work (D2) has its own scratch root, `/var/cache/rivoli/scratch/qwen4-35b-w8a8/`
(`$W` in §14): the Hub kernel tree fetched as data at its pinned commit
(`hub-kernel/3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8/`, 38 files) with its sha256 list
(`hub-kernel/sha256-3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8.txt`), the venvs, the probe
outputs (`probes/out/`) and the design of record (§14). Goldens generated there are vendored
(§14 O4(d)); no gate reads that root.

**Decisions (2026-12-10, owner).** Recorded verbatim; §5 carries them through the plan.

- **D2 = "First-party W8A8"** (the first-party W8A8 route, §14): the engine implements the checkpoint's
  declared dynamic activation scheme; the oracle is the first-party GPU W8A8 path of
  transformers v5.27.0; goldens are generated once on the device and vendored; at least one
  new kernel; intake ladder item I2 reopens; a kernel lane opens.
- **Hub kernel consent = "Yes: pinned, read first"**: fetch
  `kernels-community/finegrained-fp8` once at pinned commit
  3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8; read it as data and hash-pin it before the first
  run; run with HF_HUB_OFFLINE=1 in a scratch venv (ROCm torch + triton) under the GPU flock
  and lease; nothing else from the Hub executes; if the kernel cannot run on gfx1151, the
  coordinator returns with options.
- **D3b = "Yes, sandboxed"**: execute only the hash-pinned `encoding_qwen4.py` (sha256
  65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7) in the bwrap form already
  written in plan §5.
- **D7 = "Keep working until parity green"**: no merge offer while dNLL parity is red.
- The rebase onto the new `origin/main` was delegated and done: base is 3f3f9d2.

**Coordinator rulings (2026-12-14)** that shape this revision: stage QX is deleted (no
consumer); QR's oracle is the GPU W8A8 path with an A-versus-A control; engine-recorded pins
are taken only after parity is green; D7's option (a) is removed and no early merge request
is made, not even for the pre-work shrinks; the sibling keeps its activation rule and does not
share this member's parity status, and is proven unmoved by G0/G0' plus a "rule leaks into
the sibling" plant; Q2's CPU tiny-config anchor still covers the non-expert operators and the
routed-expert anchor is device-generated; red-proof sections are §41 (pin gate), §41-decies (oracle
anchor) and §42 (new kernels) of `docs/measurement/gate-red-proofs.md`.

## 1. What kind of port this is

**A member admission, not a new architecture.** Three independent readings agree:

- **Config.** `text_config` against the vendored sibling (`qwen-reference/config.json`): 15
  changed values, 0 added keys, 0 removed keys (READ). Every non-identity check of
  `QwenTextConfig::validate` holds on the new values; only the root pair
  (`crates/artifact/src/qwen_config.rs:326-337`, the `impl<M: QwenMember> ArchConfig for
  QwenWrapper<M>` block, `ensure_root_pair` at `:333`) and the text `model_type`
  (`ensure_text_half`, `qwen_config.rs:341-351`) refuse. (CORRECTED 2026-12-15: the earlier
  anchors `qwen_config.rs:303-307` and `validate_descent`, `:344-345`, predate the member
  wrapper; the lines above were read with grep on the tree at 857d775.)
- **Tensors.** The FP8 repo's name-pattern families are exactly the sibling census's: none
  added, none removed, no status or rank difference (READ from every shard header; counts in
  §2 and §3). One dtype differs: the routed scale grids (§3).
- **Reference code.** At the pinned tag (§2), `modeling_qwen4_moe.py` is
  `modeling_qwen4_exp.py` after the rename: 79 of 82 top-level statements are byte-identical
  and the one code difference is an MTP load-ignore regex (READ).

The house rule therefore decides the shape (D1, §5). The 33 launchers the Qwen arm calls
(READ) are dimension-generic: every width is a field of `Dims` built from `QwenTextConfig`.
The generic claim depends on one width equality that nothing checks today,
`ple_embed_dim == hidden_size` (`crates/engine/src/qwen/geometry.rs:268` against
`crates/engine/src/qwen/engine.rs:378`); Q4 adds the `ensure!` with its argument and its
plant. One text-path
arithmetic is new for this member, the routed experts' activation rule (D2): the design of
record adds two kernels for it (§14 E2, E4), so the launcher count becomes 33 plus those two.
Everything else is dimension-generic, and a parallel set of files would be a jscpd clone of
the sibling by construction.

What IS new. This model's values are READ from `config.json` at the pinned revision; the
sibling's are INHERITED from `docs/measurement/qwen-reference/`.

| surface | sibling (Qwen3.8-Flash-Next) | this model | consequence |
|---|---|---|---|
| root identity | `qwen4_exp` / `Qwen4ExpForConditionalGeneration` | `qwen4_moe` / `Qwen4MoeForConditionalGeneration` | a second `Arch` variant and a member-parameterised spelling check |
| tokenizer | HF `tokenizer.json` BPE, NFC normalizer | tiktoken rank-BPE, positional special slots, no normalizer, no BOS (§2) | the existing tiktoken loader reads these files without error and WRONGLY: it applies Kimi-K3's slot count, pattern and caps |
| chat encoding | jinja template, string then tokenize | `encoding_qwen4.py`: segments tagged allow-special, tokenized one by one | string-then-tokenize cannot reproduce the ids; a new encoder, a segment door and a reply parser |
| expert scale grids | BF16 | F32, a different grid shape (§3) | `convert_qwen`'s `add_widened` opens grids as BF16 and refuses |
| converter aux files | root `tokenizer.json`, `chat_template.jinja`, a `chat_template` key | none of the three at the root | a per-member aux contract |
| census | one `include_str!` TSV | a different name population (§3) | a per-member census |
| positions | a native limit below the ceiling, reached through YaRN | the ceiling is native, `rope_type: default` (§4) | the context ceiling becomes member data; the device Default RoPE kernels run above the sibling's native limit for the first time |
| head ratios | GDN value:key 3, GQA group 12 | GDN value:key 2, GQA group 8 | every Qwen fixture and anchor uses the old ratios |
| n-gram rows | 160 wide, 2,500,012 rows per shard | narrower and fewer (§3) | new constants; the sibling's "rows do not divide the tile" argument no longer holds |
| n-gram table scale | BF16 `0x3951` | a different BF16 value (§3) | the scale is per checkpoint and is read from the artifact, never carried |
| residency | 172.8 GiB, streams | fits resident (§4) | P4 and P6 need a budget that streams (§4) |
| expert activation rule | power-of-two-ceiled scale with a 1e-4 amax floor (the engine's rule; it equals no first-party path) | fp32 `amax/448` per row per 128-wide tile, divisor floored at 1e-12, bf16 SwiGLU (§14 E1) | two new kernels, a kernel lane, a per-member rule at the expert sites (§14 E3), device-generated goldens |

What does NOT transfer from the sibling: no golden, no tap and not its activation rule.
Tolerances are not carried either; they are re-measured under the new pin for provenance
(Q2, §14 O5).

## 2. Identity and pins

| what | value | kind |
|---|---|---|
| convert source | `Qwen/Qwen4-35B-A3B-FP8` @ `96ea0a8503cae69ab63ba4710bce595e50d2998e` | READ (Hub API, 2026-12-09) |
| bf16 twin | `Qwen/Qwen4-35B-A3B` @ `c93e56b88723044caa5fb44d752795e41f7a0cc8` | READ |
| license | Apache-2.0, ungated | READ |
| FP8 payload | 33 shards, 109 name-pattern families; tensor and byte totals in §3 | READ (headers; the byte total equals the index's `total_size`) |
| bf16 payload | 113,646,523,896 B, 1,466 tensors, 100 families (experts fused per layer) | READ |
| first-party reference | `huggingface/transformers` tag v5.27.0 = `dbe0f7546e32e2dc3fdc19123b303289908d2e90`, `src/transformers/models/qwen4_moe/`; modeling blob `24925750f88ca2b5887164335cdaf8fa989c921e` | READ; the tag is a choice (§12, "The reference tag") |
| first-party W8A8 kernel | `kernels-community/finegrained-fp8`, branch v4 (the tag selects it by `"version": 4`, `integrations/hub_kernels.py:358`, not by commit), commit `3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8`, 38 files, every one hash-equal to the scratch sha256 list (Provenance, above). The sources are not vendored; the hash list is, as `finegrained-fp8-3c8fcc86.sha256` (§14 O4(d)), and the commit pin is enforced by the `LOCAL_KERNELS` path to the hash-verified tree and the hash preflight (§14 O1), not by transformers | READ 2026-12-14 (arm p2-t38, 38/38) |
| reference stack of record | `$W/venv-t38`: torch 2.14.1+rocm7.2, triton-rocm 3.8.0, transformers 5.27.0, kernels 0.19.1 (full list and lock, §14 O1). On torch 2.15.0+rocm10.0 with triton-rocm 3.9.0 the unmodified kernel loads but does not compile: a rank check new in Triton 3.9.0 rejects `b_s[None, :]` (hub `batched.py:156`). The stack change is disclosed to the owner and unanswered (§14, Owner items 1) | READ 2026-12-14 (arms p2, p2-t38) |
| tokenizer | `tiktoken.model`, LF form, 4,579,414 B, sha256 `8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd`; 248,044 ranks + 276 positional specials = 248,320 ids | READ |
| stop ids | `[248046, 248044]` (`generation_config.json`) | READ |
| first-party chat ids shipped | one conversation of 36 ids in `README-tokenizer.md` (lines 49-86): an effort-high system turn, one user turn, the generation prompt. It ends `<\|im_start\|>assistant\n<think>` (last id 248068) and holds a `<think>` typed in user text as the ordinary tokens 361, 26003, 29 | READ |
| hot source | `/var/db/rivoli/qwen4-35b-a3b-fp8-src`: 55 files, 60,201,793,218 B, every file hash-equal to the Hub tree listing at the pinned revision (sha256 for the 35 LFS files: the 33 shards, `tiktoken.model` and `tokenizer-compat/tokenizer.json`; git blob sha1 for the other 20) | READ 2026-12-10 (`q0/verify_tree.out`, `verify_rc=0`) |
| cold source | `/swarm/storage/ai/rivoli/qwen4-35b-a3b-fp8-src`, rsync exit 0, same byte total, `.cache` excluded; the cold copy was re-hashed 2026-12-23 and equals hot, file by file | READ 2026-12-10 |

**The FP8 repo is the convert source.** The bf16 repo packs experts as one fused
`mlp.experts.gate_up_proj` tensor per layer with no scales, which fits neither the converter
nor the expert pool, and the frontier plan's standing decision is to consume the vendor format
as shipped (`frontier-flash-models.md` §3.1).

**The tokenizer trap, closed before any weights moved.** The two repos ship different
`tiktoken.model` bytes (the bf16 file is 4,827,458 B, READ). They are one vocabulary with
different line endings: CRLF-to-LF of the bf16 file is byte-identical to the FP8 file (READ).
The port pins the FP8 LF file and records the bf16 hash as its known twin.

**`tokenizer-compat/` is not used.** The checkpoint also ships `tokenizer-compat/` (an HF
`tokenizer.json` and a Jinja template). It is not used and not copied into the artifact:
`README-tokenizer.md:5`, `:147` and `:216` declare it compatibility-only and non-reproducing
for ids, and it spells a reserved token as plain ids where the native vocabulary has one id
(`<|reserved_token_248100|>` is 13 ids there; READ, one token measured,
`understand/corrections.md`). Q4's no-`tokenizer.json` gate is what enforces this.

**Vendored set (Q0b).** Directory `docs/measurement/qwen4-35b-a3b-reference/`. Upstream files
are stored byte-exact, CRLF preserved. The five that are prose, code or a licence upstream
take the suffix `.upstream`, so nothing under `docs/` is a `.md` without front matter or a
file a tool would execute or scan as source, and the licence is not read as this repository's
own (MIT, `Cargo.toml`). Bytes and git blob oids are READ from the Hub tree listing saved at
fetch time (`/var/cache/rivoli/scratch/qwen4-35b-ref/fp8/TREE.json`): an identity the
vendoring hand did not compute from the vendored file.

| upstream file | bytes | Hub git blob oid | stored as | consumer |
|---|---:|---|---|---|
| `config.json` | 62,190 | `7ee2e3fb7c53edae755b8602eacdd29c92c2c283` | same name | lanes A, B, E |
| `generation_config.json` | 201 | `8fd7f7dbbded6006f8dd45e83fca0bafe48f4a04` | same name | lanes A, E |
| `tokenizer_config.json` | 7,334 | `2b41c8b4e2d42db09607c728785cb5e2bb47b60a` | same name | lane D |
| `tiktoken.model` (LFS) | see above | LFS pointer blob `6ad2963dd9f38d8e16b938bba796400d4c58aff5`: the 132-byte pointer, not the content (READ, `TREE.json`). The content's identity is its LFS oid, the sha256 in the table above; its own git blob hash is `381004fe6d751d5f537671b5ca1d458dc061a912` (READ 2026-12-10, `git hash-object --no-filters` on the fetched file) | same name | lane D |
| `README-tokenizer.md` | 7,431 | `109b640233124ac245ae381c287fe2cbb6dbda92` | `README-tokenizer.md.upstream` | lane D (the shipped ids are parsed from these bytes) |
| `encoding_qwen4.py` | 32,745 | `ab094b2bfaa3c499007664ae8722eeaac3740ed6` | `encoding_qwen4.py.upstream` | lane D (port source; executed only by the D3b driver, in §5's form) |
| `tokenization_qwen4.py` | 14,766 | `b2dbd06411f0e0de33f78b4f2e3bd649dc60f638` | `tokenization_qwen4.py.upstream` | lane D (read as data, never imported) |
| `qwen4_detector.py` | 7,781 | `d8513248d12ac2913c5acd0a9f47e6dd1de9b3fe` | `qwen4_detector.py.upstream` | lane D (reply parser, read as data) |
| `LICENSE` | 11,544 | `f938136e3adacfd92be087f6e113b5d6d97f678f` | `LICENSE.upstream` | Apache-2.0 notice for the vendored sources |

Generated at Q0b from the hot source's shard headers, by the scouting census script, and
vendored beside them:

- `tensor-families.tsv`, in the sibling's format. Its header carries the payload totals, the
  three I64 hash buffers and the BF16 table scale (§3), so the census test has first-party
  bytes to confront.
- `shard-headers.tsv`, **the header digest**: one line per shard with the file name, the
  header length, the sha256 of the header JSON, its FNV-1a 64 (`header-fnv1a64`, the column the
  pin gate's live half recomputes), the tensor count, and the shard's LFS oid (the
  sha256 of the whole file, from the Hub tree listing), which is what Q8's cold-copy hashes
  are compared with. It pins which headers the
  family table was derived from. The headers themselves (9,215,016 B of JSON, READ) are not
  vendored, so the census walk in CI walks a table written by the census author; the
  confrontation with first-party headers is the live header-only cell that closes Q4.

The W8A8 oracle's record lands in the same directory with the oracle anchor commit (§14 X1,
commit 2): `w8a8-anchor.md`, `w8a8-venv.lock`, `finegrained-fp8-3c8fcc86.sha256` and
`w8a8-ir/` (§14 O4(d)). The pin gate's walk refuses an unpinned file, so that commit adds
their pins; `w8a8-anchor.md` joins `anchor.md` as a name the walk exempts, argued in place.
(CORRECTED 2026-12-16, Round 15: commit 2 (`626517b`) produced no `w8a8-anchor.md`, and none of the four names above exists in the reference directory at HEAD. The W8A8 record is the W8A8 section of `anchor.md`, and the anchor's red proofs are `gate-red-proofs.md` §41-decies.)

## 3. Census (FP8 source)

All READ from the shard headers, each reconciled to its file size to the byte
(`8 + N + data == size`, delta 0 on every shard of both repos).

| role | tensors | bytes | dtype |
|---|---:|---:|---|
| routed expert weights (40 layers x 256 experts x 3) | 30,720 | 32,212,254,720 | F8_E4M3 |
| routed expert scale grids, `[4,16]` and `[16,4]` (sibling: `[5,20]` and `[20,5]`, INHERITED) | 30,720 | 7,864,320 | F32 |
| n-gram table shards, `[1250028,128]` each | 128 | 20,480,458,752 | F8_E4M3 |
| n-gram table scale, `0x3BA8` = 0.005126953125 | 1 | 2 | BF16 |
| hash buffers (`layer_multipliers`, `ngram_heads_offsets`, `ngram_heads_vocab_sizes`) | 3 | 280 | I64 |
| resident (attention, mixers, shared experts, embed, head) | 891 | 5,650,704,640 | BF16 |
| **consumed (v1 text)** | **62,463** | **58,351,282,714** | |
| MTP, excluded BY NAME (35 patterns) | 1,565 | 912,139,776 | |
| vision, excluded BY NAME (21 patterns) | 333 | 893,142,496 | |
| **total** | **64,361** | **60,156,564,986** | |

Emitted on the sibling converter's file plan (DERIVED): 40 expert files of 1,536 tensors, one
file per n-gram shard, one resident file of 895 tensors; 169 files, the consumed tensor count
and the consumed bytes, because no tensor changes dtype. `modules_to_not_convert` is exact
against the headers (809 listed, 809 actual, READ). The PLE host is layer index 1
(`ple_layer_ids: [2]` is one-based, READ).

**The 282 small-body bytes have been read** (the hash buffers and the table scale; READ
2026-12-10 from the hot shards at offsets taken from each shard's own header,
`q0/read_small.out`). The three buffers equal the seed-1234 derivation, and the compare was
shown able to go red (one multiplier digit changed gives `DIFFERS layer_multipliers`,
`q0/read_small_plant.out`; the script exits 1 on that by its last line,
`q0/read_small_plant.py:56`, and the exit code was not captured in the output file). This is a
scouting read, an early warning and not the gate. The standing guards are the converter's
`confront_hash_buffers` (`convert_qwen/ngram.rs:99-124`, called at `:132`), which repeats the three
compares at convert time, and its positive-finite check on the scale (`convert_qwen.rs:284`, refusal test `:538-551`); Q4 gives
each a planted defect.

Three facts the arithmetic needs are class defaults that `config.json` does not state: the
hash seed, `norm_topk_prob = True`, and the n-gram head order. A wrong seed or head order
gathers wrong rows; a wrong `norm_topk_prob` leaves the kept expert weights unnormalised;
either still decodes fluent text (§9, row 9). The seed and the head order get a census pin
and a plant (Q4). `norm_topk_prob` is not a hash fact, so it gets the sibling's two anchor
checks at this pin (the absent-key assertion, `crates/oracles/tests/qwen_anchor.rs:276-287`,
and the top-k weight-sum fixture, `qwen_anchor_fixtures.rs:293-305`) and a Q2 defect-matrix
row: renormalisation off reddens the weight-sum assertion.

## 4. Fit, budgets and horizons

| | value | kind |
|---|---|---|
| text weights, FP8 | the consumed bytes of §3 = 54.344 GiB | DERIVED |
| box | MemTotal 124.9 GiB; GTT ceiling 116.0 GiB | READ (`/proc/meminfo`, sysfs) |
| context ceiling | `max_position_embeddings` 1,048,576, native, `rope_type: default`; the sibling reaches the same figure as 4 x its native limit through YaRN, a coincidence and not a shared rule | READ (both configs) |
| device need, every expert pinned (10,240), f32 KV | 37.1 / 38.4 / 48.5 / 83.2 GiB at ctx 4,096 / 32,768 / 262,144 / the ceiling, without `--mtp` (CORRECTED 2026-12-26, the second and the last 0.1 higher: the experts are in the shared pool, with one step's slots beside the 10,240; CORRECTED 2026-12-24, the third 0.1 higher: a step decodes up to four rows; CORRECTED 2026-12-22, each 0.1 lower: the floor had charged replicated norm rows no buffer holds) | DERIVED, held by `the_state_plus_every_expert_is_the_planned_device_need` |
| of which persistent QSA state at the ceiling | 49,671,147,520 B = 46.26 GiB: K and V 42,949,672,960 B (10 QSA layers, 2 KV heads x 256, f32) plus index keys and indexer score buffers 6,721,474,560 B | DERIVED (`layer_cache_bytes`, `crates/engine/src/qwen/indexer.rs`) |
| n-gram table | 19.07 GiB, page cache behind mmap, exempt from the pin floor (argued at `plan_pool`, `plan_partition` until 2026-12-26) | READ (§3 bytes); the placement is an INHERITED defect of the sibling |
| ceiling-context total | device need + n-gram page cache + the 16 GiB reserve the auto-sized budget assumes (`OS_RESERVE`, `crates/engine/src/seam/budget.rs:15`; it applies only when the budget auto-sizes) = 118.3 GiB of MemTotal | DERIVED |
| weights touched per decoded token | 5.64 GB, of which routed experts 17.8% | DERIVED (`understand/summaries.md`, P5) |
| sibling at the ceiling | peak GTT 115,167,449,088 B = 107.3 GiB, about 7 GiB over the script's default 100 GiB budget (`tests/qwen-longctx.sh:89`; the run's own `--max-mem` is not recorded), with no recorded explanation; prefill 82,330 s = 22.9 h | INHERITED (`qwen-flash-next-port.md:443-445` and its verdict); a streaming model, so order of magnitude only |
| P4 budgets | `PPL_MEM_A=20` pins about 4,384 experts and streams the rest (the streaming budget every streaming arm of this plan uses); `PPL_MEM_B=70` pins every expert | DERIVED (`understand/critic.md`, by the fit-perf skeptic) |
| engine horizons | more than one row tile above 512 prompt tokens (`PREFILL_ROWS`, `crates/engine/src/qwen/geometry.rs:159`); sparse selection drops blocks above 2,051 (`dense_token_ceiling`, `crates/engine/src/qwen/indexer.rs`; dense up to there); more than one prefill chunk above 4,096 (`PREFILL_CHUNK`, `geometry.rs:151`) | READ |
| id-pin length | at least 256 generated tokens (the length at which the sibling's window fixtures are cut) | rule, §9 row 5 |
| W8A8 oracle, model-level arms | about 57 GiB on the device (DERIVED from the checkpoint, unmeasured); each arm requires MemAvailable ≥ 75 GiB and a GTT baseline under 1 GiB before the lock, and its load time, decode rate and peak GTT and RSS are timed as separate spans in the first cell (§14 O4(c), O7) | DERIVED; measured at the first model-level arm |
| hot NVMe | 292 GiB free on the root pool after the download; floor: at least 100 GiB stays free | READ (`df`, 2026-12-10); the floor is a ruling |

**"Fits" compares like with like.** At the smallest context the device need is about a third
of the GTT ceiling, and the text weights are under half of MemTotal. At the ceiling context
the binding budget is system RAM, not GTT: the total row leaves under 7 GiB of MemTotal
(DERIVED). The 32k, 262k and ceiling arms therefore carry a host-memory witness (MemAvailable
and swap) beside peak GTT; the standing GPU witness reads neither.

**Storage.** The converted artifact adds the text-weight bytes to hot storage, which leaves
about 238 GiB free (DERIVED), above the floor. `df` is read before the conversion and before
every other step that writes there. The parity red proof's shadow artifact is a reflink copy,
or a hard-link tree in which the perturbed file is a NEW file written in place of its link.
It is never opened for writing through the link, which would alter the real artifact, and the
real artifact's file hash is re-checked after the proof. This port evicts nothing of the
sibling's from hot: `/var/db/rivoli/qwen38-flash-next-art` is the sibling's SOURCE in HF shard
layout, and the sibling's armed source gates read it there (§11); the sibling's converted artifact is on cold storage
(`/swarm/storage/ai/rivoli/qwen38-flash-next-rivoli`) and the sibling baseline arms run from
there, because they are byte baselines and not timings. No lane deletes a hot directory;
freeing hot space is an owner step under the cold-copy-first rule.

**Principles exposed.**

- **P1.** There is no resident-only path and this port must not add one: a model that fits is
  `residency::partition` returning an empty streamed set (the Inkling 2 Mini precedent). The
  Qwen pool's miss path is a synchronous copy from mmap (`crates/engine/src/qwen/pool.rs`,
  `on_miss`), idle when everything is pinned and exercised by the P4 arm, the determinism
  gate's streaming arm and G4's streaming arm. G4 records bytes read, the miss count and ms
  per miss on its streaming arm; whether the overlapped
  RoutedPool path is owed is decided from that number and written here. (CORRECTED 2026-12-26: both
  members now run on `RoutedPool`, with parallel O_DIRECT reads and eviction; `qwen/pool.rs` is
  gone. The decision came from the sibling, which streams at every budget of this box.)
- **P4.** The stock `ppl-gates.sh p4` cell cannot go red at its default budgets: both pin
  every expert and the script's anti-vacuity guard exits 2. The P4 arm runs at the budgets in
  the table above.
- **P6.** The n-gram table sits outside the pin floor behind mmap. Q6 closes with it either
  charged in the floor or declared at the pin with its argument, as one named term of the
  floor's term list (Q6, "The pin floor").
- **The ceiling context** is the only tight cell. A witness with a predicate at 32k and 262k
  comes before any lease for it (§10, "1M"), and both prefills are timed and extrapolated
  before that lease is requested.

## 5. Decisions

The owner decided D2, D3b and D7 on 2026-12-10, and gave the Hub-kernel consent that D2's
route needs; the verbatim record is at the top of this doc ("Decisions (2026-12-10, owner)").
No owner decision of this table is open. The owner items still open are those of the W8A8
design (§14, "Owner items"), and only those. Everything else is decided by a house rule or a
standing plan decision, or is a coordinator choice settled in a stage's review.

| # | decision | state |
|---|---|---|
| D1 | **Member shape: a second `Arch` variant (`Arch::Qwen4Moe`) on the existing Qwen arm.** No `qwen4_moe/` directory, no mirrored files. | **Decided by house rule** (CLAUDE.md Conventions: code is named for behaviour and ABI, membership is data; jscpd's zero budget). The owner is informed and may veto; Q1 does not wait. Argument and sub-shape below. |
| D2 | **The engine's expert activation rule for this member.** | **DECIDED 2026-12-10 (owner): first-party W8A8.** The engine implements the checkpoint's dynamic activation scheme; the oracle is the first-party GPU W8A8 path; goldens are generated on the device and vendored; a kernel lane opens. The route is §14; what it puts before Q6 is §7. |
| D3 | **Executing the checkpoint's `encoding_qwen4.py`** to produce chat-framing and reply-parsing goldens. | **DECIDED 2026-12-10 (owner): D3b yes, sandboxed**: only the hash-pinned file, in the form below, which is now binding. The vocabulary goldens (D3a) never needed it. |
| D4 | FP8 repo is the convert source; source and artifact live on hot NVMe; cold holds a copy of each. | Decided; the source half is done (§2). |
| D5 | v1 is text-only. ~~`--mtp` refuses on the `QWEN_MTP_NOT_LOADED` precedent.~~ (SUPERSEDED 2026-12-24, Round 27: the converter writes the draft layer to `drafter/`, `--mtp` decodes with it, and the constant is deleted.) Image, video and audio parts are refused by name in the encoder: a deliberate, argued departure from the first-party encoder, which renders `<\|vision_start\|><\|image_pad\|><\|vision_end\|>` (`encoding_qwen4.py:702-708`) into what is here a text-only engine; the sibling does render it (`qwen_encoding.rs:450`) and that is not inherited. Speculative decode stays off (`frontier-flash-models.md` §3.3). | Decided by standing plan decisions. |
| D6 | Names. Variant `Arch::Qwen4Moe`. Reference directory `docs/measurement/qwen4-35b-a3b-reference/`. Hot: `/var/db/rivoli/qwen4-35b-a3b-fp8-src` and `/var/db/rivoli/qwen4-35b-a3b-fp8-art`. Cold: `/swarm/storage/ai/rivoli/qwen4-35b-a3b-fp8-src` and `/swarm/storage/ai/rivoli/qwen4-35b-a3b-fp8-art`. Pin gate `crates/artifact/tests/qwen4_moe_pins.rs`. Scripts `tests/smoke-qwen4-moe.sh`, `tests/qwen4-moe-parity.sh`, `tests/qwen4-moe-longctx.sh`, `tests/determinism-qwen4-moe.sh`. Arming switches `RIVOLI_QWEN4_MOE_CKPT[_REQUIRED]` (source headers) and `RIVOLI_QWEN4_MOE_ARTIFACT` / `RIVOLI_QWEN4_MOE_ARTIFACT_REQUIRED` (converted artifact), the sibling's spellings per member. | Coordinator's choice. `qwen` and `qwen4` are both taken (`qwen4_exp` is Qwen3.8). The variant, the pin test and the encoder module are the argued port-boundary exception to behaviour-and-ABI naming (precedents `Arch::V41`, `inkling_pins.rs`, `inkling_encoding.rs`). |
| D7 | **Merge while this member's dNLL parity is red.** | **DECIDED 2026-12-10 (owner): keep working until parity is green.** The member is not offered for merge while its dNLL parity is red or INCONCLUSIVE; there is no PARITY RED label and no merge candidate that restores the door bail. The work continues through Q7's fix loop until G3 is green, and the acceptance is §14 E5. |
| D8 | **Reply parsing: by control id or by text.** Id-level is the first-party shape (`parse_assistant_response_ids`, `encoding_qwen4.py:743`). Text-level is what serve's `read_back` takes today (`crates/cli/src/serve/mod.rs:518`) and is a declared reduced-fidelity carry-over: a reply holding a literal `<tool_call>` as plain tokens is indistinguishable from a real one. The checkpoint also ships a text-level tool-call parser for SGLang (`qwen4_detector.py`), so text-level tool-call parsing is first-party as well; only the id-level parser has the control-id boundary. If text-level is chosen, a case pins the conflation (a reply holding a literal `<tool_call>` as plain tokens is asserted to parse as a call, labelled KNOWN DEVIATION), so §9 row 12 is met. | Coordinator, settled in Q1's review before the `read_back` arm is written, and recorded here. Not an owner decision. **RULED 2026-12-14: text-level.** `read_back` sees text, not ids, on every arm, and the checkpoint's own `qwen4_detector.py` is text-level, so the member's `split_channels` and `read_back` arms share the sibling's readers at Q1 (unreachable until Q6). Two cases are owed at Q5 and scored against the detector read as data: the KNOWN DEVIATION conflation case above, and a schema-typing case, because the detector returns a `string`-typed argument as raw text (`qwen4_detector.py:69-72`) while `parse_qwen_tool_calls` ignores the tool schema and reads `"3"` as `3`; if that case is red the member gets its own `read_back` arm before Q6. |

### D1: why a second variant, and which sub-shape

A second variant over "one variant, member read from config": the two members differ at the
doors (vocabulary shape, chat encoder, reply parser, converter aux contract). A variant makes
those door matches compile-forced instead of silently sharing the sibling's encoder. Eight
matches are exhaustive today and will refuse to compile until the new variant is decided:
`ordinal`, `name`, `summary` and `decide` in `crates/core/src/legality.rs`;
`crates/oracles/src/golden.rs:127`; `crates/cli/src/main.rs:154` (Qwen arm `:191`);
`crates/cli/src/bench.rs:52` (Qwen arm `:102`); and `Framing::of` at
`crates/cli/src/serve/mod.rs:343` (Qwen arm `:354`). Serve's framing, channel split and reply
read-back no longer match on `Arch`: they match exhaustively on the private `enum Framing`
(`serve/mod.rs:329`), so the new variant either maps to an existing `Framing` in `Framing::of`
or adds a `Framing` variant, which then compile-forces `frame_prompt` (`:282`),
`split_channels` (`:383`) and `read_back` (`:518`). Two sites are not compile-forced and Q1
edits them by hand: the recogniser at `crates/artifact/src/arch.rs:84` and the list at
`main.rs:603`. The `read_back` wildcard is gone (it is exhaustive over `Framing`); the
remaining hazard is choosing an existing `Framing` for the new variant in `Framing::of`, which
would hand it the sibling's renderer, `</think>` splitter and `parse_qwen_tool_calls`, so the
member gets its own `Framing` variant. `ArchConfig::ARCH` is also one constant per config type
(`crates/artifact/src/schema.rs:152-154`, `qwen_config.rs:326`; CORRECTED 2026-12-15 from `:300`).

| shape | what it costs |
|---|---|
| (a) one variant, member as data | loses the per-variant `summary()` (`legality.rs:147`) and every compile-forced door match |
| (b) second variant sharing the legality row with `\|` (precedent: `Arch::DeepseekV4 \| Arch::V41 => deepseek_v4(flag)`, `legality.rs:388`), the four `QWEN_*` refusal strings made member-neutral | shrinks a file that is over the soft cap (§8); must keep every fragment that `legality/tests.rs:374-377` and `tests/smoke-qwen.sh:53-55` pin |
| (c) `qwen_row(flag, members)` with per-member strings (the text-only `format` cell at `legality.rs:581` is the precedent; the struct is named distinctly from the existing `Members` at `:580`) | grows the file |

Coordinator's recommendation: (b). The sub-shape is settled in Q1's review, not by the owner.
If the review finds a neutral wording cannot keep the pinned fragments, the fallback is (c).

Consequences carried through the plan. There is no "legality flip" at Q6: the row Q1 lands is
the final row, and what Q6 removes is the door bail. `ArchCfg` gains a second variant whose
open arm goes through an extracted `open_qwen` helper (the `open_inkling` precedent,
`crates/engine/src/seam.rs:747`; `open_v41` at `:695` is the same shape), net-negative in
`seam.rs` against the inline arm at `:510-520`. The golden magic is shared
(`MAGIC_QWEN` with `|`) unless Q2 needs a distinct one; Q1's change says which and why.

### D2: the decided route, and the oracle rule

**(a) The reference arithmetic** is the first-party GPU W8A8 path of the pinned tag (§2):
transformers v5.27.0's FP8 experts calling the pinned Hub kernel, which quantises each routed
activation row per 128-wide tile with an fp32 scale `a_s = amax/448`, divides by
`max(a_s, 1e-12)` and casts to e4m3 (hub `utils.py:440-441` at the pinned commit). **(b) The
engine's rule** for this member is the same first-party rule. The engine's rule today (a
power-of-two-ceiled scale with a 1e-4 amax floor, `crates/kernels/src/prelude/actquant.rs`)
stays the sibling's, as per-member data (§14 E3). The full arithmetic delta is §14 E1.

**Oracle rule.** Agreement or disagreement with the engine never selects the oracle; the owner
fixed it. The CPU dequantise path of the tag is not the reference for this member's expert
arithmetic; it executes no activation quantisation, and the quantiser falls back to it
silently on a CPU or on a device reporting capability under (8, 9). Every oracle run therefore
asserts the path it took (§14 O3, the path gate) and refuses to write a golden otherwise. The
execution form is the owner's consent as recorded at the top of this doc, made concrete in
§14 O1 (the stack of record, the network-unshared sandbox, the offline cache, and a four-check
preflight that runs before every arm and starts with the 38-file hash check).

**The probes and the exit.** P0–P2 are run (§14 O2): on the stack of record the unmodified
kernel runs on gfx1151, repeats bit-identically, and matches an f64 evaluation of the
first-party formula to bf16 rounding. On torch 2.15.0+rocm10.0 with triton-rocm 3.9.0 it does
not compile (§2), and moving to the 3.8.0 stack was judged inside the consent; that judgement
is disclosed to the owner and unanswered (§14, Owner items 1). If the stack of record also
stops running the kernel, or the remaining constant run (§14 O2) or a golden arm cannot meet
its pass criterion, the coordinator returns to the owner with options. There is no silent
fallback to the CPU dequantise path. (2026-12-15: the constant run of §14 O2 has since run; see there.)

**The new kernels.** Candidate A of §14 E2: a quantise-dequantise kernel with the first-party
scale rule feeding the existing FP8 GEMV and GEMM, and a bf16 SwiGLU, selected only after the
vendored goldens have spoken (selection rule S0–S1). If A fails S1 the escalation is the WMMA
consumer of §14 E2, whose scope is an owner item (§14, Owner items 4).

The rejected branches (the CPU dequantise oracle with the engine unchanged or with activation
quantisation dropped, and the bf16 repo) are not carried.

### D3: narrowed to one file

**D3a needs no consent and is not blocked.** String-to-ids goldens and the regex differential
fuzz come from the `tiktoken` library driven by first-party data: the vendored rank file, the
`pretokenize_regex` and `added_tokens_decoder` from `tokenizer_config.json`, the special count
derived as `vocab_size - ranks`, and the reserved-slot name format copied and string-pinned.
This is the first-party engine without the first-party wrapper class, and the plan says so;
its cross-check is the README's shipped ids (§2). Precedent:
`crates/artifact/tests/k3_tokenizer_driver.py`.

**D3b, granted 2026-12-10:** execute ONLY `encoding_qwen4.py` (sha256
`65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7`) to emit segments `(text,
allow_special)`, and to call `parse_assistant_response_ids` (same file, `:743`) on id lists for
the reply cases; nothing else in the file is called. The `tokenizer` argument of that call
is a two-method adapter written in the driver over D3a's `Encoding`: `tokenize_segment` by
the wrapper's allow-special rule already pinned at `:172`/`:174`, and `decode` as the
encoding's byte decode with strict UTF-8 (a case that does not decode strictly is refused,
not replaced). The adapter is driver code, read by the reviewer of item 7 below, because the
parser's docstring requires a lossless `decode` and that decode decides the reply goldens'
text. Ids come from feeding each segment to
D3a's `Encoding` (`allowed_special="all"` or `disallowed_special=()`). `tokenization_qwen4.py`
is never imported; the driver passes `add_generation_prompt` explicitly and pins, by verbatim
text check against the vendored file, the three wrapper facts it copies (`:172`/`:174`, the
allow-special rule; `:306`, `add_generation_prompt: bool = True`; `:245`, `if segment.text:`).

Form for both drivers (binding since the owner granted D3b in it):

1. The driver verifies the sha256 of every input before use and stamps them in the cases file.
2. It loads the encoder by path from those bytes. No `AutoTokenizer`, `AutoProcessor` or
   `trust_remote_code` anywhere.
3. It runs as `bwrap --unshare-all --die-with-parent --ro-bind / / --dev /dev --proc /proc
   --tmpfs /tmp --tmpfs /home --ro-bind <worktree> <worktree> --bind <out-dir> <out-dir>
   <venv>/bin/python -I -B <driver> <inputs> <out-dir>` (bubblewrap 0.13.0 is on this box and
   the re-bind was tested).
4. The venv holds `tiktoken` only, version recorded.
5. The working directory and the inputs are never the checkpoint directory itself.
6. `TIKTOKEN_CACHE_DIR=` is set empty (no cache, nothing written to `/tmp`). tiktoken skips its
   `expected_hash` check when the cache is disabled (`load.py:47-49`), so the driver checks the
   pin itself: it reads the vocabulary bytes once, asserts the sha256 of §2, and stamps the
   hash and the tiktoken version in the cases file.
7. Lane D writes the drivers. A reviewer other than lane D reads each one before its first
   run. The coordinator builds the venv (its path is recorded in the cases file; the package
   install is the only network step) and runs both drivers. No lane executes checkpoint code.

Note 2026-12-15 (items 3 and 4, as run): the D3b venv was built on system Python 3.13 outside `/home`
(`/var/cache/rivoli/scratch/qwen4-35b-work/d3b/venv`, tiktoken 0.13.0, regex 2026.12.10,
`--no-deps`), because a uv-built venv's interpreter resolves under `/home`, which the form's
`--tmpfs /home` hides. The bwrap line ran as written, plus `--clearenv`, `--setenv TIKTOKEN_CACHE_DIR ''`,
`--setenv LANG C.UTF-8` and `--chdir <out-dir>`. bwrap sets `PWD` after `--clearenv` (observed); the
driver accepts `PWD` only when it equals the out-dir.

**Until the D3b driver's cases are vendored** the chat gate runs on the README's shipped
conversation, which stays the pinned framed bench prompt (the engine's `--dump-ids` prompt ids, `# prompt-ids` at
`bench.rs:291`, must equal it, and QR's reference decode starts from it).

**The bench framing rule for this member.** The bench door has one framing per architecture
(`frame_prompt`, `crates/cli/src/bench.rs:49`; `--think` is `conflicts_with = "bench"`,
`crates/cli/src/args.rs:130`). It frames this member at reasoning effort `high`,
the README's framing (§2) and the only one with first-party ids: the smoke's bench cell
passes the README's user text through `--prompt`, and the dumped prompt ids must equal the
shipped ids. QR's bench reference is decoded by the GPU W8A8 oracle under that framing. The
`off` framing that the 1M cell needs (Q8) arrives with the D3b cases as a bench effort
selector, an integration edit in `args.rs` and `bench.rs` landed with them; if it is a new
`Flag`, the legality product test forces its cell for every architecture in that change. The member's default bench
framing does not change then, so QR's bench reference stays valid. G5 waits for the
selector's landing, which is work, not an owner answer (§7).

The README gate is thin and says so: it covers one path only. It cannot redden on tools, tool
calls and results, turn reordering, assistant history and reasoning, the efforts other than
`high`, the refusal rows or multi-part content. Therefore Q5's chat half does not close and the
serve chat door does not open on the README case alone; until the D3b case sets pass, the
chat door refuses by name (§9, row 12).

## 6. Class, clock, and the intake ladder

**Class:** refresh (member admission), with one new arithmetic (D2). **Clock:** time to first
decode, target 10 working days from weights available, which was 2026-12-10 (§2). The target
was set before D2 put the oracle arms and a kernel lane on the path to first decode; it stands
as the figure the worklog measures against, not as a promise. **"Up"** is the first decode
whose greedy ids equal QR's reference on the pinned prompt under the prefix rule, where QR's
producer is the GPU W8A8 oracle (§14 O4(c)) and the comparison is defined by the oracle's own
model-level control (§14 O5, outcomes 1 to 3; the sibling's `tests/qwen-bench32.ids` is a CPU
reference and is cited only as the shape of the file). **"Done"** is G3 parity green (D7) and
the 1M gate green.

`frontier-flash-models.md` §4 lets a refresh skip a ladder stage only with a written argument.
No stage is skipped.

| ladder | here | keep or skip | argument |
|---|---|---|---|
| I0 pin | **Q0a**, **Q0b** | KEEP | new checkpoint, new tokenizer type, and a pinned Hub kernel (§2) |
| — | **QR** | NEW | real-weight first-party fixtures before the arm, generated once on the device by the GPU W8A8 oracle and vendored (model-port item 4's device-bound route; §14 O4(c)); no ladder stage owns them and V4.1 had none |
| I4 doors (recognition half) | **Q1** | KEEP | a second `Arch` variant; the hole in `Arch::ALL` is closed first |
| I1 anchor | **Q2** | KEEP, rebuilt | the reference was rewritten between the sibling's pin (transformers 5.16.1) and this one; the new head ratios are untested; nothing transfers (§1). Two halves: the CPU tiny-config anchor for every operator outside the routed experts, and the routed-expert operator anchor generated on the device (§14 O4) |
| I2 kernels | **Q3** | KEEP | the new expert kernels of §14 E2 and E4 (lane C), with their suite, census and inventory rows; plus fixture rows at this model's ratios in the existing suites |
| I3 artifact | **Q4** | KEEP | F32 grid path, aux contract, per-member census |
| I4 doors (encoding half) | **Q5** | KEEP | tiktoken shape, segment door, encoder, reply parser |
| I5 arm: greedy-id identity | **Q6**, G1–G2 | KEEP | the battery's parity row: greedy ids equal QR's W8A8 reference on the pinned prompt under the prefix rule. At G1 and G2 any flip is RED and "up" is not declared. A flip may be re-judged as a near-tie only by the rule of §14 O5 (top-2 margin under the measured floor, the engine's from G3's determinism arm and the oracle's from its control arms), never by argument; the verdict then quotes the margin and the floor and cites the arms. A near-tie stays red in the smoke's exact-id cell, and the receipt records it as such |
| I5 arm: 256-token windows | **Q7** (G3) | KEEP | the battery's ppl row: paired dNLL against QR's W8A8 windows inside ±ln(1.01); the pooled 95% interval lies inside the band and its half-width is under the band; INCONCLUSIVE is never a pass. Red or INCONCLUSIVE means the member is not offered for merge (D7): the work continues in Q7's fix loop and the scored arm is re-run under the pre-registration rule |
| I6 gates | **Q6**, **Q7** | KEEP | the smoke lands WITH the arm |
| I7 closeout | **Q8** | KEEP | the census deferral check and the 1M gate; red proof in Q8 |

## 7. Start order and stages

```
Q0a ──> Q0b ──┬──> Q1 ──┬──> lane A (Q4) ─────────────────────────────────────────┐
              │         └──> Q2 Rust halves, Q2 close ──> lane C (Q3) ─────────────┤
              ├──> lane D (Q5; Rust edits after Q1) ───────────────────────────────┤
              └──> lane B: GW1–GW3 (operator goldens) ──> GW4–GW6 (QR) ────────────┼──> lane E (Q6: G1, G2) ──> Q7 (G3, fix loop until green, then G4) ──> Q8 (G5)
lane B: Q2 CPU half (driver, taps, goldens, tolerances) ──> Q2 Rust half
lane E: expert pre-work (§14 X1, commit 1; byte-neutral, any time)
G0 ──> G0'   (sibling baseline; G0 any time before G1, G0' after the Q6 commit and before G1 is believed)
```

**Stages and device arms.** G0 and G0' are the sibling baseline; no stage of this member
closes on them. GW1–GW6 are the W8A8 oracle arms (§14 X1, arms 1 to 6): GW1–GW3 feed Q2's
device half, GW4–GW6 are QR. G1 and G2 belong to Q6, which closes at G2. G3 and G4 are Q7. G5
closes Q8. The arms themselves are §11's table; the commit order inside the W8A8 route is
§14 X1, and where this section and X1 differ, X1 rules.

- **Starts now:** Q0a (this change; the docs gate was re-run 2026-12-14, exit 0, §15); committing
  Q0b (built, §15), then Q1; Q2's CPU half; the W8A8 drivers and the deviceless preflight,
  path-gate and defect-matrix plants (§14 O1, O3, O6), reviewed by someone other than their
  author before any lease; lane C's deviceless work as §14 E7 allows; the expert pre-work
  (§14 X1 commit 1); lane D writes the D3a and D3b drivers and their case inputs, and the
  coordinator runs them after review (§5, item 7); the G0 build.

(2026-12-15: status of the list above. Done: Q0a, Q0b, Q1 (commit 16f29cc), the engine pre-work (7109234), the legality and serve shrinks (64e387e), the converter split (0a0f538), the fixture moves (9e76c78), the README-ids tokenizer test (2401471), `tileq.rs` (written and reviewed, but uncommitted until X1 commit 2), the constant run, and the consent preflight module. Not started: the CPU anchor venv and driver, the D3a and D3b drivers, the W8A8 draws module, and the golden arm.)

- **Runs that need a window.** QR and the operator golden arms are DEVICE leases: flock and
  per-arm witness through `run_arm`, nothing built inside the lock, occupancy read before GO.
  An arm expected to exceed one hour (GW1–GW3 together, GW4, GW6; §14 X1) waits for a
  window the owner assigns (§11). QR's bench cell needs only the vendored README ids; its
  raw-text windows need the D3a driver.
- **Q1 before any lane's Rust.** Q1 is built, planted and committed before lane B, C or D
  edits a file cargo compiles, because integration builds only on a tree every active lane
  has reported DONE (§8) and a half-made edit to the shared loader breaks the K3 and Inkling
  test crates. Until then they work on drivers and on Rust that integration does not yet
  build (§14 E7). The expert pre-work is the one exception: it touches only `qwen/**`, is
  byte-neutral, and integration may commit it at any time. Q2's Rust anchor tests and the
  stage's closure wait for Q1 (the variant, the golden magic, the member reader); Q1's magic
  choice takes Q2's answer first. Lane A waits for Q1 as well: its config wrapper needs
  `const ARCH: Arch = Arch::Qwen4Moe`, and workers run no builds.
- **Lane C after its anchor.** The kernel commits wait for Q2's device half: the vendored
  goldens, the tolerance rows with their provenance, and the S0/S1 selection record (§14 E2).
  No kernel commit lands before the anchor and tolerance that score it.
- **Every lane reads Q0b's vendored files** read-only; the consumers per file are §2's table.
- **What the decisions put on the path.** No owner decision is open (§5).
  - **D2** puts before Q6: the oracle arms GW1–GW6, Q2's device half, lane C's kernels with
    their suite and census rows, and arm GK. If the
    stack of record stops running the kernel, or an oracle arm cannot meet its pass
    criterion, the coordinator returns to the owner with options (§5, D2).
  - **D3b** puts the D3b driver's work (written, reviewed, run by the coordinator) before Q5's
    chat and reply halves, the serve chat door, the smoke's serve round-trips and the `off`
    bench framing the 1M cell needs (§5; so G5 and Q8). Not waiting on it: the vocabulary
    gates, QR, first decode, "up", parity. Q6 and G1 need from Q5 only its vocabulary half
    closed and the encoder merged with the README case green and the chat door refusing.
  - **D7** puts the merge request after a green G3, with §14 E5's acceptance met. While G3 is
    red the work is Q7's fix loop; G4 and G5 wait for a green G3, so that no timing or
    long-context arm is spent on a decode known to be wrong. "Merge request" in this doc
    always means the owner-facing request to merge into `main`; a lane's work reaches the
    branch by an integration commit (§8). No earlier merge request is made, not even for the
    pre-work shrinks.
  - **Taking `main`** is an owner action (§11) requested before Q6 and before G1. G0 is built
    at the base commit (ruling R5), so a take between G0 and G0' confounds their comparison
    (§11, §12).

Ordering inside a stage is the TDD rule: the thing that scores the code exists before the
code. A stage closes on the file or run named, never on a memory, and its red proof reddens
the NEW assertion (recorded per §11).

**Q0a — registration (coordinator; this change, docs only).** This doc, its INDEX row and the
dated additions to `frontier-flash-models.md`. **Closes when** the docs registry gate is green
on the three files as committed (re-run 2026-12-14, exit 0, §15). **Red proof:** the gate's standing one (a row removed from
INDEX reddens it); no new assertion is added here.

**Q0b — vendored bytes and the pin gate (integration).** The vendored set of §2, and
`crates/artifact/tests/qwen4_moe_pins.rs` (a new file: the sibling's `qwen_names.rs` is over
the soft cap). The gate walks the directory both ends against its pin table (a file with no
pin and a pin with no file both fail; `anchor.md` is the one name exempt, argued in place),
recomputes FNV-1a 64 from the bytes, and reads the vocabulary through `include_bytes!` so it
asserts in CI instead of skipping. Its live half, armed with the source switch (D6), compares
each vendored upstream file and each `shard-headers.tsv` line with the hot source.
**Closes when** (1) the receipt shows, for each of the eight non-LFS upstream files,
`git hash-object --no-filters <vendored file>` equal to the Hub oid of §2; and for
`tiktoken.model`, whose table oid is the LFS pointer's, the sha256 equal to its LFS oid and
the pointer text rebuilt from that sha256 and the byte size hashing to the pointer oid. This
is provenance, which an FNV against a self-written table cannot show; (2) the FNV gate is green;
(3) the live half is green against the hot source. The shard hashes are already confronted
(§2). **Red proofs:** one pin digit changed; one base64 character of `tiktoken.model` swapped
for another (the FNV assertion naming that file is the observed red); one vendored file
deleted; one unpinned file added. **State, 2026-12-14:** built and green, not committed: 11
pins, the live half armed and green against the hot source, the red proofs recorded in
`docs/measurement/gate-red-proofs.md` §41. The stage closes at its integration commit, with
receipt lines (1) to (3).

**QR — real-weight first-party fixtures (lane B writes; coordinator runs; device arms
GW4–GW6).** The model-level reference of §14 O4(c), generated once on the device by the GPU
W8A8 oracle and vendored. The run form is §14 O1 (stack of record, sandbox, preflight), the
load call and the path gate are §14 O3, the cells, file names and header are §14 O4(c) and
(d), and the control arms (A, A-replay, A') with their three outcomes are §14 O5. The sibling's
runner is not edited. Token ids are supplied as data (never `AutoTokenizer`, never
`trust_remote_code`).

What is specific to this plan, beyond §14's first cell, bench32 and the sibling's four
256-token windows:

- the bench reference ids at the id-pin length (§4), decoded from the README prompt ids under
  the README's framing (§5, "The bench framing rule");
- a second id pin at the same length on the sibling's bench text ("The sky is blue because"),
  so pins exist on two prompts. Its prompt ids, and the long window's, are built as data: the
  README conversation's framing ids with the user segment replaced by text encoded through
  the D3a driver. Only the README conversation is first-party for framing, and that does not
  weaken these cells: each first asserts the engine's dumped prompt ids equal the header's,
  and what it claims is the decode given those ids;
- one reference decode, from the README prompt ids or a prompt built the same way, that emits
  a stop id before its token cap, with the stop position stamped in the header (the smoke's
  EOS cell);
- the n-gram injection cell;
- the 256-token parity windows and a disjoint pilot set. The initial scored set is at least
  five windows (DERIVED from the N the sibling's sd requires, in Q7's parity rule, at 255
  scored positions per window); Q7's rule adds windows before the scored run if the pilot asks
  for more;
- one long window past the sparse-selection horizon, sized past the chunk horizon as well if
  its timed cost allows; a horizon it does not cross is recorded NOT EXAMINED (Q6, "Horizon
  cells").

Cells beyond §14's list are added only if the first cell's measured decode rate allows. Cost
and peak are unknown until GW4's first cell, whose measured load time, decode rate and peak
GTT and RSS are written here and replace the estimates of §14 X1.

**Closes when** the files exist, each header names its prompt-id source, revision, framing,
arithmetic and the stamps of §14 O4(d), and the control arms have classified each cell under
§14 O5. Under outcome 3 the id and dNLL predicates go to the owner (§14, Owner items 2), and
QR does not close until the owner answers. **Closes before Q6**, so the smoke's id cells face
a real reference from the day the smoke lands. **Red proof:** the fixtures are data, and the
gates that read them carry their own proofs (§10, "greedy-id identity", "parity"); the run's
own refusals are the path-gate plants of §14 O3 (the capability patched to (8, 0); grouped and
eager implementations), shown red once in the golden arm before any golden is written.

**Q1 — the admission commit (integration).** Pre-work first: `legality.rs` (813) and
`serve/mod.rs` (849) are over the soft cap (§8) and the next edit must shrink them
(shrunk 2026-12-14 to 607 and 720 lines by the two pure moves, into `legality/messages.rs`
(218) and `serve/reply.rs` (152));
`seam.rs` (769) is under it and only has to stay there; the two shrinks are pure moves with
no member code, reviewed and committed to the branch with their own battery receipt. They are
not offered for an early merge (coordinator ruling 4, 2026-12-14); they reach `main` with the
member. Then, in one change:

1. The count guard. The hole is a variant with its `ordinal`, `name` and `decide` arms that
   `ALL` and the count do not include: it compiles and escapes every legality product test
   (reproduced in scouting). A dropped list entry is NOT the hole; the array length already
   refuses that (`legality/tests.rs:59-60`; the array type is `legality.rs:87`). Mechanism: the
   count comes from the same list as the enum, one `macro_rules!` declaring the enum and `ALL`
   together (precedent for the shape: `defects!` at
   `crates/oracles/src/v4oracle/breakages.rs:36`, which declares `enum Defect` and its `ALL`
   from one list; `crates/core/src/hybrid.rs:93` shows only that `rivoli-core` already uses
   `macro_rules!`; `variant_count` is nightly-only), plus a `const` assertion
   with its own message that ordinals are unique and dense. `ordinal()` is `#[cfg(test)]`
   today (`legality.rs:107-108`); Q1 lifts the cfg so every build stops, or the receipt names
   the build that does.
2. `Arch::Qwen4Moe`, the recogniser arm (root pair only), the golden magic and the member
   anchor reader. `load` in `crates/oracles/tests/common/qwen_anchor_read.rs:99-100`
   hard-codes the sibling; the member reader is a NEW function beside it that takes the
   `Arch`, and `load` keeps its signature, so none of its consumers (the three
   `qwen_anchor*.rs` tests, `kernel_qwen_harness.rs`, `qwen_ngram.rs`) changes.
3. The shared Qwen row (D1). Refusal text names none of the sibling's counts, its name, its
   census path, its draft-layer parameter figure or its "widened" grid wording (today: "all
   512 experts" at `legality/messages.rs:104` and "widened F32 weight_scale_inv" at `:105`, which is
   false of this member's F32-at-source grids; "36 of its 48 layers" at `:118`;
   `QWEN_TRACE_NOT_AVAILABLE` at `:123`; and in `QWEN_MTP_NOT_LOADED`, `:138-150`, the
   parameter figure at `:141` and `docs/measurement/qwen-reference/tensor-families.tsv` at
   `:142`); it is count-free or per member. The stale clauses of `QWEN_MTP_NOT_LOADED` ("no
   converter exists yet", "no decode arm at all"), already false for the sibling, are removed
   in the same edit.
4. A named bail at the three doors (`main.rs:191`, bench's `frame_prompt` (`bench.rs:102`
   neighbourhood, match at `:52`) and serve's `frame_prompt` on the member's new `Framing` arm
   (`serve/mod.rs:282`; `Framing::of` maps the variant and cannot bail, it returns `Self`))
   with a test that asserts it. The test calls each door, asserts it visited three,
   and holds its own literal copy of the fragment, so it is not a self-compare against the
   constant. From Q1 to Q6 that test carries the premise of the two
   no-flags tests (`legality/tests.rs:196-222`, `main.rs:618-663`), which stay green because
   the row's default cells fall back loudly; their doc comments get a dated correction here
   and again at Q6.
5. A `Framing` variant for the member, with its `split_channels` and `read_back` arms
   (compile-forced once the variant exists; both are infallible at HEAD, so their member arms
   are real arms, unreachable while `frame_prompt` bails), per D8.

**Closes when** every `Arch x Flag` cell is decided for the new variant, a config trimmed to
`qwen4_moe_text` is refused by name, and the guard, bail and refusal-text tests are green.
**Red proofs:** (a) the hole itself: the variant kept with its arms, removed from `ALL`, the
count set back. The build must
stop on the NEW guard's own message, quoted in the receipt, and the same plant with the guard
removed must compile and leave `the_axis_lists_are_complete` green. If the single-list macro
makes that plant unwritable, the receipt records the control on the pre-guard tree and the
failed attempt as a kept failed plant. (b) A duplicate ordinal with `ALL` unchanged reddens
the `const` assertion. (c) The bail fragment changed reddens the bail test; and one door's
bail replaced by the sibling's arm (the shared-`|` shape of D1) reddens it naming that door.
(d) A sibling count, or the sibling's census path, restored to the shared text reddens the
refusal-text test.

**Q2 — first-party anchors and the defect matrix (lane B).** Two halves, with a seam between
them (§14 O4(b)): the CPU tiny-config anchor covers every operator outside the routed-expert
arithmetic, through the router's outputs; the routed-expert operator anchor is generated on
the device (below). The CPU half's expert-value rows are marked as not claiming this member's
expert arithmetic, so no value is gated under two tolerances.

**The CPU half.** A new driver, taps and defect table for this pin. They reuse, unchanged,
only the version-neutral parts of the sibling's modules: the golden container (`read_golden`,
`write_golden`, `MAGIC`) in `qwen_anchor_lib.py` and the scoring functions in
`qwen_anchor_compare.py`. The tiny config, capture layers, defect expectations, preflight and
provenance stamping are new code in the new driver: the sibling's are tied to its pin
(`qwen_anchor_provenance.py` stamps `modeling_qwen4_exp.py` and checks versions against
`qwen-anchor-decode-*.bin`). The member's golden files are named so they do not match that
glob. The sibling's driver, taps and defect table are not edited. The Python half starts now;
the Rust anchor test and the stage's closure wait for Q1 (§7). Environment: a venv at
`/var/cache/rivoli/scratch/qwen4-35b-anchor/venv` with torch 2.13.0+cpu, the pinned
transformers, and explicit pins for numpy, tokenizers and huggingface_hub (a fresh resolve
moves all three, `understand/corrections.md`); `accelerate` is not installed, because the tiny
config does not take the FP8 `from_pretrained` path. Every run sets `HF_HUB_OFFLINE=1
USE_HUB_KERNELS=NO`, asserts `model.use_kernels is False`, has `fla` and `causal_conv1d`
absent, and holds `recurrent_states_to_keep` at 0, stamped. `kernels` is a core dependency of
that release: option A (preferred) installs with `--no-deps` and `kernels` absent, the
sibling's preflight carried over, if the tiny model builds that way; option B keeps it
installed with the assertions. The option kept is recorded in `anchor.md` with a red proof of
its check.

(2026-12-15 note: the invocation above, `HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO`, is incomplete. Commit `99b43e6` refuses any capture unless torch runs 1 thread with `ATEN_CPU_CAPABILITY=avx2` and `MKL_CBWR=AVX2`, so every run needs `HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2`. The capture is therefore ISA-pinned, not ISA-independent, and its repeatability on another box is unmeasured; see the Round 7 entry in §15.)

- **Tiny config with THIS model's structure:** the layer pattern, both head ratios, PLE on
  layer index 1, four streams, n-gram embeddings, MoE; `ple_embed_dim == hidden_size` kept and
  said; `indexer_budget` scaled so the excluded-block count is above zero, asserted; eager
  attention and eager experts pinned (the defaults `sdpa` and `auto` are not the model file's
  bodies).
- **Goldens:** two weight draws; separate prefill and decode goldens on both, the decode run
  asserting the recurrent body ran; both axis orders scored for square tensors.
- **Anti-vacuity:** per-call capture names with a duplicate-name refusal; a tap that fires
  zero times fails (the conv1d taps are captured at the functional call, because the module
  hook fires zero times at this tag); RMSNorm gains and the PLE conv weight are
  zero-initialised by default, so the driver asserts they are non-zero before it takes a
  golden; several weight shapes are shared across roles, so a tap
  is matched by name, never by shape; `hidden / heads` is an integer that is not `head_dim`.
- **Tolerances:** fp32-versus-fp64 floors on both draws, measured before any scored code,
  written to one new table in `crates/oracles/tests/common/tolerance.rs`.
- **Provenance:** the header stamps every blob that holds arithmetic (the modeling file,
  `masking_utils.py`, `cache_utils.py`, `integrations/moe.py`,
  `integrations/finegrained_fp8.py`), and Q2 diffs those five across the tag and the release
  that wrote the checkpoint before it stamps a golden (§12). It also hashes
  `core_model_loading.py` from the installed package and confirms the n-gram shard order is
  numeric (`dot_natural_key`); scouting read that only at a later commit of `main`.
- **Rows the sibling never had:** a position near the context ceiling, with
  `RotaryEmbedding.inv_freq` printed in the anchor venv and diffed against the stand-in table
  (§12, "RoPE"); a constructed router tie; a constructed indexer-score tie; an indexer budget
  cut inside a tie.
- **Defect matrix:** at least two rows per named class, and the `norm_topk_prob` row of §3
  (renormalisation off reddens the top-k weight-sum assertion), beside the absent-key
  assertion for the two class defaults.

*Status 2026-12-15:* the first slice landed in 857d775 (tiny config, build, draws, pre-golden
checks, provenance). The venv is `/var/cache/rivoli/scratch/qwen4-35b-anchor/venv` (lock sha256
`d05ee8362b1515d3896f3b64d8dbb2c0c6b4bc164836581810704105d0ae1b0c`; kernels 0.19.1 installed,
option B). Tensor digests: draw 1 `3c953bde…df3586`, draw 2 `40081515…4581ad`. Later captures
need at least 12 positions for the indexer to exclude anything (measured: 0 excluded groups at
n <= 11, 1 at 12, 6 at 16). `dt_bias` and `A_log` are drawn over the 1-99% span measured on this
checkpoint (`dt_bias` -8.40…2.13, mean -4.22; `A_log` -3.08…4.40; real per-step decay: 88.7% of
heads > 0.5, 1.9% < 1e-3; 960 values each). `A_log` is drawn directly because torch's CPU `log_`
is not correctly rounded (5.6% of 1e6 uniforms off by 1 ulp), so Rust needs two bounds rows and
no `ln`. Owed in this stage: taps and capture, the defect matrix, goldens, tolerances, the Rust
anchor test, `anchor.md`.

**The CPU half closes when** `anchor.md` carries the tolerances and the matrix, has
status/scope/verdict front matter and its one INDEX row (added by integration in the same
commit), the anchor test reads the vendored goldens deviceless, and `anchor.md` records the
`inv_freq` diff against the stand-in table (regenerated by `verify-math-attn/myrope.py`), with
the measured gap replacing §12's range. **Red proofs:** each plant reddens its own bucket and
holds the others; one EXPECT_GREEN row deleted; one tolerance moved under its measured floor.

**The device half (routed experts; oracle arms GW1–GW3).** Everything of substance is §14:
the draws, adversarial rows, cases, taps and tables (O4(a)); the container, stamps, vendored
files and the deviceless Rust gate `crates/oracles/tests/w8a8_anchor.rs` over the spec oracle
`crates/oracles/src/tileq.rs` (O4(d)); the tolerance forms and the operator-level repeat
control (O5); the defect matrix and the pin plants (O6); the arms (O7, X1 arms 1 to 3). Its
tolerance rows go in the same `tolerance.rs` as one more table. Plan-specific: the Rust half
lands after Q1 (the member's golden magic arrives with `Arch::Qwen4Moe`); the `w8a8-*` files in
the reference directory join the Q0b pin table in the same commit (§2); and `w8a8-anchor.md`
carries the S0/S1 selection record of §14 E2, which lane C waits for (§7). **Closes when** §14
X1's commit 2 is in, with `w8a8-anchor.md`'s front matter and its INDEX row, and its red proofs
recorded in `docs/measurement/gate-red-proofs.md` §41-decies. (CORRECTED 2026-12-16, Round 15: commit 2 landed without `w8a8-anchor.md` or its INDEX row; the record is the W8A8 section of `anchor.md` and the red proofs are §41-decies, as the §2 note above says.)

**Q3 — the expert kernels and the kernel rows (lane C for the kernels; lane B hands goldens
and tolerance rows for the ratio rows; integration lands both).** Two parts.

**The expert kernels (lane C).** Candidate A of §14 E2, after the selection record exists:
`act_quant_f8_amax_prefix` and `silu_mul_bf16`, named for behaviour and ABI, registered by §14
E4's checklist (kernel source, host halves and guard, launcher rows, the bitwise suite
`crates/engine/tests/kernel_act_quant_amax.rs` against `tileq`, the two oracle-validated rows,
the inventory rows marked wired until the dispatch commit), as §14 X1's commits 3 and 4. There
is no C twin at tag `archive/hip-kernels`, so the bit-identity obligation is the
oracle-validated entry plus the suite, and `tests/bit-identity.sh` holds that the existing
`act_quant_f8_prefix` row does not move (§14 E3). The kernel census moves from N/N/0 to
N+2/N+2/0 by the test's own output. Red proofs: §14 E4's plant table and E3's L3, recorded in
`docs/measurement/gate-red-proofs.md` §42. The WMMA escalation of §14 E2 is not built without
the owner's scope ruling (§14, Owner items 4).

**The ratio rows.** No change of shape. Q2's decode goldens go in a member list beside `DECODE`
(`crates/oracles/tests/common/qwen_anchor_read.rs:56`), not into it: the sibling's anchor gate
iterates `DECODE` and indexes its first two entries. That list reaches only the four suites
that read `decode_draws()` (`kernel_qwen_harness.rs:207`): gdn_out_norm, gdn_recurrent,
hyper_residual and rope. `kernel_qwen_indexer.rs` reads the single `prefill_draw()`;
`kernel_qwen_indexer_topk_rows`, `_prefill_gemm`, `_prefill_gr`, `_prefill_ops` and
`_prefill_qsa` are rocm-only and read no golden. Q3 therefore names, per suite, the row added
at this model's ratios (GDN value:key 2, GQA group 8; §1) and its reference, or the argument
that the suite is ratio-free. The tolerance lookup becomes per member
(`tol::tolerance(tol::QWEN, operator)` at harness `:90`). Rows that would grow a file near the
hard cap go in a new sibling file (§8).
**Closes when** the expert kernels' commits are in with §42's kernel plants and L3 recorded, the deviceless half of
the ratio rows is green and red-proofed, and the device half (the new suite with its device
plants, the ratio rows with theirs, and `tests/bit-identity.sh`) is green in witnessed arms
(§11, arm GK). Q6's edits may start once the
deviceless half is merged; the door flip waits for arm GK, which is a line of Q6's receipt.
**Red proofs of the ratio rows, two plants.** Deviceless: the sibling's ratio hard-coded in the HOST ORACLE's
head-index arithmetic in the test file (for example the `rep` argument of `derepeat`,
`kernel_qwen_gdn_recurrent.rs:420`); the operator-tolerance compare reddens in exactly the
new-ratio rows and the sibling-ratio rows hold. Device: the same ratio hard-coded in the
launcher's or the kernel's head-index arithmetic; the rocm-gated compare on `o` and `state`
reddens in the new-ratio rows, left and right values shown. A launcher or kernel plant cannot
redden a deviceless row, because the deviceless tests run host oracles and call no launcher.

**Q4 — artifact and converter (lane A).** `convert_qwen.rs` and
`crates/cli/tests/qwen_convert.rs` are split or shrunk first (§8).

- **Config:** a thin member wrapper over `QwenTextConfig` with its own `const ARCH`, the
  root spelling check as one more call to the shared `schema::ensure_root_pair` with the
  member's pair (the text-half check, `validate_descent`, still hard-codes `qwen4_exp_text`
  and needs member data), and the `ple_embed_dim` equality of §1.
  *Status 2026-12-15:* landed in 87bdf41. The text-half check is no longer hard-coded: since
  87bdf41 it is `ensure_text_half`, reading member data (`qwen_config.rs:341-351`), so the
  parenthesis above is out of date. The `ple_embed_dim` equality is enforced for both members
  (the `ensure!` at `qwen_config.rs:685`, condition at `:686`; red proofs
  `docs/measurement/gate-red-proofs.md` §41-ter).
- **Census:** per member, driven by the vendored family table. The hash-buffer cell keeps the
  sibling's form (`qwen_names.rs:262-312`, body in `common/qwen_census.rs:102-148`: re-derivable at index 0, and index 1 must differ).
  The seed and the head order are pinned here; `norm_topk_prob` is pinned in Q2 (§3).
- **Converter:** an F32 scale-grid path with a per-tensor `[ceil(out/128), ceil(in/128)]`
  orientation check; the table-scale path selected by role, never by shape; the member aux
  list (`tiktoken.model`, `tokenizer_config.json`, `generation_config.json`, no template
  confrontation; K3 precedent `convert_k3.rs:61-65`); a refusal when the output would hold a
  `tokenizer.json` (`Tokenizer::load` prefers that file); the `about` text corrected
  (`convert_qwen.rs:124-125` says "BF16 scale grids widened").
- **Tests** extend the sibling's fixtures (`pinned()` at `common/qwen_fixtures.rs:21`, `source()` at
  `:97`), parameterised by member census and config, in a new test file. Integration tests
  are separate crates, so `pinned()`, `source()` and the hash-buffer cell body move once into
  shared fixture modules that both members' tests import (new files under
  `crates/cli/tests/common/`, lane A's; `crates/artifact/tests/common/` already exists with
  config-refusal helpers generic over `ArchConfig`, which member rows reuse). That move is the
  shrink of `qwen_convert.rs` and `qwen_names.rs`, and neither new test file restates them
  (a restated fixture is a duplication finding, fixed by factoring only, and no comment in
  the new files names the gate: the ledger in `crates/cli/tests/docs.rs` refuses a rise).
- **Scale direction, once, against bytes:** one FP8 expert dequantised and compared with the
  same slice of the bf16 twin, and the same for the n-gram table: one table row dequantised
  as fp8 times the artifact's scale (§3) and compared with that row of the bf16 twin's table.
  It is a scouting check recorded in the worklog; the standing coverage is QR's ids, and if
  no bf16 table shard is fetched the table scale's direction is covered only by QR's n-gram
  injection cell. Each bf16 shard is fetched by the coordinator from
  `resolve/c93e56b88723044caa5fb44d752795e41f7a0cc8/` (the bf16 pin of §2, never `/main/`)
  into `/var/cache/rivoli/scratch/qwen4-35b-work/`, after `df`; its sha256 is matched to its
  LFS oid in the bf16 tree listing before use; it is not copied to hot or cold storage.

**Closes when**, deviceless: one extra tensor name fails the count by name; a skipped tensor
outside the named exclusion sets fails; the artifact crate loads the vendored config; and
then, **before G1**, the live header-only cell is green against the hot source with its exit
code read unpiped (`RIVOLI_QWEN4_MOE_CKPT_REQUIRED=1`, `RIVOLI_QWEN4_MOE_CKPT=` the hot source
of D6). Convert → load → first decode is NOT proven here: no deviceless Qwen forward exists
(`crates/engine/src/qwen.rs:15`) and the census refuses a tiny checkpoint. It is first proven
on the real artifact at G1 (§9, row 3). **Red proofs:** one tensor name added; a transposed
F32 grid (the orientation `ensure!`); a missing aux file (the refusal by name); a
`tokenizer.json` present; one wrong hash multiplier (`confront_hash_buffers`); the seed
changed by one and the head order swapped (the census cell); a non-positive scale; a config
whose `ple_embed_dim` differs from `hidden_size` (the new `ensure!`, by name).

**Q5 — tokenizer, chat encoding and reply parsing (lane D).** `tiktoken.rs` and `tokenizer.rs`
sit just under the soft cap (§8), so the new data and the segment door go in new modules.

- **Vocabulary half (no owner answer needed).** Slot count, pre-tokenizer pattern and encode
  caps become data of the vocabulary instead of Kimi-K3 constants (K3 caps
  `MAX_SAME_CLASS_RUN` at `tiktoken.rs:57` and `MAX_ENCODE_CHARS` at `:73`; the first-party
  tokenizer has none). The pin is hashed through `include_bytes!` and parsed through a `str`
  view. Gates on vendored bytes: the id count of §2; the pattern equal to the class attribute
  in the vendored `tokenization_qwen4.py` (not a self-compare against the config the loader
  reads); and id rows from the D3a driver, each separating one alternative the K3 shape gets
  wrong: a digit run such as `2024` (`\p{N}` here, `\p{N}{1,3}` in K3), a contraction, a
  mixed-script run (this pattern has no Han alternative), an unbroken run longer than K3's
  same-class cap (the inner cap), a text longer than K3's `MAX_ENCODE_CHARS` whose character
  at that count falls mid-run and off the inner cap's grid (the outer cap; that file's own
  counterexample is `" " + "*".repeat(420_000)`, `tiktoken.rs:66`), a special at slot 256 or
  above, and `JavaScript` (one id here, two under K3's pattern, DERIVED). Expected
  ids are DERIVED until the driver produces them; a DERIVED row does not close the stage. The
  driver also runs the `fancy-regex` versus tiktoken differential fuzz.
  *Status 2026-12-15:* landed in 908113b; the stage is NOT closed. Selection is by
  `tokenizer_class` through `FAMILIES`, with no fallback (a vocabulary that declares no class is
  refused). The BPE merge was replaced (a heap merge with neighbour re-rank and stale-pair
  invalidation; guards: the D3a id driver, two lib tests including an exhaustive comparison
  against the reference scan, and the K3 armed gate, 9 passed after the replacement; red proofs
  `docs/measurement/gate-red-proofs.md` §41-ter). 61 `allowed_special_all` rows are scored; 61
  `disallowed_special_empty` rows are parsed and not scored until the specials-off door exists
  (the chat half). Limits recorded by review: Inkling's inherited caps are unmeasured against
  first party past 25,000 characters; `PreTrainedTokenizerFast` is a generic class key; the
  `fancy-regex` versus tiktoken differential fuzz, which Q5 names, is NOT built (owed). Chat and
  reply halves and the fuzz remain.
- **K3 and Inkling 2 share this loader** (`PAT_STR`, `PAT_STR_INKLING`, `SPECIAL_SLOTS`).
  K3's tokenizer gate runs armed, and Inkling's runs unconditionally (it compiles its
  vocabulary in), before and after the edit, ids unchanged (§11).
- **Chat half.** A specials-off encode; a segment door on `Tokenizer`; the encoder ported from
  the vendored `encoding_qwen4.py`, its module doc naming the upstream file, revision and
  licence. `THINKING_MAPPING` is ported row by row: 15 rows, of which 4 are conflict errors
  (`(False,"low")`, `(False,"high")`, `(False,"xhigh")`, `(True,"off")`), plus two validation
  refusals (a non-bool `enable_thinking`; an unsupported effort such as `medium`); the
  supported efforts are `xhigh`, `high`, `low`, `off` (READ). The sibling's `QwenChatOpts` is
  not reused. `add_generation_prompt` is stated explicitly in every case, because the wrapper
  defaults it to true (`tokenization_qwen4.py:306`) and the encoder to false
  (`encoding_qwen4.py:260`). Media parts refuse by name (D5).
- **Reply half.** The parser per D8, checked against the vendored `qwen4_detector.py` read as
  data (`_decode_value(raw, schema)` at its line 69). The member's reply parser is a new
  module in the artifact crate (lane D), its cases in lane D's case file. The sibling's and
  GLM's reply parsers are in `crates/cli/src/serve/tool_calls.rs` (integration), so the test
  that GLM's parser fails the member's reply case is integration's, in `crates/cli/src/serve/`
  beside `read_back_dispatches_qwen_tool_calls_to_the_qwen_parser` (`serve/mod.rs:620`).
- **Case files** carry, by class: each effort level; the mapping with at least one refusing
  conflict row; the `off` framing the 1M cell uses; the README conversation parsed from its
  vendored bytes; tools; tool calls and results; turn reordering; assistant history and
  reasoning; multi-part content; the media refusals; reply cases, including D8's
  literal-`<tool_call>` case. Each listed class has at least one scored case, and scored
  cases equal parsed cases. A case without a first-party id source is marked DERIVED and
  does not close the stage.

**Closes when** the vocabulary half passes with every row first-party, and the chat and reply
case sets from the D3b driver are vendored and pass. Q6 and G1 still need only the vocabulary
half closed and the encoder merged with the README case green and the chat door refusing:
nothing outside the branch blocks the chat half now, but it is off the decode path, so the
flip does not wait for it. The chat and reply halves close when the D3b cases pass, and Q8
does not close before they do. **Red proofs:** K3's
pattern; K3's inner cap and K3's outer cap, each reddening its own row; a 256-slot special
block (the id-count gate of §2 and the slot-256 row; the README's specials sit below slot 256
and would not see it); a flat (string-then-tokenize) encoder on the README conversation,
whose user text holds a literal control string; one mis-framed turn; the placeholder branch
restored for an image part; GLM's parser on a reply case (integration's test, above).

**Q6 — member admission in the engine, and the smoke (lane E; after Q1, Q4, QR, Q3 with arm
GK green, and Q5's vocabulary half with the encoder merged; arms G1 and G2).** Until the D3b
cases pass, what Q6 and G1 need from Q5 is the vocabulary half closed and the README chat case
green, with the serve chat door refusing and the bench door framing at the README's effort
(§5). `qwen/forward.rs` is split first: the expert pre-work of §14 E3 (X1 commit 1) is that
split; an edit to `indexer.rs` or `qsa/device.rs` shrinks it (§8).

- **Context ceiling as member data.** The sibling keeps its YaRN-extended ceiling (§4); this
  member's ceiling is its own `max_position_embeddings` with NO YaRN promotion. Both configs
  say `rope_type: default`, so the factor cannot be read from config
  (`crates/engine/src/qwen/indexer.rs:159-165` promotes "default" above the native limit
  today). Deviceless tests pin both ceilings, pin this member's `RopeSchedule` as
  Default at its ceiling and REFUSED (not promoted) one position above, and make
  `check_context`'s message member-correct (`geometry.rs:328-334`). New tests go in a new file
  (`qwen_qsa.rs` is near the hard cap).
  *Done 2026-12-22 (since 2026-12-23 the table is `MEMBERS`, with the expert arithmetic in the same row):* the checked table `CONTEXT_LIMITS` (`qwen_config/member.rs`) holds each member's
  factor, none for this one; `RopeSchedule::for_context` now lives in `qwen/indexer/rope.rs` and
  promotes only where the table gives a factor, so the citation above describes the tree before it.
- **`ArchCfg`** variant through `open_qwen` (integration's edit, D1).
- **The expert rule as member data (D2).** §14 E3 and X1's commit 5: `ExpertArith` on `Dims`,
  selected through one checked table keyed on the validated model_type pair, read by exactly
  two helpers at the four quantise sites and two SwiGLU sites; the uncalled inventory rows are
  deleted and the caller columns filled in the same commit; the chain rows in
  `qwen_prefill.rs`. The sibling's path is byte-unchanged, held by G0' and by the leak plants
  L1 and L2 (§14 E3), recorded in §42.
- **The pin floor (P6).** Q6 adds the assertion, because nothing today can see a dropped
  term: `qwen/pin.rs:204-213` builds a `Floor`, and `partition` refuses when the budget is
  below `Floor::total()` (`crates/core/src/residency.rs:47-50`), so dropping a term lowers
  the bound and nothing reddens; and `pin.rs` is rocm-only (`crates/engine/src/qwen.rs:15`).
  The floor's terms are therefore built by a deviceless function in `qwen/geometry.rs` that
  returns them by name: resident, KV plus GDN state, trunk scratch, QSA scratch, chunk
  scratch, slot bytes, and the n-gram table or its written exemption (the P6 decision,
  argued at the pin). A deviceless test asserts each named term is non-zero and compares
  their sum, plus every pinned slot, with the device need of §4 recomputed by the test's own
  arithmetic from the vendored config, at the smallest context of §4 and at the ceiling. A
  disagreement with §4's scouting figures is a finding against §4, corrected there. `pin.rs`
  maps the named terms onto `Floor`, which has four fixed fields; a new field is
  integration's edit in `crates/core/src/residency.rs`.
- **The door flip:** integration removes the three door bails, wires the dispatch, and deletes
  the bail constant and its doc comment in the same commit; the frame bails are replaced by
  ONE member renderer in a new `crates/cli/src/serve/<member>.rs` (the `serve/qwen.rs` shape:
  body and `TemplateArgs` to the Q5 encoder through the segment door), called by serve's
  `frame_prompt` and by bench's `frame_prompt` with `one_turn(text)`; bench does not hold a
  second copy of the encoder call. The member's bench framing (effort `high` until the D3b cases land) is
  expressed in the `TemplateArgs` bench passes, and its rendered form is added to the pin at
  `bench.rs:314`.
  *Done 2026-12-22:* the three bails and their constant are gone (Q1 item 4 describes them as they
  stood). The renderer is `serve/chatml.rs::chatml_prompt`, called by both doors. What asserts the
  dispatch now is `dispatch_opens_each_qwen_member_as_itself` in `main.rs`. (Named `dispatch_opens_each_vendored_checkpoint_as_itself` since 2026-12-25.)
- **Gate scripts** (lane E). The smoke gates are cell lists over `tests/smoke-lib.sh`, and
  bash is under the duplication gate, so no member script may carry a copy of a sibling cell.
  A member wrapper is one of two shapes and nothing else: (1) where the member runs the
  sibling's cells with other data (parity, longctx, determinism), an env-setting script that
  ends in `exec` of the sibling script, which keeps the env-override pattern of
  `smoke-qwen.sh:46-47,53-55` with unchanged defaults; (2) where the member has cells of its
  own (`tests/smoke-qwen4-moe.sh`: horizon, EOS, README-prompt and second-prompt cells), a
  cell list that sources `smoke-lib.sh`, calls `smoke_setup smoke-qwen4-moe <a port no other
  smoke owns: 18173-18177 are taken> "$@"`, then `refuse`, `decode`, `ids_of`,
  `smoke_serve_up`, `smoke_chat`, `smoke_serve_down`, `smoke_done`. Every cell both members
  run that is local to `smoke-qwen.sh` today (`pinned_ids_cell` `:60-72`, `prefill_tokens`
  `:140-145`, the A/B prompt generator and attn A/B cell `:115-182`, the models-payload and
  ordered-SSE checks `:188-245`) is first MOVED into a sourced file as a function taking the
  member's values as arguments (the arch-neutral ones into `smoke-lib.sh`, the Qwen-arm ones
  into one new sourced file), and `smoke-qwen.sh` calls it with today's literals. G0' runs the
  edited sibling smoke and parity at their defaults and is the evidence that those defaults
  did not move; it also shows that the shared files did not move the other gates: edits to
  `smoke-lib.sh` are additive (new functions only, shown by the diff touching no existing
  function body), or each of the seven other sourcing scripts gets a receipt line.
  *Done 2026-12-22:* all the shared cells went into `tests/smoke-qwen-lib.sh`; `smoke-lib.sh` is
  unchanged, so no other smoke owes a receipt. The line ranges above are those before the move.
  *2026-12-25:* the cells GLM-5.3-Flash runs too have since moved on to `smoke-lib.sh`.
  `tests/ppl-gates.sh` needs no edit (cells `profile` and `p4`; `tf` is GLM-only).
  - **Smoke.** Parameters: id-file paths; the pinned id count (today the literal 32 passed twice at
    `smoke-qwen.sh:100`, as `pinned_ids_cell`'s n and as `--bench`; the function at `:60-72`
    already takes the count, so the edit is the call site only; the id-pin length for this
    member); and a refusals-only
    selector (deviceless: no lock, no witness), which is the run closing condition (2) reads
    and whose exit code is its receipt line (the script has no cell selector today and exits
    at the first red). One deliberate change to the sibling's default run: an EOS and
    chat-framing cell added for both members (the serve cell today requests 4 tokens and
    asserts neither). It has no G0 baseline; the sibling's framing reference is the
    `prompt_ids (17)` line of `tests/qwen-bench32.ids`; and a sibling red it exposes is
    recorded as a sibling finding, never a reason to weaken the cell.
  - **Horizon cells** live in `tests/smoke-qwen4-moe.sh`: one id-compare cell per QR long
    window, at a named `--ctx` that holds the window. Each parses its event counts from the
    engine. Row tiles and prefill chunks are derived from the engine's own
    `PREFILL (qwen): N tokens ... C= R=` line (`qwen/decode.rs:65`) as ceil(N/R) and
    ceil(N/C). The dropped-block count has no engine output today; lane E adds it to that
    line (blocks scored minus blocks selected, per QSA layer). A count that is zero or absent
    is VACUOUS, exit 1. A horizon no QR window crosses is recorded NOT EXAMINED.
    (CORRECTED 2026-12-22: not built. The owner's ruling leaves `load32` as the only id cell, so no
    id cell reads these counts, and the count follows from the prompt length alone: it would print
    the same number for a selection that dropped the wrong blocks. The slot bytes have no reader
    either.)
  - **Parity.** Parameters: reference revision, arithmetic marker, ctx, window count and
    length, N; and the two predicates become two red calls with distinct fragments,
    `underpowered` and `outside` (one fixed string today, the `red parity` call at `qwen-parity.sh:76`; the two asserts are
    `:111-112`; `--expect-red` matches the message handed to smoke-lib's `red`, so each
    predicate needs its own `red` call).
  - **Longctx.** Parameters: the context and the prompt length, with the haystack sized from
    them and the prefill floor derived from them (today the constant `CTX=1048576` at
    `qwen-longctx.sh:97` and a constant sentence count at `:167`; the defaults reproduce
    both); tokens per sentence measured with this tokenizer; the reference-context wording;
    the excess predicate of §10 with its bound as a parameter, its prediction summed from the
    engine's `qwen partition` and `qwen chunk scratch` lines (`qwen/pin.rs:214-232`) plus the
    slot bytes (§10); and the host predicate of §10 on a host-memory sample. G0' does not run
    this script, because the sibling's arm is a ceiling-length prefill (§4). Its unchanged
    defaults are shown deviceless instead: with no override set, the generated haystack file
    and the composed `run_arm` command line are byte-identical before and after the edit
    (sha256 of each, in the Q6 receipt).
  - **Determinism.** `tests/determinism-qwen4-moe.sh` is required here (§11, G3); the sibling doc
    defers it as owed only if its S7 floor wobbles (`qwen-flash-next-port.md:341`). It is a
    thin wrapper over `tests/determinism-glm.sh`, which already has the comparator, the
    truncated-stream `--self-test` and a length floor, and which lane E parameterises the
    same way (prompt, CLI flags, a second compare for NLL and top-2 rows). The same command
    runs twice at each of two budgets: every expert pinned (G4's control budget, §11) and the
    streaming budget of §4. Length floors, asserted before the compare: that script's
    `MIN_NGEN` for the id stream (512, `MIN_NGEN` in `tests/determinism-glm.sh`; argued there
    from GLM's measured divergence rate and taken unchanged because this arm has no rate of
    its own; it is above the id-pin length), and 32 scored positions for the NLL and top-2
    streams (the floor `tests/ppl-gates.sh:465` enforces). Its default path is shown
    unchanged the way the long-context script's is.
- **The smoke** (`tests/smoke-qwen4-moe.sh`) lands in the same change: every refusal quoted
  from the table's own fragment; a bench cell that passes the README's user text through
  `--prompt`, asserts the dumped prompt ids equal the README conversation's, and pins its
  generated ids to QR's reference (§5, "The bench framing rule"); the second-prompt id cell
  and the horizon cells; the n-gram cell; the EOS cell; and the serve cells. The EOS cell is
  a CLI decode of QR's stop-id prompt with a cap above the reference's stop position: it
  asserts the engine's id stream ends at the reference's stop position, counts stop events
  and is VACUOUS at zero. Until the D3b cases pass, the chat door refuses and the serve cell
  asserts the refusal fragment. Once it opens, the serve cells cover a completion that stops on a stop id before
  `max_tokens`, one thinking and one tool-call round trip, and an image part refused by name.

**Smoke reference ids are first-party** (QR). Ids recorded from the engine are labelled
regression pins and claim nothing about correctness. They are taken only after G3's parity
is green (coordinator ruling 3, 2026-12-14): a pin recorded on a red tree would freeze a decode
known to be wrong, and Q7's perf-commit check would then defend it. The parity verdict is
stamped in the pin file's header, and the pins are re-recorded on any change to the expert
kernels or the member's rule.

**Closes when** (1) the integration receipt for the door-flip commit carries, green and each
with its recorded red proof, the gates of every earlier stage: the pin gate (Q0b), the guard,
bail and refusal-text tests (Q1), both anchor tests (Q2), the expert kernels' suite, the
kernel census at N+2, the inventory agreement, `tests/bit-identity.sh` and arm GK (Q3), the
kernel rows (Q3), the member-rule table census and the leak plants (Q6), the converter
and census tests and the live header cell (Q4), the tokenizer and chat case tests (Q5),
QR's fixtures with their headers, and Q6's own deviceless gates: the two ceiling tests, the
pin-floor test and the determinism script's `--self-test`. A stage with no receipt line
blocks the flip. Until the D3b cases pass, Q5's line is: the vocabulary tests green, the
README-conversation chat test green and the chat-door refusal test green, marked "chat half
OPEN (D3b cases)". That marked line does not block the flip, and no other missing line is excused.
(2) The smoke's refusals-only run passes against a directory that holds the member's
artifact config and nothing else, before any device run (refusals are decided at legality; a
cell that turns out to need weights moves to G2 and the receipt says so). (3) The full smoke
runs at G2, which is where Q6 closes. **Red proofs:** one wrong refusal fragment; one reference id changed; the
stop ids removed (the EOS cell must redden while the chat door refuses, and the serve cell
as well once it opens, on a completion that runs to `max_tokens`); another member's framing
(the prompt-id cell must redden); `chunk_scratch` removed from the sum in the floor function
(the deviceless floor test, naming the term); the ceiling promoted instead of refused. The
plants that need a decode are steps of G2 (§11).

**Q7 — the scored battery (device, coordinator-leased; arms G3 and G4).** The arms and their
order are §11's table. Rules that bind every device arm, Q6's and Q8's included:

- **Every id pin states its producer.** A first-party pin (QR) is a correctness claim; an
  engine-recorded pin is a regression pin and claims nothing about correctness. An arm is
  never compared with itself.
- **Horizon cells.** Each cell that claims to cross a horizon of §4 asserts a count of the
  horizon event (blocks dropped; prefill chunks; row tiles), is VACUOUS at zero, and names the
  `--ctx` it runs at (a pin past the chunk horizon cannot run at G4's `--ctx`). The cells,
  their script and the source of each count are Q6's "Horizon cells". Pins are at the id-pin
  length on the two prompts QR emits.
- **Parity.** N is pre-registered before the scored run, from the sd of a pilot arm on QR's
  disjoint windows. The pilot is the parity script run on
  the pilot windows with its verdict discarded: it prints the pooled sd, and `underpowered` is
  expected. N is the smallest window multiple whose 1.96·sd/√N is under the band of §6, plus a
  margin written with it. The pilot sd, the margin and N are written to the worklog and to
  `tests/qwen4-moe-parity.sh` in a commit before the scored arm's GO. If N exceeds the scored
  windows QR emitted, QR emits the additional windows before the scored run. Windows are never
  added after the interval is seen. The sibling's predicate is the cautionary case: at its sd
  0.179562 it needs N > 1,251 and scores 1,020 (INHERITED, `qwen-flash-next-port.md:406`), so
  it cannot go green as written. Stated blind spot: a defect that adds variance with zero mean
  shift buys a larger N instead of a red (`tests/ppl-gates.sh:394-396` states the same for p4);
  the verdict reports the sd beside the determinism floor, and the oracle's own A-versus-A
  floor from QR's control arms beside the engine's (§14 O5). If QR's controls fell under
  outcome 3, the dNLL gate reports UNCALIBRATED and the predicate is the owner's (§14 O5,
  Owner items 2). The band is not claimed to discriminate the activation rule; D2 is carried
  by the operator anchor and the chain rows (§14 E5 (f)).
- **The fix loop (D7).** A red or INCONCLUSIVE G3 is a work state, not a verdict to label. The
  red is localised stage by stage: the chain rows and the operator taps against the device
  goldens first (§14 E5), then first-divergence positions against QR (§14 E6, item 2), and the
  differences §14 E6 lists (the n-gram scale dtype, the bf16 pipeline, the combine) in that
  order, each fix a normal commit with its own gate. Every re-score obeys pre-registration: a
  new N or new windows are fixed and committed before the interval is seen, and no window is
  added after. The loop ends only on a green G3.
- **The perf-commit id check** compares with the engine-recorded pin file, which exists only after G3 is green (Q7), not with HEAD.

**Closes when** G3 is green with its witnesses (§14 E5's acceptance, (a) to (f)), then G4 has a
witnessed verdict. A red G3 does not close Q7 and moves the member no nearer to merge. G5
closes Q8.

**Q8 — closeout (integration; lane E for the long-context script, landed in Q6; G5 and the
cold copy are the coordinator's).** The 1M gate green (arm G5). `tests/qwen-longctx.sh` has
no "YaRN activates" assertion to replace (YaRN appears only in comments and in the message
of the optional NLL cell's refusal); what changes for this member is the reference-context
rationale text, the haystack sizing (Q6, "Longctx"), and the bench framing, which must be
effort `off` (the selector of §5) or the digits-only needle cannot fit the bench's token
budget behind a thinking block. The paired-NLL cell stays optional. Then: `README.md` (the
model-table row, a status word only after the gate that proves it is green, and never before
G3's parity is green, with the receipt
path, and the converter list's `convert_qwen` line) and `site/src/models.md` (the member's row
in each of its two tables, 'At a glance' and 'Pipeline and verification'; no gate enforces
either file, and the site deploys on any push touching `site/**`); census N+2/N+2/0 or
milestone-named deferrals; this doc's verdict, its INDEX row and the sibling docs' stale
lines corrected together (`qwen-flash-next-port.md`, `docs/reference/qwen-architecture.md`,
including that the two members now differ in their expert activation rule);
source and artifact both on cold storage, copied with `rsync -a` and verified by file count
and total bytes equal to hot AND by hashes recomputed on the cold copy: the source shards
against the LFS-oid column of `shard-headers.tsv` (§2), the artifact files against hashes
taken on hot at G1 and written to the worklog.

**Closes when** G3's parity is green (D7) and G5's 1M verdict is green with its witnesses and
receipt; Q5's chat and reply halves are closed; the census prints N+2/N+2/0 or every deferral
names its milestone; one commit
carries the `README.md` word, the `site/src/models.md` rows, the census line, this doc's verdict, its INDEX row and the
sibling-doc corrections, with the docs gate green; and both cold copies verify. **Red
proof:** one deferral row deleted while its gap exists reddens the census (ladder I7); if the
census stands at N+2/N+2/0 with no deferral to delete, the kernel census's standing both-ends
proof is cited and this stage adds none. The 1M gate's own proofs are §10's.

## 8. Lanes, exclusive files, and who integrates

One tree, exclusive files, by the sibling's precedent and model-port item 9. This is a stated
departure from the investigative-launch skill's commit-to-own-branch shape: lanes commit
nothing, and "merge" means integration's commit of a lane's reported file list, while "merge
request" always means the owner-facing request to merge into `main` (§7). Integration
builds and plants only when every active lane has reported DONE for the stage. A second lane
editing a listed file is the defect, not a merge conflict. Worker contract: model-port item 9,
unchanged. Lanes are lettered A to E; **C (kernels) is open** since D2 selected the
first-party W8A8 rule (2026-12-10). §14 X1 groups the W8A8 work into an oracle lane (lane B
here), a kernel lane (lane C) and an engine lane (lane E); where X1's file lists and this
table differ, this table rules: integration keeps every `mod` line and manifest,
`crates/cli/tests/kernel_coverage.rs` and `kernel_coverage/**`,
`docs/reference/kernel-inventory.md` and `docs/measurement/gate-red-proofs.md`, and a lane
hands its rows for those files to integration; `crates/artifact/src/qwen_config.rs` stays lane
A's, which writes the member-rule table to §14 E3's specification.

| lane | owns (every file a stage edits has exactly one owner) |
|---|---|
| **Integration (coordinator)** | `crates/core/src/legality.rs`, `crates/core/src/legality/tests.rs`, `crates/core/src/residency.rs` (a new `Floor` field only); `crates/artifact/src/{arch.rs,schema.rs,lib.rs}`; `crates/oracles/src/golden.rs`, `crates/oracles/tests/common/qwen_anchor_read.rs`; `crates/cli/src/{main.rs,args.rs,bench.rs,nll.rs}`, `crates/cli/src/bin/ppl.rs`, `crates/cli/src/serve/**`; `crates/engine/src/{seam.rs,lib.rs,qwen.rs}`; `crates/engine/tests/kernel_qwen_*.rs` (11 files, harness included); `crates/artifact/tests/qwen4_moe_pins.rs`; `crates/artifact/tests/{k3_tokenizer.rs,inkling_tokenizer.rs}` for import and signature adaptation ONLY, expected ids and counts untouched; `crates/cli/tests/{docs.rs,kernel_coverage.rs,invariants.rs}` and `crates/cli/tests/kernel_coverage/**`; every `mod` line and manifest; the reference directory except `anchor.md` and the oracle lane's `w8a8-*` files (§14 X1); `docs/00-orientation/INDEX.md`, `docs/reference/{kernel-inventory.md,qwen-architecture.md}`, `docs/measurement/gate-red-proofs.md`, `docs/investigations/{qwen-flash-next-port.md,frontier-flash-models.md}`, this doc, `README.md`, `CLAUDE.md`; the pre-work shrinks of its own over-cap files; every build, plant, commit, receipt and lease |
| **A artifact** (after Q1) | `crates/artifact/src/qwen_config.rs`, `crates/artifact/src/qwen_config/**`, `crates/artifact/tests/qwen_config.rs`; `crates/artifact/src/census/qwen.rs`, `crates/artifact/src/census/qwen/**`; `crates/cli/src/bin/convert_qwen.rs` and the modules split from it; `crates/cli/tests/qwen_convert.rs` and its new sibling test file; `crates/artifact/tests/qwen_names.rs` and the new member census test file; the shared fixture modules both members' tests import (new files under `crates/cli/tests/common/` and `crates/artifact/tests/common/`, Q4) |
| **B oracle** (Python today; Rust after Q1, §7) | the new anchor driver, taps, defect table, shell wrapper, goldens and Rust test under `crates/oracles/tests/` (new files only, except `crates/oracles/tests/anchor-lib.sh` for added functions: the member's wrapper sources it and calls `regen_cell`, `begin_matrix`, `vendored_check`, `defect_check` where they fit); `docs/measurement/qwen4-35b-a3b-reference/anchor.md`; `crates/oracles/tests/common/tolerance.rs`, where it adds one table for this member and does not edit the K3, GLIMMER or QWEN tables (no `mod` line: tests take it by `#[path]`); the W8A8 oracle's drivers and runs under the `qwen4-35b-w8a8` scratch root (§14 O1–O7), `crates/oracles/src/tileq.rs`, `crates/oracles/tests/w8a8_anchor.rs`, `crates/oracles/tests/w8a8-anchor.sh`, the vendored `w8a8-anchor-*.bin` and `w8a8-cast-sweep.bin`, and `docs/measurement/qwen4-35b-a3b-reference/w8a8-anchor.md`; the fixtures QR emits under `tests/` (`tests/qwen4-moe-reference-*`) |
| **C kernels** (deviceless work as §14 E7 allows; kernel commits after Q2's device half and its selection record, §7) | `crates/kernels/src/prelude/actquant.rs`, `crates/kernels/src/mla.rs`, `crates/kernels/src/activation.rs`; `crates/backend/src/hip_prefill_gemm.rs`, `crates/backend/src/launch/mla.rs`, `crates/backend/src/launch/activation.rs`; `crates/engine/tests/kernel_act_quant_amax.rs`, `crates/engine/tests/common/scoring.rs`, and `crates/engine/tests/kernel_gemm_fp8_w16.rs` for moving its helpers out only; the §42 plant patches; reviews `tileq.rs`. Hands to integration its oracle-validated rows, inventory rows and §42 text |
| **D doors** (after Q0b; Rust edits after Q1, §7) | `crates/artifact/src/tiktoken.rs`, `crates/artifact/src/tiktoken/**`; `crates/artifact/src/tokenizer.rs` and the new module split from it; `crates/artifact/src/qwen_encoding.rs` and `crates/artifact/src/qwen_encoding/tool_calls.rs`, edited only for an extraction the new encoder shares (tool rendering; that file is the prompt-side renderer, not a reply parser), the sibling's cases untouched; the new encoder module and its submodules; the member's reply parser, a new module in the artifact crate; the new tokenizer, chat and reply tests, case files and the two drivers under `crates/artifact/tests/` |
| **E arm** (the expert pre-work any time; the rest after A, QR, Q3 and D's vocabulary half, Q6) | `crates/engine/src/qwen/**` (`pin.rs`, `indexer.rs`, `geometry.rs`, `forward.rs`, `decode.rs`, the new `expert.rs` of §14 E3 and the rest); `crates/engine/tests/qwen_*.rs` and the new ceiling test file; `crates/engine/examples/qwen_probe.rs` (it calls `QwenPin::build` and `QwenEngine::new`); `tests/smoke-qwen.sh`, `tests/qwen-parity.sh`, `tests/qwen-longctx.sh`, `tests/smoke-qwen4-moe.sh`, `tests/qwen4-moe-parity.sh`, `tests/qwen4-moe-longctx.sh`, `tests/determinism-qwen4-moe.sh`, and `tests/determinism-glm.sh` for its parameters only (Q6); `tests/smoke-lib.sh` for ADDED functions only (no edit to an existing function body: seven other gates source it) and the one new sourced file holding the Qwen-arm smoke cells both members run; receives `open_qwen` and the door flip from integration |

Read-only for every lane: `tests/qwen-reference/qwen_ref_runner.py` and `sequential_golden.py` (deleted 2026-12-23),
the sibling's anchor driver, taps and defect table, `tests/ppl-gates.sh`,
`tests/gpu-witness.sh` (its `run_arm`, `arm_guards` and `witness_join` are consumed, never copied), `tests/feature-matrix.sh`, the other smoke and anchor scripts that source the two libs, `tests/bit-identity.sh` with its plants and `crates/engine/tests/bit_identity/`, `crates/engine/tests/kernel_v4_quant.rs`, and the Hub kernel tree in scratch, which is data. A file no row lists that a stage turns out
to need is integration's until this table is revised. Q0b's vendored files pass to the lanes
that consume them (§2) read-only once Q0b lands; a change to them is a request to integration,
because the pin table moves with it.

**Files at or near a cap** (`wc -l` at the base commit; hard cap and soft cap per CLAUDE.md).
The owner's pre-work shrinks or splits each BEFORE the stage grows it; new tests for a file
near the hard cap go in a new sibling file.

| file | lines | owner | rule |
|---|---:|---|---|
| `crates/engine/src/qwen/forward.rs` | 1,168 | E | split first (CORRECTED 2026-12-14: the §14 E3 pre-work is implemented in the working tree, device check and commit pending; now 1,082) |
| `crates/cli/src/bin/convert_qwen.rs` | 1,002 (2026-12-15: 721 after the pure moves) | A | split first |
| `crates/cli/tests/qwen_convert.rs` | 1,059 (2026-12-15: 640 after the pure moves) | A | new rows in a new file |
| `crates/engine/tests/qwen_qsa.rs` | 1,048 | E | new tests in a new file |
| `crates/engine/tests/kernel_qwen_prefill_gemm.rs` | 1,020 | integration | new rows in a new file |
| `crates/engine/src/qwen/qsa/device.rs` | 932 | E | an edit shrinks it |
| `crates/engine/tests/kernel_qwen_prefill_ops.rs` | 902 | integration | an edit shrinks it |
| `crates/artifact/tests/qwen_names.rs` | 901 (2026-12-15: 758 after the pure moves) | A | member cells in a new file |
| `crates/engine/tests/kernel_qwen_indexer.rs` | 891 | integration | an edit shrinks it |
| `crates/engine/src/qwen/indexer.rs` | 848 | E | an edit shrinks it (`YARN_1M_MAX_CTX` is defined here) |
| `crates/cli/src/serve/mod.rs` | 849 (2026-12-14: 720 after the pure move of the reply writers to `serve/reply.rs`, 152) | integration | shrink in Q1's pre-work (the Qwen render already left for `serve/qwen.rs`; the pre-work must move something else, e.g. `Framing` with its two readers, or the test module) |
| `crates/engine/src/seam.rs` | 769 | integration | under the soft cap; Q1's edit must not cross 800 (`open_qwen` extracted, net-negative) |
| `crates/core/src/legality.rs` | 813 (2026-12-14: 607 after the pure move of the refusal consts to `legality/messages.rs`, 218) | integration | shrink in Q1's pre-work |
| `crates/artifact/src/tokenizer.rs` | 798 | D | the segment door goes in a new module |
| `crates/artifact/src/tiktoken.rs` | 795 | D | the shape data goes in a new module |
| `crates/artifact/src/qwen_encoding.rs` | 787 | D | no growth |
| `crates/artifact/src/qwen_config.rs` | 706 | A | the member wrapper and the member-rule table must not cross the soft cap |
| `crates/engine/src/qwen/engine.rs` | 752 | E | the expert pre-work moves `run_expert_group` out (§14 E3) (CORRECTED 2026-12-14: done in the working tree, device check and commit pending; now 678, with `crates/engine/src/qwen/expert.rs` at 154) |
| `crates/backend/src/hip_activation.rs` | 796 | none | not edited: the new launcher rows go in `hip_prefill_gemm.rs` (249) |

Lane C's other files are all under 520 lines (`activation.rs` 514, `launch/activation.rs`
438, `mla.rs` 366).

Lanes A and D both touch files the sibling's, K3's and Inkling's gates read. A gate that turns
red on a lane's edit is that lane's finding, reported, never "fixed" by editing the
expectation.

## 9. What V4.1 taught, as rules for this port

Source: the git history of `main`, `4416e96..98a7675` (main's tip before the 2026-12-14 rebase). Durations are DERIVED from author
dates between the two shas named; each rule names the §10 row or the stage that enforces it.

| # | rule | what happened | enforced by |
|---|---|---|---|
| 1 | Tokenizer type, authoritative file and revision settled before download (done, §2); the pin gate green before convert | V4.1 pinned 3 of 5 files and `tokenizer.json` is still unvendored; `v41-port.md` named a pin test (`crates/artifact/tests/v41_pins.rs`) and an `anchor.md` that never existed | "pins"; Q0b is in G1's needs |
| 2 | Run the converter's checks on headers before any body is read | `convert_v41` has zero tests. 2 census errors were stopped by the index-only census before a byte was written (`2bdb2a7`); 3 shape errors sat behind 1 h 46 m of streaming (`d76ad1f`; READ from file mtimes on `/swarm/storage/ai/rivoli/v41-f4-full`, not in git) | "census", "converter" |
| 3 | Prove convert → load → first decode on the real artifact before any merge request: **no merge request is made before G1 is green**, and under D7 none before G3's parity is green; the pre-work shrinks are not offered early either (§7) | the arm merged as PR #16 could not load the artifact `convert_v41` writes: two load refusals and two first-forward errors, fixed in `d94a2c1` (inferred from the code; the merged commit was never run). It sat unloadable for 23 h 45 m (`87869c3` to `d94a2c1`) | the rule; G1 |
| 4 | Wire first-party anchors to launcher and host-module tests, and say what they do not cover: composition is gated only by QR's ids and Q7 parity | V4.1's only operator anchor was a transliterated Engram oracle consumed by its own test (first-party encoding gold came later, `6db369b`). Block 128-for-32 and the hyper-connection order were found on the real artifact (`3aafb79`) | "anchor", "kernel rows", "greedy-id identity", "parity" |
| 5 | Every id pin states its producer, crosses its horizon with the event counted, and is never an arm against itself | `--dspark` was documented lossless and diverged for 45 h 14 m (`2b6a6bb` to `d318600`), the last 26 h under 256-token benches that compared the engine with itself and never forced a rejection past the 128-row window (`c9a2440`, `c062f38`, `d318600`). `gate-red-proofs.md` §26's "64-token" sentence is contradicted by those commit bodies (correction owed, §11) | "greedy-id identity"; Q7's rules |
| 6 | Smoke with serve, the model's own framing, EOS and its reply parser | V4.1 served GLM's framing and ignored EOS for 87 h 45 m (`c0276ea` to `6db369b`); `tests/smoke-v41.sh:37-38` asserts only that some ids came back | "smoke", "chat", "reply parser" |
| 7 | Never state "unchanged from the sibling" without a gate | `v41-port.md:422` said the hyper-connections were unchanged from V4; `3aafb79` shows they were not. Here the claim is "same code as Qwen3.8 except the expert activation rule" | "anchor" and "kernel rows" at the new ratios; the expert kernels' suite and chain rows (§14 E4, E5); G0' and the leak plants (§14 E3) |
| 8 | Source on hot NVMe before convert; archive to cold after | V4.1 converted on cold storage; about 16 h of row 3's window is the copy to hot (READ by the review from file birth times on `/var/db/rivoli/v41-f4-full`, not in git, not re-read for this revision) | done (§2, §4); Q8 |
| 9 | Hash side tables with what the reference hashes; read small buffers from the artifact | V4.1's first coherent decode hashed Engram with raw token ids (fixed `2ee2d7d`). It first decoded fluent text 38 h 34 m after its census commit (`ba5ecdd` to `7b85a01`), having reached `main` at 7 h 39 m (`ba5ecdd` to `87869c3`) | "hash buffers and n-gram scale", "n-gram shard order" |
| 10 | A side table is charged in the pin floor or declared at the pin | V4.1's Engram: "No mmap, deliberately" (`crates/engine/src/v41/engram.rs:10`); the Qwen n-gram table is mmap outside the floor | "pin floor" |
| 11 | Never import checkpoint Python in place, and never execute downloaded code that is not hash-pinned first | V4.1's `encoding.py` was imported on cold storage and left a `__pycache__` in the archive (`/swarm/storage/ai/rivoli/deepseek-v4.1-flash-1017/encoding/__pycache__/encoding.cpython-314.pyc`, 2026-12-09 16:54) | D3b's form (`-B`, a working directory that is not the checkpoint); for the Hub kernel, §14 O1 (hash preflight before every arm, offline and network-unshared, a scratch venv, the flock) |
| 12 | A declared deviation or interim gate merges only with its red-capable gate in the same change, or behind a door refusal; a comment may not name a gate that does not exist | V4.1 merged declared numeric deviations under comments promising a parity gate that never came (`crates/engine/src/v41/compress.rs:15-20`, `attn.rs:12-15`) and a serve "KNOWN GAP" (`c0276ea`) | the door-bail test; the chat door refusing until the D3b cases pass; the member-rule table census (§14 E3) |
| 13 | A door bail is asserted by a test, and deleted with its doc comment at the flip | V4.1's bail was never asserted; its const `V41_ARM_NOT_BUILT` survives at HEAD as dead text behind a stale doc comment (`legality.rs:47-50`, `legality/messages.rs:108-113`) | "doors"; Q6 |
| 14 | A skipped stage is refused by a receipt, not noticed by a reader | `v41-port.md` set out its stages with closing files and red proofs, and five were skipped with nothing noticing | Q6's closing condition; §11's receipt |
| 15 | Docs move with the code | see rows 1 and 7 | §11: every stage-closing commit updates this doc's verdict, its INDEX row and the worklog |
| 16 | Keep the speed levers | census from the index on day one; reuse by extraction under jscpd pressure; every perf commit from 2026-12-08 on names a witness and an id comparison in its body, and all but `e47487a` and `98a7675` (one before/after prefill time each) record interleaved or reversed pairs; the six of 2026-12-07 have empty bodies | Q7: the id check compares with the pin file |
| 17 | Merge through the battery | ten stacked PRs (#13–#22) merged by their author; a local merge (`c062f38`) whose own body lists bit-identity, parity-glm, ppl-gates, the other smokes and CodeScene as not run (it ran the deviceless battery, `tests/smoke-v41.sh`, `tests/qwen-parity.sh` and a 256-token DSpark bench against the branch tip); then 16 commits pushed directly (`git rev-list --count 7130f9a..98a7675`) | §11 |
| 18 | An oracle that can fall back silently asserts the path it took before it writes a golden | the first-party FP8 quantiser turns the W8A8 path into the dequantise path with only a log warning, on a CPU or under capability (8, 9) (`quantizers/quantizer_finegrained_fp8.py:38-57` at the tag); not a V4.1 event, a hazard read in this port's scouting | the path gate (§14 O3) |

## 10. Gates, and the five questions each must answer

The five questions are model-port item 10. Column 1 is what the gate scores and against what;
2 is the plant and the assertion that must redden; 3 is where the examined population is
derived (a remembered count is not an answer); 4 is the behaviour under test; 5 is what holds
when the tree is right.

| gate (stage) | 1 scores, against | 2 plant → assertion that reddens | 3 examined-count source | 4 behaviour tested | 5 holds when right |
|---|---|---|---|---|---|
| pins (Q0b) | vendored bytes equal the revision's blob oids at Q0b (receipt, against the Hub tree listing) and have not drifted since (FNV) | one pin digit; one vocabulary character; one file deleted; one file added → the FNV or walk assertion, by file name | the directory walk against the pin table, both ends | drift and omission of bytes the doors parse | the vendored set at the pinned revision |
| census (Q4) | every header tensor is consumed or excluded by name; against the family table, and against first-party headers in the live cell | one name added; one name moved between sets → the count `ensure!`, naming the tensor | the header walk; in CI the vendored table (stated limit, §2); the live cell walks the hot source and refuses a zero-tensor run | exact accounting, both exclusion sets | the hot source |
| hash buffers and n-gram scale (Q4, G1) | the three I64 buffers against the derivation from the config and the class defaults; the scale positive and finite, read from the artifact | seed plus one; head order swapped; one multiplier digit; a non-positive scale → the census cell at index 0, `confront_hash_buffers`, the scale check | buffer element counts from the family table's header | wrong rows gathered while text stays fluent | index 0 re-derives and index 1 must differ |
| n-gram shard order (Q4, G2) | shards concatenate in numeric order; against the reference loader's rule (hashed in Q2) and QR's n-gram cell | lexicographic order → the converter's order test; the smoke's n-gram cell | n-gram table tensors walked, equal to the n-gram family's count in the vendored family table (§3) | a silently permuted table | numeric order |
| `Arch::ALL` guard (Q1) | no variant escapes the legality product; against the enum | the variant kept with its arms but absent from `ALL` and the count; a duplicate ordinal → the new guard's own message; if the single-list macro makes the first plant unwritable, the kept failed plant and the pre-guard control of Q1 | the single list that declares the enum and `ALL` | the appended-variant hole, at compile time | every listed variant; the control compiles without the guard |
| doors (Q1 to Q6) | an unbuilt member cannot start; against the bail fragment | the fragment changed → the bail test (which holds its own literal copy); one door's bail replaced by the sibling's arm → the bail test, naming that door | the doors the test visited, asserted equal to the three sites of Q1 | refusal by name at each door, not only a compile-forced decision | until the flip; then the smoke's refusal cells |
| refusal text (Q1) | shared refusals name no sibling count, name, census path or grid wording; against the fragments the sibling's tests and smoke pin | a sibling count, or the sibling's census path, restored → the member's fragment test | the row's cells for the new variant | member-correct messages | the sibling's pinned fragments still present |
| anchor, CPU half (Q2) | each operator outside the routed-expert arithmetic against first-party goldens at this pin, two draws | at least two defects per named class; renormalisation off (`norm_topk_prob`, §3) → the top-k weight-sum assertion; one EXPECT_GREEN row deleted; one tolerance under its floor → its own bucket, others hold | per-tap examined counts; a zero-fire tap and a duplicate capture name fail | operator arithmetic, ties, the position near the ceiling, prefill and decode separately | both draws inside measured tolerances |
| W8A8 operator anchor (Q2 device half; §41-decies) | the spec oracle `tileq` against the device goldens, tap by tap, under §14 O5's exact and bound forms | §14 O6's operator plants (each names the first tap that reddens; upstream taps hold) and its pin plants | an examined count per tap, a failure on zero; each adversarial row class counted above zero (§14 O4(a)) | the first-party quantiser, both dots, SwiGLU, weighting and combine | both salts, both weight draws, and the controls of §14 O6 |
| hub-kernel pin and oracle path (every W8A8 arm) | the kernel tree against the pinned 38-entry list before every arm; the path the run took against the W8A8 path | §14 O1's preflight plants (one byte of `batched.py`, an extra file, a list line deleted, `USE_HUB_KERNELS=0`, a non-empty cache) and §14 O3's path-gate plants (dequantise forced, capability patched to (8, 0), grouped and eager implementations) → the refusal, exit 2, no golden written | the 38 files walked both ends; the kernel-module count and batched-call count above zero, VACUOUS at zero | the owner's consent conditions and no silent fallback | the unmodified tree on the stack of record |
| expert kernels (Q3, GK; §42) | `act_quant_f8_amax_prefix` and `silu_mul_bf16`, bitwise against `tileq`, and through it the goldens | §14 E4's plant table (the old scale rule, the amax floor, no 1e-12 guard, one scale per row, the unrounded input, single and no rounding in SwiGLU, the tail mask) and E3's L3 → the suite's rows named there | the suite's examined count, the rows where division and reciprocal differ and the rows where old and new rule differ, each non-zero | the new kernels, and that `act_quant_f8_prefix` does not move | oracle-validated entries; census N+2 both ends; inventory rows; bit-identity row `act_quant_f8_prefix` unchanged |
| member rule (Q6; §42) | each member gets its own expert rule, from one checked table keyed on the validated model_type pair | L1, the sibling mapped to the member's rule → the table census and the sibling's bench32; L2, the member mapped to the sibling's rule → the chain rows of `qwen_prefill.rs` (§14 E3) | every admitted model_type has a row and every row is admitted, the count printed | no rule leaks across members | the sibling's pinned ids unchanged |
| kernel rows (Q3) | the launchers at this model's ratios, against Q2's goldens | the sibling's ratio hard-coded in the host oracle's head-index arithmetic (deviceless) and in the launcher's or kernel's (device, arm GK) → the tolerance compare on `o` and `state` in the new rows | the per-suite row list of Q3, each suite's new-ratio row count above zero | host oracles and device kernels at the new ratios | the sibling-ratio rows, under the plant too |
| converter (Q4) | F32 grid orientation, aux contract, no `tokenizer.json`, table scale by role | transposed grid; missing aux file; `tokenizer.json` present; a config whose `ple_embed_dim` differs from `hidden_size` → the orientation `ensure!`; the refusals by name; the width `ensure!` by name | the per-tensor walk; a zero-tensor run is refused | refusals before any body is read | the sibling's fixtures, unchanged |
| tokenizer (Q5) | ids equal the first-party engine's on text the wrong shape gets wrong; against the D3a driver and the README ids | K3's pattern; K3's inner cap; K3's outer cap → the id rows, one per alternative, each cap its own row; K3's slot count → the id-count gate of §2 and the row holding a special at slot 256 or above | a per-alternative floor, and scored rows equal to parsed rows | pattern, slots, caps, specials off | K3's gate armed and Inkling's unconditional, ids unchanged |
| chat encode (Q5) | segment-wise ids equal first-party; against the README conversation, and the D3b cases (granted 2026-12-10) once vendored | a flat encoder; one mis-framed turn → the control-string-in-user-text case | at least one scored case per class listed in Q5, and scored cases equal to parsed cases | segment framing | thin until the D3b cases are vendored (§5), and says so |
| chat effort and thinking table (Q5) | every mapping row and both validation refusals; against the vendored encoder's table | one conflict row made to pass; one effort remapped → that row's case | rows parsed from the vendored table equal rows scored | the conflict and validation errors | every mapping row |
| reply parser (Q5, G2) | reasoning split and tool calls per D8; against the detector read as data and D3b's cases | GLM's parser on a Qwen reply (the sibling's own row, `serve/mod.rs:620`); a reply holding a literal `<tool_call>` as plain tokens: if id-level it must not parse as a call, if text-level the KNOWN DEVIATION case asserts that it does (D8) → those cases | at least one scored case per reply class, and scored cases equal to parsed cases | read-back, not wiring | the sibling's reply cases |
| media refusal (Q5, G2) | image, video and audio parts refuse by name | the placeholder branch restored → the refusal cases; the smoke's image-part serve cell | one scored case per media kind (image, video, audio), and scored cases equal to parsed cases | the refusal | text parts |
| context ceiling (Q6) | the ceiling is member data; against both vendored configs | the new member promoted instead of refused → the test one position above the ceiling | the two members | schedule kind and refusal | the sibling's ceiling and its YaRN schedule |
| pin floor (Q6) | every term charged or declared, by name; the sum against the device need of §4 recomputed in the test | `chunk_scratch` removed from the sum in the deviceless floor function → the floor test, naming the term (no `ensure!` in the partition can see it: dropping a term lowers the bound) | the named terms the function returns, each asserted non-zero | a memory floor that omits nothing ctx-scaled | the full list, at the smallest context and at the ceiling |
| smoke (Q6, G2) | the CLI and serve doors end to end; ids against QR | a wrong refusal fragment; a changed reference id; stop ids removed (the EOS cell, a CLI decode, so it reddens while the chat door refuses); another member's framing → that cell | the cell count, printed and compared; the EOS cell's stop-event count, VACUOUS at zero | refusals, ids, EOS, framing, round trips | every cell on the right tree |
| greedy-id identity (G1, G2) | engine greedy ids equal QR's GPU W8A8 ids on the pinned prompt and the long window, under the prefix rule and §14 O5's outcomes | one reference id changed; an argmax tie reversed → the id compare, first differing position printed | id count; a zero-id compare is VACUOUS; the horizon event counts parsed from the engine's `PREFILL (qwen)` line (Q6, "Horizon cells") are above zero | composition end to end, across each horizon QR's window crosses; a horizon it does not cross is recorded NOT EXAMINED | the GPU W8A8 oracle's ids; a flip is RED until the floors of §6 exist |
| determinism (G3) | A-vs-A at two budgets: every expert pinned (G4's control budget) and the streaming budget of §4 | a changed id; a truncated stream (both the comparator half, deviceless) → the `cmp` | stream lengths, equal and at or above the floors of Q6's "Determinism" (ids; NLL and top-2 positions), asserted before the compare | repeatability, which the house record ties to streaming | sets the floor every later comparison uses |
| parity (G3) | paired dNLL against QR's windows, in the band of §6, N pre-registered | a scale-perturbed shadow artifact → `--expect-red=outside`, with the `underpowered` line shown passing | scored positions in the verdict; the oracle's own A-versus-A floor beside the engine's | NLL against the GPU W8A8 reference at real weights; RED or INCONCLUSIVE blocks the merge request (D7) and starts Q7's fix loop | the band; its stated blind spots are variance and the activation rule (§14 O5) |
| P4 (G3) | the budget moves speed, never text | the script's `--red-proof-corpus` proves the comparison and the anti-vacuity check, not a residency-dependent format defect, for which no plant exists in this tree (`tests/ppl-gates.sh:114-119`); the ledger's §5b records that proof PAID on GLM (2026-08-21), and this port re-runs it on this arm at the budgets of §4 and claims no more → the byte or interval predicate per the gate's own calibration | positions scored; hit% must move more than 10x the control and more than 1 point, or the script exits 2 | text invariance under the budgets of §4 | the control arm |
| sibling regression (G0, G0') | shared-code edits leave the sibling's bytes alone; against G0's files | comparator half, deviceless: one NLL digit changed in a copy of G0's `.nll` → the `cmp` (or the paired-dNLL-against-floor compare, whichever G0' uses). Engine half, one further sibling arm after G0': a planted change in a shared Qwen path that is observed to move at least one byte of the sibling `.nll`; a one-ulp change is the first rung, and CLAUDE.md records it erased by fp16 narrowing on GLM, so the receipt names the rung that reddened and keeps each failed rung as a kept failed plant. The specific leak plant is L1, the member's rule applied to the sibling (§14 E3), which must move sibling bytes and redden G0'; if bench32 stays green under it, a logits-level sibling pin is owed | scored positions; G0's own A-vs-A shows whether the baseline is byte-reproducible | no regression on the sibling, which keeps its rule and its own parity status; its red is out of scope and this port does not change it | G0 against G0 |
| 1M (G5) | prefill, decode, needle, and the memory witnesses | the block that holds the needle dropped from the positional index (the engine plant of the script's header; its payload-replacement flag proves the classifier only) → the needle predicate, planted at 32k through the parameterised script, above the sparse-selection horizon, so the proof does not cost a second ceiling-length lease; one ctx-scaled device allocation made outside the floor while every floor term stays listed (so Q6's floor test holds) → the excess predicate, planted at 262k; the receipt shows the floor test green and the predicate red | token count from the tokenizer, not a constant; witness sample count | retrieval at the ceiling; memory inside its budget | the excess bound below |

**The memory predicate (32k, 262k, then the ceiling).** Its instrument is the parameterised
long-context script (Q6, "Longctx"); the script at the base commit runs only at the ceiling
and checks only a lower bound (`qwen-longctx.sh:97`, `:280`). Excess = measured peak GTT
minus the arm's own floor-plus-pinned prediction, summed from the engine's partition and
chunk-scratch lines plus the slot bytes, which those lines do not print and the script
computes as that slot count times the per-slot bytes. The per-slot figure is derived in the
script from the artifact's `config.json` widths by the layout rule of `SlotLayout::new`
(`qwen/pool.rs`, deleted 2026-12-26; the pool's stride is now `RoutedGeom`'s), cited there by line, because G0's baseline binary cannot print it; lane E
also adds it to the `qwen partition` line, and the member's arms assert the two agree. The
bound is the excess the sibling shows at
32k, measured as one extra arm of G0 and written here before G5 is requested. An excess
above the bound, or a peak above the `--max-mem` budget plus the bound, is RED and blocks the
lease for the ceiling until it is explained in writing. The excess plant is sized as the K
and V term at 262k, a quarter of the ceiling's K and V bytes of §4; if the measured bound
exceeds that, the predicate cannot see the plant and this paragraph is corrected to say so.

**The host predicate.** The n-gram term is page cache, which GTT does not count, and at the
ceiling the binding budget is system RAM (§4), so the host-memory sample has a red condition
of its own: the arm is RED if swap in use grows during it, or if the minimum MemAvailable
sampled falls under a floor that is written here, with its argument, before G5 is requested.

**Mapping to the acceptance battery** (`frontier-flash-models.md` §6). Its doors row is met by
"doors", "smoke" and the chat rows; its parity row by "greedy-id identity"; its ppl row by
"parity"; its artifact row by "converter" and "pin floor". Its docs row is met by the standing
gates with their recorded red proofs (docs registry, jscpd, CodeScene, line caps); this port
adds nothing to them. The remaining battery rows carry the same names here.

## 11. Review, battery, base and sync, and the device

**Review.** Model-port item 11 and the investigative-launch skill's "Review gates", before
every commit. The one departure: lanes commit nothing, so integration spawns the reviews, and
no lane reviews its own work.

**Battery and receipt.** Model-port item 11 at every integration commit that joins a lane's
work to the branch, plus `cargo build -p rivoli` as the last check before any `.rs` or `.sh` commit under
`crates/` or `tests/` (the duplication gate scans both languages); a finding is fixed by
factoring, no new comment names the gate, and no lane adds an ignore marker. Exit codes are read unpiped; each gate is a line in the receipt with its command,
exit code, log path and examined count. The receipt is written into the stage-closing
commit's worklog entry (§15), with its logs under
`/var/cache/rivoli/scratch/qwen4-35b-work/receipts/<stage>/`. Additions and arming:

- CodeScene is armed (`CS_ACCESS_TOKEN` in the environment, `RIVOLI_CS_REQUIRED=1`).
- Artifact-conditional gates are armed together with their paths: `RIVOLI_QWEN_REQUIRED=1`
  with `RIVOLI_QWEN_ARTIFACT=` the sibling artifact; `RIVOLI_QWEN_CKPT_REQUIRED=1` with
  `RIVOLI_QWEN_CKPT=` the hot sibling source (the compiled default,
  `/swarm/storage/ai/rivoli/qwen38-flash-next-fp8`, does not exist); this member's own
  switches (D6).
- Lane D's shared loader is consumed by K3 and Inkling, not by the sibling
  (`crates/artifact/tests/k3_tokenizer.rs:35`, `inkling_tokenizer.rs:26`,
  `crates/artifact/src/tiktoken/tests.rs:26`). `RIVOLI_K3_REQUIRED=1` is set on the Q5
  integration commit: K3's tokenizer gate skips without it, and its artifact with its
  `tiktoken.model` is `/swarm/storage/ai/rivoli/kimi-k3-f4`. The Inkling tokenizer gate
  (`crates/artifact/tests/inkling_tokenizer.rs`) reads vendored bytes through `include_str!`
  and asserts unarmed, so it needs no switch. `RIVOLI_INKLING_REQUIRED=1` arms the Inkling
  census, dequant, pins and convert gates against their compiled paths under
  `/swarm/storage/ai/rivoli/inkling-2-*-src`; it is set when those paths are present, and
  otherwise those gates are recorded NOT EXAMINED.
- A gate whose artifact is not on the box is recorded NOT EXAMINED, never green. A
  `DID NOT RUN` line is a red receipt.
- `tests/feature-matrix.sh quick` joins the battery: it is the only prescribed build of the
  rocm + teacher-forcing cell, where the Qwen scoring body (`crates/engine/src/greedy.rs:509`, reached by the Qwen arm's `score_first` hook at
  `qwen/decode.rs:294-298`) and `Engine::score`'s dispatch (`seam.rs:654`, `:674`) compile. `full` is run once before G3.
- `tests/bit-identity.sh` joins the battery from lane C's first integration commit on (a
  device arm under the flock with its own witness: the launcher rows, where
  `act_quant_f8_prefix` must not move), with `--census` run deviceless before the lease. The
  kernel census and the inventory agreement are named receipt lines. The device crate is
  outside clippy's reach, so the receipt names what did scan it (jscpd, CodeScene, the line
  caps, the deviceless and device suites).
- The W8A8 anchor gate (`w8a8_anchor.rs`) runs in every deviceless battery; its real-weight
  case prints NOT EXAMINED where the checkpoint is absent (§14 O4(a)).

**Red proofs are recorded.** Every new gate's red proof is run by integration at the stage's
commit, observed red on the assertion named, reverted (or kept as a standing fixture), and
recorded in a new section of `docs/measurement/gate-red-proofs.md` in the same commit: the
plant, the observed tree change, the reddened assertion's file and line, the exit code, the
revert. No stage closes with its proof owed. A proof that needs the device is a named step
of the arm that scores its gate (the arms table below), so the stage closes at that arm.
Plants are reverted with the edit tool, because
the harness guard blocks `git checkout` and `git restore`. Owed correction, outside this
change's diff: that ledger's §26 (lines 2580 and 2605) is corrected in place with a dated note
(§9, row 5) in the first commit that touches the ledger.

**Docs move with the code.** Every integration commit that closes a stage updates this doc's
verdict, its INDEX row and a worklog entry in the same commit. Every `.md` this port adds
under `docs/` lands with front matter and its INDEX row.

**Base and sync.** Base `3f3f9d2` (rebased 2026-12-14 from `98a7675`; `origin/main` is `3f3f9d2`, nothing
ahead). The ten commits taken touch `docs/00-orientation/INDEX.md` (two rows) among the docs
this change edits.
`git rev-parse HEAD origin/main` is recorded in the worklog at every stage boundary. Merge and
rebase are blocked in harness shells (guard rule R3), so taking `main` is an owner action,
requested at the two points of §7 (the rebase of 2026-12-14 was delegated by the owner and
done). **No push and no merge to `main` without the owner.** No merge request is made before
G3's parity is green and §14 E5's acceptance holds (D7, §9 row 3), and none earlier for the
pre-work shrinks (coordinator ruling 4). Lanes commit nothing; integration commits to
`kryptt/qwen4-35b-a3b-model`.

**The sibling baseline is pinned to the base commit (ruling R5).** G0 is scored with
binaries built from the base commit in their own target dir, and G0' compares with G0's
files. The kept `.ids` and `.nll` live under `/var/cache/rivoli/scratch/qwen4-35b-work/g0/`,
and the worklog records each file's sha256. The rebase of 2026-12-14 reset the base: G0 is
built at `3f3f9d2`, and any G0 file scored at `98a7675` is superseded and not compared. R5
does not say what a G0' difference means once `main` has been taken between the two arms, and
whether a later take of `main` moves sibling bytes is unmeasured. A red G0' after
a take of `main` is therefore reported to the coordinator before it is charged to this port.
Re-scoring the baseline at each taken sha was proposed in review and is not adopted here,
because a ruling outranks a finding's fix; it is §12's open question.

**Device and memory leases.** The lease protocol is `qwen-flash-next-port.md` § "GPU lease
protocol" and the gpu-measure skill, unchanged. The device is shared with another live session:
a V4.1 DSpark bench loop held 120.9 GB of GTT during scouting (READ from `mem_info_gtt_used`, 2026-12-10, not
reproducible), so occupancy is read from
`/sys/class/kfd/kfd/proc/` and `mem_info_gtt_used` before every GO. Reading occupancy says when
not to start, not who yields: arms longer than one hour (G0, GW1–GW3 together, GW4, GW6,
G5, and the full battery before the merge request) run in a window the owner assigns; the
request names the expected wall-clock and peak memory, and the oracle's model-level peak is a
lease term (§4); the other session's coordinator is told before GO; a non-empty witness on such
an arm is reported to the owner, not silently rerun. The W8A8 oracle arms, QR included, are GPU
arms: `run_arm` takes the flock and the witness per arm, the venv is installed and the inputs
generated outside the lock, and Triton compiles inside the arm because its target is the live
device (§14 O7).

Arms, in order, each with a per-arm witness:

| arm | what | needs |
|---|---|---|
| G0 | sibling baseline with binaries built from the base commit in their own target dir (built before this port's first code commit; ruling R5, above): `tests/smoke-qwen.sh`; `tests/qwen-parity.sh` twice (its A-vs-A); one 32k arm for the memory bound of §10, which runs that baseline's binary through the parameterised long-context script via `LONGCTX_BIN` once lane E's edit exists, because the script at the base commit runs only at the ceiling; its prompt length, `--max-mem` and the log lines read are recorded with the bound. Engine `.ids` and `.nll` kept. If the A-vs-A is not byte-identical, G0' compares paired dNLL against that measured floor instead of `cmp` | the sibling artifact on cold storage; any time before G1; not a prerequisite of the deviceless stages |
| GW1–GW3 | the W8A8 operator arms of §14 X1 (arms 1 to 3): the constant run, the operator goldens on both salts with the device path-gate plants, and their repeat in a second process with a fresh cache | the preflight green and the CPU plants of §14 O1, O3 and O6 recorded; drivers reviewed; an owner window for the three together, or split at the 2/3 boundary |
| GW4–GW6 | QR: the model-level arms A, A-replay and A' of §14 O5 (X1 arms 4 to 6), with the cells of QR (§7) | GW1–GW3; MemAvailable ≥ 75 GiB and GTT under 1 GiB before the lock; an owner window each |
| GK | the `kernel_qwen_*` device suites with the new-ratio rows, green, then Q3's ratio plant; the expert kernels' suite and each §42 plant as its own arm; `tests/bit-identity.sh` (X1 arms 7 and 8); part of the first flocked battery after Q3's integration commits | Q3 committed; before the Q6 door flip |
| G0' | the edited sibling smoke and parity at their defaults on the post-Q6 tree, compared with G0's files (a difference after a take of `main` goes to the coordinator first, above); `smoke-v4.sh`, `smoke-v41.sh` and `tests/dspark-lossless.sh` (§14 X1 arm 10); then the leak plant L1 and the sibling-regression engine plant of §10, one further sibling arm per rung; repeated before closeout if shared code changed after it | Q6 committed; before G1's results are believed |
| G1 | `df` read; convert on hot NVMe (host I/O, no lock); hashes of the converted files taken for Q8; first decode of the new artifact; `confront_hash_buffers` runs here | Q0b, Q4 (live header cell), Q5's vocabulary half and encoder, Q6 committed; QR closed |
| G2 | the chain rows of `qwen_prefill.rs` and chunked-equals-sequential (§14 X1 arm 9); smoke; greedy-id identity ("up"); then the decode-needing plants of the smoke and the id compare (Q6), one `--expect-red` run each. If the id compare shows a flip, "up" is not declared at G2: the flip is RED until the floors of §6 exist | G1 |
| G3 | `tests/feature-matrix.sh full` first (deviceless). Then, in this order: A-vs-A engine determinism at two budgets (the floor, a precondition); the parity pilot, the scored parity (§14 X1 arm 11), then its shadow-artifact `--expect-red=outside` run; ppl profile and p4, with p4's `--red-proof-corpus` run. Red or INCONCLUSIVE: Q7's fix loop, and G3 is re-run under pre-registration until green (D7) | G2 |
| G4 | first measured cell: release profile, greedy `--bench 64`, `--ctx 4096`; a control arm at `--max-mem 100` and a streaming arm at the streaming budget of §4; bytes read, miss count and ms per miss recorded on the streaming arm, VACUOUS at zero misses; the new kernels timed against the ones they replace (§14 E5, cost) | G3 green |
| G5 | the memory and host predicates at 32k and 262k through `tests/qwen4-moe-longctx.sh` with the context set, both prefills timed and extrapolated; the needle plant at 32k and the excess plant at 262k (§10); then the 1M gate, once | G4; the bench effort selector landed with the D3b cases (§5) |
| GB | the full flocked battery, once, before the merge request (§14 X1 arm 12) | G3 green, Q8's commit; an owner window |

The red-proof runs named in these rows have no measured cost on this model. Each is one
further run of the cell it plants; it is timed at its first run and the figure is written
into its row.

## 12. Risks and open questions

- **The W8A8 oracle stack.** The pinned kernel runs on gfx1151 only on the stack of record
  (torch 2.14.1+rocm7.2, triton-rocm 3.8.0); on triton-rocm 3.9.0 it does not compile (§2).
  The stack change is disclosed to the owner and unanswered (§14, Owner items 1). If the stack
  of record stops running the kernel, or an oracle arm cannot meet its pass criterion, the
  coordinator returns to the owner with options; there is no fallback to the CPU dequantise
  path (§5, D2). The constant run and the golden arms are still to run (§14 O2, X1). (2026-12-15: the constant run has since run (run `p3const`; receipts under `/var/cache/rivoli/scratch/qwen4-35b-w8a8/`): K = 16 worst 2^-21.47, so `C` = 2^-20 (coordinator ruling: next power of two 2^-21, one binade above); the K = 128 probe worst 2^-19.88 lies under 8·C = 2^-17, so the 8·C form stands; the golden arms are still to run.)
- **The oracle may not repeat at model level.** The operator kernel repeats bit-identically
  (P1, P1d, P2), but whether whole-model decodes repeat on the device is unmeasured. Under §14
  O5's outcome 3 the id and dNLL predicates go to the owner (§14, Owner items 2), and D7's
  green may then need the owner's ruling to be reachable.
- **A red at G3 is no longer explained by the activation rule.** The member runs the
  first-party rule, so a red must be localised (Q7's fix loop, §14 E6); D7 keeps the member
  unoffered until it is green. The sibling's red stays attributed, not proven, to the FP8 MoE
  path flipping router near-ties; it is out of scope, the sibling keeps its rule, and nothing
  here changes its bytes. (CLOSED 2026-12-23: the sibling's gate is green on the new reference with its rule
  unchanged, Round 23.)
- **The candidate kernel may not land inside the bound.** If candidate A fails S1, the
  escalation is the WMMA consumer, whose scope is the owner's (§14 E2, Owner items 4).
- **Shared-code edits change a model whose own gate is red** (green since 2026-12-23, Round 23). G0 and G0', with the leak plant
  L1, are the regression detector for the sibling, and they are only as strong as the
  sibling's reproducibility, which G0 measures. The rebase of 2026-12-14 reset G0's base to
  `3f3f9d2` (§11). Open for the coordinator: ruling R5 pins G0 to the base commit, so once
  `main` is taken again a G0' difference mixes `main`'s commits with this port's. The review
  proposed re-scoring G0 at each taken sha (procedure:NEW-6, critic:NEW-1); that would amend
  R5 and no ruling adopts it. Until one does, §11's rule stands.
- **The reference tag.** The pinned tag (§2) is a choice: the checkpoint was written by
  5.26.0.dev0 and `masking_utils.py` (the selection-mask builder) changed between the two. Q2
  diffs the arithmetic-bearing files across both before it stamps a golden. The tag selects
  the Hub kernel by version, not by commit, so the commit pin is enforced by the
  `LOCAL_KERNELS` path to the hash-verified tree and the hash preflight (§14 O1), not by transformers.
  *Note 2026-12-15:* the release diff was run against the 5.26.0 wheel (sha256
  `2d004b7a9b721d2ce91cacdedc938215cdf5627a1cb4bf86a0e9c3d314a62dd1`), standing in for the
  unidentifiable dev0 commit. `modeling_qwen4_moe`, `masking_utils`, `integrations/moe`,
  `integrations/finegrained_fp8` and `conversion_mapping` differ; `cache_utils`,
  `core_model_loading` and `configuration_qwen4_moe` are identical. Read hunk by hunk (verdict
  file `/var/cache/rivoli/scratch/qwen4-35b-work/tf-5.26.0/release-diff-verdict.md`, to be vendored
  with `anchor.md`): no hunk changes a computed value, selection, dtype or loaded tensor on the CPU
  tiny path. On the device path the FP8 batched body, quantizer, scale conventions, router and
  shard concatenation are unchanged, on the condition that `experts_implementation="batched_mm"`
  is explicit and reaches the text sub-config (5.27.0 changes the unset default from
  `grouped_mm` to `auto` and drops 5.26's decode-time switch to `batched_mm`). The mask builder
  `build_selection_mask` changed in form only: old and new bodies executed side by side on 20,560
  cases, 0 differences, two planted variants red (script `mask_equiv.py`, sha256 `b0a844b4…`).
  Still owed from that verdict: tiny-config bit-equality under a 5.26.0 venv; load equivalence
  with at least 10 n-gram shards; `get_experts_implementation()` reading `batched_mm` everywhere on
  the device arm; shard census K == `split_ngram_parts`; every config field the modeling code
  reads explicit in `config.json`; no `_hf_hook` on `ple.conv1d`; the resolved Hub kernel
  revision recorded.
- **RoPE near the ceiling.** The reference table is fp32 and the engine's is f64. The gap is
  of order 1e-2 to 1e-1, DERIVED with numpy's float32 `pow` as a stand-in for torch's
  (`verify-math-attn/myrope.py`): 2.4e-2
  at the last position, 3.5e-2 worst case over the last 4,096 positions, and 3.6e-2 to 8.5e-2
  if torch's `pow` differs by one ulp. The torch side is unmeasured and no gate looks until
  Q2's row, whose measured gap replaces this range.
- **Reply parsing by text or by id** (D8) is settled in Q1's review (D8, §5); text-level loses a distinction the
  first-party id-level parser has.
- **`fancy-regex` against tiktoken's engine** on this pre-tokenizer pattern is unverified; the
  D3a driver's differential fuzz answers it and needs no consent.
- **The n-gram shard order** was read as numeric only at a later commit of the reference; Q2
  confirms it at the pin.
- **Unread sources:** the vLLM, SGLang and llama.cpp implementations the model card
  recommends. D2 is decided; they bear on localising a red as leads, never as oracles.

## 13. The port checklist (model-port), answered today

Each answer names what closes it; an answer that is a memory is open.

1. **Config pins, byte-compared** — Q0b: built and green with its red proofs (§41), not
   committed. Open until its commit; the W8A8 record's pins join it at §14 X1 commit 2.
2. **Tokenizer type first** — settled before any weights moved (§2); revision SHA and
   tokenizer type were fixed before the download. The pin is Q0b and is green before convert;
   the loader is Q5.
3. **Converter counts, exclusions by name** — the table is §3; the code is Q4, closed by the
   live header cell. Open.
4. **First-party anchors and a defect matrix, before kernels** — Q2: the CPU tiny-config half,
   and the routed-expert half by the device-bound route (goldens generated once on the device
   by the pinned Hub kernel and vendored, with the anchor and tolerance in before any kernel
   commit, §14 X1); real-weight first-party fixtures are QR, generated the same way. Open.
5. **Kernel census both ends** — two new launchers (§14 E4), oracle-validated with no C
   twin, census N+2 both ends, inventory rows; rows at the new ratios are Q3. Open.
6. **Registration in the same change** — this doc, its INDEX row and the frontier additions,
   in the commit that adds this file (Q0a); and every `.md` this port adds under `docs/`
   (Q2's `anchor.md` and `w8a8-anchor.md`) with its row in its own commit. Scope `qwen` already exists.
7. **Thin smoke with the exit gate** — `tests/smoke-qwen4-moe.sh` lands at Q6 with the arm.
8. **Behaviour and ABI names** — no kernel, trait or struct is named for this model: the new
   kernels and the rule enum are named for behaviour (`act_quant_f8_amax_prefix`,
   `silu_mul_bf16`, `ExpertArith::AmaxDivBf16`); D6 lists the argued port-boundary
   exceptions.
9. **Worker contract** — §8.
10. **Evidence and anti-vacuity** — §10; red proofs recorded per §11.
11. **Independent review and delivery** — §11.

## 14. First-party W8A8 route (design of record)

Scope: the oracle side (O1–O7) and the engine side (E1–E7) of the route in which the member's routed experts follow the first-party W8A8 arithmetic of the pinned Hub kernel `kernels-community/finegrained-fp8` at commit 3c8fcc86. Repo state read at HEAD 3f3f9d2. `W=/var/cache/rivoli/scratch/qwen4-35b-w8a8`. Measured facts cite their arm and the file under `$W/probes/out/`; "derived" marks arithmetic from source; "estimate" marks every unmeasured time. (2026-12-15: the branch head is 2401471 on base 3f3f9d2; "HEAD 3f3f9d2" above was the base when this was read.)

### O1

**Stack of record, run sandbox, consent preflight.**

The stack of record is the built venv `$W/venv-t38`: CPython 3.12.13 (uv-managed, under scratch), torch 2.14.1+rocm7.2 (bundles ROCm; `torch.version.hip` 7.2.53211), triton-rocm 3.8.0, transformers 5.27.0, kernels 0.19.1, accelerate 1.16.0, safetensors 0.8.0, tokenizers 0.23.3, huggingface-hub 2.7.0, numpy 2.5.5. Its freeze, `$W/venv-build/t38-freeze.txt`, is the lock; it is vendored as `docs/measurement/qwen4-35b-a3b-reference/w8a8-venv.lock` and the preflight re-derives the installed census from it. The torch 2.15.0+rocm10.0 / triton-rocm 3.9.0 stack is not usable: the pinned kernel loads (9 modules, 0 bad hashes) but every launch fails at Triton compile with "too many indices for tensor of rank 0" at hub `batched.py:156` (`b_s[None, :]` on a rank-0 load; the same expression is at `grouped.py:215`, `matmul.py:149,294`). The rank check in `triton/language/core.py` `tensor.__getitem__` exists in v3.9.0 only, and the Hub's v4 head carries the same build id, so there is no upstream fix (arm p2, `p2.out`; coordinator facts, P2 block).

**Run sandbox** (every arm): `run_arm <arm> <out> <err> bwrap --die-with-parent --clearenv --unshare-net --ro-bind / / --dev /dev --dev-bind /dev/kfd /dev/kfd --dev-bind /dev/dri /dev/dri --proc /proc --bind $W/run/<arm>/{home,tmp} … --ro-bind <checkpoint> <checkpoint> … $W/venv-t38/bin/python -I -B <driver>`. The flock and the witness are taken by `run_arm` outside bwrap, so the pid namespace is not unshared and the witness still sees host pids. `--unshare-net` makes "no other Hub repo was fetched" structural; `HF_HUB_OFFLINE` is the second lock.

**Run environment.** Triton line numbers below are in the installed 3.8.0 wheel (`venv-t38/lib/python3.12/site-packages/triton/`), opened and confirmed.

| variable | value | reason |
|---|---|---|
| `HIP_VISIBLE_DEVICES` | `0` | measured: selects gfx1151 as the only device, `device_count` 1, capability (11, 5) (arms p0-dev0, p0-t38). Triton's target is the current device (`backends/amd/driver.py:396-397`) and the quantizer's capability test reads it too |
| `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE` | `1` | no Hub request |
| `LOCAL_KERNELS` | `kernels-community/finegrained-fp8=$W/hub-kernel/3c8fcc86…` | pins by path to the hash-verified tree; the path holds no `:` |
| `DISABLE_KERNEL_MAPPING` | `1` | second lock behind `use_kernels=False` |
| `HF_HOME`, `KERNELS_CACHE` | fresh empty dirs under `$W/run/<arm>/` | an empty cache cannot serve another repo |
| `TRITON_HOME`, `TRITON_CACHE_DIR`, `TRITON_DUMP_DIR` | under `$W/run/<arm>/` | the defaults resolve under `~/.triton` on NFS (`knobs.py:344-354`); the cache is also the kept IR record |
| `TRITON_KERNEL_DUMP` | `1` | per-stage IR kept (`knobs.py:359`) |
| `TRITON_PRINT_AUTOTUNING`, `TRITON_CACHE_AUTOTUNING` | `1` | winner per key printed and persisted for replay arms (`knobs.py:383-384`) |
| `TMPDIR`, `HOME`, `XDG_CACHE_HOME`, `XDG_CONFIG_HOME` | under `$W/run/<arm>/` | nothing under `/tmp` or the NFS home |
| `CC` | `/usr/bin/gcc` | Triton's launcher build reads it at `runtime/build.py:24` |
| `PATH` | `/usr/bin:/bin` | `hipconfig` is looked up on PATH (`backends/amd/driver.py:127`); `ldconfig` is called as `/sbin/ldconfig` by absolute path (`:146`) |

Must be unset (guaranteed by `--clearenv`, asserted by the preflight): `USE_HUB_KERNELS`, `UNSTABLE_KERNELS_ALL_LATEST`, `TRITON_DEFAULT_FP_FUSION`, `TRITON_LIBHIP_PATH` (`knobs.py:523`), `TRITON_OVERRIDE_ARCH`, `TRITON_INTERPRET`, `TRITON_KERNEL_OVERRIDE`, `TRITON_ALWAYS_COMPILE`, every `TRITON_HIP_*`, `ROCM_PATH`, `HIP_PATH`, `LD_LIBRARY_PATH`, `LD_PRELOAD`, `HSA_OVERRIDE_GFX_VERSION`, `ROCR_VISIBLE_DEVICES`, `PYTHONPATH`.

**FP fusion is on.** In the 3.8.0 wheel `HIPOptions.enable_fp_fusion: bool = True` (`backends/amd/compiler.py:94`), and when the caller does not pass it the value is taken from `knobs.language.default_fp_fusion` (`compiler.py:179-180`), which is `env_bool("TRITON_DEFAULT_FP_FUSION", True)` (`knobs.py:497`). There is no `TRITON_FORCE_DISABLE_FP_FUSION` knob and no warning in this version. The oracle runs that default; `TRITON_DEFAULT_FP_FUSION` was unset in every t38 arm (recorded as `null` in `p1-t38.out` and `p2-t38.out`). Whether the scale step is emitted as an FMA is read from the kept assembly (O2, constant run).

**Consent preflight.** Four checks; each refuses with exit 2 and runs before every arm.

| check | scores | plant that reddens it | constructed input |
|---|---|---|---|
| kernel hash (static, stdlib, no lease) | every file under the kernel tree hashes to the pinned 38-entry list; file set equal at both ends; the list's own sha256 pinned in the Rust gate. Measured green 38/38 on arm p2-t38 | one byte flipped in a scratch copy of `batched.py`; one extra file; one line deleted from the list (also reddens the Rust pin) | no |
| environment (static) | the table above: required values present, must-be-unset absent | `USE_HUB_KERNELS=0`; `TRITON_DEFAULT_FP_FUSION=0`; `LOCAL_KERNELS` at another directory; `LD_LIBRARY_PATH` at the Gentoo ROCm | no |
| empty cache (static, re-checked after the run) | `HF_HOME` and `KERNELS_CACHE` empty before and after | a file dropped into `HF_HOME` | no |
| runtime module census (in every driver, stamped) | every loaded module with a file is under stdlib, venv site-packages, the driver's directory or the pinned kernel tree; kernel-tree modules re-hash to the list; the kernel-module count is above zero and includes `batched.py` and `utils.py` | the driver imports a module from a fifth root; the driver exits before the first forward (zero kernel modules: VACUOUS) | no |

Third-party code that executes at run is the frozen venv (torch with its bundled ROCm runtime, Triton building a C helper with gcc, kernels with its compiled extension) and the one Hub repo, whose import constructs every decorated kernel while only the batched matmul is launched.

### O2

**Probes as run, and the one remaining probe.**

All arms below ran through `run_arm` with clean witnesses on venv-t38 unless marked 3.9.0.

- **P0** (arms p0-all and p0-dev0 on 3.9.0; p0-t38): device 0 is AMD Radeon 8060S, gfx1151, capability (11, 5), total memory 124,554,051,584 B; device 1 is the RX 5700 (gfx1010). With `HIP_VISIBLE_DEVICES=0` the count is 1. `memory_clock_rate` 1000000, `memory_bus_width` 256 and `is_integrated` 1 are present; `shared_memory_per_block_optin` is absent. An `float8_e4m3fn` tensor round-trips bytewise against the CPU cast on a 6-value sample (`p0-t38.out`). Capability ≥ (8, 9), so the quantizer selects the W8A8 path.
- **P1** (`p1-t38.out`): the fp32 → e4m3 cast over 1,040 targeted inputs (every code, every tie and both neighbours, the 448/464 edge, inf, subnormals, signed zero, negatives) differs from an exact round-to-nearest-even saturating reference in 0 inputs, and equals torch's CPU and device casts; NaN gives 0x7F / 0xFF. The cast is RNE, whatever the source comment in `ConvertFpCastOpToLLVM.cpp` says ("RTNZ" above a function named `…RtneSW`; Triton source tree, not part of the wheel). The fp8 × fp8 `tl.dot` with an fp32 accumulator repeats bit-identically. Worst `|err| / Σ|terms|` against the exact sum, over 116,736 outputs at BLOCK_SIZE_M = 16: 2^-20.6 at K = 128, 2^-20.0 at K = 512, 2^-18.5 at K = 2048. On arm p1 (3.9.0) the kernel lowered to `llvm.amdgcn.wmma.f32.16x16x16.f16` (17 intrinsic calls in the LLVM IR, 64 `v_wmma_f32_16x16x16_f16` in the assembly); digest A records the same lowering on t38.
- **P1d** (`p1d-t38.out`): all 12 launch configs (`num_warps` 2, 4, 8, 16 × `num_stages` 2, 3, 4) on four shapes (2,048 to 32,768 outputs) give 0 differing outputs in every pair. At BLOCK_SIZE_M = 16 the autotune winner does not change the bits.
- **P2** (arm p2-t38, `p2-t38.out`): the unmodified kernel runs. Eight cells (2 seeds × gate_up/down × S 8/64, E = 4): repeat bit-identical 8/8; grouped against batched 0 differing outputs in 8/8; NaN 0; the bf16 output equals bf16 of the f64 evaluation of the first-party formula on all but 36 of 442,368 outputs (35 off by one bf16 step, 1 off by more, in down S64 seed 0x4101). Autotune took 138.9 s to 151.3 s per key; batched keys include S (keys at S 8 and S 64 were tuned separately).

Reading of P2: the off-by-more output is cancellation (|acc| / M ≲ 2^-13 is expected about 200 times in that cell), not a formula mismatch. Two probe fields mislead and are not cited: `same_sign` miscounts ±0, and `max_err_over_mass` ≈ 2^-8 is bf16 output rounding.

**Remaining probe: the constant run** (one arm, the only probe still to run). It supplies the constant of O5's bound and three records:

1. a driver-authored dot with the Hub kernel's shape, at BLOCK_SIZE_M = 1 (the batched entry's) and 16, at K = 16 (one WMMA instruction: the per-instruction constant C, which P1 never measured) and K = 128 (one tile, eight chained instructions), random e4m3 codes on two salts plus cancellation tiles, at least 5,000,000 outputs, against exact integer sums;
2. the kept `.llir`/`.amdgcn` of every compiled variant, read for the WMMA intrinsic, the K-chunk order and whether `acc + (dot·a_s)·b_s` is an FMA;
3. the one off-by-more element of P2 (down S64 seed 0x4101) re-run with `output_dtype=float32`, to confirm the cancellation reading against the f64 value.

(2026-12-15: the constant run ran as `p3const` (receipts under `/var/cache/rivoli/scratch/qwen4-35b-w8a8/`): record 1 is done, with the results given in O5, "The constant". Still open from this probe: record 2's reading of the kept `.llir`/`.amdgcn` for the fused operand order (whether `acc + (dot·a_s)·b_s` is an FMA), and record 3, an fp32-output rerun of P2's off-by-more element (down S64 seed 0x4101).)

### O3

**Oracle configuration and the path gate.**

**Load call.** The model class is named from `transformers.models.qwen4_moe`; token ids are supplied as data; no `AutoTokenizer`, no `trust_remote_code`. `from_pretrained(<checkpoint>, device_map={"": 0}, use_kernels=False, experts_implementation="batched_mm", attn_implementation="eager", local_files_only=True)`, then `eval()` under `no_grad()`.

- **`batched_mm`, pinned.** `BLOCK_SIZE_M = 1` (hub `batched.py:388`, `utils.py:198`), grid (S, N/128): each routed row is its own program, so its arithmetic cannot depend on other rows, which is what the engine's decode-equals-prefill rule needs. On P2's eight cells grouped and batched gave identical bytes, so no grouped or eager goldens are taken. Batched re-tunes per routed-row count (measured above, ~140–150 s per key); model-level cells therefore use fixed lengths and persisted winners.
- **`auto` excluded** because it chooses an entry per call: the guard is at `moe.py:693` (`:692` is the `compiling =` line) and `_rocm_strategy` reads device properties at `moe.py:626-640`. The properties are present on this box (P0), so absence is not the reason.
- **`use_kernels=False`** with `DISABLE_KERNEL_MAPPING=1`; the FP8 experts still load the kernel lazily on first forward. That an offline `use_kernels=True` load raises `ValueError` is derived from source and unverified; the network-unshared sandbox is the gate either way.
- **dtype not passed**: the checkpoint decides; the driver asserts the loaded per-parameter dtype census against the safetensors header census. The n-gram embedding's `weight_scale` (stored bf16, declared fp32) gets one loaded-dtype assertion in the first model-level cell; a golden for that multiply is taken only if the loaded dtype is bf16 (E6).
- **Attention `eager`**; gated-delta and conv run the model file's torch bodies (`fla`, `causal_conv1d` absent; which body ran is tagged by name). cudnn switches left at default and recorded. `recurrent_states_to_keep` 0. ~~A forward hook on `mtp.layers.0.mlp.experts` must count zero calls.~~ CORRECTED 2026-12-15: wrong. transformers 5.27.0 `modeling_qwen4_moe.py:1002,2491` names `mtp` only in `_keys_to_ignore_on_load_unexpected`; the model class builds no MTP tower, so the hook would raise before the first forward. The gate asserts that no `mtp.` module is built, and the header census skips the `mtp.` prefix.

**Path gate.** One function, `assert_w8a8_path(model, counters)`, stamped into every golden:

1. `torch.version.hip` set; `device_count() == 1`; arch starts with `gfx1151`; capability ≥ (8, 9).
2. `quantization_config.dequantize is False`.
3. Every module named `*.experts` is `FP8Experts`, count printed (~~41 is expected from the config~~ CORRECTED 2026-12-15: `num_hidden_layers` (40) is expected, still unverified until the first model-level cell); each with e4m3 one-byte weights of the checkpoint's shapes, fp32 scales, `block_size == [128, 128]`, `activation_scheme == "dynamic"`. A count of zero fails.

   Added 2026-12-15: the gate has an operator mode, for X1 arm 2's standalone experts operator goldens. The caller states the expected batched calls per forward and passes the experts modules; checks 7 and 10 are stamped `NOT APPLICABLE (operator mode)`, neither green nor red.
4. `_experts_implementation == "batched_mm"` on the config and the text config.
5. Counters on transformers' own `_FINEGRAINED_FP8` handle (counting pass-throughs, Hub files untouched): per forward, batched == 2 × layers, grouped == 0, tensor-wide == 0; a forward with zero batched calls is VACUOUS.
6. Every counted call saw bf16 input, one-byte weight, fp32 scale, and returned bf16.
7. `use_kernels is False`; `_KERNEL_MODULE_MAPPING` keys == {`finegrained-fp8`}.
8. The Triton cache holds the batched kernel and none of the grouped, tensor-wide, MX or fused ones.
9. No log record matching the quantizer's dequantise warning.
10. The dtype census.

| plant | reddens | where | constructed input |
|---|---|---|---|
| `FineGrainedFP8Config(dequantize=True)` on the tiny config | 2, 3 | CPU | no |
| `torch.cuda.get_device_capability` patched to (8, 0) during a tiny load | 2, with 9 catching the warning | device, golden arm | no |
| `experts_implementation="grouped_mm"` | 4, 5, 8 | device, golden arm | no |
| `experts_implementation="eager"` | 5 | device, golden arm | no |
| a stub model with zero `.experts` modules | 3 (VACUOUS) | CPU | no |
| a forward that routes nothing | 5 (VACUOUS) | CPU | yes: an empty input |

The dequantised first-party arm (W8A8 against dequantised dNLL, a full-scale dequantised load, the GPU/CPU dequantised references) is deferred until after the exit commit; no gate reads it.

### O4

**Goldens.**

**(a) Operator goldens.** Per-stage taps are taken for localisation, not because a final output is blind: one flipped code changes roughly 370 to 1,000 bf16 outputs (derived, numerics critique), so the output alone would go red but could not say which stage is wrong.

*Draws.* Real geometry, small expert count: hidden 2048, intermediate 512, top-k 8, E = 16, block [128, 128]; two salts, `w8a8-anchor-1` and `w8a8-anchor-2`. Nothing is drawn in floating point on either side; all tensors are regenerated from the salt through `crates/oracles/src/torchdraw.rs` (name-keyed seed, 24-bit draws) with integer post-processing, and each tensor's sha256 is stamped and re-derived by the Rust gate.

- weight codes, two draws per salt: code-uniform (`r24 * 254 >> 24` over the 254 non-NaN codes), and Gaussian-quantised, because code-uniform weights do not look like the checkpoint (an Irwin–Hall sum of twelve 24-bit draws, mapped to a code through an integer threshold table vendored with its sha256);
- weight scales: fp32 bit patterns from integers, exponent range read from the checkpoint's `weight_scale_inv` tensors, 23 random mantissa bits;
- activations: bf16 bit patterns from integers, exponent 2^-8 to 2^4, both signs;
- routing: `top_k_index` without replacement, `top_k_weights` fp32 positive summing to one.

*Adversarial rows*, labelled in the metadata, each count asserted above zero: `zero_row`; `zero_tile`; `tiny_amax` as ENTIRE rows (every tile of the row below the threshold) at amax 2^-40, 2^-33, 2^-32 and 2^-31, and the same rows built as the down projection's input `h`, which needs a kernel-entry call because the module produces `h` itself; `neg_zero`; `ties` (amax 1.75·2^j so the scale is a power of two, elements on e4m3 midpoints both ways, both signs, subnormal midpoints included); `div_vs_recip` (pairs where division and reciprocal multiply give different codes, found deviceless); `amax_element` (the element equal to amax, both signs; the quotient is at most 448·(1 + 2^-23), so this row does not saturate and is not called saturation); `range` (one tile at 2^6 among tiles at 2^-6); `cancel`; `nonfinite` (scored as a class only).

*Note 2026-12-15, as built in the draws module (857d775):* `cancel` is REAL cancellation,
constructed per salt and projection against the drawn weights (exact |acc|/M <= 2^-26 achieved,
asserted <= 2^-10), routed as kernel-entry rows to one named expert. The earlier sign-flipped-tile
row is kept as `sign_pair` and claims no cancellation. `tiny_amax` straddles the first-party 1e-12
guard (2^-40, 2^-33, 2^-32 below; 2^-31 above, a_s about 1.0394e-12), asserted. Adversarial rows
live in separate kernel-entry tensors (`adv.x` 14x2048, `adv.h` 4x512) because the decode case has
one token. The `div_vs_recip` hit list is returned as metadata, to be vendored. The Gaussian
threshold table sha256 is `581f6f0e675572607bed081834aa47cbd5acc56ba93a6dd5517eb18bf4380119`
(sigma = 112 in value units, a construction choice).

*Cases.* `decode`: 1 token, 8 routed rows. `prefill`: 5 tokens, 40 routed rows, whose first token repeats the decode token so the row-independence comparison is bytewise and free. Both projections: K 2048 → N 1024 and K 512 → N 2048. A third case, `real`, takes the weights and scales of two experts in two layers from the checkpoint (their sha256 stamped, the weights not vendored) with drawn activations; the Rust gate scores it where the checkpoint is present and prints NOT EXAMINED elsewhere, and the engine chain rows on the device always run it (these are the real-weight rows of E2 and E5). (CORRECTED 2026-12-22: the rows as captured hold real activations, 20 tokens of real text, not drawn ones. Without the checkpoint the device chain prints a skip too; `RIVOLI_QWEN4_MOE_CKPT_REQUIRED=1` makes the skip a failure, and an acceptance arm sets it.)

*First-party calls.* The `FP8Experts` module built as transformers builds it (`finegrained_fp8.py:988-1008`) with `_experts_implementation = "batched_mm"`, so bf16 SwiGLU, bf16 weighting and the bf16 combine are inside the golden; plus kernel-entry calls for the measurement taps.

| tap | content | source |
|---|---|---|
| `x` | (tokens, 2048) bf16 | driver |
| `up.codes`, `up.scale` | e4m3 codes and fp32 scales per 128 tile | the package's standalone `fp8_act_quant(A, 128)` (hub `utils.py:783-820`; same expression as the inline quantiser, `utils.py:440-441`) |
| `qdq` | fl(q · a_s) per element | the one-hot probe: the batched entry with weight code 1.0, weight scale 1.0 and `output_dtype=torch.float32`, so each output is exactly fl(q·a_s) of one input element. This is the direct tap of the inline quantiser that P1 lacked, and the division check |
| `up.acc` | (rows, 1024) fp32 | batched entry with `output_dtype=torch.float32` (`batched.py:363`); a measurement tap |
| `up.out` | (rows, 1024) bf16 | the module's first kernel call, captured by the counter |
| `h` | (rows, 512) bf16 | the module's SwiGLU, `_apply_gate` (`finegrained_fp8.py:799-821`); the driver asserts from the config that its softcap, alpha and limit branches are off |
| `down.codes`, `down.scale`, `down.acc`, `down.out` | as above on `h` | as above |
| `w.bf16`, weighted rows | `top_k_weights.to(bf16)`, `down.out * w` | driver, checked against the module |
| `out` | (tokens, 2048) bf16 | the module's return |

Tables taken once in the golden arm: the device's `act_fn` over all 65,536 bf16 inputs; 10^6 bf16 products against `bf16_rne(a·b)`; 10^6 eight-term bf16 slot sums against three host models (sequential bf16, fp32-accumulate-then-round, pairwise); P1's 1,040-input cast sweep vendored as `w8a8-cast-sweep.bin`.

**(b) Seam with the CPU tiny-config anchor (plan Q2).** Q2 keeps every operator outside the routed-expert arithmetic, through the router's outputs (`top_k_index`, fp32 renormalised `top_k_weights`). The W8A8 anchor takes those as given inputs and gates everything from the bf16 cast of the weights to `out`. Q2's expert-value rows are marked as not claiming this member's expert arithmetic, so no value is gated under two tolerances. Composition at real weights is the model-level reference.

**(c) Model-level reference.** Cells, in order: the first cell is the full load, all path assertions, the n-gram loaded-dtype assertion, and a 32-token greedy decode from the README prompt ids with load time, autotune time, decode rate and peak GTT/RSS timed as separate spans; then bench32; then the sibling's four 256-token windows (code, math, narrative, window). More cells only if the measured rate allows. Per cell `.ids`, `.nll`, `.top2`, `.txt` in the sibling's `rivoli-ids v1` format, named `tests/qwen4-moe-reference-<cell>.*`, header `backend=transformers-rocm-w8a8` plus the stamps of (d) and the command line.

**(d) Container, stamps, Rust gate.** The existing container (`crates/oracles/src/golden.rs`, read by `GoldenSet::read_anchor_for`), written by the sibling's `write_golden` with the member's magic, which arrives with `Arch::Qwen4Moe` in plan stage Q1; the Rust half cannot land before Q1. Codes and fp32 bit patterns go in the int table. Stamps, by value: Hub commit and hashes, the lock's sha256, device and arch, the load flags, autotune winners, effective fp-fusion and FMA presence, the IR hashes, the path-gate and preflight verdicts with counts, the counters, salt and tensor hashes, the witness verdict.

Vendored: `crates/oracles/tests/w8a8-anchor-<case>-<salt>.bin`, `w8a8-anchor-tables-<salt>.bin`, `w8a8-cast-sweep.bin`; record `docs/measurement/qwen4-35b-a3b-reference/w8a8-anchor.md` (front matter, one INDEX row) with `w8a8-venv.lock`, `finegrained-fp8-3c8fcc86.sha256` and `w8a8-ir/`. Regeneration: `crates/oracles/tests/w8a8-anchor.sh` in the `anchor-lib.sh` shape (`begin_matrix`, `regen_cell`, `vendored_check`) with `run_arm` from `tests/gpu-witness.sh`; its census globs the directory the files are in.

Deviceless Rust gate `crates/oracles/tests/w8a8_anchor.rs`, over one spec-oracle module `crates/oracles/src/tileq.rs` (pure Rust, f64 exact values; the e4m3 cast is `rivoli_core::num::f32_to_e4m3`, `crates/core/src/num.rs:128`, which returns 0x7f for every NaN, so `nonfinite` rows compare as a class; draws via `torchdraw.rs`). It checks byte pins, stamps, regenerated-input hashes, then each tap under O5 with an examined count per tap and a failure on zero. The same module is the engine suite's host oracle (E4) and the selection-rule emulator (E2). (CORRECTED 2026-12-15: the spec oracle's e4m3 cast is `rivoli_oracles::v4oracle::numerics::e4m3_encode` (`crates/oracles/src/v4oracle/numerics.rs:68`; true round-to-nearest-even, saturating), not `rivoli_core::num::f32_to_e4m3`: that function rounds subnormal ties half-away, and P1 measured the first-party cast as RNE. `f32_to_e4m3` is left unchanged.)

### O5

**Tolerances and controls.** Exact where the stage is one correctly rounded operation or a measured table; the bound form of the numerics critique (D.9, D.11) for the dots. Every constant is stamped with its run, seed and count in `w8a8-anchor.md` and lives as one new table in `crates/oracles/tests/common/tolerance.rs`, where floor and tolerance are separate statements that must agree.

| tap | rule |
|---|---|
| T0 `codes`, `scale`, `qdq` | bitwise. The cast is RNE-saturating (P1). Whether the scale is `amax / 448` or `amax · fl(1/448)` is decided by the one-hot `qdq` tap on both salts; if neither matches bitwise, nothing is built (E2, S0) |
| T1 `acc` | `abs(acc_golden − d) ≤ B_oracle`, with `d` the f64-exact value of the spec and `B_oracle = (8·C + (tiles + 2)·2^-24)·M`, `M = Σ_tiles a_s·b_s·Σ abs(a8·w8)`. Each tile is charged against its own mass inside `M`; there is no extra factor of the tile count |
| T2 `out` (bf16) | `bf16_down(d − B_oracle) ≤ out ≤ bf16_up(d + B_oracle)`; the count of `out ≠ bf16_rne(d)` is recorded per draw |
| T3 `h` | exact against `bf16_rne(table[gate]·up)` under the measured SiLU table and product check; if the product check has mismatches, the measured product rule is recorded and used |
| T4 weighted rows | exact, `bf16_rne(down.out · w.bf16)` |
| T5 `out` combine | exact under the one host model with zero mismatches on the 10^6 slot sums; if none has zero, the analytic seven-rounding bound at the largest partial, with the census printed |

**The constant.** `C` is the per-instruction constant of one `v_wmma_f32_16x16x16_f16`: the worst `|err| / Σ|terms|` of the K = 16 probe of the constant run (two salts, cancellation tiles, ≥ 5M outputs), rounded up to the next power of two, one binade above the measured worst, as in gate-red-proofs §29. The K = 128 probe must lie under `8·C`; if it does not, the eight instructions carry the accumulator differently and `8·C` is replaced by the measured per-tile constant under the same rounding-up rule. `(tiles + 2)·2^-24` counts one rounding per tile accumulate and the two scale multiplies; if the kept assembly shows the scale step fused, the count is recomputed from the instruction sequence. `B_oracle` must lie above the oracle's own measured worst on both salts (the golden arm checks this; a `B_oracle` below it is the plant). Nothing here is a chosen number. Still to be measured: `C` and the per-tile check (constant run); the FMA question (constant run IR, confirmed in the golden arm's IR of the batched kernel at BLOCK_SIZE_M = 1); the oracle's worst on both salts, the SiLU table, the product check and the slot-sum model (golden arm). (2026-12-15: MEASURED and ruled. the constant run ran 2026-12-15 (run `p3const`; receipts under `/var/cache/rivoli/scratch/qwen4-35b-w8a8/`): K = 16 worst 2^-21.47, so `C` = 2^-20 (coordinator ruling: next power of two 2^-21, one binade above); the K = 128 probe worst 2^-19.88 lies under 8·C = 2^-17, so the 8·C form stands. `WMMA_C` in `crates/oracles/src/tileq.rs` is 2^-20. C and the per-tile check are therefore no longer "still to be measured"; still open are the FMA question, the oracle's worst on both salts, the SiLU table, the product check and the slot-sum model. Caveat: `p3const.err` shows "(null): No such file or directory" four times; its cause is to be read before the run is cited in `w8a8-anchor.md`.)

(2026-12-15: spec-oracle rulings as implemented in `crates/oracles/src/tileq.rs`. (a) The scale rule and the division rule are switchable data (`ScaleRule`, `DivRule`), decided by the one-hot `qdq` tap, not hard-coded. (b) `silu_mul_bf16` takes the activation as a parameter, so the measured device SiLU table is what is scored. (c) `Projection` carries the value, the per-tile mass and the tile count, and `bound()` is B_oracle. (d) Zero tiles and NaN codes are refused. (e) The sign of a zero result (-0) is left open by design until the golden arm shows the first-party behaviour.)

**How the engine is scored.** Stage by stage with the golden's own upstream tap as input, so a legitimate bf16 flip upstream does not cascade.

- *Bound route* (candidate A): `|acc_engine − acc_golden| ≤ B_oracle + B_engine`, where `B_engine` is the same analytic per-tile-mass form over the engine kernel's own instruction count (for A: the fp32 `fmuladd` chains and `wave_sum` of `prelude/dot_fp8.rs:199-224`). At bf16 outputs the explained-flip rule: every output differing from the golden lies within `B_oracle + B_engine` of a bf16 rounding boundary; the unexplained count must be zero and the examined count non-zero. Plants: `B` shrunk below the oracle's measured worst reddens `acc`; one code flipped on the largest-magnitude weight term with `B` unchanged (×1) reddens `acc`.
- *Bitwise route* (C-WMMA only, E2): exact equality on `acc` and `out`; plant: one bit flipped in one output reddens it.

**Controls.** Operator level: the golden arm is repeated in a second process with a fresh Triton cache, and the two must be byte-identical (P2 and P1d already showed repeat and config independence; this repeats it at the golden's own shapes and BLOCK_SIZE_M = 1). If they differ, operator goldens are scored only by the bound forms and regeneration is checked against the bound, never by `cmp`.

Model level, three arms per cell in separate processes: A (fresh cache, the vendored reference), A-replay (a copy of A's cache: run-to-run repeat), A' (fresh cache: winner sensitivity; a differing-winner count of zero is printed as NOT EXAMINED). Outcomes:

1. all three byte-identical: ids by the prefix rule against A; dNLL against A; regeneration by `cmp`;
2. A-replay identical, A' differs: A with its winners stamped is the reference; regeneration reuses A's kept cache;
3. A-replay differs: regeneration is by the bound; the id gate examines each prompt only up to the first position where a control arm differs from A (examined count printed, zero is VACUOUS); an engine flip at a position whose top-2 margin is below the measured A-versus-control logit floor is reported as a near-tie and stays red; the dNLL gate reports UNCALIBRATED (exit 1), as `tests/ppl-gates.sh` does for a non-reproducing arm, and the predicate goes to the owner.

The dNLL band is the pre-registered ±ln(1.01); INCONCLUSIVE is never a pass. The sibling passes that band with the power-of-two rule against a reference that quantises no activation (`tests/qwen-parity.sh:8-14`), so the band is not claimed to discriminate the activation rule.

### O6

**Defect matrix.** Every gate ships a recorded red run. "Constructed" means the plant reddens only on purpose-built rows; "random" means the random draws suffice.

**Operator (spec oracle in `tileq.rs` against the goldens; all deviceless).** Each plant names the first tap that must redden; taps upstream of it must hold. Both salts.

| plant | reddens | input needed |
|---|---|---|
| power-of-two-ceiled scale (the engine's present rule) | `up.scale` (the two rules agree on ~0.8% of tiles) | random |
| reciprocal multiply instead of division | `up.codes`, `qdq` (~15–19 differing codes per salt); random rows are not claimed to hold | random |
| cast truncates | `up.codes` (48% of codes differ) | random |
| cast rounds half away from zero | `up.codes` (~0.26% of codes) | random |
| 1e-4 amax floor in place of the 1e-12 divisor guard | `up.scale` on `tiny_amax`, `zero_row`, `zero_tile` and `neg_zero` rows, and `down.scale` through the kernel-entry call on constructed `h`; holds elsewhere (CORRECTED 2026-12-15 by the draws review: the first form said `tiny_amax` only, but at amax 0 the correct scale is 0 and the planted one is about 2.2e-7, so the three zero rows redden too) | constructed (entire rows) |
| floored scale used as the multiplied scale | `up.acc` on `tiny_amax` rows only; `up.codes` holds | constructed |
| one scale per row instead of per 128 tile | `up.scale` | random (`range` rows sharpen it) |
| weight scale indexed (k tile, n tile) | `up.acc`; `up.codes` holds | random |
| scale applied once after the K loop instead of per tile | `up.acc`; control: the per-element `(q·a_s)` reassociation stays inside `B` | random (tile scales differ on random rows) |
| one K tile dropped | `up.acc` | random |
| SwiGLU in fp32, one rounding at the end | `h` (27% of pairs differ) | random |
| no bf16 rounding between the two matmuls | `h` | random |
| gate and up halves swapped | `h` | random |
| down input not re-quantised | `down.scale` | random |
| routing weights kept fp32 in the multiply | weighted rows | random |
| combine in the wrong order or precision (whichever host model the slot-sum table rejects) | `out` | random |
| `B` shrunk below the oracle's measured worst | `up.acc` | random |
| one code flipped on the largest-magnitude weight term, `B` ×1 | `up.acc` | random (the plant edits one code) |

Controls that must hold: the unmodified spec on both salts and both weight draws; a different valid summation order inside a tile (inside `B`); the per-element `(q·a_s)` reassociation. The unrounded-f32 quantiser input is invisible to every oracle tap (the goldens' inputs are bf16); it is carried by the engine matrix (E4).

**Pins (Rust, deviceless).** One byte of a vendored `.bin` changed reddens its byte pin; stamped `experts_implementation` rewritten to `auto`, or the Hub commit changed, reddens the provenance assertion; a golden of the other salt under this salt's name reddens the regenerated-input hash; counters stamped zero reddens the VACUOUS refusal; the sibling's magic reddens `read_anchor_for`. None needs constructed input.

**Consent and path gates**: the plant tables in O1 and O3. **Regeneration**: the `anchor-lib.sh` matrix's own refusals (narrowed run prints the unverified census; empty output directory exits 1); no bespoke plants.

**Model level.** The plan's red proofs stand (a changed reference id reddens the id gate; `--expect-red=outside` with a scale-perturbed shadow artifact reddens dNLL). No forced-old-rule parity arm: the leak plant L2 (E3), the member mapped to the old rule, reddens the operator-level chain rows, and that carries the claim.

A proof that refuses to go red is kept as a failed plant with its reason.

### O7

**Oracle device arms.** Run so far, all with clean witnesses: p0-all, p0-dev0, p1, p1d, p2 (3.9.0 stack; p2 is the compile failure of O1) and p0-t38, p1-t38, p1d-t38, p2-t38. Remaining arms are in X1 with estimates. Every arm: one flock per arm taken by `run_arm`, exit code read unpiped, a non-empty witness is exit 3 and the arm is discarded and reported. Triton compiles inside the arm by necessity (the target is the live device and autotune times on it); no cargo build happens in or between oracle arms. Before any lease, deviceless: static preflight green, drivers reviewed by someone other than their author, the CPU plants of O1, O3 and O6 recorded, inputs generated and hashed. Model-level arms require `MemAvailable ≥ 75 GiB` and a GTT baseline under 1 GiB before the lock; the full model is about 57 GiB on the device (derived from the checkpoint, unmeasured). After the model-level arms, the caches of the A arms are copied to cold storage beside the checkpoint (regeneration under outcome 2 needs them).

### E1

**Arithmetic delta between first-party and the Qwen arm today.**

First-party, batched form: hidden states bf16; router weights renormalised in fp32 then cast to bf16; per routed row and 128-wide K tile `a_s = amax/448`, `q = (a / max(a_s, 1e-12))` cast RNE to e4m3 (hub `utils.py:440-441`), `acc += dot(q, b) · a_s · b_s` in fp32 (`batched.py:149-160`), the dot being eight chained `v_wmma_f32_16x16x16_f16` per tile at BLOCK_SIZE_M = 16 (P1; the batched entry's BLOCK_SIZE_M = 1 lowering is read from the golden arm's IR); output bf16; SwiGLU in bf16 by `_apply_gate` (`finegrained_fp8.py:799-821`); the down projection re-quantises that bf16 tensor; `down · w.bf16` in bf16; bf16 `sum(dim=1)` over the slots; shared expert added in bf16.

Engine today: decode `moe_routed_experts` (`crates/engine/src/qwen/forward.rs:508-539`; CORRECTED 2026-12-14: moved by the E3 pre-work, now `crates/engine/src/qwen/expert.rs:62-89`, called from `forward.rs:408`) quantises x in place with the power-of-two rule, runs `gemv_fp8_bf16` (bf16 store, `crates/kernels/src/mla.rs:333`), an unrounded f32 `swiglu`, the quantiser again, the down GEMV, then folds into `sub` in f32. Prefill uses the same kernels row-batched (`gemm_fp8_bf16_rows` is bitwise the GEMV at m = 1; `moe_combine_rows` is bitwise the f32 fold).

| # | item | first-party | engine today | status | needed for |
|---|---|---|---|---|---|
| 1 | scale rule | fl(amax/448), unfloored; divisor max(a_s, 1e-12) | power-of-two ceiling of max(amax, 1e-4)·fl(1/448), `ACT_QUANT_AMAX_FLOOR = 1e-4` (`crates/kernels/src/mla.rs:219-239`, `prelude/actquant.rs:10,24-28,45`; confirmed at source) | the rules agree on ~0.8% of tiles (numerics critique) | the declared arithmetic |
| 2 | where scales apply | (tile dot · a_s) · b_s per tile | fl(q·s) per element, then `fmuladd` chains per 4 columns (`prelude/dot_fp8.rs:199-224`) | association only; the bf16 flip rate is an estimate until S1's emulation scores A against the goldens | bit-closeness only |
| 3 | dot shape | WMMA f16 per tile (above) | 32 lane-strided ascending fp32 chains, then `wave_sum` | association; makes A unable to be bitwise | bit-closeness only |
| 4 | gate_up and down outputs | bf16 | bf16 | match | — |
| 5 | SwiGLU | bf16 SiLU then bf16 product | unrounded f32 | 27% of pairs differ (numerics critique) | defines the second quantiser's input |
| 6 | routing-weight cast | bf16 | bf16: `normalized_weight` narrows after the division (`crates/engine/src/qwen/engine.rs:701-703`; confirmed) | match | — |
| 7 | slot combine and shared add | bf16 products, bf16 sum (model measured in the golden arm), bf16 add | f32, unrounded | bf16-ulp class, after the kernel | bit-closeness; deferred (E6) |
| 8 | first quantiser input | a bf16 tensor | unrounded f32: `gated_residual_collapse_f32` writes `acc / n_r` without rounding (`crates/kernels/src/residual.rs:319-335`; rows form `prefill_ops.rs:121-126`; confirmed) | not seen by any oracle tap | DE6 |

Rows 1 and 5 are what the member's arithmetic requires. Rows 2 and 3 decide only whether bitwise equality with the oracle is reachable. Row 8 is decided by DE6.

### E2

**Candidate A, the selection rule, and the escalation.**

**Candidate A** (built first): one quantise-dequantise kernel `act_quant_f8_amax_prefix` on the existing `ActQuantPrefix` kernarg, per (row, tile): amax from zero, `s = amax / 448` (or the reciprocal form if the one-hot tap selects it), `d = max(s, 1e-12)`, `out = e4m3(rne(x / d)) · s` (multiplied back by `s`, not `d`, as `dot · a_s` does); plus one elementwise `silu_mul_bf16` on the existing `Gate` kernarg computing bf16(bf16(silu(g))·u) with the formula fixed by the `h` tap. Both feed the untouched `gemv_fp8_bf16` / `gemm_fp8_bf16_rows`. No new kernarg; P5 bytes per token unchanged; compute cost one elementwise kernel swapped for another (to be timed, E5). The quantiser is the only larger-than-rounding difference and is common to every consumer, so its goldens, suite and `silu_mul_bf16` carry over whole on escalation.

**Selection rule** (inputs are the vendored goldens; emulation is `tileq` on CPU; no kernel is built before it has spoken):

- **S0, quantiser.** The emulated quantiser equals the `qdq` and `codes` taps bitwise on both salts and every adversarial row, under `amax / 448` or `amax · fl(1/448)`; the golden picks which, and the count of rows where the two differ is printed and non-zero. If neither matches, stop and re-read the kernel.
- **S1, consumer.** A-emulated `acc` lies within `B_oracle + B_engine` of `acc_golden`, and its bf16 outputs pass the explained-flip rule, on both salts, both weight draws and the real-weight rows (O5). If so, build A. (CORRECTED 2026-12-16: S1 ran as `304fe3a` through one shared host model of the shipped consumer, `rivoli_oracles::fp8_consumer`, and candidate A lies inside the bound on the vendored goldens: 724,992 outputs, worst |acc_A - acc_g| / (B_o + B_e) 0.119, worst |acc_A - d| / B_engine 0.388, 140 bf16 flips, 510,680 outputs off fl(d); the commit's words: "The route is candidate A." The real-weight rows (O5) were NOT EXAMINED, printed every run, because no vendored golden holds one, so that clause of S1 was not met. S1 is not independent evidence: given T0 and T1 the headline bound follows from a rounding count, so it cannot fail for an association reason. What has teeth is pinned instead: flip counts per (family, draw), the count off the exact value, and the measured ratio held in a 1% window.) (2026-12-22: the real-weight clause is met. Two experts in each of layers 0 and 39, 20 tokens of real text, 245,760 outputs: worst |acc_A - acc_g| / (B_o + B_e) 0.0128, 22 bf16 flips, all explained. The cell was captured once; no repeat arm covers it.)
- **S2, escalation.** If A fails S1, the named escalation is **C-WMMA**: an engine consumer over unscaled codes and per-(row, tile) scales that issues the oracle's instruction sequence (eight chained `v_wmma_f32_16x16x16_f16` per tile, then the scale step associated as the oracle's IR shows, fused if it is fused), gated bitwise on the device against the `acc` and `out` taps. It is not built up front; its scope is an owner item.

The fused-projection candidate is not built. An IEEE-order emulation grid is not used to select anything: the oracle's dot is WMMA, which no IEEE order reproduces, and the only bitwise route is C-WMMA. This member is never routed through `gemm_fp8_bf16_w16`: it truncates activations to bf16 and is exact only for power-of-two scales (`crates/kernels/src/gemm_fp8_wmma.rs:6-10`).

### E3

**Per-member dispatch, and the proof that nothing else moves.**

**Selecting data.** `expert_arith: ExpertArith` on the Qwen arm's `Dims` (`crates/engine/src/qwen/geometry.rs:18-42`), variants named for behaviour: `Pow2Prescaled` (today's rule) and `AmaxDivBf16`. The source cannot be `quantization_config`: both members' config.json declare the identical block (fp8, dynamic, [128, 128]; read from `/var/db/rivoli/qwen38-flash-next-art/config.json` and `/var/db/rivoli/qwen4-35b-a3b-fp8-src/config.json`). It is member identity through one checked table in `crates/artifact/src/qwen_config.rs` keyed on the validated (root, text) model_type pair, whose validation is at `qwen_config.rs:326-337` and `:341-351` (CORRECTED 2026-12-15 from `:303-307` and `:344-345`; `ensure_root_pair` at `:333`, `ensure_text_half` at `:341`). The new member's pair is not admitted there yet, so the census "every admitted model_type has a row, every row is admitted" is vacuous for the member until Q1 admission lands; until then it holds the sibling's row only, and says so in its printed count. (CORRECTED 2026-12-16, as shipped in 50ee94c: the table is `EXPERT_ARITH` in `crates/artifact/src/qwen_config/member.rs`, not in `qwen_config.rs`, and it is keyed on the TEXT half's `model_type` alone, by each member's own `TEXT_MODEL_TYPE` constant, not on the (root, text) pair. `ExpertArith` is reached through a derived method, `QwenTextConfig::expert_arith()`, which refuses a text `model_type` with no row instead of inheriting a sibling's rule; `Dims::from_config` fills `Dims.expert_arith` from it, so the existing pin-against-config comparison refuses a mismatch. The census `every admitted model_type has a row, every row is admitted` was NOT built: no list of admitted members exists to derive it from, and the commit holds only that the table's keys are distinct (`table_keys_are_distinct`). Its tests parse the vendored `config.json` of each member.)

**Sites.** Exactly two helpers read the field: `expert_quantise(buf, rows, n)` selects `launch_act_quant_f8_prefix` or `launch_act_quant_f8_amax_prefix` (same signature, one `match` yielding a fn item), and `expert_swiglu(g, u, n, h)` selects `launch_swiglu` or `launch_silu_mul_bf16`. The four quantise sites (decode via `act_quant_f8_inplace`, `forward.rs:111-123`, at `:511` and `:527`; prefill open-coded at `forward.rs:1070` and in `run_expert_group`, `engine.rs:551-622`) and the two routed SwiGLU sites (`forward.rs:520`, `engine.rs:593`) go through them. (CORRECTED 2026-12-14: implemented in the working tree, device check and commit pending. `act_quant_f8_inplace` no longer exists; it is `expert_quantise`, `expert.rs:42-46`. Current sites: decode `moe_routed_experts` calls `expert_quantise` at `expert.rs:66` and `:77` and `expert_swiglu` at `:76`; `run_expert_group` (`expert.rs:92-153`, no longer in `engine.rs`) calls `expert_swiglu` at `:138` and `expert_quantise` at `:139`; prefill `moe_tail` calls `expert_quantise` once at `forward.rs:992`. `expert_swiglu` (`expert.rs:54-56`) takes three arguments `(g, u, n)`, in place with the gate buffer as output, not the four of the sentence above: a fourth pointer parameter scored below 10 in CodeScene, and both routed sites were already in place.) (CORRECTED 2026-12-16, as shipped in 688a826 in `crates/engine/src/qwen/expert.rs`: the dispatch is NOT one `match` yielding a fn item. Each arm hands its launcher BY NAME to a small helper as that helper's first argument (`quantise_by(launch_act_quant_f8_prefix, rows)` and `quantise_by(launch_act_quant_f8_amax_prefix, rows)`, `gate_by(launch_swiglu, ..)` and `gate_by(launch_silu_mul_bf16, ..)`), because the liveness census in `crates/cli/tests/kernel_coverage.rs` is textual: it counts a launcher passed as a helper's first argument as a production caller, and one picked into a variable first would read as uncalled. The helpers also take the member's `ExpertArith` as an argument rather than reading `self`.)

**Pre-work, one commit, byte-neutral.** Move `fp8_proj`, `act_quant_f8_inplace`, `moe_routed_experts` and `run_expert_group` into a new `crates/engine/src/qwen/expert.rs` (`forward.rs` is at 1,168 of the 1,200 cap, `engine.rs` at 752), and route the six sites through the two helpers with one rule each. Same kernels, same arguments. (CORRECTED 2026-12-14: implemented in the working tree, device check and commit pending; `expert.rs` is 154 lines, `forward.rs` 1,082, `engine.rs` 678. `expert_swiglu` takes `(g, u, n)`, three arguments, in place, because a fourth pointer parameter scored below 10 in CodeScene and both routed sites were already in place.)

**Nothing else moves.** `act_quant_f8_prefix`'s body (`mla.rs:217-239`) is factored generic over the scale rule, since a copy would be a duplication finding; its emitted code is held by bit-identity row `act_quant_f8_prefix` and `tests/bit-identity.sh --census`, and by `kernel_v4_quant.rs`'s bitwise prefix test. `fast_round_scale`, `act_quant_roundtrip`, `act_quant_f8`, `gemv_fp8_bf16` and `gemm_fp8_bf16_rows` are not edited. (CORRECTED 2026-12-16: `act_quant_roundtrip` WAS edited: it now delegates to `act_quant_roundtrip_by(x, GroupScale { div: s, mul: s })` (`crates/kernels/src/prelude/actquant.rs:46-52`), and the scale rule is the `GroupScale` of `prelude/group_scale.rs`. The commit's evidence that the old kernels did not move is instruction streams of `act_quant_f8_prefix`, `act_quant_f8` and probe `ex_aq8` identical before and after, with bit-identity launcher rows 66 of 66 and probe rows 222 of 222 BIT-IDENTICAL (8a711fb; `docs/measurement/gate-red-proofs.md` §42). `tests/bit-identity.sh --census` is red at HEAD on 72 of 118 rows independent of this port (owner item 9), so it is not evidence for the sentence above.) The sibling is held by `tests/smoke-qwen.sh` (bench32 and n-gram ids), `crates/engine/tests/qwen_prefill.rs` (chunked equals sequential) and `tests/qwen-parity.sh`; V4, V4.1 and DSpark never construct the Qwen `Dims` and are held by their bit-identity rows, `smoke-v4.sh`, `smoke-v41.sh` and `tests/dspark-lossless.sh`.

| plant | reddens | input needed |
|---|---|---|
| L1: table rows swapped, the sibling mapped to `AmaxDivBf16` | the deviceless table census; `smoke-qwen.sh` bench32 on the device. If bench32 stays green its ids are insensitive to the rule, which is recorded and a logits-level sibling pin is owed | no |
| L2: the member mapped to `Pow2Prescaled` | the chain rows against the operator goldens (pow2 scale reddens on random rows). (CORRECTED 2026-12-16: the chain rows are in `crates/engine/tests/qwen_expert_chain.rs`, not `qwen_prefill.rs`; the plant ran in 688a826, `gate-red-proofs.md` §43.) | no |
| L3: the generic's old-rule instantiation given the amax-division rule | bit-identity row `act_quant_f8_prefix`; `kernel_v4_quant.rs` (CORRECTED 2026-12-16, observed in `gate-red-proofs.md` §42: the plant reddens exactly the `act_quant_f8_prefix` bit-identity row, 2,607,751 words, and nothing else; `kernel_v4_quant` stays green, 7 passed, so the prediction of a red there was wrong; `kernel_v4_compress`'s checkpoint-backed cases skipped, model not in hot storage, so that red is NOT EXAMINED) | no |

### E4

**Registration checklist for candidate A.** Two kernels, zero kernargs, no C twin. Precedent fcebbfd, which added one kernel of this shape.

1. `crates/kernels/src/prelude/actquant.rs`: `amax_div_scale(amax)` and the round trip with divisor max(s, 1e-12) and multiply-back by s, citing hub `utils.py:440-441` at 3c8fcc86 and the golden that fixed division against reciprocal.
2. `crates/kernels/src/mla.rs`: the generic body; the existing entry instantiates today's rule, `act_quant_f8_amax_prefix(a: ActQuantPrefix)` the new one. `silu_mul_bf16`: one `gate_map` row in `crates/kernels/src/activation.rs` beside `swiglu`.
3. Kernargs reused: `ActQuantPrefix` (`crates/abi/src/kernarg/mla.rs:43-55`) and `Gate`. (CORRECTED 2026-12-16, for items 2 and 3, as shipped in c223f90: `silu` is a prelude function, `crates/kernels/src/prelude/activation.rs::silu`, the division form `x / (1.0 + exp(-x))`, moved there from `moe.rs`; `swiglu`, the GLM gate-up kernels and `silu_mul_bf16` share that one body, so the `silu_mul_bf16` row of `crates/kernels/src/activation.rs` calls it rather than carrying its own.)
4. (CORRECTED 2026-12-16: as shipped in 8a711fb the host halves live in `crates/backend/src/launch/mla.rs` (`act_quant_prefix_hosts!`, one guard `act_quant_prefix_geometry`) and the launchers in `crates/backend/src/hip_prefill_gemm.rs` (`act_quant_prefix_launchers!`, one parameter list for both entries); the sentence below put both in `hip_prefill_gemm.rs`.) Host handles and host halves in `crates/backend/src/hip_prefill_gemm.rs` (249 lines; `hip_activation.rs` is at 796 of the 800 soft cap; CORRECTED 2026-12-16 (Round 15): both counts were true at the base and are stale after 8a711fb and c223f90, which edited both files; they are deleted rather than restated, because a count that lives only in prose is gated by nothing and the soft-cap warning is the live reading). The new quantiser's guard is that of `rivoli_act_quant_f8_prefix` (`crates/backend/src/launch/mla.rs:105-117`): 1001 for non-positive extents or `row_stride < n`, 1002 for a strided copy (`src != dst` needs contiguous rows), 1004 for `n % block != 0`; it is factored into one checked-geometry function both halves call. `silu_mul_bf16` reuses `rivoli_swiglu`'s guard the same way. (CORRECTED 2026-12-16, Round 14, as shipped in c223f90: the macro `act_quant_prefix_launchers!` named in the note above no longer exists. The launchers of both prefix quantisers are rows of `launcher_family!`, defined in `crates/backend/src/hip_prefill_gemm.rs`, one parameter list and one `ActQuantPrefix` block for the family. The host half of `silu_mul_bf16`, `rivoli_silu_mul_bf16`, is in `crates/backend/src/launch/activation.rs` and shares `gate_plain` with `rivoli_swiglu`, guard 1001 for `n <= 0`.)
5. Launcher rows in `hip_prefill_gemm.rs`'s `launchers!` block, argument lists of `launch_act_quant_f8_prefix` and `launch_swiglu`. (CORRECTED 2026-12-16, as shipped in c223f90: the `launch_silu_mul_bf16` row is in `crates/backend/src/hip_activation.rs`, in the `launcher_family!` block beside `launch_swiglu`, so the two share one parameter list and one fn-pointer type; the prefix quantisers' rows are in the `launcher_family!` block of `hip_prefill_gemm.rs`. Neither is in a `launchers!` block of its own. The census's row reader accepts the family row form.)
6. Suite `crates/engine/tests/kernel_act_quant_amax.rs`, bitwise against `tileq` (itself scored against the goldens by the oracle lane's deviceless gate), in the shape of `kernel_v4_quant.rs`'s prefix test. `rbf16`, `f32_dir` and the sentinel-row idiom move from `kernel_gemm_fp8_w16.rs:49-61` into the existing `crates/engine/tests/common/scoring.rs` so the suite does not clone them (2026-12-15: `rbf16` and `f32_dir` moved; the sentinel row is inline code in `run`, not a function, and stays until the second suite needs it). Rows: both salts' activations; real activations from the chain rows; zero tile; entire rows with amax below 448e-12; single spike; e4m3 midpoints after division; subnormal codes; negative zero; a non-bf16 input whose result must equal the result on rbf16 of it (if DE6 adopts in-kernel rounding); `src == dst` and `src != dst`; rows in {1, 3, 37}; n in {512, 2048, 2560}; sentinel rows past `rows`. Refusals: examined count non-zero; rows where division and reciprocal differ non-zero; rows where old and new rule differ non-zero. (CORRECTED 2026-12-16, suite rows for `silu_mul_bf16`, as shipped in c223f90: its suite is its own file, `crates/engine/tests/kernel_silu_mul_bf16.rs`, not rows of the file above. Its first two populations, which this list lacked, are the exhaustive SiLU-table sweep (every bf16 gate times `u = 1` against each salt's vendored `act_fn.out` table) and the golden `h` tap (both salts, both cases, both draws); then random bf16 pairs and the constructed edges, as `docs/measurement/gate-red-proofs.md` §42-bis lists them. Each runs as a copy and in place over `g` and over `u`.)
7. `crates/cli/tests/kernel_coverage/oracle_validated.rs`: two rows naming the suite. `docs/reference/kernel-inventory.md`: one row per kernel (`*(no C twin)*`); until the caller commit, one uncalled-table row each marked **wired**; the caller commit deletes them and fills the caller column. The census refuses either state stale.
8. `docs/measurement/gate-red-proofs.md` §42 (§41 is the pin gate of Q0b, §41-decies the oracle lane's anchor).

**§42 plants** (each a small patch, shown red, reverted; all on random suite rows unless marked): (CORRECTED 2026-12-16: for `silu_mul_bf16` the two rows below are not the plant list that ran. Nine plants ran against c223f90 and are recorded as run in `docs/measurement/gate-red-proofs.md` §42-bis: single rounding, unrounded, outer rounding dropped, the sigmoid form, halves swapped, tail mask off, the guard, a vacuous stub, and `h` written from `g` first (the in-place plant). The sigmoid form (p4) HELD as predicted and is a recorded hold, not a red proof; the other eight reddened.)

| plant | reddens | holds | input needed |
|---|---|---|---|
| `amax · fl(1/448)` for `/ 448` (or the converse, per S0) | rows where the two differ (count printed) | the rest | random |
| `fast_round_scale` in the new instantiation | nearly every row | zero tile | random |
| amax seeded at `ACT_QUANT_AMAX_FLOOR` | entire rows with amax below 1e-4 | all others | constructed |
| no 1e-12 guard | zero-tile row (NaN) | all others | constructed |
| multiply back by max(s, 1e-12) | rows with s below 1e-12 | all others | constructed |
| one scale per row | every multi-tile row | single-tile shapes | random |
| **unrounded f32 quantiser input** (D.5: invisible to every oracle tap) | the non-bf16 metamorphic row, or, if DE6 places the rounding upstream, the chain row fed a non-bf16 x | every bf16-valued row | constructed (non-bf16 input) |
| `silu_mul_bf16` with a single rounding | rows where double and single rounding differ | the rest | random |
| `silu_mul_bf16` unrounded | nearly all | exact-zero rows | random |
| tail mask off | the sentinel guard | all values | no |

The suite's stub arm (zero rows examined) prints VACUOUS and fails. L1–L3 are recorded in the same section. Plants of the spec oracle are not repeated in the chain rows.

### E5

**Gates and the acceptance criterion.**

Gates the route adds, each with its red proof above: the oracle lane's deviceless anchor gate and its matrix (O6); the kernel suite and §42; the two census rows; the member table census; the chain rows in `qwen_prefill.rs` (the expert helpers run on the operator golden's `x` and the draws' weights, scored per tap against T0–T5 with `B_engine` for A); the member's parity arm. (CORRECTED 2026-12-16: the chain rows live in `crates/engine/tests/qwen_expert_chain.rs`, not `qwen_prefill.rs`, and as shipped in 688a826 they are held bitwise per stage, each stage fed the golden's own upstream tap, not scored per tap against T0–T5 with `B_engine`; `gate-red-proofs.md` §43.)

**Acceptance for D7**, on witness-clean arms:

- (a) §41-decies and §42 complete: every plant red where it should be and holding where it should.
- (b) The chain rows are green on both salts, both weight draws and the real-weight rows. (2026-12-16 status: green on both salts and both draws in 688a826; the real-weight rows are OWED and NOT EXAMINED, printed every run, because no vendored golden holds one.) (2026-12-22: the real-weight rows are vendored and in the chain suite; Round 21 has their status.)
- (c) Paired dNLL of the member against the device W8A8 reference: the pooled 95% interval lies inside ±ln(1.01) and its half-width is smaller than the band (the `tests/qwen-parity.sh` rule).
- (d) Greedy ids token-identical under the prefix rule, conditional on the oracle's own model-level control (O5 outcome 1 or 2) and the engine's own determinism (two runs, ids and final logits byte-identical); otherwise the predicate goes to the owner.
- (e) L1 red, and the sibling's pinned ids unchanged.
- (f) One recorded line: the dNLL band does not discriminate the activation rule (O5); D2 is carried by (a) and (b).

Cost (P5 unchanged; compute only): the new quantiser and `silu_mul_bf16` timed against the kernels they replace at m = 1 and at prefill row counts, release build, paired arms, no build between arms.

### E6

**Other differences the GPU oracle exposes.**

1. **N-gram scale dtype.** First-party computes `rows.to(weight_scale.dtype) · weight_scale` (`finegrained_fp8.py:467-469`), the parameter declared fp32 and stored bf16; the engine computes `e4m3_to_f32(b) · scale` in f32 (`crates/engine/src/qwen/ngram.rs:188`), exact. One loaded-dtype assertion in the first model-level cell decides it: bf16 means one host-side rbf16 for this member and a small golden of the n-gram rows; fp32 means nothing changes there. (2026-12-22: it loads as bf16. Nothing changes even so: the scoring reference is first-party with an fp32 pipeline, by the owner's ruling, its scale is fp32, and the engine's f32 product is that arithmetic.)
2. **bf16 pipeline against f32 pipeline.** First-party rounds to bf16 between ops (fp32 islands where the model says `.float()`); the Qwen arm's kernels are the `_f32` family. Not new (the sibling passes its band with it), but it bears on the ids predicate; first-divergence positions are recorded as diagnostics.
3. **GPU against CPU torch for non-expert ops**: unmeasured; the dequantised references that would isolate it are deferred with the dequantised control arm.
4. **Implementation choice**: batched is pinned; grouped equalled it bytewise on P2's eight cells.
5. **Combine and shared add** (E1 row 7): the slot-sum model is measured in the golden arm; a bf16 combine kernel is built only if a D7 gate is red and the chain rows localise the miss there.
6. **Not on this path**: no dense FP8 linear; the MTP head's experts would inherit this design if ported.

**DE6, open until measured.** Whether the new quantiser reads rbf16(x) (or the rounding moves upstream into the member's residual collapse) is decided after measuring, on the first engine model-level run of the member, the fraction of first-quantiser codes that differ between x_in and rbf16(x_in) and the paired dNLL with and without it. The D.5 plant stays in the matrix either way.

### E7

**Interfaces, and what the kernel lane may do before a lease.**

Backend: `launch_act_quant_f8_amax_prefix(src: *const f32, dst: *mut f32, rows, row_stride, n, block, stream) -> Result<()>`, argument for argument `launch_act_quant_f8_prefix`, `src` may equal `dst`, refusals 1001/1002/1004; `launch_silu_mul_bf16(g, u, n, h, stream)`, argument for argument `launch_swiglu`, `h` may equal `g`. (CORRECTED 2026-12-16, as shipped in c223f90, `crates/backend/src/hip_activation.rs`: `h` may alias `g` or `u`, not only `g`, and `g` and `u` must hold bf16 values, which the launcher does not round. The row is generated by `launcher_family!` and expands to `pub unsafe fn launch_silu_mul_bf16(g: *const f32, u: *const f32, n: usize, h: *mut f32, stream: *mut c_void) -> Result<()>`.)

Spec oracle (`rivoli_oracles::tileq`, pure): `amax_scale(tile) -> f32`; `quantise_tile(tile, codes) -> f32`; `qdq_rows(x, n, block)`; `project_exact(q, a_s, w, w_scale, k, block) -> Vec<(f64, f64)>` (exact value and mass per output); `bound(mass, tiles, c) -> f64`; `silu_mul_bf16(g, u)`. (CORRECTED 2026-12-16, signatures as shipped in `crates/oracles/src/tileq.rs`: `amax_scale(tile: &[f32]) -> f32` and `amax_scale_recip`; `quantise_tile(tile: &[f32], q: Quantiser, codes: &mut [u8]) -> f32` is private; `qdq_rows(x: &[f32], q: Quantiser) -> Qdq` with `Qdq { codes: Vec<u8>, scales: Vec<f32> }` and the constant `AS_WRITTEN: Quantiser`; `Qdq::dequantised(&self, tile: usize) -> Vec<f32>`, public, which refuses a tile width that does not match its scales (6702e08); `project_exact(a: TiledRow, w: TiledRow, block: Width) -> Result<Projection, RowError>` with `Projection { value, mass, tiles }`; `Projection::bound(&self) -> f64`; `silu_mul_bf16(pair: GateUp, act: impl Fn(f32) -> f32) -> Bf16`.)

Engine: `unsafe fn expert_quantise(&self, buf, rows, n) -> Result<()>`; `unsafe fn expert_swiglu(&self, g, u, n) -> Result<()>`; `pub enum ExpertArith { Pow2Prescaled, AmaxDivBf16 }` on `QwenTextConfig` and `Dims`.

Before a lease the kernel lane may write `tileq`'s unit tests against hand-computed vectors, the kernel source and the generic factoring, the suite and every plant patch, and §42 with empty red columns; build with an explicit `CARGO_TARGET_DIR`; run the deviceless arm, clippy on both arms, `cargo build -p rivoli` (jscpd) and `tests/bit-identity.sh --census`. It may not run a device suite, cite a number, or start the kernel commit before the selection record exists.

### X1

**Commit order.**

1. (DONE 2026-12-16 note: landed as `7109234`.) **Engine pre-work** (engine lane, any time): the move into `qwen/expert.rs` and the two helpers, one commit, byte-neutral; device check is `qwen_prefill.rs` and `smoke-qwen.sh` bench32.
2. (DONE 2026-12-16 note: landed as `626517b`, with tolerances in `3f94410`; the list below names `w8a8-anchor.md`, which does not exist: the record is the W8A8 section of `anchor.md`.) **Oracle anchor** (oracle lane; Rust half after Q1): `tileq.rs`, `w8a8_anchor.rs`, vendored goldens and tables, tolerance rows with provenance, `w8a8-anchor.sh`, `w8a8-anchor.md` with the S0/S1 selection record, gate-red-proofs §35. The anchor and the tolerance exist before any kernel.
3. (DONE 2026-12-16 note: landed as `8a711fb`; the plants are recorded in §42; the engine does not call it yet.) **`act_quant_f8_amax_prefix`** (kernel lane): kernel, host half, launcher row, suite, scoring helpers moved, census and inventory rows (uncalled: wired), §42 plants for it.
4. (DONE 2026-12-16 note: landed as `c223f90`; the nine plants are recorded in §42-bis; the engine does not call it yet.) **`silu_mul_bf16`** (kernel lane): the same shape.
5. (DONE 2026-12-22, slice S5: `gate-red-proofs.md` §43-bis.) (PARTLY DONE 2026-12-16 note: slices S1 to S4 landed as `50ee94c` (`ExpertArith`, the checked table `EXPERT_ARITH`, `QwenTextConfig::expert_arith()`, `Dims.expert_arith`) and `688a826` (the routed experts dispatch on the member's arithmetic; the chain suite `crates/engine/tests/qwen_expert_chain.rs`; the two uncalled inventory rows left); slice S5 is in progress, final entry in the worklog's next round. The chain rows are in `qwen_expert_chain.rs`, not `qwen_prefill.rs`, and the table is in `crates/artifact/src/qwen_config/member.rs`; the real-weight rows are OWED and NOT EXAMINED.) **Dispatch** (engine lane, after Q1 admission): `ExpertArith`, the table and its census, the `Dims` field, second arms in the helpers, uncalled rows deleted and caller columns filled in the same commit as the first call, chain rows in `qwen_prefill.rs`, L1 and L2 recorded.
6. (OPEN.) **Parity** (engine lane, with the oracle lane's model-level fixtures): the member's arm of the parity script and its red proof.

Escalation to C-WMMA, if S1 fails, inserts a kernel commit after 4 with two kernargs, a new kernel file and a bitwise device suite; it waits for the owner's scope ruling.

**Device arms.** All times are estimates unless marked measured; every measured wall-clock replaces its estimate in `w8a8-anchor.md` (CORRECTED 2026-12-16: that file does not exist; read the W8A8 section of `anchor.md`) or §42. Per commit only the new suite and touched rows run; the full battery runs once before merge.

| # | arm | lane | estimate | basis |
|---|---|---|---|---|
| 1 | constant run (O2) | oracle | 15–30 min | 24+ compiles and ≥ 5M outputs; no autotune (2026-12-15: ran; K = 16 worst 2^-21.47, so `C` = 2^-20; run `p3const`, receipts under `/var/cache/rivoli/scratch/qwen4-35b-w8a8/`) |
| 2 | operator goldens A: both salts, both cases, one-hot probe, tables, device path-gate plants | oracle | 30–45 min | about 8 autotune keys at the measured 139–151 s per key (p2-t38) plus compile and run |
| 3 | operator repeat, second process, fresh cache | oracle | 25–40 min | same keys retuned |
| 4 | model-level A: first cell (load, path gate, n-gram assertion, 32-token decode), bench32, four windows | oracle | over 1 hour | load, decode rate and peak unmeasured; about 10 autotune keys at ~145 s; needs an owner window |
| 5 | model-level A-replay: bench32 and one window on a copy of arm 4's cache | oracle | 30–60 min, sized from arm 4 | pays the load; under the one-hour line, no owner window needed |
| 6 | model-level A': bench32 and four windows, fresh cache | oracle | over 1 hour, sized from arm 4 | pays load and autotune |
| 7 | new suite, after commits 3 and 4, then each §42 plant as its own arm | kernel | 2–5 min each | single-suite device runs |
| 8 | `tests/bit-identity.sh` launcher rows (`act_quant_f8_prefix` must not move); `--census` deviceless before the lease | kernel | 5–10 min | `--probes` plus eight plants measured 281 s (2026-11-18, house figure) |
| 9 | after commit 5: `qwen_expert_chain.rs` (chain rows; CORRECTED 2026-12-16, plan said `qwen_prefill.rs`) and `qwen_prefill.rs` (chunked equals sequential), engine determinism (two runs) | engine | 15–30 min | member load dominates |
| 10 | sibling regression: `smoke-qwen.sh` (and its L1 arm), `smoke-v4.sh`, `smoke-v41.sh`, `tests/dspark-lossless.sh` | engine | 45–90 min | dspark-lossless measured ~8 min for six arms (house figure); the smokes unmeasured here |
| 11 | parity (commit 6): ids under the prefix rule and paired dNLL on bench32 and the four windows | engine | 30–60 min | unmeasured for this member |
| 12 | full flocked battery, once before merge | all | over 1 hour | unmeasured on this tree |

Arms 1–3 can share one lease (estimate 70–115 min, so over one hour: owner window or split at the 2/3 boundary). Arms 4 and 6 each need an owner-assigned window (arm 5 is estimated at 30–60 min). Builds happen outside the lock with the lane's explicit `CARGO_TARGET_DIR`; no build runs between the two arms of a timed pair.

**Lanes and exclusive files.**

- **Oracle lane**: drivers and runs under `$W`; `crates/oracles/src/tileq.rs` (and its `mod` line in `crates/oracles/src/lib.rs`); `crates/oracles/tests/w8a8_anchor.rs`, `w8a8-anchor.sh`, `w8a8-anchor-*.bin`, `w8a8-cast-sweep.bin`; `crates/oracles/tests/common/tolerance.rs`; `docs/measurement/qwen4-35b-a3b-reference/w8a8-*` and its INDEX row; `tests/qwen4-moe-reference-*`. The kernel lane reviews `tileq.rs`.
- (CORRECTED 2026-12-16, Round 15: the list below is the plan's. By `git show --stat`, commits 3 and 4 (`8a711fb`, `c223f90`) also touched, in the kernel lane's area: `crates/kernels/src/prelude/group_scale.rs` (new), `crates/kernels/src/prelude/mod.rs`, `crates/kernels/src/prelude/activation.rs`, `crates/kernels/src/moe.rs`, `crates/backend/src/hip_activation.rs`, `crates/backend/src/hip_attn.rs`, `crates/abi/src/kernarg/mla.rs`, `crates/engine/tests/kernel_silu_mul_bf16.rs` (new), `crates/engine/tests/kernel_qwen_prefill_gemm.rs`, `crates/cli/tests/kernel_coverage.rs` and `tests/bit-identity/plants/launch/moe.patch`; and in the oracle lane's files, `crates/oracles/src/golden.rs`, `crates/oracles/src/tileq.rs`, `crates/oracles/tests/common/w8a8_goldens.rs` and `crates/oracles/tests/w8a8_anchor.rs` with its `w8a8_anchor/` modules. Commit 5 added `crates/engine/tests/common/fp8_fold.rs` and `crates/engine/tests/w8a8/`.)
- **Kernel lane**: `crates/kernels/src/prelude/actquant.rs`, `crates/kernels/src/mla.rs`, `crates/kernels/src/activation.rs`; `crates/backend/src/hip_prefill_gemm.rs`, `crates/backend/src/launch/mla.rs`, `crates/backend/src/launch/activation.rs`; `crates/engine/tests/kernel_act_quant_amax.rs`, `crates/engine/tests/common/scoring.rs`, `crates/engine/tests/kernel_gemm_fp8_w16.rs` (helpers moved out); `crates/cli/tests/kernel_coverage/oracle_validated.rs`; `docs/reference/kernel-inventory.md` (the uncalled rows are removed in commit 5 by handoff to the engine lane).
- **Engine lane**: `crates/engine/src/qwen/expert.rs` (new), `forward.rs`, `engine.rs`, `geometry.rs`; `crates/artifact/src/qwen_config.rs`; `crates/engine/tests/qwen_prefill.rs`; the member's parity script arm.
- **Shared, serialised by commit order**: `docs/measurement/gate-red-proofs.md` (§41-decies in commit 2, §42 in commits 3–5).

### Owner items

1. The stack change to torch 2.14.1+rocm7.2 / triton-rocm 3.8.0 was judged inside the existing consent; it is disclosed here and unanswered. (ANSWERED 2026-12-14: the owner replied "yes, go ahead" to the coordinator's list of this item, the windows of item 5, and the two Q1 rulings (golden magic `RIVQ4GLD`, D8 text-level). Read as: stack change accepted, rulings stand, and arms over one hour may run when the device is free under the usual lock and witness. Items 2, 3, 4 and 6 were not in that list and stay open.)
2. The D7 ids predicate if the oracle's own model-level ids do not repeat (O5 outcome 3): keep token-identical ids as an acceptance predicate, or demote them to a diagnostic as on the sibling. (ANSWERED 2026-12-16, owner: (a). Token-identical ids stay an acceptance predicate even if the oracle's own ids do not repeat.)
3. Whether the sibling is later re-pointed to the same arithmetic, as a separate change with its own goldens (this design moves none of its bytes). (ANSWERED 2026-12-16, owner: (a). The sibling may be re-pointed to the member's arithmetic, with its own goldens, if measurement shows that arithmetic is the cause of item 13's red.)
4. Scope if only C-WMMA lands inside the bound: accept the WMMA consumer before the member is offered for merge, or have the coordinator return with options. (CONFIRMED with the owner 2026-12-16: S1 selected candidate A, so the escalation did not fire and C-WMMA is not built. Two conditions reopen the item: the real-weight rows S1 owes and has not examined, and item 2's answer, because candidate A is inside the measured bound and not bitwise (140 bf16 flips in S1), so a member id mismatch traced to those flips leaves C-WMMA as the only bitwise route. Whether it is then built without a further ruling was asked and is unanswered.)
5. Windows for the arms estimated over one hour (oracle arms 1–3 together, 4, 6; engine arm 12).
6. The drivers wrap transformers' own kernel handle with counting pass-throughs and, in one path-gate plant, patch `torch.cuda.get_device_capability` in the driver process; no Hub or Triton file is modified. Say if either counts as patching. (ANSWERED 2026-12-16, owner: "patch it". The capability plant may patch `torch.cuda.get_device_capability` in the driver process; still no Hub or Triton file is modified. The arm is OWED.)
7. (2026-12-15) The device was not free for a five-suite check arm: the witness measured 32,522 MiB of GTT held before the arm (llama-swap's `llama-server --alias qwen3.6-medium`, root-owned, up 4 h 23 min, no KFD entry) and discarded the arm. Every device arm of this plan needs that tenant unloaded; the coordinator does not unload another tenant's model without the owner's word. (2026-12-16 00:49 note: on the owner's instruction the coordinator freed the device by the documented route, `POST /api/models/unload` on the llama-swap pod (`docs/reference/llama-swap.md`): `/running` went from `qwen3-embedding-4b` to empty and GTT from 34,083,708,928 bytes to 13,905,920 with no KFD holder. llama-swap reloads on its next request (13,314,990,080 bytes of GTT were held again after the battery finished), so every arm still samples the witness and a later arm may need the unload repeated.)
8. (2026-12-16, S0 ruling, FOR THE OWNER) The spec's step S0 demanded that the matmul-side qdq tap be bitwise equal to the quantiser model "or stop". The coordinator ruled the premise wrong: the qdq tap is a MATMUL output, not the quantiser's value. Measured: the drift is position-dependent (6,613 of 22,165 same-tile same-code groups differ), which shows the inline codes equal the standalone codes while the dequantised value drifts in the matmul. The coordinator therefore ruled the gate a measured bound, not bitwise: the qdq tap held to 0 to 2 fp32 steps below fl(code x a_s) with pinned miss populations (salt 1: 21,426; salt 2: 21,407), and the accumulator within the analytic bound B and to the measured floor (anchor.md, W8A8 section). A coordinator hypothesis (a quantised one-hot weight) was tested and refuted by the author (122 association trees, none reproduces zero drift). A mechanism probe (arms A single tile, B a_s = 1 rows, C control, D reproduce) is designed and OWED; it needs a separate driver version and no re-vendor. Say if a bound in place of bitwise equality at this tap is acceptable.
9. (2026-12-16, FOR THE OWNER) `tests/bit-identity.sh --census` is red at HEAD independent of this port: 72 of 118 rows RED "no twin" (receipt `/var/cache/rivoli/scratch/qwen4-35b-work/receipts/round5/census-check1.out`). Not fixed; the owner decides. (RULED 2026-12-16, owner: troubleshoot and fix. Outcome in the worklog, round 16.)
10. (2026-12-16, FOR THE OWNER) The llama-swap tenant reloads within seconds of the documented unload. An arm that compiles before taking the lock (the bit-identity launcher rows) was discarded five times by the witness and ran clean only with the unload repeated once per second for the arm's duration (`docs/measurement/gate-red-proofs.md` §42). The owner decides whether that procedure is acceptable or is to be documented.
11. (2026-12-16, FOR THE OWNER) The launchers over `Gate` cast `n` with `as i32` (`crates/backend/src/hip_activation.rs`: the `Gate { g, u, h, n: n as i32 }` block of `launcher_family!`, line 40 at c223f90, and the same cast in `launch_swiglu_clamped_bf16` and `launch_situ_glu_f32`), so an `n` above `i32::MAX` wraps and the launch returns Ok over the wrapped count. (`docs/measurement/gate-red-proofs.md` §42-bis's refusal row covers `n = 2^31`, which wraps negative and is refused 1001.) This predates this port; it is reported, not fixed.
12. (2026-12-16, PROVISIONAL ruling by the coordinator on DE6; the owner may overrule) On the member, the routed experts' input is rounded to bf16 at the first quantise site. Owed at member parity: the rounding on and off as paired dNLL with an A-vs-A control, and the per-layer MoE-input tap against a first-party bf16 tap. The alternative placement is upstream, in the residual collapse. (RULED 2026-12-16, owner: keep W8A8. The placement of the rounding stays provisional and is decided by the measurements named here.)
13. (2026-12-16, FOR THE OWNER) The sibling's `tests/qwen-parity.sh` is RED on main's own arithmetic: pooled N=1020, mean dNLL +0.01114058, half-width 0.01101971 against ±0.00995033, CI [+0.00012087, +0.02216029] (Round 15, entry 3; receipt `/var/cache/rivoli/scratch/qwen4-35b-work/receipts/round5/c5-sibling-parity3.out`). It is pre-existing, recorded before this branch in `docs/investigations/qwen-flash-next-port.md`. The owner decides who fixes it and whether it blocks this port's merge; D7 as written concerns this member's parity. (RULED 2026-12-16, owner: this port's coordinator fixes it, and it BLOCKS this port's merge.) (CLOSED 2026-12-23: green on the new reference, Round 23.)
14. (2026-12-16, OPEN for member parity) The shared expert's SwiGLU runs in f32 where first-party computes it in bf16: `moe_shared_and_router` (decode) and `moe_shared_tile` (prefill) in `crates/engine/src/qwen/forward.rs` call `launch_swiglu`, the unrounded f32 kernel. Not changed by commit 5.

## 15. Worklog

- **2026-12-10, scouting and first draft** — deviceless, branch `kryptt/qwen4-35b-a3b-model`
  at `98a7675`. Baseline on unmodified HEAD: `CARGO_TARGET_DIR=/var/cache/rivoli/target/noddy
  cargo test --workspace --no-default-features`, exit 0, no failed suite. Both Hub revisions
  pinned; every shard header of both repos read and reconciled; tokenizer type settled.
- **2026-12-10, measured after the draft** (coordinator; §2, §3 and §4 carry the figures) —
  the FP8 source is on hot NVMe, every file hash-equal to the Hub tree listing at the pinned
  revision (`q0/verify_tree.out`, `verify_rc=0`), and archived to cold (rsync exit 0; the cold
  copy not re-hashed). The small-body bytes were read from the hot shards and equal the
  derivation; the compare was shown red on a planted digit (`q0/read_small.py`,
  `read_small.out`, `read_small_plant.out`). Hot free space read with `df`. `origin/main`
  read as `fcebbfd`. "Weights available" for the clock: this date.
- **2026-12-10, review and this revision** — the first draft was reviewed by nine lenses with
  a skeptic per finding: 109 findings, none refuted, and 18 coordinator rulings
  (`review/findings-full.md`, `review/rulings.md`). This revision applies them: D1 decided by
  house rule; D2 split into oracle rule and engine rule with a per-branch table; D3 narrowed
  to one file; D7 and D8 added; Q0 split into Q0a and Q0b; QR added; QX reshaped as a
  diagnostic (superseded 2026-12-14); Q4 no longer claims a deviceless decode; the pin-floor decision moved to Q6;
  determinism ordered before parity; lanes listed file by file; the V4.1 table corrected
  against the commit record; the gates table extended and answered on all five questions.
  The frontier doc's additions were corrected in the same change.
- **2026-12-10, fix round 1** — independent checkers re-read the revision against the tree
  and left items open; this round closes them in place. Corrected facts: the vocabulary's
  §2 oid is the LFS pointer's (READ: `git hash-object --no-filters` on the fetched file gives
  a different hash, and the pointer text rebuilt from the sha256 and size gives the listed
  one), so Q0b's closing condition is restated; the `Arch::ALL` precedent and the
  `legality/tests.rs` cite; the Inkling tokenizer gate needs no switch; `c062f38`'s and the
  perf commits' bodies as they read; the stock-load arithmetic of §12. Reshaped: the bench
  framing rule and the `off` selector (§5); Q1 before any lane's Rust, and Q2's Rust half
  after Q1; stages mapped to arms (Q6: G1 and G2; Q7: G3 and G4; Q8: G5) with arm GK for
  Q3's device half; the pin-floor assertion as a deviceless named-term test; horizon counts
  with a named source; the long-context script's context parameter with the excess and host
  predicates; determinism as a wrapper over `tests/determinism-glm.sh`; the sibling baseline
  kept at the base commit as ruling R5 pins it (a second fix round reverted this revision's
  re-score after each take of `main`, which no ruling adopts; the confound is §12's open
  question); a flip at G2 is RED until G3's floor exists; D7's option (a) reconciled with
  Q6's bail deletion; the one pre-G1 merge request (Q1's shrinks) (superseded 2026-12-14) stated as the exception.
- **Registration gate** — `CARGO_TARGET_DIR=/var/cache/rivoli/target/noddy cargo test -p rivoli
  --no-default-features --test docs` is re-run by the coordinator after this revision and
  before the commit. No result is claimed here: the green recorded for the first draft was
  invalidated by these edits, and the writer of this revision ran no cargo. Q0a does not
  close until this entry carries that run's exit code, pass count and log path, on the three
  docs as committed (superseded 2026-12-14: the run is recorded in the last entry).
- **2026-12-14, base, Q0b, probes and the W8A8 design** —
  - Base: the rebase onto the new `origin/main`, delegated by the owner, is done;
    `git rev-parse HEAD origin/main` reads `3f3f9d2` twice (READ 2026-12-14). The owner's
    decisions of 2026-12-10 (D2 first-party W8A8, the Hub-kernel consent, D3b, D7) are folded
    into this revision with the coordinator's rulings of 2026-12-14 (top of this doc): QX is
    deleted, QR moves to the GPU oracle with control arms, the branch-1 default and D7's
    option (a) are gone, lane C opens and ladder I2 is kept.
  - Q0b: `crates/artifact/tests/qwen4_moe_pins.rs` built, 11 pins over the vendored set, the
    live half armed and green against the hot source; two older gates now route through its
    shared helpers (`tests/common/pins.rs`, `tests/common/live.rs`). Red proofs are
    `docs/measurement/gate-red-proofs.md` §41, logs under
    `/var/cache/rivoli/scratch/qwen4-35b-work/receipts/q0b/fix/`. Not committed.
  - The Hub kernel was fetched once as data at `3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8`
    and hash-pinned (38 files) before its first run. A first venv (torch 2.15.0+rocm10.0,
    triton-rocm 3.9.0) failed its own check on attempt 1, when the PyPI step replaced the
    ROCm torch with the CUDA build; it was rebuilt with a torch constraint. Probes, every arm
    through `run_arm` with a clean witness: P0, P1 and P1d pass on that stack, and P2 shows
    the pinned kernel loading (0 bad hashes) but failing every launch at Triton compile, on
    the rank check new in Triton 3.9.0 (`b_s[None, :]`, hub `batched.py:156`; no upstream
    fix on the v4 head). A second venv, `venv-t38` (torch 2.14.1+rocm7.2, triton-rocm 3.8.0),
    runs the unmodified kernel: p0-t38, p1-t38, p1d-t38 and p2-t38 green, hash gate 38/38;
    P2's eight cells repeat bit-identically, grouped equals batched, and the bf16 output
    equals the f64 evaluation of the first-party formula on all but 36 of 442,368 outputs.
    Figures: §14 O2; outputs `/var/cache/rivoli/scratch/qwen4-35b-w8a8/probes/out/`. The stack
    change is disclosed to the owner and unanswered.
  - The W8A8 design was written, critiqued
    (`/var/cache/rivoli/scratch/qwen4-35b-w8a8/design/critique/`) and revised the same day; the
    revision is §14, the design of record.
  - No convert, no engine code and no engine device arm.
  - Docs gate after this revision: `CARGO_TARGET_DIR=/var/cache/rivoli/target/noddy cargo test
    --workspace --no-default-features --test docs`, exit 0 read unpiped, `5 passed`
    (`/var/cache/rivoli/scratch/qwen4-35b-work/receipts/q0a/docs-gate-2026-12-14.log`).
  - Q0b's deviceless battery on the same tree: `cargo fmt --all -- --check` 0; `cargo build -p
    rivoli --no-default-features` 0; `cargo test --workspace --no-default-features` 0 (166 `test
    result: ok` lines); clippy `--workspace --all-targets` 0 on both feature arms. CodeScene was not
    scored locally (no `CS_ACCESS_TOKEN` in this shell; the gate warns and skips). (CORRECTED
    2026-12-14: it was scored. The `cs` CLI is licensed on this box and the gate needs no
    `CS_ACCESS_TOKEN` to run; `every_workspace_rust_file_scores_ten` passed in that same
    `cargo test --workspace --no-default-features` run, so the tree including the Q0b files
    scored 10/10, and the same day the gate went red on a new file at 9.68 ("Excess Number of
    Function Arguments"), proving it scores rather than skips.)
- **2026-12-14, expert pre-work (§14 X1 commit 1).** The routed-expert chain moved into
  `crates/engine/src/qwen/expert.rs` with the two helpers `expert_quantise` and `expert_swiglu`;
  `forward.rs` 1168 to 1082 lines, `engine.rs` 752 to 678. Deviceless: fmt 0, clippy both arms
  0, `cargo build -p rivoli` 0 (no clones), `cargo test --workspace --no-default-features` 0
  after `expert_swiglu` lost a pointer argument (CodeScene 9.68 before, 10 after). Device, dev
  profile, sibling artifact `/var/db/rivoli/qwen38-flash-next-rivoli`: `qwen_prefill`
  (`chunked_prefill_is_bitwise_the_sequential_walk_on_the_shipped_artifact`) rc 0, witness clean,
  4459 s; `tests/smoke-qwen.sh` rc 0, `SMOKE GREEN: 14 cells`, bench32 32/32 ids and n-gram 8/8
  ids against the recorded references (GTT 579 MiB pre-arm, under the script's 1 GiB discard
  line). Receipts: `/var/cache/rivoli/scratch/qwen4-35b-work/receipts/prework/`.
- **2026-12-14, Q1 pre-work shrinks.** `legality.rs` 813 to 607 lines (the 26 message consts
  moved verbatim to `legality/messages.rs`, 24 widened to `pub(super)`, the two public ones
  re-exported) and `serve/mod.rs` 849 to 720 (the reply writers moved to `serve/reply.rs` behind
  one entry, `finish`; `hung_up` is true only on the streaming arm, so the two-armed call equals
  the old three-armed match). Line anchors in this doc, two Inkling docs, the kernel inventory
  and the smoke scripts' comments follow the move. Battery: fmt 0, clippy both arms 0,
  `cargo build -p rivoli` 0, `cargo test --workspace --no-default-features` 0 (166 `test result:
  ok` lines). No device arm: no file on a device path changed. Receipts:
  `/var/cache/rivoli/scratch/qwen4-35b-work/receipts/shrinks/`.
- **2026-12-14, Q1 admission.** `Arch::Qwen4Moe` (ordinal 8, `name()` `"qwen"` on the Inkling
  precedent, recogniser on the root pair `Qwen4MoeForConditionalGeneration` / `qwen4_moe`), the
  one-list `arches!` macro with a `const` ordinal assertion, the shared member-neutral Qwen row,
  the bail `QWEN4_MOE_ARM_NOT_BUILT` at three doors (`dispatch`, bench `framing`, serve
  `prompt_text`, each extracted so a test can call it), `Framing::Qwen4Moe`, the member reader
  `load_member`, and a distinct golden magic `RIVQ4GLD` (coordinator ruling: §14 O4 and its pins
  need the sibling's golden refused, as Inkling's two members already are). D8 ruled text-level
  (§5). Battery: fmt 0, clippy both arms 0, `cargo build -p rivoli` 0, `cargo test --workspace
  --no-default-features` 0 (166 `test result: ok` lines). Red proofs:
  `docs/measurement/gate-red-proofs.md` §41-bis (a unwritable with its control; b, c1, c2 x3, d
  and the magic pin observed red). Reviews: correctness (no blockers; 11 lesser findings, 9
  applied) and quality (no blockers; the reader's second refusal layer and its six-times-compiled
  tests cut). Declined: the door test's "visited three" count, which was a count over a
  three-element literal and could not fail; the loop over that literal is the same statement.
  Owed: the vendored config through `schema::arch_of_named` (Q4); `QWEN_MTP_NOT_LOADED`'s
  "excluded BY NAME from the conversion" is true of the member only once its converter exists
  (re-read at Q6).
- **2026-12-15, Round 3.** Six workers on exclusive files. Integration ran fmt, clippy on both
  arms, `cargo build -p rivoli` and `cargo test --workspace --no-default-features`: all exit 0,
  167 `test result: ok` lines, CodeScene 10. Receipts:
  `/var/cache/rivoli/scratch/qwen4-35b-work/receipts/round3/`.
  - Commits: 0a0f538 (`convert_qwen.rs` 1002 to 721 lines, `routed.rs`, `ngram.rs`); 9e76c78
    (`qwen_convert.rs` 1059 to 640, `qwen_names.rs` 888 to 758, fixtures in `tests/common`);
    2401471 (the README ids test; plants opener, skip and think each observed red and restored).
  - `tileq.rs` (uncommitted, X1 commit 2): 14 tests. Plants on the final file observed red and
    restored by cp and cmp: bound ([8.0,8.0] against [8.25,8.5]), silu (Bf16(16189) against
    Bf16(16188)), mass (two tests), div ([63,63] against [62,63]), nan ("did not panic").
    Reviews: an opus numerics review, its findings ruled and applied (the rulings of §14 O5, and
    C = 2^-20). CodeScene Primitive Obsession (9.68) fixed with a `Bf16` newtype and `GateUp`.
  - Duplication findings during integration, each fixed by factoring: struct fields that had
    gained `pub(super)` became structs kept in the parent with private fields; an import block
    shared by `qwen_convert.rs` and `qwen_fixtures.rs` was removed by moving the two live-source
    helpers into the fixtures module.
  - Declined, with reason: restoring the hash-cell test body into `qwen_names.rs` (Q4 names it
    shared, and it would pass 800 lines); its doc comment was corrected instead.
  - The scoring helpers `rbf16` and `f32_dir` moved to `crates/engine/tests/common/scoring.rs` and
    the near-copies in four suites were replaced: compile-checked on the rocm clippy arm only,
    NOT committed. Its device arm was DISCARDED by the witness (§14, Owner items 7), so it is
    unverified on the device.
  - Consent preflight `w8a8_preflight.py` (scratch,
    `/var/cache/rivoli/scratch/qwen4-35b-w8a8/drivers/`): reviewed by a non-author and hardened
    (embedded list hash `912ea8e2e89b31fae23544336724ccb8ea2675042eb3bf4eff32f7936f46f529`, a
    closed environment set, exact `build/torch-rocm/{batched,utils}.py`, torch-cuda and torch-xpu
    forbidden, absolute existing roots). Self-check exit 0, "ALL PLANTS RED, CLEAN GREEN". The
    real arm's launcher must pass CC, TRITON_KERNEL_DUMP, TRITON_PRINT_AUTOTUNING,
    TRITON_CACHE_AUTOTUNING, TRANSFORMERS_OFFLINE, TRITON_HOME, TRITON_DUMP_DIR and
    XDG_CONFIG_HOME, and `--run-dir` must contain `$SCR/tmp`.
- **2026-12-15, Round 4.** Eight workers and five reviews on exclusive files; opus for numerics,
  the shared loader and design, sonnet for drivers, docs and the quality review. Commits: 87bdf41
  (member config), 908113b (tokenizer shape, merge, first-party ids), 857d775 (CPU anchor first
  slice, raw24), 8208f59 (docs). Battery after all fixes: fmt, clippy on both arms,
  `cargo build -p rivoli` and `cargo test --workspace --no-default-features` all exit 0, 168 `ok`
  results (receipts `b3/`). The first battery was red on one duplication finding (a regex split
  helper in a test and in the loader's tests), fixed by factoring `split_by`; it was then red on
  CodeScene for five new Python files (7.0 to 9.68), refactored to 10.0 with outputs proven
  unchanged. Comment ledger 315 to 312.
  - Reviews: correctness (tokenizer and config) no blocker, every should-fix applied; quality
    applied except inlining two named shape constants (declined: they carry the behaviour docs and
    are plant targets); draws review no blocker, four should-fix applied; tiny-config review one
    BLOCKER (7 of 11 checks never red), fixed with 26 plants. Red proofs:
    `docs/measurement/gate-red-proofs.md` §41-ter.
  - Two worker contract deviations, disclosed and harmless: a docs worker ran the docs gate, and a
    worker ran one system python text edit. First-run failures caught by integration: the
    tokenizer self-test fixture pattern missing `|`, draws sign coverage in one row, a struct
    field named with a reserved keyword.
  - The `p3const.err` "(null): No such file or directory" x4 caveat is RESOLVED as stack noise:
    the same four lines appear in every venv-t38 process's stderr, including the device probe
    p0-t38 and the smoke p3const-smoke (counted in
    `/var/cache/rivoli/scratch/qwen4-35b-w8a8/probes/out/*.err`), and never in the old stack's.
    The cause is unlocated, and not run-specific.
  - Device: still held by another tenant (34,083,708,928 bytes GTT on the card at the end of the
    round), so the five-suite scoring-helper check and every oracle arm remain blocked (Owner
    item 7). Uncommitted on purpose: `tileq.rs` (X1 commit 2) and the scoring-helper move.
- **2026-12-15, Round 5.** Commits `85877e0` (per-member census) and `5956e77` (draw families).
  Battery (receipts `round5/b3/`): fmt 0, clippy on both arms 0, `cargo build -p rivoli` 0,
  `cargo test --workspace --no-default-features` 0, 169 `ok` results. Comment ledger 312 to 309.
  - Census: the first pass planted 12 (one, `scale-dtype`, was a compile error and was replanted).
    The correctness review found the layer-domain check scored by its own generator (`Census::names`
    in src shared `layer_legal` with `check_indices`). Fixed by deleting `names` from src and moving
    the independent expander to `crates/artifact/tests/common/qwen_expand.rs`, shared by `#[path]`
    with `crates/cli/tests/common/qwen_fixtures.rs`; new test
    `a_tensor_moved_off_its_layer_domain_is_refused`. 16 plants red and restored on the fixed code
    (`census-plants3.out`, `census-plants4.out`; first-pass receipts `census-plants.out`,
    `census-plants2.out`). Red proofs: `docs/measurement/gate-red-proofs.md` §41-quater.
  - torchdraw pins: Python-twin receipt `td-receipt.out` (bits equal to the Rust constants).
  - D3b: the driver was read by the coordinator and by an independent reviewer before its first run
    (form item 7); the reviewer's run-blocker (`PWD`) was fixed. Self-test: 37 plants, rc 0 under the
    run venv. Run: exit 0, scored 66 == parsed 66, data-only 2, 0 mismatches, the README's 36 ids
    reproduced through the first-party encoder; outcome kinds 43 ids / 17 refusal / 6 parsed. Output
    sha256 `6ed9607242c13857e2ae05d73d89ad34a10a0943f684da7e1b9766cbe3460827`; driver sha256
    `92dc0de0…702f`, cases `5d0815d8…8b56`, launcher `accf33f1…3a03`. Encoder facts the run fixed:
    `encode` always emits an effort system turn at position 0; four `THINKING_MAPPING` rows refuse as
    conflicts; seven refusals beyond the two the plan named; media parts render placeholders rather
    than refuse; the two `qwen4_detector.py` cases stay data-only (that file imports sglang and is
    outside the consent). Vendoring is in progress, not yet committed. Venv and bwrap as run: note
    under §5's D3 form.
  - W8A8 path gate (scratch `/var/cache/rivoli/scratch/qwen4-35b-w8a8/drivers/w8a8_pathgate.py`
    sha256 `db3338f4…cb5f`, fixtures `828cb421…8b30`, test `eae47c14…8de9`): self-test rc 0, 47
    plants (45 model-mode, 2 operator-mode), 5 clean runs, each plant asserting its fault text.
    Review findings fixed: operator mode, no MTP tower, check 8 stage stems and orphans, check 10
    non-expert BF16 rule, `SEEN_WANT` weight dtype, extra-kernel allow-list, audibility resampled.
    Owed on device: capability plant {2, 9}, `grouped_mm` {4, 5, 8}, `eager` {5}, check 8 on a fresh
    cache, batched == 80 per forward and 40 experts modules, check 10 on the loaded model, operator
    mode on X1 arm 2.
  - CPU anchor taps (`crates/oracles/tests/qwen4_moe_anchor_taps.py` plus its test): written,
    self-test rc 0 with 7 plants; under review, NOT committed.
  - Device: still held at 2026-12-15 (card1 `mem_info_gtt_used` 34,083,708,928 bytes); Owner item 7
    stands; no device arm ran this round.
- **2026-12-15, Round 6 — converter member path.** Commit `61e837c` (`convert_qwen`, member-generic).
  - `convert_qwen` resolves the member from the source's root pair and runs `convert::<M>` over
    `M::TABLE`. Qwen4-35B-A3B's F32 scale grids are copied verbatim; FlashNext's BF16 grids are widened
    to F32; the manifest chain names which.
  - New refusals: a transposed non-square scale grid; a root pair naming no Qwen member; a layer range
    past the member (40 accepted and 41 refused for Qwen4-35B-A3B; 48 and 49 for FlashNext); a
    conservation check on tensor COUNT, read back from the written headers (a name swap at equal count
    is outside it; name sets were declined because the n-gram writer renames what it carries); and an
    over-full existing routed-layer file now fails the reuse schema.
  - FlashNext output bytes and manifest are unchanged, per review; its stderr order changed.
  - Three reviews; the two correctness passes each returned FIX FIRST and were fixed.
  - Known open, pre-existing, not addressed: `SourceFingerprint` hashes only `config.json` and the
    index, so an interrupted re-conversion of a different same-shape revision into the same directory
    can leave reusable stale layer files; the tests write under `std::env::temp_dir()`; a square scale
    grid's orientation is undetectable by shape.
  - The conservation check has never run against the real 172 GiB FlashNext checkpoint nor the
    Qwen4-35B-A3B checkpoint: no real conversion has been made yet.
  - Receipts (`/var/cache/rivoli/scratch/qwen4-35b-work/receipts/round5/`): `q4-plants2.out`,
    `q4-plants3.out`, battery `q4-b8/` plus `q4-b8-nff.log` (170 suites ok, 0 failed, deviceless).
    Red proofs: `docs/measurement/gate-red-proofs.md` §41-quinquies.
- **2026-12-15, Round 7 — CPU anchor taps.** Commit `99b43e6` (`feat(oracles): CPU anchor taps for
  Qwen4-35B-A3B, pinned capture`).
  - The harness hooks the first-party transformers 5.27.0 `qwen4_moe` model on a tiny random-weight
    config and captures per-site tensors on prefill and decode. It is split into taps (hooks, families
    cited to first-party lines), stages (prefill, decode, seam, short), and judges plus compare. The
    judges score decode against prefill by raw bits with NaN counted, state chains per site (including
    the PLE short-conv window), filing identities, and the final gated-delta state bit-equal to a re-run
    of the first-party body from the captured inputs. The tiny driver was split into env, draws and probe
    modules and its bare asserts became checks that survive `python -O`; its JSON and both draw digests
    are byte-identical to before (per the commit message).
  - Pins: torch runs 1 thread, `ATEN_CPU_CAPABILITY=avx2`, `MKL_CBWR=AVX2`, and the triple is part of the
    capture identity. Every run needs
    `HF_HUB_OFFLINE=1 USE_HUB_KERNELS=NO ATEN_CPU_CAPABILITY=avx2 MKL_CBWR=AVX2`; a run without the pins
    refuses at preflight (receipt `taps-nomkl.log`: `MKL_CBWR` unset, refused with the pin named).
    Measured on this box, per the commit message: thread count, the ATen capability and MKL's code path
    each change most record bits (603/719, 5040-5800/6667 and 463-603/723 records). Repeatability on
    another box under these pins is unmeasured. Per the comment in `qwen4_moe_anchor_env.py`,
    `MKL_CBWR=COMPATIBLE` would have moved the tiny driver's `router_gap_min`, so it was not chosen, and
    `MKL_NUM_THREADS` and `MKL_DYNAMIC` changed nothing under the thread pin; I did not find a separate
    receipt file for those two.
  - Four non-author correctness passes, each finding a hole that is now closed: thread-dependent bits;
    decode-vs-prefill unable to go red; the prefill final state checked only for orientation; ISA
    unpinned; MKL path unpinned.
  - Self-test: 40 plants red, clean green, also under `python -O`. Receipts
    (`/var/cache/rivoli/scratch/qwen4-35b-work/receipts/round5/`): `taps-selftest5.log`,
    `tiny-selftest5.log` and `taps-nomkl.log`; reviewer probes under
    `/var/cache/rivoli/scratch/qwen4-35b-work/review/r3/` and `r4/`.
  - Not done: nothing writes goldens yet. The golden writer, the defect matrix, the tolerance floors and
    the Rust anchor test are the next slices.
- **2026-12-15, Round 8 — segment door and golden writer.** Two commits on the branch, none pushed.
  - `53b7eac` (`feat(artifact): specials-off encode and segment door`). `SpecialMode::{Allowed,
    Ordinary}`, `Vocab::encode_as`, one `Vocab::encode_capped(text, caps, mode)` and
    `Tokenizer::encode_segments(&[Segment{text, specials}])`. Files: `crates/artifact/src/tiktoken.rs`,
    `tiktoken/special_mode.rs`, `tokenizer.rs`, `tokenizer/segment.rs`, `tests/k3_tokenizer.rs`,
    `tests/qwen4_moe_tokenizer.rs`.
    - Evidence: deviceless battery, every step rc 0, 170 test results ok, 0 failed (receipts
      `/var/cache/rivoli/scratch/qwen4-35b-work/receipts/round5/q5-b4/`); 10 code plants observed red plus
      one control that holds (`q5-plants*.out` in `round5/`); K3 armed gate (`RIVOLI_K3_REQUIRED=1`)
      9 passed (`q5-k3-armed3.log`). Red proofs: `docs/measurement/gate-red-proofs.md` §41-sexies.
    - OWED: the ids file's `cases` and `driver` sha256 stamps are not yet compared with the vendored
      files.
  - `05bf1c7` (`feat(oracles): golden writer for the CPU anchor`). Files:
    `crates/oracles/tests/qwen4_moe_anchor_golden.py`, `qwen4_moe_anchor_golden_class.py`,
    `qwen4_moe_anchor_golden_parse.py`, `test_qwen4_moe_anchor_golden.py`. Container magic `RIVQ4GLD`;
    record classes `exact`, `ordered_selection`, `selection_mask`, `report`; `selection_gaps` metadata;
    selection `representative-layers-v1` (layers 0, 1, 3); parameter-alias drops pinned by sha256 of the
    drawn tensors.
    - Evidence: self-test rc 0 plain and under `python -O`, 47 plants all red with a clean green
      (`golden-selftest4.log`); an independent coordinator run reproduced the author's four files byte
      for byte; a non-empty `--out` is refused; CodeScene 10.0 on all four files.
    - Three review passes; findings fixed: fp rope records had been labelled exact; release-diff sides
      could be mislabelled or skipped; output could be left half-written (now judged first, written to a
      temp dir and renamed); top-k integer records moved from exact to ordered_selection, with an order
      check and gaps.
    - The four `.bin` goldens (3,101,925 / 3,101,910 / 2,739,821 / 2,739,759 bytes, 11.65 MB total,
      about twice Glimmer's 5.4 MB) are NOT in this commit; they land with the Rust reader. Every run
      needs the pinned environment already recorded in §7's dated note.
  - State: the chat encoder port and the Rust anchor reader are in review, uncommitted. Device arms are
    still blocked (card GTT 34,083,708,928 bytes held by another tenant, sampled 2026-12-16 00:20).

- **2026-12-16, Round 9 — device check of the shared bf16 helper, the anchor goldens and reader, D3b rounds 2 and 3.** Commits on the branch, none pushed.
  - `160d1ac` (`test(engine)`). The bf16 round helper shared by five device suites now lives once in `crates/engine/tests/common/scoring.rs`.
    - Evidence: device arms on rh-anine, flock and contention witness per arm, GTT 31 MiB pre-arm, no arm discarded: `kernel_gemm_fp8_w16` 2 passed, `kernel_moe_f4_w16` 1, `kernel_v4_indexer` 9, `kernel_v4_quant` 6, `kernel_v4_hc` 3 (receipts `/var/cache/rivoli/scratch/qwen4-35b-work/receipts/round5/device-arms1.out` and `arms1/`).
  - `525f9b0` (`feat(oracles)`). The four RIVQ4GLD CPU anchor goldens (3,101,925 / 3,101,910 / 2,739,821 / 2,739,759 bytes) vendored with the Rust reader (`crates/oracles/tests/qwen4_moe_anchor_golden.rs`, `common/qwen4_moe_anchor_read.rs`, `common/selection_gaps.rs`; `read_member` in `common/golden_read.rs` is shared with the sibling member, which now refuses trailing bytes too). The reader holds: byte pins recomputed each run, the writer's payload_sha256, the records table against the payload, the four record classes, selection_gaps with the group/padding/tail-column structure of grouped ordered selections, the writer's own counts, and regeneration of drawn parameters and dropped aliases from the salt.
    - Evidence: 29-row defect matrix; 35 code plants observed red and restored byte for byte (`q2r-plants3.out`, `q2r-plants4.out` in the receipts dir; an earlier round, `q2r-plants1.out` and `q2r-plants2.out`: 18 of 19 red, the 19th plant was itself wrong and its corrected form reddened, and the unproven half of the pairs/null rule it exposed got its own matrix row); deviceless battery 172 results ok (`q5c-b9/`); two non-author correctness reviews and one quality review. Red proofs: `docs/measurement/gate-red-proofs.md` §41-septies.
    - OWED from the last review: a mask entry's rows/kind/source/boundary are not held equal to the entry it is derived_from; eight reader refusals have no plant; gap minima are checked for consistency, not recomputed.
  - Full dev-profile workspace battery under the flock as one witnessed arm (receipts `battery-dev1/`, `device-battery1.out`): 171 results ok, 1 failed, witness clean (GTT 31 MiB pre-arm). The one failure was `qwen4_moe_chat`, a deviceless suite whose already-built binary read a golden file the coordinator re-vendored while the arm ran; it is green in the deviceless battery on the settled tree. No device suite failed.
  - serde_json's `float_roundtrip` feature is now enabled in `crates/artifact/Cargo.toml` (uncommitted, lands with the chat encoder): decimal literals parse correctly rounded, as CPython does; the V4 boundary row `1e-30` moved from diverging to agreeing. The feature unifies across every binary linking the artifact crate; the deviceless and device batteries above ran with it on. A reviewer's check of vendored configs found three literals over 15 significant digits; the one whose f64 changes (`qk_l2_clip_threshold: 22.627416997969522`, inkling2 configs) narrows to the same f32 (modelled, not measured).
  - D3b rounds 2 and 3 ran in the consented sandbox (exit 0, no mismatches; a non-author reviewer read driver and cases before each): 27 `r2_*` and 7 `r3_*` observe cases, 100 cases total, cases.json sha256 `a2e11c20cfdeddb12c0701db20531a72a5600bbfd56e306ffe82f823aed7d430`.
  - State: the chat encoder port is still uncommitted, in its last fix round.

- **2026-12-16, Round 10 — chat encoder, D3a stamp check, reply parser.** Three commits on the branch, none pushed.
  - `8b611c1` (`feat(artifact)`: the Qwen4 chat encoder as tagged segments, `chatml_segments`, scored on 100 first-party cases; Round 9 listed it as uncommitted). Details the worklog did not yet carry:
    - Evidence: 64 planted defects, all observed red, in four receipts under `/var/cache/rivoli/scratch/qwen4-35b-work/receipts/round5/`: `q5c-plants3.out` (44), `q5c-plants4.out` (12 red; r4 was a compile error and r6 did not apply), `q5c-plants5.out` (r4 and r6 rewritten, both red), `q5c-plants6.out` (4 red). D3b sandbox rounds 2 and 3 exit 0 with no mismatches. Deviceless batteries `q5c-b9`, `q5c-b10` and `q5c-b11`: all steps rc 0. Red proofs: `docs/measurement/gate-red-proofs.md` §41-octies.
    - FOR THE OWNER AT MERGE TIME: serde_json's `float_roundtrip` feature is enabled in `crates/artifact/Cargo.toml`. Cargo unifies features, so this is a workspace-wide behaviour change in float parsing, not one local to the artifact crate. One V4 boundary row (`"1e-30"`) moved to the agreeing set as a consequence.
  - `a6a649f` (`test(artifact)`: the D3a ids file's stamps held to the vendored cases and driver). This closes the item Round 8 left OWED. Test `d3a_stamps_match_vendored_cases_and_driver` in `crates/artifact/tests/qwen4_moe_tokenizer.rs` recomputes the sha256 of the vendored cases and driver and compares both to the ids file's stamps; `sha2` is added as a dev-dependency of the artifact crate (already in the lockfile).
    - Evidence: three plants red: the comparison itself, one byte of `cases.json`, one byte of `d3a_ids.py` (receipts `q4tok-plants.out`, `q4tok-plants2.out`). Red proofs: `docs/measurement/gate-red-proofs.md` §41-octies.
  - `696741f` (`feat(artifact)`: text-level reply parser `chatml_reply::parse_reply(text, tools)`, owner ruling D8: text-level), scored on 37 first-party replies.
    - Evidence: D3b sandbox rounds 4 (19 cases) and 5 (8 cases) exit 0 with every stated expectation matched; the vendored D3b case file now holds 127 cases, sha256 `ee20456a3ae91f8d8b68b0712960425b01c895ed08641f521bf7a45111e62078`. Plants: `q6-plants1.out` 18 of 22 red, the other 4 were compile errors; `q6-plants2.out` those 4 rewritten, 4 of 4 red; `q6-plants3.out` 7 of 7 red; 29 distinct plants red. Red proofs: `docs/measurement/gate-red-proofs.md` §41-octies.
    - Review changes: the unpinned end-of-text match became an anchored match; a malformed block that crosses a close tag is refused (`crosses_a_close`); decoding is strict (`Vocab::decode_strict`); recorded departures fell from 8 to 7. Stated honestly: the final small fix batch was committed without a further review pass.
    - OWED: serve wiring of `parse_reply`; the server does not call it yet. (CORRECTED 2026-12-16: done by `5bbb54d` and `6702e08`, Round 13: the server's read-back for this framing goes through `parse_reply`. The statement was true when written and is false of the tree now. `prompt_text` still refuses this framing, so nothing reaches a client.)
  - Device note: after the 2026-12-16 device battery the llama-swap tenant reloaded (GTT 13,314,990,080 bytes used), so the documented unload must be repeated before the next device arm.

- **2026-12-16, Round 11 — Qwen4 anchor tolerances from measured fp32 floors.** One commit on the branch, none pushed; the W8A8 operator-anchor work is written but NOT committed.
  - `3f94410` (`feat(oracles)`: per-family tolerance rows for the Qwen4-MoE CPU anchor, `QWEN4_MOE` in `crates/oracles/tests/common/tolerance.rs`, 22 rows, each 10x a floor measured before any kernel exists: the captured fp32 run against a float64 twin with the twelve in-forward float32 casts lifted, on both weight draws, prefill and decode). The pin `crates/oracles/tests/qwen4-moe-anchor-tolerance.json` stamps the script and the four goldens by sha256 and the Rust gate recomputes both; the scorer (`common/qwen4_moe_report.rs`) is reachable only through `RowMap::report`; `Gaps::hold_derived` now holds a mask's five copied fields to its `derived_from` entry, which closes the item `525f9b0` left owed. The anchor doc is `docs/measurement/qwen4-35b-a3b-reference/anchor.md`.
    - Evidence (receipts under `/var/cache/rivoli/scratch/qwen4-35b-work/receipts/round5/`): deviceless battery `q7-b6` (fmt, clippy both arms, cli build, tests: all steps rc 0, 175 ok results); the independent floors rerun is byte-identical to the vendored pin (`/var/cache/rivoli/scratch/qwen4-35b-work/q7/coord3`); 27 plants red: `q7-plants5.out` (26 red, `elsenop` a compile error) and `q7-plants6.out` (that plant rewritten as `elsenop2`, red). Red proofs: `docs/measurement/gate-red-proofs.md` §41-nonies.
    - Review history: the first correctness review found that the matrix scored the scorer against its own bound, so four planted scorer defects (bound doubled, score scaled 0.6, admits at 1.9x the bound, class check removed) stayed GREEN (`q7-green-probe.out`); all four are red after the fix. A second review found the scorer struct publicly constructible, a length check that had never been red, and no perturbation off the largest element; all fixed. The last small batch of fixes was not re-reviewed.
    - A slip, stated plainly: the slice's author agent once loaded the CodeScene token lines from another project's `.envrc` before a local `cs review` call. No value was printed, later calls ran without it, and the rule against it was restated to every agent.
    - OWED: nothing checks that `RowMap::report` returns the named record's own values (a swap within a row would pass); the fp16 pass counts in `tolerance.rs` are dated measurements, not gated.
  - W8A8 status (not committed). The W8A8 operator-anchor gate, launcher and golden driver are written. The gate compiles and its seven deviceless tests pass in battery `q7-b6`. A non-author pre-run read of the launcher and driver returned GO after one blocking fix (the repeat check accepted a witness-discarded arm). Golden capture on the device has NOT run yet. (CORRECTED 2026-12-16: the capture ran later the same day and succeeded on its third attempt; see Round 12. The statement was true when written and is false of the tree now.) The capability plant stays withheld under owner item 6.

- **2026-12-16, Round 12 — W8A8 operator anchor: device capture, vendored goldens, deviceless gate.** Device arms on rh-anine (gfx1151), every arm through `crates/oracles/tests/w8a8-anchor.sh` under the flock and the contention witness, the tenant unloaded first by the documented `POST /api/models/unload` of `docs/reference/llama-swap.md`. Stack: transformers v5.27.0 with the Hub kernel `kernels-community/finegrained-fp8` at pinned commit `3c8fcc86c0e42b7abe5bcf666d3a3afdce93a0e8`, torch 2.14.1+rocm7.2, triton-rocm 3.8.0, `HF_HUB_OFFLINE=1`, in the bwrap sandbox (`--clearenv --unshare-net --ro-bind / /`, only the run dir writable). Receipts under `/var/cache/rivoli/scratch/qwen4-35b-work/receipts/round5/`.
  - Capture attempt 1 (`w8a8-capture1.out`): arm A refused in the sandbox (`PWD is not in the closed environment set`; bwrap `--chdir` exports PWD), fixed by `/usr/bin/env -u PWD` in the launcher's `sandbox_argv`; arm B discarded by the witness (tenant `qwen3.6-medium` reloaded 12.7 GiB of GTT; it has live client traffic and reloads within seconds of an unload, a standing hazard of every device arm).
  - Attempt 2 (`w8a8-capture2.out`): arm A discarded by the witness (tenant back); arm B refused by the driver's own runtime module census (Triton's `hip_utils` shim loaded from the run's triton cache; `torch.classes` and `torch.ops` with relative `__file__`). The fix is argued admissions: `hip_utils` admitted only at the recomputed cache slot `FXUFZC5OBHYQSX76UMS2OMPQYEV7D4A772ALK7CFCUQ3DCXHRU5Q` with `driver.c` sha256 `921ac82f0170b5405c131395b2900c6fdab84484da96c98cf1d688610007fc7c` (a pinned constant, cross-checked against the wheel RECORD); `torch.classes` and `torch.ops` resolved through their owner module. A reviewer other than the author read the delta before the rerun (GO). NOT proven: that the loaded `.so` is the compile of that `driver.c`; the `.so` bytes differ between arms (recorded in run.json and the provenance).
  - Attempt 3 (`w8a8-capture3.out`, succeeded): arms `w8a8-gold3-A` and `w8a8-gold3-B`, each rc 0, witness CLEAN, pre-arm GTT 31 MiB, post-arm GTT 455,827,456 B (the rise of about 423 MB after the arm is UNEXPLAINED, OWED). Path gate checks 1, 2, 3, 4, 5r (8/8), 6r, 8 (batched kernel 72, act-quant 2) and 9 GREEN; 7 and 10 NOT APPLICABLE. Module census PASS twice (2443 and 2497 modules). Wall 1124 s and 1196 s. `repeat A B`: examined 6, holds 6, differing 0, rc 0 (the six goldens are byte-identical across arms).
  - Path plants on the device (`w8a8-plants-dev1.out`): `w8a8-plant-grouped` rc 0, CLEAN, red {4, 8}, check 8 names the forbidden kernel `w8a8_block_dynamic_fp8_matmul_grouped_kernel`; `w8a8-plant-eager` rc 0, CLEAN, red {4, 8}, names `w8a8_block_dynamic_fp8_matmul_kernel`; neither wrote a golden. Check 4 is red by construction under a path plant, so check 8 is the proof. The capability plant (`plant <arm> capability --owner-item-6`) was NOT run: withheld pending owner item 6.
  - Vendored goldens (magic `RIVQ4GLD`), `crates/oracles/tests/w8a8-anchor-{decode,prefill,tables}-w8a8-anchor-{1,2}.bin`; sha256 in `docs/measurement/qwen4-35b-a3b-reference/anchor.md`, W8A8 section.
  - Deviceless gate: `crates/oracles/tests/w8a8_anchor.rs` with `w8a8_anchor/`, model in `crates/oracles/src/tileq.rs`. Armed run (`q8-armed3.log`): 18 passed, 0 failed, 0 ignored (73 s); `tileq` lib tests 15 passed. Red proofs: `docs/measurement/gate-red-proofs.md` §41-decies. Scoring is in the anchor doc.
  - S0 ruling: new owner item 8 (section 14). The qdq tap is held to a measured bound, not bitwise; the mechanism probe is OWED.
  - Reviews: quality FIX FIRST and correctness FIX FIRST on the first gate; all findings applied (six predicted-green plants P1 to P6 from the correctness review now redden). The last fix batch and the coordinator's move of `sha256_of` into `rivoli_oracles::torchdraw` were NOT re-reviewed.
  - Slips, stated plainly: the W8A8 author called `torch.cuda.is_available()` once outside the lock in a CPU repro (the GPU was hidden); the tolerance-slice author loaded a CodeScene token from another project once (no value printed). The rule was restated to all agents.
  - OWED: the capture drivers are not vendored (scratch `/var/cache/rivoli/scratch/qwen4-35b-w8a8/drivers/`; `w8a8_golden.py` sha256 `739d51fb06bc1dbc50e7911d9dd5c6fe528923941cac464626b2e2d0d006409e` scores CodeScene 8.31 and `w8a8_preflight.py` 7.36, both under the 10.0 bar, and their hashes are stamped in the bins, so vendoring after a refactor needs a recapture decision) (DONE 2026-12-24 without a refactor: Round 25); the qdq mechanism probe; the capability plant (owner item 6); the post-arm GTT rise; the `.so` provenance.

- **2026-12-16, Round 13 — S1, serve read-back, the amax quantiser kernel.** Four commits on the branch, none pushed. Receipts under `/var/cache/rivoli/scratch/qwen4-35b-work/` (`receipts/round5/`, `serve-wiring/`). Device arms under flock, the tenant unloaded first by the documented call, every witness empty.
  - `304fe3a` (`test(oracles)`: S1, candidate A through one shared model of the fp8 consumer). Measured deviceless: 724,992 outputs, worst |acc_A - acc_g| / (B_o + B_e) 0.119, worst |acc_A - d| / B_engine 0.388, 140 bf16 flips, 510,680 outputs off fl(d). The route is candidate A.
    - What S1 can and cannot show: given T0 and T1 the headline bound follows from a rounding count, so it cannot fail for an association reason. What has teeth is pinned instead: flip counts per (family, draw), the count off the exact value, and the measured ratio held in a 1% window. Real-weight rows (O5) are NOT EXAMINED, printed every run; no vendored golden holds one.
    - The host model is `rivoli_oracles::fp8_consumer`, one copy, shared with `kernel_v4_quant.rs`, whose private `FoldRow` it replaces; the device suite compares it bitwise to the kernel. `tileq::Qdq::dequantised` becomes public.
    - A device red proof first REFUSED to go red: a descending chain in the shared model left `kernel_v4_quant` 6/6 green. Diagnosis by CPU replay: the suite compares bf16 outputs on power-of-two scales, so it never saw chain order, lane striding or fusion. A constructed-cancellation test now makes each observable, and the old test's doc is corrected in place.
    - Evidence: deviceless battery `q9-b3` all rc 0, gate 20 passed (`s1-run2.log`); deviceless plants 11 red (`s1-plants1.out`, `s1-plants2.out`); device, clean 7 passed, and six plants (descending chain, contiguous lanes, unfused accumulate, mirrored quad, scale over sum, upper lanes lost) all red (`kv4q-devplants1.out`). The clean pass is also the first device check that the kernel's two fmuladd sites are fused. CLAUDE.md's ledger of lines naming the duplication gate fell 309 to 308.
    - Reviews: correctness and quality, both FIX FIRST, findings applied. The fix batch, the device test and `Qdq::dequantised` were not re-reviewed. Owed at the commit: `dequantised` pairs tiles with scales by zip and would truncate on a wrong tile width (closed by `6702e08`); the wave ladder's plants were not replayed (it lives in the frozen V4 oracle).
  - `5bbb54d` (`feat(serve)`: read Qwen4 replies back through the text-level parser, owner ruling D8). The server's one read-back (stream epilogue and JSON body) for this framing goes through `chatml_reply::parse_reply`; the generation is decoded strictly through a new `Tokenizer::decode_strict`; the prompt's own tail decides where the reply starts, not the request's flag; the stream's split keeps whitespace after `</think>` and cuts at a literal `<|im_end|>`. A reply the parser refuses is answered as text with no tool calls and logged once. Nothing reaches a client yet: `prompt_text` still refuses this framing until the engine arm lands. The other framings are unchanged (two reviewers compared each function against HEAD). `tokenizer.rs` sheds its stop-id piece into `tokenizer/eos.rs` (796 to 688 lines, a move).
    - Evidence: deviceless battery `q9-b3` all rc 0; 14 plants, 13 red and one hold, each as predicted (`serve-plants1.out`, `predictions.md` under `serve-wiring/`). Six tests drive the functions chat calls over the 37 vendored first-party replies; one case (whitespace after `</think>`) is constructed and labelled so, argued from `encoding_qwen4.py:786-789`.
    - Reviews: quality FIX FIRST, correctness GO with fixes, both applied; delta correctness review GO.
    - Owed at the commit: the stream-side `<|im_end|>` cut had no test (closed by `6702e08`); the request parse's use of the prompt tail cannot run until the renderer exists; an artifact with a HuggingFace vocabulary would refuse every reply and should refuse at load; a reasoning tail ending in a partial marker is held back from the stream (pinned by `6702e08`, not fixed); whole-generation strict decoding departs from first-party, which never decodes text after the last tool call (recorded in `chatml.rs`).
  - `6702e08` (`test(serve)`: pin the stream's end-marker cut; hold back a partial `</think>`). A constructed row feeds the text one character at a time through `Streamed::advance`, the step `stream_decode` itself runs, and holds each channel to a prefix of the finished read. It exposed a real defect in the member's split: while streaming, a partial `</think>` was sent as reasoning, after which the reasoning delta could never be completed; the split now holds it back as it already held a partial `<|im_end|>`. Pinned as today's behaviour, not fixed: a reasoning tail that ends the generation on a partial marker is never sent to the stream (the finished read keeps it). `Qdq::dequantised` now refuses a tile width that does not match its scales. `chatml.rs` cites the span decode at `encoding_qwen4.py:765-766`.
    - Evidence: battery `q10-b2` all rc 0; plants p11 (no end-marker holdback) and p12 (no `</think>` holdback) red on the predicted tests (`serve-plants3.out`); p11's first failing prefix is `a<|`, as the author predicted against the reviewer. Delta correctness review GO: streamed bytes, order and hang-up behaviour for the shipping framings are unchanged against `5bbb54d`. The final helper factoring (`finished_read`) and the tile-width assertion were not re-reviewed.
  - `8a711fb` (`feat(kernels)`: `act_quant_f8_amax_prefix`, the first-party W8A8 quantiser; X1 commit 3). Quantise-dequantise per row per 128-wide tile with the rule the vendored goldens selected (tileq AS_WRITTEN): amax from zero, s = amax / 448 by true fp32 division, divisor max(s, 1e-12), RNE to e4m3 saturating, multiply back by s. It instantiates the existing `act_quant_f8_prefix` body, now generic over the scale rule (`GroupScale`, `prelude/group_scale.rs`); the old entry keeps its power-of-two rule. Both launchers come from one macro row and both host halves from one signature with the shared 1001/1002/1004 guard. Not called by the engine yet: the inventory lists it as wired, and X1 commit 5 makes the call.
    - Evidence, cell by cell in `docs/measurement/gate-red-proofs.md` §42: deviceless battery `q11-b2` all rc 0 (fmt, clippy on both arms, the duplication gate, workspace tests including the census, CodeScene, line caps). The old kernels did not move: instruction streams of `act_quant_f8_prefix`, `act_quant_f8` and probe `ex_aq8` identical before and after; bit-identity launcher rows 66 of 66 and probe rows 222 of 222 BIT-IDENTICAL. The new suite, first run: 8 passed; 420,608 random words and every constructed tile bitwise equal to the spec; in place equals copy. `kernel_qwen_prefill_gemm` 22, `kernel_gemm_fp8_w16` 2, `kernel_v4_quant` 7 passed on the lifted NaN-class and guard-word helpers. 12 device plants red, each scored population by population against its written prediction; the old entry given the new rule reddens exactly the `act_quant_f8_prefix` bit-identity row (2,607,751 words) and nothing else.
    - NOT shown: `kernel_v4_compress`'s checkpoint cases skipped (model not in hot storage), so that predicted red is NOT EXAMINED; the stride plant's log does not name the failing case; the tail-mask plant's hold half is not visible; P7 (unrounded quantiser input) stays OPEN on DE6, with the datum that all 6,144 outputs of the off-grid row change under rbf16(x). `tests/bit-identity.sh --census` is red at HEAD on 72 of 118 rows, independent of this change, so it is not evidence here (owner item 9).
    - Reviews: correctness and quality before the build (both FIX FIRST, all findings applied, three predicted-green plants now red), delta correctness review of the macro refactor GO. The launcher-rows arm was discarded five times by the witness (tenant reload during its pre-lock compile) before it ran clean (owner item 10).
  - Slips, stated plainly: a docs agent ran the docs cargo test despite a no-cargo instruction (deviceless, isolated target dir); one reviewer's `pkill -f` killed its own shell; one reviewer left a read-only `find /` running in the background; a plant predicted to HOLD (G4, the flip bracket at bound 0) went RED and is recorded as a wrong prediction (the bound is relative to mass, not to |acc|).
  - Owner items added: 9 (the census is red at HEAD) and 10 (the tenant reload procedure); items 2, 3, 4, 6 and 8 stay open as written.
- **2026-12-16, Round 14 — `silu_mul_bf16`, the first-party W8A8 SwiGLU kernel.** One commit on the branch, not pushed. Receipts under `/var/cache/rivoli/scratch/qwen4-35b-work/` (`receipts/round5/`: `q12-b3`, `kc4-clean*`, `kc4-plants*`, `kc4-bitident1.out`, `q12-final-gates.log`; `kernel-c4/`: `isa1.out`, `precheck.out`, `predict.out`). Every device arm under flock after the documented tenant unload, every witness empty.
  - `c223f90` (`feat(kernels)`: `silu_mul_bf16`, first-party W8A8's SwiGLU with both roundings; X1 commit 4). One new device kernel on the existing `Gate` arguments: `h = rbf16(rbf16(silu(g)) * u)`, the two rounding points the vendored goldens measured (the SiLU output is a bf16 tensor, then the product is rounded once). No existing launcher has them: `swiglu` never rounds, `swiglu_clamped_bf16` rounds inputs and once. Not called by the engine yet: the inventory lists it as wired and X1 commit 5 makes the call.
    - Factoring that came with it: `silu` (division form) lives once in the kernel prelude, `moe.rs`'s private copy is gone and `swiglu` calls it. `launch_swiglu` and `launch_silu_mul_bf16`, and the two prefix quantisers, come from one `launcher_family!` macro (one parameter list and call per family), so each pair is one fn-pointer type; the census's row reader accepts the family row form. `rivoli_swiglu` and the new host half share `gate_plain` (guard 1001). The elementwise suites share `Census`, the sentinel and the label filter in `tests/common/scoring.rs`; `bits_differ` is one library function in `rivoli_oracles::golden`; the golden list is one table that both the anchor gate and the engine suite include; `table_act` moved into `tileq`. `tests/bit-identity/plants/launch/moe.patch` is retargeted, because its context left `moe.rs`: it now defines the multiply-form `silu` locally, the same defect in the same two kernels. Also: `ActQuantPrefix`'s doc names both prefix kernels (owed from `8a711fb`), and `tileq`'s doc no longer claims the bf16 product is exact in f32 below the normal range.
    - Evidence, recorded in `docs/measurement/gate-red-proofs.md` §42-bis: deviceless battery `q12-b3` all rc 0, 177 ok results; final gates rc 0. All 157 function symbols of the previous embedded object have identical instruction streams in the new one (addresses stripped, encodings kept); one new symbol. Bit-identity launcher rows 66 of 66. The new suite, first device run, 6 passed: the device's SiLU equals the first-party table on every one of 65,536 bf16 gates for both salts; the golden `h` tap, 98,304 words, 0 differ; 262,141 random pairs, 0 differ; constructed ties, round-to-infinity edge, non-finite, subnormal and signed-zero rows, 0 differ; every run in place over `g` and over `u` bit-identical to the copy. `kernel_act_quant_amax` 8, `kernel_qwen_prefill_gemm` 22 and `kernel_gemm_fp8_w16` 2 passed on the shared helpers.
    - Nine device plants, each red or hold test by test as predicted: single rounding, unrounded, outer rounding dropped, halves swapped, tail mask off, guard, vacuous stub and an in-place plant all red; the sigmoid form HELD as predicted and is not a red proof (both forms round to the same bf16 on every gate). Four predicted word counts were off by 1 to 15 words (the CPU model used a correctly rounded `exp`); recorded in §42-bis as wrong predictions.
    - NOT shown: first-party behaviour on subnormal products (no golden covers it; that row is a datum against `tileq`); the retargeted `moe.patch` has not been rerun on the device (its builder reads `git archive HEAD`); the guard plant's panic does not name which refusal case fell through; and a datum, not a gate: 1,639 of 4,096 outputs change when inputs are off the bf16 grid, so the kernel's precondition is that `g` and `u` hold bf16 values.
    - Reviews: correctness and quality before the build (both FIX FIRST, no arithmetic defect; findings applied), then two battery reds fixed by factoring, then a delta correctness review GO. The §42-bis fill and the move of `launcher_family!` out of `hip.rs` (already over the soft cap) were not re-reviewed.
  - OWED: the retargeted standing plant `tests/bit-identity/plants/launch/moe.patch` has not been rerun on the device in its new form (`tests/bit-identity/build-launch-plants.sh`, which builds from `git archive HEAD`).
  - Corrections in place, §14: E7 (`h` may alias `g` or `u`; the launcher's real signature), E4 items 2 to 5 and the suite and plant lists (where the launcher rows, the host half and `silu` live; the suite's first two populations; the nine plants as run, in §42-bis), and X1 (commit 4 done, commits 5 and 6 open).
  - Owner items added: 11 (the `n as i32` cast in the launchers over `Gate`); items 2, 3, 4, 6, 8, 9 and 10 stay open as written.
- **2026-12-16, Round 15 — X1 commit 5: the member's routed-expert arithmetic, slices S1 to S4.** Two commits on the branch, not pushed. Receipts under `/var/cache/rivoli/scratch/qwen4-35b-work/` (`receipts/round5/`, `engine-c5/`). Device arms under flock after the documented tenant unload, witnesses empty, test binaries built outside the lock.
  - `50ee94c` (`feat(qwen)`: routed-expert arithmetic is a checked table keyed on the member; slices S1 and S2). `ExpertArith { Pow2Prescaled, AmaxDivBf16 }`; the checked table `EXPERT_ARITH` (`crates/artifact/src/qwen_config/member.rs`), keyed on each member's TEXT `model_type` constant; `QwenTextConfig::expert_arith()`, which refuses a text `model_type` with no row; `Dims.expert_arith`, filled in `Dims::from_config`, so the existing pin-against-config comparison refuses a mismatch. Nothing dispatched on it yet. Both tests parse the vendored `config.json` of each member.
    - Evidence: deviceless battery `receipts/round5/q13-b1/`, all rc 0; seven plants (`engine-c5/s12-plants1.out`), each as predicted.
    - Not shown: the table's length against a list of admitted members, since no such list exists to derive it from; only key distinctness is held. Review: one combined pass, GO.
  - `688a826` (`feat(qwen)`: routed experts dispatch on the member's arithmetic, scored per stage; slices S3 and S4). The engine's routed-expert helpers take the member's `ExpertArith` and pick the launcher pair: `Pow2Prescaled` keeps `launch_act_quant_f8_prefix` and `launch_swiglu`, the same launches with the same arguments as before; `AmaxDivBf16` calls `launch_act_quant_f8_amax_prefix` and `launch_silu_mul_bf16`, which gives both kernels their first production call site. Each arm hands its launcher to a small helper as first argument, the form the liveness census reads, so the two uncalled inventory rows left and no census code changed. No shipped binary reaches the new arm: all three CLI doors still refuse the member (`QWEN4_MOE_ARM_NOT_BUILT`). New device suite `crates/engine/tests/qwen_expert_chain.rs` runs both arms through the engine's launch shapes on the vendored first-party goldens, each stage fed the golden's own upstream tap. `kernel_v4_quant.rs` gains constructed rows that put an inexact term in the consumer's strided remainder loop (the experts' down projection, k = 512, runs entirely in it; no test pinned it), and its comment claiming that loop unreachable at engine dimensions is corrected. Shared test helpers moved to `tests/common/fp8_fold.rs` and `tests/w8a8/`.
    - Evidence, `docs/measurement/gate-red-proofs.md` §43 (receipts `receipts/round5/`: `q14-b2`, `c5-clean3*`, `c5-plants*`, `c5-sibling-parity*`, `q14-final-gates.log`): deviceless battery all rc 0, 178 ok results, final gates rc 0. Chain suite, with the prediction written before its first run: 40 populations, 1,277,952 words, 0 differ in member up, h, down and sibling up, down; member flips against first-party's `out`, per draw, gauss 42 and uniform 46, equal to S1's pins. `kernel_v4_quant` 7 passed with the new rows, `kernel_silu_mul_bf16` 6, `kernel_act_quant_amax` 8. Ten plants, every one red where predicted and held where predicted, population by population: member mapped to the sibling's rule (24 red, 16 hold), sibling arm given the member's quantiser (16 red, 24 hold), wrong quantiser on the member arm (16 red), wrong gate (8 red), a vacuous stub, three census plants, two unit plants. No wrong predictions recorded.
    - Not shown: the member's own call sites (pool offsets, gate/up split, widths, order of quantise and gather) are scored by nothing until member parity, the chain suite supplying its own offsets; the real-weight rows, NOT EXAMINED, printed every run, since no vendored golden holds one; the rounding of the first quantise input (DE6, P7), which this suite's bf16-by-construction inputs cannot see; and no chain plant reaches the flip-count assertion, which is shown passing only on the clean run.
    - Reviews: correctness (production GO, tests FIX FIRST) and quality (FIX FIRST), findings applied; delta correctness review GO. Three wording fixes and §43 after it were not re-reviewed. The receipts' tree record names the snapshot `b0fd64b`, which the commit amends.
  - Sibling parity after `688a826`. `tests/qwen-parity.sh` on the sibling artifact scored RED, exit 1, witnesses empty: pooled N=1020, mean dNLL +0.01114058, half-width 0.01101971 against ±0.00995033, 95% CI [+0.00012087, +0.02216029] (receipt `receipts/round5/c5-sibling-parity3.out`). It equals, in every digit that record prints (six places), the red already recorded at `docs/investigations/qwen-flash-next-port.md` lines 406-408 (`+0.011141`, `0.011020`, `[+0.000121, +0.022160]` against `+/-0.009950`), whose witness was not clean.
    - State it exactly: this is NOT a pass and not evidence of parity. It shows that the sibling's score did not move with the dispatch change. The sibling's parity gate was red before this branch. Owner item 13.
  - Slice S5 is in progress (snapshot `0234bf5`, to be amended); its final entry follows in round 16.
  - Operational notes. The llama-swap tenant's pod address changed after a pod restart, so the unload call failed; receipts now use the Service address `10.43.248.60:8080`. The documented unload returns before the tenant's child exits, so an arm now waits until `mem_info_gtt_used` falls below 1 GiB before starting. Twenty-three arm attempts were DISCARDED on non-empty witnesses before these two fixes (20 clean-arm tries, 3 sibling-parity tries); none is scored.
  - Corrections in place, §14: E3 (the table's file and key, the by-name dispatch form, the census not built), L2 and E5 (the chain rows' file and form; real-weight rows OWED), E4 (stale line counts), X1 (commit 5 status, the kernel-lane file list, the engine-lane files, arm 9) and the `w8a8-anchor.md` statements in §2, Q2 and X1 (no such file; the record is `anchor.md`'s W8A8 section and §41-decies); front-matter verdict and its INDEX row (the engine calls both kernels since `688a826`).
  - Owner items added: 12 (the provisional DE6 ruling), 13 (the sibling's parity gate is red on main's arithmetic) and 14 (the shared expert's SwiGLU is f32); items 2, 3, 4, 6, 8, 9, 10 and 11 stay open as written.
- **2026-12-22, Round 16 — new base, slice S5, the barrier census, owner rulings.** Nothing pushed. Receipts under `/var/cache/rivoli/scratch/qwen4-35b-work/`.
  - Base: rebased onto `origin/main` `a1edfa1` at the owner's request (seven commits of compression work). Three conflicts: `format/set.rs` (`qwen_source` keeps the `chain` argument), the kernel inventory's verdict (the version without counts), and its table (both rows kept). Guard rule R3 blocked `rebase --continue`; the owner allowed the bypass for this rebase only.
  - The rebase renamed this branch's commits. Hashes in this doc and in `gate-red-proofs.md` written before this round are the old ones: 7109234 is f12b53d, 64e387e is 7690ee7, 16f29cc is 58b8505, 0a0f538 is fa0aaff, 9e76c78 is 0f4c9a9, 2401471 is d1cd45c, 8208f59 is a76be14, 87bdf41 is 2cec2b7, 908113b is 40d57fd, 857d775 is 2d16aba, 85877e0 is 753d357, 5956e77 is 2d48f1e, 99b43e6 is e77f7aa, 53b7eac is c6cabe0, 05bf1c7 is c3e71ce, 160d1ac is acb77fd, 525f9b0 is 32d5d64, 8b611c1 is cacf37c, a6a649f is 032a04b, 696741f is 6c99921, 3f94410 is 5c82766, 626517b is 7182e22, 304fe3a is 294359b, 5bbb54d is 1588f21, 6702e08 is 415d7ad, 8a711fb is 4ee8cb8, c223f90 is 98857c5, 50ee94c is 26e6f02, 688a826 is 2d912d9.
  - `9603497`: `mxfp8_loading.rs` arrived from main at code health 9.09 and reddened the CodeScene gate; factored back to 10 at the owner's request. (SUPERSEDED 2026-12-23: main's own later version of the file scores 10 and replaced ours in the sync; this commit is no longer on the branch.)
  - Slice S5, `gate-red-proofs.md` §43-bis: 8 populations, 49,152 words, 0 differ; six plants as predicted. This closes X1 commit 5. Delta correctness review: GO.
  - Owner item 9, §21: the census's list of kernels without a C twin was four hand-written names. It is now a file that `kernel_coverage` holds to its own waivers; the census reads 46 of 46.
  - Owner rulings of 2026-12-16 are written into the items above (2, 3, 4, 6, 9, 12, 13).
  - Coordinator's calls for the engine arm: a first decode may run on the branch before the ratio rows and the reference ids, marked unscored, and closes no gate; the shared expert's bf16 SwiGLU (item 14) goes in before the first parity run.
- **2026-12-22, Round 17 — the engine arm.** Nothing pushed. Receipts under `/var/cache/rivoli/scratch/qwen4-35b-work/engine-arm/`.
  - The checkpoint is converted: 62,463 tensors in 169 safetensors files, 58,351,282,714 bytes, as §3 predicted; in cold and in hot storage.
  - `ArchCfg::Qwen4Moe` opens through the sibling's `open_qwen`; the three door bails and their constant are gone. The server and the bench frame through one renderer, `chatml_prompt`, as segments, so no request text can become a control token. The bench asks at effort `high`.
  - Context ceilings are member data (`CONTEXT_LIMITS`): 1,048,576 native here, 262,144 with factor 4 for the sibling.
  - Five kernel suites gain rows on this member's CPU goldens, and two suites are new (`kernel_qwen_qsa_group`, `kernel_qwen_indexer_classed`). Evidence and plants: `gate-red-proofs.md` §43-ter.
  - First decode on the device, release build, `--max-mem 40 --ctx 4096`, witnesses clean: 128 tokens of coherent English at 6.35 tok/s, a 4-token reply at 8.59 tok/s, no expert misses. It is unscored: it closes no gate and says nothing about parity.
  - `tests/determinism-glm.sh` exited 0 on unequal, short or empty output (§43-ter). Fixed, and parameterised for this member. GLM's earlier greens from this script are to be re-read against their id files.
  - Shared expert (owner item 14): a patch that stores its steps in bf16 as first-party does is written and held back. The coordinator's call of round 16 to land it before the first parity run is replaced: parity is measured with and without it, since it adds four launches per MoE layer and no golden covers it.
  - Reviews: quality and correctness, both FIX FIRST, findings applied; a delta correctness review found two gate defects and three stale statements, applied, not re-reviewed. Declined: reading the indexer suite's `RATIO`, `HEADS` and `DIM` from the golden's config, since every record's element count is held against them.
  - Open before a merge offer: member reference and parity, sibling parity (item 13), the smoke's decode, horizon and serve cells, determinism arms, long context.
- **2026-12-22, Round 18 — the memory floor, long context, the smoke's cells.** Nothing pushed.
  - The pin floor is a sum of named terms held against the config's shapes; two wrong charges found and fixed. The n-gram table and the chunk walk's host staging stay outside it, argued at `plan_partition` (`plan_pool` since 2026-12-26).
  - `tests/qwen4-moe-longctx.sh` is new, 32,768 tokens by default. `tests/smoke-qwen4-moe.sh` has its decode, serve and reference cells. Evidence and what is not shown: `gate-red-proofs.md` §43-quater.
  - `qwen_prefill` looked for `config.json` in this member's artifact, which carries `manifest.json`, so its member test failed before it examined anything. Fixed; its device run is owed.
  - Item 13, first of four windows (255 positions, mean dNLL and sd): first-party bf16 against first-party fp32 -0.0006, 0.122; first-party W8A8 against first-party bf16 +0.0163, 0.170; the engine with this member's arithmetic against first-party W8A8 -0.0125, 0.152, and against first-party fp32 +0.0032, 0.107. The first-party arms differ from each other by as much as the engine differs from them. No decision before all windows are in.
  - Review: correctness, FIX FIRST, all findings applied.
- **2026-12-22, Round 19 — first device gates, the member's reference, both parity questions measured.** Nothing pushed. Receipts under `/var/cache/rivoli/scratch/qwen4-35b-work/` (`member-gates/`, `t16/`, `engine-arm/ids/`, `sib13/golden/`), every scored arm with an empty witness.
  - Gates on `66919a83`: long context at 32k GREEN (30,784 tokens prefilled in 934 s, needle exact); determinism GREEN at 100, 40 and 20 GiB, 512 tokens, and the ids are the same at all three budgets; `qwen_prefill` GREEN on both artifacts, 13,670 rows each, zero differing logits; the smoke as `gate-red-proofs.md` §43-quater states.
  - The capability plant (owner item 6) is red on checks 2, 3 and 9 and on nothing else. The first-party W8A8 reference then ran: seven greedy or scored 256-token cells and `load32`; three greedy cells repeat bit for bit from a copied kernel cache. The n-gram scale loads as bf16.
  - Greedy ids: `load32` 32 of 32. The 256-token cells leave first-party at token 56, 14 and 12, where its own top-two margins are 0.375, 0.125 and 0. By the ruling on item 2 this is not a pass.
  - Scored windows, 1,020 positions, mean dNLL, 95% half-width, sd, argmax differences, rms of the top-two margin's change:

    | pair | mean | half | sd | argmax | margin |
    |---|---|---|---|---|---|
    | engine - first-party W8A8 | +0.0034 | 0.0182 | 0.296 | 72 | 0.397 |
    | first-party W8A8 with an fp32 pipeline - first-party W8A8 | +0.0064 | 0.0175 | 0.285 | 71 | 0.397 |
    | engine - first-party W8A8 with an fp32 pipeline | -0.0030 | 0.0153 | 0.250 | 68 | 0.337 |

    The engine is as far from the reference as the reference is from itself in fp32. The fp32 run tuned its kernels anew, so its row may hold more than rounding. This finds no engine defect and is not a parity pass: no interval is inside the band.
  - Item 13, the rule fixed in advance (`power.py closer`): INCONCLUSIVE against W8A8 (+0.0022 +- 0.0123) and against W8A8 with an fp32 pipeline (+0.0060 +- 0.0072). The sibling keeps its arithmetic. The gate's fixture is the outlier: engine minus fixture is +0.0111 +- 0.0110, while engine minus first-party on transformers 5.27.0 is +0.0002 (bf16), -0.0088 (W8A8), +0.0083 (fp32) and -0.0010 (W8A8, fp32 pipeline), each +- 0.010 to 0.014. Four windows cannot pass the band at this spread, whatever the engine does.
  - Shared expert (owner item 14): with the held-back patch the greedy cells leave first-party at 27, 14 and 8, no later than without it. Its scored windows are owed.
- **2026-12-22, Round 20 — owner rulings, and the parity predicates fixed before any new text is written or scored.**
  - Rulings (owner, 2026-12-22). Item 2 is amended: `load32` stays the hard token-identity check for this member; longer text is judged by the scored windows and by a margin check on every greedy split. The scoring reference of both members is first-party W8A8 with an fp32 pipeline.
  - Scored windows: 40 new texts of 256 tokens in a fixed order; this member scores all 40 (10,200 positions), the sibling the first 24 (6,120). The predicate is the old one: the 95% interval of the pooled mean dNLL inside +-ln(1.01), its half-width below the band. The four old windows are design data and are not pooled. At the measured spreads (sd 0.250 and 0.192) either gate passes 8 times in 10 when the true offset is 0.003.
  - No text is dropped, replaced or added after its reference is scored, and a red result is not answered with more windows.
  - Greedy splits, this member: 8 new prompts, 256 tokens. Where the engine first leaves the reference, the reference's own top-two margin must be at most 1.125, the largest margin at which first-party changed its own top token between its two pipelines in the 1,020 design positions. (Tightened 2026-12-23: an engine that ends its reply there is red unless the reference's runner-up is a stop id.) No engine run entered that number. 54% of the design positions have a larger margin, so a defect that splits at arbitrary positions passes 8 prompts about twice in a thousand.
- **2026-12-22, Round 21 — the parity texts frozen, the reference's own noise, real-weight operator rows.** Nothing pushed.
  - The 40 texts and 8 prompts are committed in `5f53e39f`, before any reference or engine scored one. The gate is `d9ecdef0` (`gate-red-proofs.md` §43-quinquies).
  - First-party against itself, W8A8 with a bf16 pipeline, the four design windows: a second arm in its own directory differs by -0.0010 +- 0.0109, sd 0.177, 53 argmax differences, rms margin change 0.289, and its greedy cells leave the first arm at tokens 49, 53, 94 and 37.
  - That difference is not kernel tuning. Both arms chose the same kernels with byte-identical code. A copy of the second arm's cache under another directory name gives the first arm's numbers, and the second arm run again in place repeats its own. Four cells repeat bit for bit from a copy of the first arm's cache. So the output follows the run directory's name; why is not found.
  - Shared expert (owner item 14): the held-back patch scores +0.0047 +- 0.0188 against first-party, the engine without it +0.0034 +- 0.0182. No gain is shown, so the patch stays out.
  - Real-weight rows of the operator anchor: green with every bound unchanged. On the device, with the checkpoint required (`engine-arm/real-rows/`, empty witness), the chain is bit-identical to the host model for both members' arithmetic, and this member's bf16 flips are the 8 and 14 the host model predicts. Owner item 4's reopening condition on real-weight rows is not met: candidate A stays.
- **2026-12-23, Round 22 — this member's parity gate is GREEN on its first run.** Reference `852dfc8d`, committed before any engine scored a text; engine `66919a83` (release, `teacher-forcing`; no engine source has changed since); 48 arms, every witness empty; evidence `/var/cache/rivoli/scratch/parity-qwen4-moe.Cshh9e`.
  - Windows: 40 texts, 10,200 positions, mean dNLL -0.0001, 95% interval [-0.0065, +0.0063] inside +-0.00995, half-width 0.0064, sd 0.330.
  - Greedy: all 8 prompts leave the reference, at tokens 10 to 156. The reference's margins there are 0.04 to 0.96, against a bound of 1.125.
  - Owner item 12: the shipped rounding placement passes the scored gate. The alternative was not scored.
  - The reference comes from two processes of one arm (texts 1 to 25, then the rest), because the driver stops itself before its memory limit. The second first refused to start: its launcher had renamed the directory that the kernel cache's index files point into, so the kernels were compiled again, byte-identical. With the old path restored it ran.
  - Smoke on `66919a83`, 2026-12-23: GREEN, 21 cells, with `load32` 32 of 32 and without the `ngram` cell.
- **2026-12-23, Round 23 — the sibling's parity gate is GREEN on its first run; item 13 is closed.** Reference `8bccd417`, committed before any engine scored it; engine `66919a83`; 24 arms, every witness empty; evidence `/var/cache/rivoli/scratch/parity-qwen-flash-next.Ebuhhj`.
  - 24 texts, 6,120 positions, mean dNLL -0.00002, 95% interval [-0.0057, +0.0057] inside +-0.00995, half-width 0.0057, sd 0.227. The sibling's arithmetic did not change; the reference and the texts did.
  - The old fixture set `tests/qwen-reference-*` and `tests/qwen-reference/sequential_golden.py` are deleted. `qwen_ref_runner.py` stays.
- **2026-12-23, Round 24 — sync with main, and the review of the whole branch.** Nothing pushed. Receipts under `/var/cache/rivoli/scratch/qwen4-35b-work/sync/`.
  - Base: rebased onto `origin/main` `98cef0e2` with the owner's permission for this one sync. Hashes written before this round are the old ones: f12b53d is cf5b8b6, 7690ee7 is 38efd05, 58b8505 is 34c9c3d, fa0aaff is bd8e6d5, 0f4c9a9 is 504c51b, d1cd45c is 4adeca2, a76be14 is 40ae1c1, 2cec2b7 is 55a90ff, 40d57fd is f6e9dc2, 2d16aba is b661341, 753d357 is 0190824, 2d48f1e is c7cb131, e77f7aa is 87da7e5, c6cabe0 is 0411dab, c3e71ce is 5b84684, acb77fd is 6d0c090, 32d5d64 is 8d65135, cacf37c is b5907d0, 032a04b is bd2c88d, 6c99921 is e5555d2, 5c82766 is 20e4796, 7182e22 is 3d4c4db, 294359b is 89b45c1, 1588f21 is f7f7f3d, 415d7ad is dac0562, 4ee8cb8 is 7712cc2, 98857c5 is d21580a, 26e6f02 is 9d50e19, 2d912d9 is 0f3f8ef, 66919a8 is cc204e2, 5f53e39 is 5fd6af6, d9ecdef is 30b71f7, 852dfc8 is 82cfec2, d804896 is 05209b7, 8bccd41 is e7f7086. `9603497` has no successor.
  - Four reviewers read the branch: engine and kernels GO, resolutions and command line GO, quality GO with cuts, gates FIX FIRST. The fixes are `gate-red-proofs.md` §43-septies. The five `test_qwen4_moe_anchor_*.py` self-tests have no runner in the tree: run them by hand, with the command in each file's header, after an edit to those drivers. They ran after this round's edit, all plants red and all clean checks green.
  - Both cold copies were hashed file by file and equal the hot ones: 173 files of the artifact, 55 of the source (`q8/cold/`).
  - The plan's long-context predicates (§10, "The memory predicate" and "The host predicate") were not built as written. The gate checks a lower bound only: the growth of device memory must reach the K and V bytes. At 32k the weights alone pass that bound, so the 32k arm shows the prefill and the needle and nothing about memory. At the ceiling the weights are smaller than the bound, so that arm does examine it. The 262k arm is dropped: the ceiling arm runs the same cells on a longer prompt.
  - Device gates on the synced tree, every witness empty. On `25447c09`: member smoke GREEN, 21 cells, `load32` 32 of 32; V4.1 smoke GREEN, 9 cells; determinism GREEN at 100, 40 and 20 GiB, 512 tokens; long context at 32k GREEN, 30,784 tokens prefilled in 904 s, needle exact. On `d307ed46`, which adds the review fixes: `h2d_ordering` 4 of 4; the phase profile GREEN; P4 GREEN and strict, 773 of 773 NLLs byte-identical between 20 GiB (43% of expert reads hit) and 100 GiB.
  - First scored speed (arm G4), release, 64 tokens, `--ctx 4096`: 6.26 tok/s at `--max-mem 100` with no miss, 5.31 tok/s at 20 with 11,490 misses in 20,160 expert reads. Streaming costs 15%, so moving this arm to the overlapped pool would gain at most that; the rest is compute.
  - The rest of the device gates, run 2026-12-23 on the binaries of `d307ed46` (`6b50835` after it changes documents only), every witness empty: member smoke GREEN, 21 cells; sibling smoke GREEN, 14 cells; member parity GREEN, 48 cells; sibling parity GREEN, 24 cells, stopped after 13 by a time limit of the runner and resumed from the finished ones; the P4 red proof red as demanded; chunked prefill bitwise equal to the sequential walk on both members. The flocked `cargo test --workspace` on `6b50835`: 184 suites ok, 1,448 tests passed, 0 failed. Bit-identity: 66 of 66 launcher rows identical, and the barrier census 46 of 46 after its probe object was built.
  - Long context at the ceiling (`--ctx 1048576`, `--max-mem 100`, a `--features trace` build for the progress lines) GREEN, 2026-12-24, witness empty: 1,035,079 tokens prefilled in 38,829.4 s with every expert resident, the needle at 10% depth returned exactly after the thought, 39 tokens decoded. Device memory peaked at 85,331 MiB from 17 MiB; the K and V bound is 40,960 MiB, so this arm examined it. Test suites of another project shared the host all day and its available memory fell to 0.9 GiB for a moment, so the times are a record and not a speed claim. Of the prefill, sparse attention took 22,458 s and the experts 4,786 s; a step of 4,096 tokens went from about 115 s at the start to about 185 s at the end. Evidence: `/var/cache/rivoli/scratch/qwen4-moe-longctx.GDViBu`, host memory by the minute in `sync/1m-host-memory.log`.
- **2026-12-24, Round 25 — merged, and the capture scripts vendored.** The owner approved the merge; `main` was fast-forwarded to `cf88d82`, then to `8d30929`, and CI is green on the second.
  - Three script sets made the references, not one: the operator goldens' drivers, the model-level driver behind `load32` and the real-weight rows, and the scoring reference of each member's parity cells. All lived in scratch only. They are now under `docs/measurement/qwen4-35b-a3b-reference/w8a8-capture/`, byte for byte as they ran, with their inputs, launchers, package lock and Hub kernel list.
  - They were not cleaned up to CodeScene 10.0. A cleaned script has another hash, and 145 references carry these hashes; the parity cells took one night of device time (22:50 to 06:45 for both members). The directory is outside `crates/`, so neither CodeScene nor the line caps read it.
  - `crates/oracles/tests/w8a8_capture_scripts.rs` holds each stamp to the hash of its file. Red proofs: `gate-red-proofs.md` §43-octies. Restore recipe: the anchor doc, "Capturing again".
- **2026-12-24, Round 26 — decode tuned, no bit moved.** A kernel trace showed the device idle while the host worked, and three kernels waiting on memory. Commits `39b6b0c9` and the one after it.
  - The expert pool protected all 10,240 pinned experts again at every layer: 30 ms per token on the host. It now ends only the last batch's protection.
  - The gated residual scales stay on the device, so each layer loses two syncs, and the four branch norms run as one launch.
  - `act_quant_prefix` ran one thread per 128-wide group; it runs one wave (44 us to 2.4 us for a 512-wide row). `gemm_bf16` and `gemm_bf16_rows` keep eight loads per lane in flight (29.6 us for hipcc's, 14.9 us now, at `[1, 1024, 4096]`).
  - Speed, release, 64 tokens, `--ctx 4096`, default prompt, witnesses empty: 14.04, 17.26, 14.42 and 13.73 tok/s at `--max-mem 100`, 11.27 and 11.40 at 20. The ids of all six arms are identical. The spread of the resident arms is not explained. On a second prompt the old and new binaries give identical ids over 512 tokens (6.65 and 14.93 tok/s).
  - The sibling shares this code: Qwen3.8-Flash-Next at `--max-mem 90` went from 3.61 to 6.01 tok/s, one arm each, ids identical. V4.1-1214 shares the two kernels: 7.29 and 8.03, one arm each, ids identical.
  - Gates: bit-identity 66 of 66; the flocked suites of every crate but the command line's, whose suites ran deviceless, 1,264 passed and 0 failed; member smoke 21 cells, sibling smoke 14, V4.1 smoke 9; determinism at 100 and 20 GiB; member parity 48 cells, sibling parity 24, all GREEN.
  - What is left per token: `gemm_bf16`, then the FP8 matrix-vector kernels, launch gaps, the output head and the n-gram rows read through the memory map.
- **2026-12-24, Round 27 — twice the speed, the same ids.** The owner asked for at least 2x with the weights untouched. `--mtp` reaches it; plain decode gained too.
  - **Drafting.** The checkpoint carries one extra layer that predicts the token after next. The converter now writes it to `drafter/` (29 tensors and 256 experts, equal to the source tensor for tensor), and `--mtp` loads it. Each step drafts three tokens and the model checks them in one pass of up to four rows; it keeps the ones it would have picked itself. A wrong draft is taken out of every history: the gated-delta carry and its convolution, the K/V rows, the indexer's open block, the n-gram hasher and its convolution. Drafts come from the first 65,536 ids, a quarter of the output head's work (since 2026-12-26 from all ids while the text uses higher ones: [qwen-flash-next-port.md](qwen-flash-next-port.md), Drafting).
  - **Plain decode.** The four projections that read the MoE input run as one launch. The router's copy no longer drains the stream: the shared expert runs while the host picks experts. The 16 expert matrices of a row run as one launch over a table (`gemv_fp8_bf16_table`), and the host's `silu` and `sigmoid` moved to the device, bit for bit (`silu_scaled_f32`, `sigmoid_scale_f32`). `gemm_bf16` and `argmax` load sixteen bytes at a time.
  - **Attention past 2,048 tokens.** One wave per query head loaded the selected K and V rows a float at a time. Now the query heads of one K/V head share a workgroup, load each tile once and fetch the next while they fold this one (`gqa_selected_attend`).
  - **Speed**, release `c80bd599`, `--ctx 4096`, `--max-mem 100` unless named, every witness empty, ids identical between all arms of a prompt:

    | arm | before (Round 26) | plain | `--mtp` |
    |---|---|---|---|
    | default prompt, 64 tokens | 14.9 (mean of 4) | 24.5 (22.6, 25.1, 25.9) | 33.8 (33.1, 33.9, 34.3) |
    | the same at `--max-mem 20` | 11.3 (mean of 2) | 13.8 (13.9, 13.7) | 13.5 (13.7, 13.3) |
    | prose, 256 tokens | - | 24.4 | 39.8 |
    | code, 256 tokens | - | 24.6 | 40.2 |
    | Chinese prose, 256 tokens | - | 24.8 | 30.0 |
    | 5,280-token prompt, 256 tokens, `--ctx 8192` | 8.1 (this work's build before the attention kernel) | 18.5 | 32.9 |
    | prose at `--max-mem 20`, 256 tokens | - | - | 16.6 |

    The one-arm rows are the lossless gate's. Streaming experts from the disk, drafting gains nothing on the default prompt: a wrong draft's experts are read too. Reading the 5,280-token prompt went from 88 s to 34 s.
  - **What limits it.** Three drafts a step at 47 to 71% acceptance. A step, its three drafts included, costs about 1.6 plain ones. A second card was not measured: the dock left the bus on 2026-12-21. On paper its 3.5 GB/s link suits the draft layer or the output head, not the experts.
  - **Compared with others on this chip** (their figures, not reproduced here): AMD reports 63.8 tok/s without drafting and 95.9 with it for this model; llama.cpp users about 37 to 57, mostly on 4-bit weights. This engine runs the first-party FP8 weights and activation rule. (CORRECTED 2026-12-25: AMD's figures are for 4-bit weights too. Its model card, `amd/Qwen4-35B-A3B-fp16-ve-fp16-int4-rtn-gs32`, gives INT4 in groups of 32 for the experts, the dense layers and the head, with FP16 activations.)
  - **Why AMD is faster (2026-12-25).** A plain token reads 5.64 GB of weights here: 1.01 GB of FP8 experts and 4.63 GB of BF16 dense weights, 1.02 GB of that the output head. AMD's file averages 0.57 bytes a parameter, so the same token reads about 1.89 GB. At 63.8 tok/s that is 120 GB/s; this engine moves 143 GB/s at 25.4. At 63.8 tok/s these weights would need 360 GB/s, and the memory's nominal peak is 256. On AMD's own prompt (67 tokens in its chat form, 256 generated, three arms each, release `5ab11b49`, witnesses empty) this engine gives 24.2 tok/s plain and 46.1 with `--mtp`, equal ids; AMD's cards give 65.7 and 94.9, and say that their drafted text can differ from the plain one.
  - **What is left here.** A traced plain token (the tracer adds about 6 ms) has 36.1 ms of weight kernels, 4.0 ms of small kernels and 5.3 ms of gaps. The weight kernels average 156 GB/s; the head alone reaches 196. All of them at 196 would save about 7 ms.
  - **Sharing experts between the rows of a drafting step: no gain (2026-12-25).** On AMD's prompt, 128 tokens, a four-row step picks 20.2 distinct experts of 32 a layer (1,742 layer calls). The two expert launches of a layer take 407 us on average, 327 us at 8 to 11 distinct and 537 at 32: the cache already serves most repeats, because neighbouring waves take the same output row. Even 20.2 experts at the one-row rate would save only about 54 us a layer, 2 ms of a 69 ms traced step. Placing equal experts side by side in the table left the mean at 410 us, one arm each, same text; it was not kept.
  - Gates: bit-identity 66 of 66 and the barrier census; the flocked device battery, every crate but the command line's, whose suites ran deviceless (1,053 passed); `tests/qwen4-moe-mtp-lossless.sh`, ten `--mtp` arms on five prompts; member smoke 21 cells, sibling smoke, V4.1 smoke; member parity 48 cells, sibling parity 24; four requests on one `serve --mtp` process equal to plain serving; determinism at 100 and 20 GiB. All GREEN, witnesses empty. The sibling decodes at 7.66 tok/s at `--max-mem 100` (mean of ten arms over both builds below, 6.86 to 7.92; 6.25 before), same ids. Red proofs: `gate-red-proofs.md` §43-nonies.
  - The engine modules were then factored (`qwen/ple.rs` is new; no kernel and no launch argument changed) and checked again as release `5ab11b49`: 25.2 and 25.4 tok/s plain, 33.6 and 34.1 with `--mtp`, 14.1 plain at 20 GiB, the same ids; the lossless gate, both smokes, the device battery, determinism and both parity gates GREEN again, witnesses empty. On the sibling, three interleaved arms of each build gave 7.49, 7.92, 7.48 before and 6.86, 7.92, 7.72 after: the spread is wider than any difference. Bit-identity was 66 of 66 again; the V4.1 smoke was not run again.
- **2026-12-26, Round 28 — the experts move to the shared pool.** `qwen/pool.rs` pinned whole layers once and copied every miss from a memory map, one after another. Both members now stream through `RoutedPool`: eviction (2Q), direct parallel reads, and a start-up fill of as many experts as fit. The step's schedule is GLM-5.3-Flash's, factored into `moe_table/stream.rs`: resident picks run at once, the missing ones as they land.
  - **Speed**, release, 64 tokens, default prompt, `--ctx 4096`, old and new build in turn, three arms each, every witness empty, ids identical in every pair:

    | arm | old | new | misses, old and new |
    |---|---|---|---|
    | `--max-mem 100` | 24.74 | 25.55 | 0, 0 |
    | the same with `--mtp` | 33.05 | 32.91 | 0, 0 |
    | `--max-mem 20` | 13.74 | 20.68 | 11,518, 1,750 |
    | the same with `--mtp` | 13.47 | 26.13 | 13,744, 2,291 |

    A drafting step now counts an expert that several rows pick once, so its hit counts are not comparable with the old ones.
  - **Two defects, both fixed in the shared code.** A review found that a missing expert could read its row before the row was quantised. The lossless gate then hung at 20 GiB. Both are in `gate-red-proofs.md` §44, with the plants.
  - Gates: teacher-forced NLL byte-equal to the old build for both members and V4.1; `qwen_prefill`; both smokes; `tests/qwen4-moe-mtp-lossless.sh`; determinism; the deviceless battery (1,149 passed). GLM-5.3-Flash, which shares the schedule: `glm53_moe`, `glm53_snapshot`, its smoke and its lossless gate. All GREEN, witnesses empty. Parity was not run again, since no scored value moved.
- **2026-12-26, Round 29 — reads one layer ahead.** While a layer runs, the next layer's router scores its input and the likely missing experts start loading; how and why is in [qwen-flash-next-port.md](qwen-flash-next-port.md). With every expert resident nothing is guessed.
  - **Speed**, the same set-up, three arms each, every witness empty, ids identical:

    | arm | off, tok/s | on, tok/s | mean |
    |---|---|---|---|
    | `--max-mem 20` | 20.21, 20.25, 20.12 | 21.52, 22.03, 21.93 | +8% |
    | the same with `--mtp` | 26.13, 26.65, 25.79 | 27.54, 27.31, 26.76 | +4% |
    | `--max-mem 100`, nothing guessed | 24.26, 25.56, 24.76 | 25.35, 25.56, 24.75 | +1%, inside the spread |
    | the same with `--mtp` | 32.15, 32.17, 32.76 | 33.24, 32.44, 32.60 | +1%, inside the spread |

    The 100 GiB arms ran while the load average fell from 46 to 13, so they show only that no slowdown is visible. `--mtp` at 20 GiB, run again
    with the committed source while another job loaded the machine: off 25.87, 25.80, 25.83, 26.05; on 25.78, 26.65, 26.76, 26.75
    (+2%). One earlier arm of the committed source gave 18.23; it did not come back in these four, and its cause was not found.

  - Gates: teacher-forced NLL byte-equal to the old build for both members and V4.1; `qwen_prefill`, `qwen_expert_chain`, `qwen_qsa`, `qwen_qsa_tile` and `h2d_ordering`; both smokes; `tests/qwen4-moe-mtp-lossless.sh`; determinism; the deviceless battery (1,150 passed). GLM-5.3-Flash, which shares the schedule: `glm53_moe`, `glm53_snapshot`, its smoke and its lossless gate. All GREEN, witnesses empty. Parity was not run again, since no scored value moved.
