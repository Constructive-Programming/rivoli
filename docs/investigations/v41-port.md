---
status: live
scope: v4
verdict: BUILT AND DECODING ON HOT NVME (updated 2026-12-07; original census 2026-12-05). DeepSeek-V4.1-Flash-1017 is a NEW architecture, not a V4-0731 revision: 40 text layers plus 3 DSpark draft layers, 384 routed FP4 experts top-6, two Engram n-gram tables of 188.8 GiB that stream from NVMe at 12,672 B/token, shared-KV MQA whose compressed KV and index keys come from only 4 and 8 source layers, a two-level candidate-block indexer, FP8 weights at [32,32] blocks against V4-0731's [128,128], and NO hash-routed tid2eid layers. Converter (`convert_v41`), `[32,32]` FP8 kernel tiles, Engram oracle (12/12 + defect matrix), and `V41Engine` decode/serve arm landed in PRs #13-#18; full 468 GiB artifact converted and promoted to `/var/db/rivoli/v41-f4-full`, decoding coherent English at witnessed 4.40 tok/s (`--max-mem 100 --ctx 2048 --no-secondary-gpu --bench 64`, 227.20 ms/tok, clean KFD witness). Open: device-side HC `pre_mix` blend (currently host round-trip), compressed Engram vocab map (S5), secondary-GPU expert dispatch, and first-party parity/PPL gates. CORRECTED 2026-12-19: the converters and the `.f4` artifact are gone; V4.1 reads its 1214 snapshot in place (standard-formats.md). MEASURED 2026-12-24 on 1214, greedy, `--max-mem 100`: 7.45 tok/s on prose and 7.82 on code.
---

# DeepSeek-V4.1-Flash-1017: census and port plan

**LIVE, updated 2026-12-07 (originally 2026-12-05, deviceless census).**

> **CORRECTED 2026-12-19.** V4.1 no longer goes through a converter: the engine reads the
> upstream 1214 snapshot in place (`docs/investigations/standard-formats.md`), and DSpark drafts
> from that snapshot's own `mtp.*` layers. `convert_v4`, `convert_v41`, `convert_v41_dspark`,
> `crates/artifact/src/v4_config.rs` and the V4-0731 engine arm (`v4/attn.rs`, `v4/blocksel.rs`,
> `v4/moe.rs`, `v4/pin.rs`) are deleted; `crates/engine/src/v4/` survives as the shared helpers
> V4.1 instantiates. Where this document names those files, or the `v41-f4-full` artifact, as
> existing, it describes the tree before 2026-12-19.
**2026-12-07 update (PRs #13–#18 merged to `main`):** `Arch::V41`, `V41Config`, `engram.rs`,
`v41_schedule.rs`, `[32,32]` FP8 kernel tiles, `engram_oracle.rs`, `convert_v41`, `V41Engine`
(`crates/engine/src/v41/` + shared `moe_shared.rs`), CLI/serve wiring, and `tests/smoke-v41.sh`
are all landed. The full 48-shard checkpoint converted to `/var/db/rivoli/v41-f4-full` (47 files,
468 GiB on local NVMe: 9.37 GiB resident, 268.95 GiB routed FP4, 188.8 GiB Engram). Witnessed
hot-NVMe release decode (`--max-mem 100 --ctx 2048 --no-secondary-gpu --bench 64`, flocked, clean
KFD witness, `card0` GTT 18.7 MB, `card1` VRAM 11.7 MB): **4.40 tok/s** (227.20 ms/tok = attend
50.33 + ffn 158.85 + fetch-wait 0.00 + head 6.43 + other 11.58 ms; 12,148 hits / 2,972 misses;
1.5 s prefill; coherent English output). Open items: move the shift-by-one HC `pre_mix` blend
onto device (currently a per-sublayer host round-trip costing ~30–40 ms/tok), wire the compressed
Engram vocab map (S5), add secondary-GPU expert dispatch for V4.1, and run first-party parity/PPL
gates.

The census below is preserved verbatim from 2026-12-05 (read from four kinds of evidence, each
named where it is used):

- the HuggingFace repo at revision `08c8657f02291e11b6f6b63e0e16014f8e748518`
  (`/swarm/storage/ai/rivoli/deepseek-v4.1-flash-1017`, a PARTIAL 26 GB copy: 4 of 48 shards);
- the vendored first-party files under `docs/measurement/v41-reference/`
  (`config.json`, `tokenizer_config.json`, `chat_template.jinja`);
- the vendor's own runtime under the repo's `inference/`
  (`model.py`, `engram.py`, `kernel.py`, `convert.py`), copied to
  `/var/cache/rivoli/scratch/v41-ref/`;
- `model.safetensors.index.json` (7,470,294 B, 96,085 tensors, 48 shards), read whole.

A derived number is labelled DERIVED. The tensor counts and the `total_size` are exact from
the index; the per-category byte totals are derived from config shapes and are checked
against the only shard headers available (shards 1, 2, 5 and 6). The three source files the
index cannot describe — the Engram `q_weight`/`k_weight`, and the MTP Markov/confidence
tensors — are called out where their dtype matters.

---

## 1. Identity and pins

| file | bytes | blob id | in tree? |
|---|---:|---|---|
| `config.json` | 3,311 | `09917a9139b22d5bf8be52132787f435147b1020` | yes, vendored |
| `tokenizer_config.json` | 801 | `f3dad388a2bbfd6a8605bd02754acd86d9ca5112` | yes, vendored |
| `chat_template.jinja` | 16,722 | `35b5c61155f2ffbf911d0c836b3e92e7b32362cb` | yes, vendored; `cmp`-identical to the repo copy (2026-12-05) |
| `tokenizer.json` | 6,367,257 | `6a15814dd25c934028034531da744c689f87ff21` | **NO — not downloaded, not vendored** |
| `model.safetensors.index.json` | 7,470,294 | `54c85064dd92c8550471302e9ae59bedbbf96ca4` | scratch only |

The checkpoint's root declares `architectures: ["DeepseekV41ForCausalLM"]` and
`model_type: "deepseek_v41"`; its nested text block is `deepseek_v41_text` and its vision
block `deepseek_v41_vision`. The recogniser must read the ROOT only, on the K3/Glimmer/Qwen
precedent: the nested spellings name a half of the checkpoint, and admitting one would let a
hand-trimmed text dict resolve as the whole model.

**The tokenizer type is `PreTrainedTokenizerFast`, `legacy: true`, vocab 129,280, and its
merges live in `tokenizer.json`.** That file is the port's first blocker and it is not in the
tree: the local repo copy is a partial download (26 GB of 475 GiB), and `tokenizer.json` is
not among the four shards present. Per the port checklist it is established BEFORE any
weights move, because the Engram hash map is a pure function of it (see §3.2). The vendored
`tokenizer_config.json` alone cannot reproduce it.

`generation_config.json` does not exist in this repo (the V4-0731 converter's aux list
expects one; V4.1's converter must not). `inference/config.json` (1,982 B) is the vendor
runtime's `ModelArgs` spelling — the same values under different key names (`n_layers`,
`dim`, `n_activated_experts`, `kv_source_layers`, `engram_pad_id`) and it is the authority
for the four MTP expert counts the HF config only partly carries.

---

## 2. Exact tensor census

`metadata.total_size` is **510,286,023,000 B (475.24 GiB)** over **96,085 tensors in 48
shards**. The five categories below sum to that total exactly; the byte column is derived
from config shapes and cross-checked against shard headers where they exist.

| category | tensors | bytes | GiB | shards |
|---|---:|---:|---:|---|
| text trunk, layers 0–39, incl. routed experts | 93,406 | 295,661,870,528 | 275.36 | 3–42 |
| — of which routed FP4 experts | 92,160 | 288,777,830,400 | 268.95 | 3–42 |
| — of which non-expert layer tensors | 1,243 | 6,884,040,128 | 6.41 | 3–42 |
| model-level `embed`/`head`/`norm` | 3 | 2,647,664,640 | 2.47 | 2, 43 |
| Engram tables + projections | 12 | 202,915,636,240 | 188.98 | 47, 48 |
| MTP / DSpark layers 40–42 | 2,401 | 8,090,345,352 | 7.53 | 44–46 |
| vision tower + aligner + image embeddings (EXCLUDED) | 266 | 970,506,240 | 0.90 | 1–2 |
| **total** | **96,085** | **510,286,023,000** | **475.24** | 48 |

The non-expert trunk count is 1,246 (1,243 layer tensors + 3 model-level). The row above
splits it because the 92,160 expert tensors are a different storage path.

### 2.1 Text trunk, non-expert (1,246)

Per layer (0–39), 30 tensors:

| group | tensors |
|---|---|
| attention | `attn_sink` F32[64]; `q_norm` BF16[1280]; `kv_norm` BF16[512]; `wkv` weight F8_E4M3[512,5120] + scale F8_E8M0[16,160]; `wq_a` [1280,5120] + [40,160]; `wq_b` [32768,1280] + [1024,40]; `wo_a` [8192,4096] + [256,128]; `wo_b` [5120,8192] + [160,256] |
| norms | `attn_norm` BF16[5120]; `ffn_norm` BF16[5120] |
| router | `ffn.gate.weight` BF16[384,5120]; `ffn.gate.bias` F32[384]; `ffn.gate.bias_vl` F32[384] |
| shared expert (fp8, resident) | `w1` [2304,5120]+[72,160]; `w2` [5120,2304]+[160,72]; `w3` [2304,5120]+[72,160] |
| hyper-connections | `hc_attn_{base,fn,scale}` + `hc_ffn_{base,fn,scale}`: F32[24], F32[24,20480], F32[3] each |

Plus, on the four KV sources (2, 8, 14, 20), a `Compressor`: `norm.weight` BF16[512] and
`wkv.weight` BF16[512,5120] on all four, and `wgate.weight` BF16[512,5120] on the three with
ratio > 1 (2, 8, 14 — layer 20 has ratio 1 and therefore no gate). That is 11 tensors.

Plus, on the eight index sources (2, 8, 14, 20, 24, 28, 32, 36), an `Indexer`:
`wq_b.weight` F8_E4M3[4096,1280] + scale [128,40] and `weights_proj.weight` BF16[32,5120] on
all eight; `wk.weight` BF16[128,512] and `k_norm.weight` BF16[128] only on the four that are
ALSO KV sources (`owns_k`). That is 32 tensors.

`3 + 40×30 + 11 + 32 = 1,246`. **There is no `tid2eid`/`tie2eid` tensor anywhere in the
index**, and no `ape`: V4-0731's hash-routed first three layers and its overlapping
compressor's `ape` are both gone. The `bias_vl` tensor exists on every layer because the
checkpoint has a vision tower, even though v1 is text-only; it is a real F32[384] per layer
and must be counted, copied or excluded by name, never dropped by a family prefix.

### 2.2 Routed FP4 experts (92,160)

`40 layers × 384 experts × 6 tensors`. Each expert is:

| tensor | shape | dtype |
|---|---|---|
| `w1.weight` / `w3.weight` | [2304, 2560] | I8 (e2m1 nibble pairs, 2 per byte along K) |
| `w1.scale` / `w3.scale` | [2304, 160] | F8_E8M0 (one per 32 along K) |
| `w2.weight` | [5120, 1152] | I8 |
| `w2.scale` | [5120, 72] | F8_E8M0 |

Per expert 18,800,640 B; per layer 7,219,445,760 B; all 40 layers 288,777,830,400 B. This is
the same `.f4` ABI V4-0731 already holds (nibble pairs + e8m0 per-32 scales), so the existing
`RoutedRepack`/`F4Expert` path is reusable with new dimensions — 384 experts, `expert_in`
5120, `moe_inter` 2304.

### 2.3 Engram (12 tensors, shards 47 and 48 only)

Two layers, `engram_layer_ids: [1, 14]`, six tensors each. Shard 47 holds layer 1; shard 48
holds layer 14; **no other shard contains an Engram tensor**.

| tensor | shape | dtype | notes |
|---|---|---|---|
| `embed.weight` | [rows, 256] | F8_E4M3 | rows = 384,006,168 (layer 1), 384,016,682 (layer 14) |
| `embed.scale` | [rows, 8] | F8_E8M0 | one scale per 32-wide block |
| `q_weight` | [4, 5120] | not in index | gate query weight; only its product with `k_weight` is used |
| `k_weight` | [4, 5120] | not in index | gate key weight |
| `wkv.weight` | [25,600, 6,144] | F8_E4M3 | `n_hash_cols·head_dim = 24·256` in, `dim·(hc_mult+1) = 25,600` out |
| `wkv.scale` | [800, 192] | F8_E8M0 | block 32 on both axes |

Byte total **202,915,636,240 B (188.98 GiB)**: the two `embed` tensors are 98,305,579,008 +
98,308,270,592 B, their scales 3,072,049,344 + 3,072,133,456 B, `wkv` 157,286,400 B and its
scale 153,600 B, and `q_weight`/`k_weight` 81,920 B each under the F32 reading (the reference
declares them without a dtype under a float default). The `embed`+`scale`+`wkv` part
(202,915,472,400 B) is exact from config shapes; only the 163,840 B of `q_weight`/`k_weight`
depends on that dtype assumption, and the table's total is closed against `total_size`
regardless because the MTP row is the subtraction remainder.

**The rows are not padded at single rank, and that is a structural check.** Each layer's row
count equals the exact sum of its 24 bucket primes (§3.2): layer 1's three n-gram-size sums
are 128,000,880 + 128,002,054 + 128,003,234 = 384,006,168; layer 14's are 128,004,290 +
128,005,694 + 128,006,698 = 384,016,682. The two layers draw from one never-reused prime
sequence, so the layer-14 buckets continue where layer 1's stopped.

### 2.4 MTP / DSpark, layers 40–42 (2,401)

Shards 44 (mtp.0, 801 tensors), 45 (mtp.1, 798) and 46 (mtp.2, 802). Each layer has **768
routed-expert tensors = 128 experts × 6** (`dspark_n_routed_experts: 128`,
`dspark_num_experts_per_tok: 3`), plus 33 / 30 / 34 non-expert tensors: the same attention
(ratio 0, no compressor, no indexer), a gate `[128,5120]` + two F32[128] biases, the shared
expert at 2304, hyper-connections, and the two norms. Stage 0 (layer 40) adds `main_proj`
F8_E4M3[5120,15360] + scale [160,480] and `main_norm`; stage 2 (layer 42) adds `norm`,
`markov_head.embed.weight` [129280,256], `markov_head.head.weight` [129280,256] and
`confidence_head.proj.weight` [1,5376]. The 8,090,345,352 B row is the exact remainder after
the other four categories; the index carries no dtypes and shards 44–46 are not downloaded,
so the Markov head's and `q_weight`/`k_weight`'s dtypes are the only open byte-level
questions in this census.

### 2.5 Vision (266, EXCLUDED from v1)

259 `vision.*` tensors = 32 blocks × 8 (two F32 norms, `wqkv` weight+bias, `wo` weight+bias,
`w1` [5632,1024], `w2` [1024,2816]) + `patch_embed.proj` weight+bias + `vision.norm.weight`;
plus the top-level `aligner.w1/w2` (weight+bias, BF16, `w1` [5120,9216], `w2` [5120,5120])
and `image_start`/`image_end`/`image_newline` BF16[5120]. Exact bytes from shard-1 headers:
970,506,240 B. v1 excludes all 266 by name. The Engram code still needs its `token_mask`
hook because an image span is DEAD in the n-gram cache; the hook is written even while the
vision path is absent.

---

## 3. Architectural diff against V4-0731

The existing arm is `crates/artifact/src/v4_config.rs` (`V4Config`), the converter
`crates/cli/src/bin/convert_v4.rs`, and `crates/engine/src/v4/{geometry,attn,select,blocksel,kvcompress,moe,forward,pin,rope,decode,engine}.rs`.
V4.1 is **not** a revision of that checkpoint: it is a different layer count, a different
width set, a different attention-selection state machine, a different FP8 block, and it
deletes the one mechanism (`tid2eid`) V4-0731's router is built around while adding one
(Engram) with no counterpart. The crate's own rule — one config type per architecture,
duplication is the point — decides the shape: a new `V41Config`, not optional fields on
`V4Config`.

### 3.0 The constant diff

| field | V4-0731 | V4.1 | consequence |
|---|---:|---:|---|
| `num_hidden_layers` | 43 | 40 | every per-layer table, pin and trace shortens |
| `hidden_size` | 4096 | 5120 | expert entry width, `hc_*_fn` second dim 16384 → 20480 |
| `moe_intermediate_size` | 2048 | 2304 | FP4 group counts 64 → 72 |
| `n_routed_experts` | 256 | 384 | pool units 11,008 → 15,360 |
| `num_experts_per_tok` | 6 | 6 | same |
| `q_lora_rank` | 1024 | 1280 | `wq_a`/`wq_b`/`q_norm` shapes |
| `o_lora_rank` | 1024 | 1024 | same |
| `o_groups` / `num_attention_heads` / `head_dim` / `qk_rope_head_dim` | 8 / 64 / 512 / 64 | same | attention block reusable |
| `index_n_heads` | 64 | 32 | indexer `wq_b` [8192,1280] → [4096,1280] |
| `index_head_dim` / `index_topk` | 128 / 512 | same | same |
| `rms_norm_eps` | **1e-06** | **1e-20** | every norm, the Engram gate and `hc_mixes` |
| `compress_ratios` | 0,0 then 4/128 alternating to 42, tail 0,0,0 | 0,0; 2×18 (2–19); 1×20 (20–39); tail 0,0,0 | pooling changes at layer 20 |
| `kv_source_layer_ids` | absent (each ratio-4 layer owns its KV) | [2,8,14,20] | 4 producers, 36 consumers |
| `index_source_layer_ids` | absent (each ratio-4 layer owns its indexer) | [2,8,14,20,24,28,32,36] | 8 producers, shared keys |
| `candidate_*` | absent | source 20, 2048 blocks × 8 | a new level-1 selection |
| `engram_*` | absent | layers 1, 14; 188.98 GiB | a new streamed tier |
| `num_hash_layers` / `tid2eid` | 3 / present | **absent / zero tensors** | delete the hash-router branch |
| `quantization_config.weight_block_size` | [128,128] | **[32,32]** | fp8 kernels and strides |
| `num_nextn_predict_layers` | 1 | 3 | 3 DSpark layers, not 1 |
| `vision` | absent | 32-layer ViT + aligner | excluded from v1 |
| `compress_rope_theta` / `rope_theta` / YaRN | 160000 / 10000 / 16 | same | same table, new layer assignment |
| `swiglu_limit` / `routed_scaling_factor` / `scoring_func` | 10.0 / 1.5 / sqrtsoftplus | same | same MoE arithmetic |
| `hc_mult` / `hc_sinkhorn_iters` / `hc_eps` | 4 / 20 / 1e-6 | same | same hyper-connections |

### 3.1 What survives from V4-0731, and what must not be copied

**Survives, with new constants:** the hyper-connection sandwich (`hc_pre`/`hc_post`/Sinkhorn
over 4 copies); shared-K=V MQA with a single 512-wide KV entry, low-rank Q, grouped low-rank
output, and `attn_sink`; the sliding-window ring (128) and its index builder; the FP4 expert
ABI; the shared-expert fp8 path; `sqrtsoftplus` + `noaux_tc` + renormalize + 1.5; the
converter's routed repack; the pin's expert pool; the two coordinate systems in `select.rs`.

**Must not be copied:** `V4Config`'s required-field set (it has `n_hash_layers`, no
`kv_source_layer_ids`, no Engram, and a [128,128] quantisation check); the `tid2eid` router
branch; `FP8_BLOCK = 128` anywhere on the resident or KV path; `KV_QUANT_BLOCK = 64`; the
per-layer compressor/indexer ownership assumption in `attn.rs`; the V4-0731 `rms_norm_eps`
default of 1e-6; the 43-layer / 46-ratio tables.

### 3.2 Engram: exact hash lookup, storage, and the streaming design

Engram is applied at the START of the block for layers 1 and 14, before attention:
`h = layer.engram(h, hashes[:, :, layer_hash_index, :], engram_mask)`. It writes into every
one of the 4 hyper-connection copies (`h` is `[B,L,4,5120]`), gated by how well the current
stream matches the fetched key.

**Token compression map.** `build_compressed_token_map` walks all 129,280 ids. For each id it
decodes with the raw backend (`skip_special_tokens=False`); if the text contains U+FFFD (a
partial UTF-8 byte token) it keys by the raw token string, otherwise it normalizes with
`NFKC → NFD → StripAccents → Lowercase → collapse [ \t\r\n]+ to one space → sentinel for the
single-space token → Strip → restore space`, and keys by the result (falling back to the raw
text when the normalization is empty). Equal keys collapse to one compressed id. The result
is a 129,280-entry `lookup` plus a compressed vocab size that MUST equal
`engram_compressed_vocab_size = 99,092`; the reference asserts it, because every hash
multiplier is derived from that size and a mismatch silently rehashes the whole table. The
pad id is `token_map[2]` (raw pad 2).

**N-gram ids.** For each position, `max_ngram_size = 4` look-backs are gathered (the token
itself and the 3 before it), stopping at the sequence start and at `DEAD = -1` (an image
span); blocked slots take the compressed pad id. With `n_heads = 8` and n-gram sizes 2..4,
each position produces `(4-1)·8 = 24` hash columns per layer, 48 across both layers.

**Hash arithmetic.** One multiplier per (layer, look-back), from
`np.random.default_rng(10007·layer_id).integers(0, 288,230,376,151, size=4, dtype=int64)`,
then `2v+1` (odd, and bounded so `token_id · multiplier` cannot overflow int64). Exact values:

| layer | multipliers (look-back 1..4) |
|---|---|
| 1 | 474,601,728,837 · 29,974,562,615 · 222,707,240,591 · 458,222,077,713 |
| 14 | 419,387,138,109 · 319,019,304,219 · 191,503,633,563 · 511,681,524,431 |

The rolling hash XORs the multiplied ids one look-back at a time, so the value after step i is
the hash of the (i+1)-gram; each is reduced modulo its own prime-sized bucket range and then
offset by the per-(layer, n-gram-size) cumulative bucket start.

**Bucket primes.** Per layer, 3 n-gram sizes × 8 heads are drawn in order, each the next
prime above `engram_vocab_size - 1 = 15,999,999` that has not been handed out to any earlier
(layer, size, head); the two layers share one `seen` set. Exact:

| layer | n-gram 2 | n-gram 3 | n-gram 4 |
|---|---|---|---|
| 1 | 16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183 | 16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321 | 16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463 |
| 14 | 16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627 | 16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769 | 16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889 |

Their sums are exactly the two row counts (§2.3), so at single rank the table is 24 disjoint
prime-sized ranges and nothing else. The offsets are the cumulative sums of the 8 head sizes
within each n-gram size, reset per layer.

**Row fetch and dequant.** A hash id is a row index in the layer's table. The reference reads
24 rows per token per layer: 24 × (256 fp8 bytes + 8 e8m0 scale bytes) = 24 × 264 = **6,336 B
per layer, 12,672 B per token for both layers**. The embedding dequantizes each row in fp32
as 8 blocks of 32 (`value_block × scale_block`), then narrows to bf16. `wkv`
([25600,6144] fp8 + [800,192] e8m0) turns the 24×256 concatenated rows into a key of
`hc_mult·dim = 20,480` and a value of `dim = 5,120` per token.

**Gate.** `key` is reshaped `[hc, dim]`; `weight = q_weight · k_weight` (elementwise, F32,
[4,5120]); with `eps = rms_norm_eps = 1e-20`,
`rstd = rsqrt(mean(h²)+eps) · rsqrt(mean(key²)+eps)`,
`dot = Σ(h·weight·key) · rstd · dim^-0.5`, and
`gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))`. The output is
`h + gate[..., None] · value` over the hc axis. `token_mask` false (an image span) zeroes the
gate so those positions pass through untouched.

**How rivoli must stream ~189 GiB.** These two tables are 39.7% of the checkpoint and about
twice the 100 GiB residency budget the baseline records; they cannot be pinned, cached, or
repacked into `.f4` per-layer blocks. The design is a row-addressed side file per layer:

- **Layout.** Two arrays per layer at fixed stride: fp8 weights `[rows, 256]` (264-byte rows
  once the 8 scale bytes are interleaved, or two parallel arrays), so a hash id maps to an
  offset by multiplication. Row 0 is the first byte; there is no per-row header.
- **Access.** 48 row reads per token (24 per layer), 12,672 B logical. At 4 KiB page
  granularity a scattered row touches 1–2 pages, so the worst case is ~384 KiB/token; still
  small against the routed experts' stream (six 18.8 MB experts per layer, before pinning).
  Prefill with a 4,096-token prompt is 196,608 rows (~52 MB) — a batched gather, not a
  per-token loop.
- **No cache.** The ids are uniform over ~16M-row buckets, so LRU/2Q/ARC have no working set
  to exploit; the same argument V4-0731's `--cache-policy` fallback makes. What is pinned is
  the 157.7 MB of `wkv`/`q_weight`/`k_weight` and the 517 KB token map.
- **No demand paging.** A first-touch major fault on a 101 GB mapping is far costlier than a
  queued read, and 48 of them per token would dominate the step. Use the repo's existing
  asynchronous read path (`crates/engine/src/fetch/`, the expert streamer's ring) with a
  small prefetch depth, not `mmap` faults. The
  engram sits at layers 1 and 14, so the prefetch distance is 13 layers for the second table
  and one layer for the first — the easiest overlap in the whole model.
- **Prefill batching.** Gather the whole prompt's ids for layer 1 before layer 1 runs, and
  for layer 14 before layer 14 runs; the two tables are independent files.

### 3.3 Shared KV, shared indexer, and the candidate blocks

V4-0731 has one compressor and one indexer per ratio-4 layer and no sharing. V4.1 replaces
that with four shared slots written in layer order:

| slot | producer | consumers |
|---|---|---|
| `compress_kv` | the 4 `kv_source_layer_ids` (2, 8, 14, 20) | every layer with ratio > 0 (all 38 of layers 2–39) |
| `index_k` | the 4 KV sources that are also index sources (`owns_k`) | the 4 index sources 24, 28, 32, 36 |
| `topk_idxs` | the 8 `index_source_layer_ids` | every ratio > 0 layer between sources |
| `candidates` | layer 20 only | index sources above 20 (24, 28, 32, 36) |

**Ratios.** `compress_ratios` is 0 at layers 0–1, **2 at 2–19**, **1 at 20–39**, 0 at the
three MTP layers. So the shared compressed cache changes granularity at layer 20: layers 2–19
pool two tokens per latent, layers 20–39 are a plain per-token projection. A consumer's ratio
equals its source's in every group (2 with 2, 1 with 1), so `compress_len = end_pos/ratio`
stays consistent.

**Compressor.** Ratio 1: `norm(wkv(x))`, bf16, no gate. Ratio > 1: fp32 `wkv` + `wgate`,
softmax over each group, `norm`; prefill pools whole groups and holds the remainder in
`kv_state`/`score_state`, decode fills one slot and emits every `ratio` steps. The latent is
pre-RoPE on purpose (the indexer needs the unrotated form); attention rotates the last 64 dims
at the group's first-token position (`j·ratio`) and quantizes the result to fp4 with **block
16 and E4M3 scales** into the shared cache. The indexer's own keys use **block 32 and E8M0
scales**. These are two different fp4 finishings in one layer and must not be conflated.

**Indexer.** `q = wq_b(qr)` [4096,1280] fp8, RoPE on the last 64 dims, fp4 block 32 e8m0;
keys `wk(latent)` [128,512] bf16 + `k_norm`, rotated, fp4 block 32 e8m0, cached at
`start_pos/ratio`; `weights_proj` [32,5120] bf16 scaled by `softmax_scale · n_heads^-0.5`;
`score = Σ_heads relu(q·k) · weight`; then `topk(min(512, end_pos/ratio))`, sorted back into
position order, unreachable rows -1, valid rows shifted by the window offset.

**Candidate blocks.** Layer 20 is the only level-1 producer. `select_candidate_blocks` scores
each 8-position block by its best position, pins the query's newest (partly filled) block to
+inf so recency cannot be outscored, keeps the top 2,048 blocks, and returns a bool mask over
positions. Index sources above 20 mask their level-2 scores with it before their own top-k.
The mask is per query row and is published in `shared_attn.candidates`.

**The state-machine traps**, each silent-wrong:

- A consumer must read `compress_kv` AFTER its producer wrote it. Layers run in order, and the
  four producers are 2, 8, 14, 20, so a reordered loop reads an empty or stale cache.
- Layers 24, 28, 32, 36 are index sources but NOT KV sources: they must not allocate or write
  a compressed-KV cache, and their indexer must read layer 20's `k_cache` (ratio 1, one entry
  per token). Their `Indexer` has no `wk`/`k_norm` tensors, and a port that gives them one
  reads missing weights.
- The candidate mask exists only from layer 20 onward. A layer ≤ 19 that consults it reads
  the previous forward's mask (or none); `uses_candidates` is `0 <= 20 < layer_id`.
- `topk_idxs` is published by index sources and reused by the layers between them; it is a
  QUERY-row selection, so a consumer layer reuses the source's selection by design, not its
  own scores.

### 3.4 FP8 at [32,32], and the four other quantisation finishes

`quantization_config` is `quant_method: fp8`, `activation_scheme: dynamic`,
`weight_block_size: [32,32]`, `scale_fmt: ue8m0`, `expert_dtype: fp4`. The reference's
`fp8_block_size = 32` is a module constant, not a config field, and every quantized `Linear`
quantizes its activation on the same 32-wide block. Scale grids confirm it: `wq_a`
[1280,5120] → [40,160]; `wq_b` [32768,1280] → [1024,40]; `wkv` → [16,160]; `wo_a`
[8192,4096] → [256,128]; `wo_b` → [160,256]; indexer `wq_b` → [128,40]. Shard 5's header
carries every one of these.

V4-0731 is `FP8_BLOCK = 128` in both `crates/artifact/src/quant/fp8.rs` and
`crates/engine/src/v4/geometry.rs`, and its checkpoint is [128,128]. Reusing either constant
on V4.1 reads four times too few scales and strides every weight row wrongly — a finite,
fluent, wrong result. The resident fp8 GEMV, the block GEMV, the activation quantiser and the
scale readers all take the block size as a parameter (or gain a block-32 launcher) rather
than a second hard-coded 128.

The other finishes, each distinct:

| path | format | block | scale |
|---|---|---:|---|
| resident `Linear` weights | F8_E4M3 | 32×32 | E8M0 |
| activations into those Linears | F8_E4M3 | 32 along K | E8M0 (power-of-two, `fast_round_scale`) |
| routed experts | FP4 e2m1 | 32 along K | E8M0 |
| window KV (whole post-RoPE 512-vector) | F8_E4M3 | 32 | E8M0 |
| compressed KV latent | FP4 e2m1 | **16** | **E4M3** |
| indexer q/k | FP4 e2m1 | 32 | E8M0 |
| attention output before `wo_a` | F8_E4M3 | 32 | E8M0 |

`wo_a` is the one resident weight the reference DEQUANTIZES to bf16 at convert time
(`convert.py` removes its scale and writes a bf16 tensor), then uses in a bf16 einsum after a
quantise/dequantise of the output. Rivoli can either keep fp8+e8m0 and match the reference's
bf16 arithmetic at the einsum, or dequantise at convert like the reference. This is a
quality-vs-resident-bytes decision with a paired-dNLL measurement attached, not a silent
choice: 2.1 GB of resident set at bf16 against 1.05 GB at fp8.

### 3.5 Hyper-connections, attention geometry, MoE, epsilon, RoPE

**Hyper-connections.** Unchanged from V4-0731: 4 copies, `mix_hc = (2+4)·4 = 24`, `hc_*_fn`
[24, 20480] F32, `hc_*_base` [24] F32, `hc_*_scale` [3] F32, Sinkhorn 20 iterations, `hc_eps`
1e-6, the "coefficients computed by one sublayer are consumed by the next" order, and the
head's `hc_pre` collapse before `norm` and the logits. The one arithmetic change is
`rms_norm_eps` inside `hc_mixes`: 1e-20 here against 1e-6 on V4-0731.

**Attention geometry.** This family is shared-K=V MQA, not MLA: there is no nope/rope split
and no latent absorb. One `wkv` [512,5120] entry is both K and V for all 64 heads; Q is
low-rank (`wq_a` 5120→1280, `q_norm`, `wq_b` 1280→32768); the output is grouped low-rank
(`wo_a` block-diagonal over 8 groups, [8192,4096]; `wo_b` [5120,8192]); `attn_sink` [64] F32
enters the softmax denominator only. The block is reusable; every width is new.

**MoE.** 384 routed experts top-6 (V4-0731: 256 top-6), `moe_intermediate_size` 2304 (2048),
one shared fp8 expert, `sqrtsoftplus`, `noaux_tc`, `norm_topk_prob: true` (renormalise with
the hard-coded 1e-20, not `norm_eps`), `routed_scaling_factor: 1.5`, `swiglu_limit: 10.0`
(up clamped both sides, gate only above). The gate carries both `bias` and `bias_vl`; a
text-only run uses `bias`. **`num_hash_layers` does not exist and the census has zero
`tid2eid` tensors**: the hash-router branch and `layer_routes_by_hash` have no V4.1 reader.

**Epsilon.** `rms_norm_eps = 1e-20` (V4-0731: 1e-6). It enters `q_norm`, `kv_norm`, both
block norms, the compressor norm, the indexer's `k_norm`, the Engram gate and `hc_mixes`. A
default of 1e-6 is a small, uniform, unattributable shift on every layer — the exact failure
`v4_config.rs` already argues about for `hc_eps`.

**RoPE / YaRN.** `rope_theta = 10000` and `compress_rope_theta = 160000`; `rope_scaling` is
YaRN with `factor 16`, `beta_fast 32`, `beta_slow 1`,
`original_max_position_embeddings 65536`. Ratio-0 layers (0, 1 and the three MTP layers) use
theta 10000 with YaRN OFF (`original_seq_len = 0`); every ratio > 0 layer uses 160000 with
YaRN ON. The rotation is adjacent-pair complex; Q, the window K, the compressed latent and
the indexer q/k are rotated, and the attention output is inverse-rotated. The reference's
`ModelArgs` defaults disagree with this checkpoint on `rope_factor` (40 vs 16) and
`compress_rope_theta` (40000 vs 160000), so the table must be built from the artifact config
and never from a default.

### 3.6 DSpark and vision: excluded, not forgotten

**DSpark** is 3 draft layers (40–42), block 5, noise token 128799, target layers 37/38/39,
128 routed experts top-3, Markov rank 256, and a confidence head. The reference implements
`forward_spec` but **nothing calls it** — its own header says the speculative-decoding loop is
out of scope. v1 excludes all 2,401 tensors by name and `--mtp` refuses with DSpark's own
wording (not the shared `MTP_DEFERRED`): the blocker is the draft loop, not a missing kernel
in the target model.

**Vision** is a 32-layer ViT + 2-layer aligner + 3 image embeddings, 266 tensors. v1 is
text-only and excludes them by name. The Engram `token_mask`/DEAD path is still written, and
`image_token_id = 129264` is still parsed, because a later vision port must not have to
retrofit the hash cache.

---

## 4. Phased port plan

Stage names follow the Qwen/Inkling precedent. **Ordering is the TDD rule: the thing that
scores the code exists before the code.** No stage is closed by memory; each names the file
or run that closes it.

### S0 — pins, before anything moves

Vendor `tokenizer.json` (6,367,257 B) and a canonical copy of `model.safetensors.index.json`
under `docs/measurement/v41-reference/`; keep the three files already vendored. The gate
recomputes FNV-1a over each file's bytes and compares, and a structural test checks the keys
it expects — the FNV is what catches an ADDED field, which a structural test cannot. Pin the
revision string in the same test.

**Closes when:** `crates/artifact/tests/v41_pins.rs` fails on a one-byte edit to any pinned
file, and passes on the shipped bytes. Red proof: edit one byte of the vendored config, show
the test red, restore.

### S1 — recognition and refusal

`Arch::DeepseekV41` joins `rivoli_core::legality` (ARCH_COUNT 7 → 8, `ALL`, `ordinal`,
`name`, `summary`); `rivoli_artifact::arch::from_manifest_str` accepts
`DeepseekV41ForCausalLM` / `deepseek_v41` at the ROOT only. The legality row refuses every
cell — the arm does not exist — with `--mtp` keeping its own DSpark wording after the arm
lands. `main`, `serve` and `bench` gain their dispatch arms; the existing
`the_arms_and_the_legality_table_agree_about_who_can_start` test must see V4.1 as armless.

**Closes when:** every `Arch × Flag` cell is decided by the exhaustive match, the refusal
fragments are asserted against the table's own strings, and a `deepseek_v41_text`-only config
is refused by name. Red proof: remove one `decide` arm and show the build stop.

### S2 — first-party anchors and a defect matrix, before kernels

Generate goldens on CPU from the vendor's own `model.py`/`engram.py` with fixed weights and a
fixed token sequence, and vendor them with self-describing pins. The operators that need
anchors: the compressed token map (all 129,280 ids and the 99,092 count), the 48 primes and
offsets, the two multiplier rows, the hash ids for a 16-token sequence at both layers, the
Engram gate and its output, the compressor pooling at ratio 2 and ratio 1, the indexer scores
and top-k, the candidate mask at layer 20, the Sinkhorn mixes, and the router's top-6.

Tolerances come from operator fp32 floors on **≥ 2 weight draws**, measured BEFORE the
kernels exist, and cite the measurement. The defect matrix plants, each shown red where it
should and green where it should not: wrong prime order, reused prime across layers, wrong
multiplier seed, off-by-one offsets, pad id 0 instead of `token_map[2]`, block 32 read as 128,
fp4 block 16 with E8M0 instead of E4M3, layer 24 given a `wk`, candidate mask transposed, and
the two RoPE thetas swapped.

**Closes when:** `docs/measurement/v41-reference/anchor.md` carries the tolerances and the
matrix, and the anchor test reads the vendored bytes deviceless. Red proof: each plant reddens
its own assertion and holds the others.

### S3 — kernels, scored by S2

- Parameterise the resident fp8 path on block 32 (`gemv_fp8_bf16`/`gemm` scale grid, activation
  quantiser, `ue8m0` scale read). A second hard-coded 128 is the defect this stage exists to
  prevent.
- Add a block-16 fp4 quantise/dequantise with E4M3 scales for the compressed KV; the block-32
  E8M0 variant already exists as the indexer's `act_quant_f4_rotated` shape.
- Engram gather + dequant: either a device kernel (row gather, 8-block dequant to bf16, into
  the `wkv` GEMV) or a host gather into a small staging buffer feeding the existing GEMV. The
  hash arithmetic itself is a pure function over token ids and tables and belongs in
  `rivoli-core` (deviceless, proptested against the anchor).
- The shared-KV/indexer/candidate wiring reuses `select.rs`'s two coordinate systems and adds
  the block level; `blocksel.rs`'s scored pipeline is the closest existing shape.

Every new launcher gets a `kernel_coverage.rs` row (oracle or live `DEFERRED`, both ends) and
a `bit_identity` row bound to its C twin. A row that examined nothing is VACUOUS and fails.

**Closes when:** the kernel census reads every new launcher, the bit-identity script scores
each against the tagged C reference, and the S2 anchors pass on device.

### S4 — artifact and converter

`crates/artifact/src/v41_config.rs` is a NEW type (not `V4Config` with optional fields): every
field required, the V4-0731 header's argument for one-type-per-architecture applies verbatim.
It descends into `text_config`, requires the root pair, asserts the nested `deepseek_v41_text`,
and validates: 40 layers, ratios 0/1/2 only, the 4/8 source lists, `engram_layer_ids == [1,14]`
with the two row counts, `engram_compressed_vocab_size == 99092`, `hc_mult 4`, `rms_norm_eps
1e-20`, `weight_block_size [32,32]`, `expert_dtype fp4`, and the two DSpark counts.

`crates/cli/src/bin/convert_v41.rs` asserts the **exact** tensor counts: 1,246 trunk, 92,160
routed, 12 Engram, 2,401 MTP, 266 vision. Exclusions are BY NAME — the 266 vision tensors and
the 2,401 MTP tensors are named, never absorbed by a `vision.`/`mtp.` prefix. The Engram tables
are written as row-addressed side files (weights and scales), not `.f4` blocks; `wkv`/`q_weight`/
`k_weight` join the resident set. The manifest records the source revision, the five counts,
the two row counts and the compressed-vocab size. The converter's aux list is
`tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` — there is no
`generation_config.json` to copy.

**Closes when:** a checkpoint with one extra tensor fails the count, a skipped tensor not in
the named exclusion set fails, and `--verify-only` byte-compares the Engram rows it wrote.
Red proof: add a fake tensor name to the index, show the converter refuse it by name.

### S5 — tokenizer and the Engram derived tables

Vendor `tokenizer.json`; generate the 129,280-entry compressed map, the 48 primes, the 24
offsets per layer and the two multiplier rows with the reference `engram.py`; vendor them as
first-party anchors. Reimplement the normalizer in Rust and score it against the anchor on
ALL 129,280 ids (a spot check is not a gate). Pin the map's FNV. Assert
`compressed_vocab_size == 99,092` in the converter and again at engine load.

**Closes when:** the Rust map equals the anchor on every id, and a one-id plant reddens it.

### S6 — prompt encoding

V4.1 SHIPS a `chat_template.jinja` (16,722 B), unlike V4-0731, so there is a source of truth.
Hand-port it into `crates/artifact/src/v41_encoding.rs` on the Glimmer/Qwen/Inkling pattern:
`thinking_mode`/`thinking`/`enable_thinking`, `drop_thinking`, `reasoning_effort`
(`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max` plus the 1..100 integer), tools with
dict arguments, image blocks, and the `raise_exception` cases. Gate id-for-id against the
repo's `encoding/tests/test_output_{1..5}.txt` and against `apply_chat_template` renderings;
every literal is the template's, byte for byte.

**Closes when:** the five gold files pass, and a wrong role marker or effort mapping reddens.

### S7 — the arm and the exit smoke, one change

`crates/engine/src/v41/**` (or behaviour-named modules shared with `v4` where the code is
genuinely the same): the shared-KV/indexer/candidate state machine, the Engram gather and its
prefetch, 384/6 MoE, fp8 block 32, the hyper-connections, the pin (resident set + routed pool +
the two row-addressed Engram files), and the decode loop. Legality flips atomically in the
same commit. `tests/smoke-v41.sh` lands WITH the arm: readiness, `/v1/models`, a non-stream
completion, an SSE completion, every legality refusal asserted against the refusal table's own
fragments, and one bench cell pinned to recorded reference ids. Thin is allowed; absent is not.

**Closes when:** the smoke passes on a hot artifact and its wrong-fragment red proof is
recorded.

### S8 — the exit gate

Greedy ids against the pinned reference (prefix rule: the reference may stop at EOS, the
smoke may not), the `tf` paired-dNLL cell inside the pre-registered band, the `profile` phase
census, the bit-identity and kernel censuses, and the docs registry. Vision and MTP stay
refused/excluded with their named blockers; no deferral is left unnamed.

---

## 5. The port checklist, answered

Each answer names the artifact that closes it; an answer that is a memory is open.

1. **Config pins, byte-compared.** Vendored config/tokenizer_config/template now; tokenizer.json
   and the index are S0. The gate recomputes FNV-1a from the live file. **Partially closed;
   the tokenizer pin is the blocker.**
2. **Tokenizer type first.** `PreTrainedTokenizerFast`, legacy, 129,280 vocab, merges in
   `tokenizer.json`; the Engram compressed vocab is 99,092 and is asserted. The file is not in
   the tree. **Open until S0/S5.**
3. **Converter exact counts and named exclusions.** Counts are enumerated in §2; the converter
   is S4. **Open.**
4. **First-party anchors + defect matrix.** Planned S2; the reference is CPU-runnable
   (`model.py` self-test builds a small model), so the goldens can be generated once and read
   deviceless. **Open.**
5. **Kernel census both ends.** No V4.1 launcher exists; S3 names the new ones. **Open.**
6. **Registration in the same change.** This doc and its INDEX row land now. **Closed.**
7. **Thin end-to-end smoke with the exit gate.** `tests/smoke-v41.sh` lands at S7 with the arm,
   not after it. **Planned, not built.**
8. **Name for behaviour + ABI.** `V41Config` follows the existing per-architecture config
   convention (`V4Config`, `GlimmerTextConfig`); kernels are named for what they do
   (`act_quant_f8_b32`, `fp4_quant_e4m3_b16`, `engram_gather`, `candidate_blocks`), never
   `v41_*`; model membership is data in the converter's count table and the pin. **Decided.**

---

## 6. Risks and open questions

- **The tokenizer is the first blocker.** Without `tokenizer.json` the compressed map cannot be
  reproduced and the Engram hashes are wrong in a way no shape check sees. Do not start S2's
  Engram anchors until S0 has the file.
- **189 GiB of random-read traffic is the port's new performance question.** The logical
  12.7 KiB/token is small, but 48 scattered reads per token at 4 KiB granularity and a
  first-touch fault cost are not. The ring depth and the read path are measured, not assumed.
- **FP8 block 32 is a new ABI on every resident weight.** A parameterised block is the only
  safe form; a forked "V4.1 kernel" would be the second convention the workspace forbids.
- **`rms_norm_eps` 1e-20 against V4-0731's 1e-6** is the single easiest constant to carry over
  wrongly, and it touches every norm plus the Engram gate and the HC mix.
- **`wo_a` bf16 vs fp8** is a quality/resident-bytes trade with a measurement attached; decide
  it at S4, not silently in the converter.
- **The MTP Markov head and `q_weight`/`k_weight` dtypes** are not in the index and their
  shards are not downloaded; the byte census closes by subtraction, but S4's converter must
  read the real dtypes from the shard headers before it writes anything.
- **The local repo copy is partial (26 GB of 475 GiB).** The index is complete; the shards are
  not. A convert run must not treat a missing shard as an empty tensor.

---

## 7. Worklog

- **2026-12-05** — census and plan written, deviceless, branch `kryptt/v41-flash-1017`. Read
  the pinned index (96,085 tensors, 510,286,023,000 B), the vendored config/tokenizer_config/
  template, the vendor's `inference/` sources, and the four downloaded shard headers (1, 2, 5,
  6). Computed the 48 bucket primes and the two multiplier rows from the reference's own
  algorithms; verified layer-2 and layer-3 shard byte totals against the config-derived model
  to the byte (7,405,694,680 and 7,389,500,888). No GPU, no convert, no artifact.

- **2026-12-24** — first speed figure for 1214 read in place. Release build of `f2b8fa10`, greedy,
  `--bench 64 --max-mem 100 --ctx 2048`, primary GPU only, KFD witness empty, 17 MiB of GTT before
  each arm: 7.31 and 7.60 tok/s on the lossless gate's prose prompt, 7.79 and 7.84 on its code
  prompt, ids identical within each pair. DSpark was not measured: the box has no secondary GPU at
  present. The parameter total was counted from the snapshot's headers (FP4 experts are packed two
  to a byte): 551.6B text, 196.9B Engram, 14.2B draft layers, 0.5B vision, 763.2B together.
  README.md had said 579B, a figure with no recorded source.

- **2026-12-24, later** — the same arms after the decode tuning of the Qwen port, which shares
  `act_quant_f8_prefix` and `gemm_bf16` with this model: 7.55 and 7.76 tok/s on the prose prompt,
  7.89 and 7.99 on the code prompt, ids identical within each pair, witnesses empty. README.md and
  the site carry these.
