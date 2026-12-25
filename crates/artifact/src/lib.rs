//! # rivoli-artifact — the artifact IS the model
//!
//! Format discriminators (`Fmt`), per-model config types sharing a validation
//! vocabulary (never a shared struct — that hazard caught two fields living in
//! the wrong struct in the old tree), architecture sniffing (from the weights,
//! never a `--arch` flag; unknown architectures refuse at startup), the
//! tokenizer, and the converters' sealed writer. Host-only and featureless:
//! every test here runs in the featureless CI job.
pub mod arch;
/// The vendored tensor-family censuses and the reader they share. Library code rather than a
/// test helper because `convert_qwen` reads one at runtime — its exclusion list IS the census.
pub mod census;
/// Reading a ChatML reply back from its decoded text: the leading `<think>` block, the content,
/// and the `<tool_call>` + `<function=…>`/`<parameter=…>` calls typed by the tool schemas.
pub mod chatml_reply;
/// Segment-tagged ChatML chat encoding: a reasoning-effort system turn, one tight `<think>`
/// block per assistant turn, the `<tool_call>` + `<function=…>`/`<parameter=…>` tool grammar,
/// and specials allowed on protocol delimiters only, every piece of data encoded with them off.
pub mod chatml_segments;
pub mod drafter_config;
/// DeepSeek-V4.1's Engram n-gram tables: the 48 bucket primes, the per-layer offsets and the
/// rolling-XOR hash, derived in Rust from the checkpoint's four scalars. A separate module
/// rather than part of [`v41_config`] because it is arithmetic the engine will spend, not a
/// document shape it parses.
pub mod engram;
pub mod format;
pub mod glimmer;
pub mod glimmer_config;
/// Muse Glimmer's prompt encoding. A sibling of [`tokenizer`]'s GLM surface rather than a
/// member of it, and the split is the models': GLM's encoder builds a token-ID list, Glimmer's
/// builds a **string** that is tokenized afterwards. The old tree's own header says of that
/// pair that "the two must not converge", so they do not share a module.
pub mod glimmer_encoding;
pub mod glm53_config;
/// GLM-5.3-Flash's prompt encoding: a port of its `chat_template.jinja` to a **string**, which
/// is tokenized whole. It shares the tool declaration and call markup with [`tokenizer`]'s
/// GLM-5.2 surface.
pub mod glm53_encoding;
/// Reading a GLM-5.3-Flash reply back from its decoded text: the reasoning the prompt opened,
/// the content, and the `<arg_key>`/`<arg_value>` tool calls, whole or as a stream prefix.
pub mod glm53_reply;
pub mod glm_config;
/// Inkling 2's config schema — two members (Mini `inkling2_loop`, Small `inkling2`) over one
/// shared text stack. A sibling of [`qwen_config`] rather than a member of it: the nesting and
/// the member differences are this checkpoint's own, per the rule that per-model config types
/// stay separate.
pub mod inkling_config;
/// The Inkling 2 rename/transform rules BOTH member converters read — one table, two binaries,
/// because the two members share one text stack and a second copy is how one of them gets a
/// rename fix the other does not.
pub mod inkling_convert;
pub mod inkling_dequant;
pub mod inkling_draws;
/// Inkling 2's chat framing — a hand-port of the checkpoint's `chat_template.jinja`. A sibling
/// of [`glimmer_encoding`] and [`qwen_encoding`] for their reason: it builds a **string** that
/// is tokenized afterwards, and unlike GLM's ID-list encoder it returns a `Result` because the
/// template calls `raise_exception` on several reachable inputs (unknown role, audio content,
/// out-of-range effort).
pub mod inkling_encoding;
pub mod k3_config;
/// Python string semantics (`str.strip` family, string-or-`json.dumps`) the encoders share.
mod py_str;
pub mod quant;
pub mod qwen_config;
/// Qwen3.8-Flash-Next's prompt encoding. A sibling of [`tokenizer`]'s GLM surface for the same
/// reason [`glimmer_encoding`] and [`v4_encoding`] are: this one builds a **string** that is
/// tokenized afterwards where GLM's builds a token-ID list, and the old tree's own header says
/// of that pair that "the two must not converge". Unlike its three siblings it returns a
/// `Result`, because this checkpoint's template calls `raise_exception` in NINE places and
/// three of them are reachable from an ordinary OpenAI client — see the module header.
pub mod qwen_encoding;
pub mod rans;
pub mod rans_fp8;
mod rans_fused;
pub mod rans_mxfp8;
pub mod schema;
pub mod tiktoken;
pub mod tokenizer;
/// The tool-call delimiters and bodies the encoders and reply readers share.
pub mod tool_call_markup;
/// DeepSeek-V4.1-Flash-1017's config schema — its own wrapper (`text_config`,
/// `quantization_config`, `vision_config`) because V4.1 is a new architecture, not a V4
/// revision. The port plan is `docs/investigations/v41-port.md`.
pub mod v41_config;
pub mod v41_home;
/// DeepSeek-V4.1's prompt encoding (the module keeps the V4 name its machinery was ported under). A
/// sibling of [`tokenizer`]'s GLM surface for the same reason [`glimmer_encoding`] is: V4's encoder
/// builds a **string** that is tokenized afterwards where GLM's builds a token-ID list, and the old
/// tree's own header says of that pair that "the two must not converge". It is a directory rather
/// than a file because the reference module is 2822 lines against this tree's 800-line cap — see
/// its header for the split.
pub mod v4_encoding;
/// Chunked-zstd codec with checksum-bearing frames, used by ExpertHeader v2 blocks.
pub mod zstd;
