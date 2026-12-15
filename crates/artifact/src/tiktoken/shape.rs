//! A tiktoken vocabulary's SHAPE: how many special slots sit above the base ranks (or that the
//! specials are inline), which pre-tokenizer pattern splits text, and which encode caps chunk it.
//!
//! **Plain data, one value per vocabulary family, selected by the config's own
//! `tokenizer_class` through [`FAMILIES`] — and never defaulted.** The three facts used to be
//! Kimi-K3 constants read from inside the loader, so a third vocabulary loaded under K3's shape
//! with no error: Qwen4-35B-A3B's config names only ids above its base ranks, which the old
//! detection read as K3's positional block, so it would have loaded with 256 slots instead of
//! 276, split `2024` as `202`+`4`, and chunked long runs at caps its reference does not have
//! (`docs/investigations/qwen4-35b-a3b-port.md` Q5). A class absent from the table, or a config
//! that declares none, is refused by [`Shape::declared_by`] rather than read as anyone's. One
//! key is weaker than the rest: `PreTrainedTokenizerFast` is HuggingFace's generic class name, so
//! a future tiktoken-only checkpoint declaring it would get the inline family's shape unasked.
//!
//! Shapes are named for what they DO; which checkpoint ships which one is the table's data.

use anyhow::{Context, Result};

/// Ids reserved for special tokens above the base vocabulary — `num_reserved_special_tokens`.
///
/// **The block is positional, and that is the part a config-driven port gets wrong.** Every id
/// in `num_base .. num_base + 256` has a spelling whether `added_tokens_decoder` names it or
/// not; unnamed slots are `<|reserved_token_{id}|>`, so that literal in a prompt encodes to
/// that single id. K3 names 16 of the 256.
pub const SPECIAL_SLOTS: usize = 256;

/// The reference's cap on consecutive same-class (whitespace vs not) characters per encode
/// call, from `tokenization_kimi.py`'s `MAX_NO_WHITESPACES_CHARS`.
///
/// It exists upstream to dodge a panic in tiktoken's Rust core
/// (`openai/tiktoken` issue 195), and it is carried because it **changes ids** once it trips:
/// the reference encodes each chunk separately, so a 30,000-character unbroken run tokenizes
/// differently from the same run encoded whole. Nothing in ordinary prose reaches it; a
/// base64 blob pasted into a prompt does.
pub const MAX_SAME_CLASS_RUN: usize = 25_000;

/// The reference's OUTER cap, `TIKTOKEN_MAX_ENCODE_CHARS` — characters per encode call.
///
/// Reachable: K3's longest token is 256 bytes, so 8192 tokens can carry ~2.1 M characters.
/// Measured: `" " + "*".repeat(420_000)` is **1,664 ids** without this cap and **1,666** in the
/// reference. The reference restarts the inner run counter at each outer boundary, so the two
/// diverge whenever character 400,000 falls mid-run and off the inner grid;
/// `"*".repeat(400_001)` does not (400,000 = 16 x 25,000 lands on the grid).
pub const MAX_ENCODE_CHARS: usize = 400_000;

/// The reference's two encode caps, as one value.
///
/// **A struct because they are a PAIR and because both are `usize`.** `_encode_text_piece` nests
/// them — the outer slices characters, the inner run counter restarts inside each slice — so they
/// are never meaningfully chosen apart, and two adjacent bare `usize` parameters are the silent
/// call-site swap `format::meta::ArtifactDirs` exists to prevent (its doc carries the argument).
/// Swapping these would not fail to compile and would not fail any short fixture: with
/// `chars = 25_000, run = 400_000` the inner cap simply never trips and ordinary prompts tokenize
/// identically. It also keeps this module out of the Primitive Obsession band CodeScene records
/// (12 primitive arguments across the methods, against a threshold of 11).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EncodeCaps {
    /// Characters per outer slice — [`MAX_ENCODE_CHARS`].
    pub chars: usize,
    /// Consecutive same-class characters per inner chunk — [`MAX_SAME_CLASS_RUN`].
    pub run: usize,
}

impl EncodeCaps {
    /// `tokenization_kimi.py`'s nested pair.
    pub const CHUNKED: Self = Self {
        chars: MAX_ENCODE_CHARS,
        run: MAX_SAME_CLASS_RUN,
    };

    /// No chunking: the reference hands the whole text to one `Encoding.encode` call
    /// (`tokenization_qwen4.py:170-174`). `usize::MAX` on both is exactly that here, because
    /// neither counter can reach it, so the capped path needs no second branch.
    pub const NONE: Self = Self {
        chars: usize::MAX,
        run: usize::MAX,
    };

    /// These caps with the inner one replaced — a gate aiming at the inner boundary.
    pub const fn with_run(self, run: usize) -> Self {
        Self { run, ..self }
    }

    /// These caps with the outer one replaced — a gate aiming at the outer boundary.
    pub const fn with_chars(self, chars: usize) -> Self {
        Self { chars, ..self }
    }
}

/// The pre-tokenizer pattern, character for character from `tokenization_kimi.py`'s `pat_str`.
///
/// Pinned by string equality against the driver's copy (`tests/k3-tokenizer-cases.json` carries
/// `pat_str`), because the failure mode of a hand-copied regex is not a compile error — it is a
/// tokenization difference on whichever input happens to cross the broken alternative, which no
/// round-trip and no smoke test would see.
///
/// **Two alternatives are traps and neither fails loudly:**
///
/// * `\s+(?!\S)` is a **negative lookahead**, and the `regex` crate supports no lookaround at
///   all. That is why this module uses `fancy-regex`. The clause makes a whitespace run give
///   its last character to the following piece — measured: `"a    b"` is `["a", "   ", " b"]`
///   = `[64, 274, 291]`, where taking the run whole would yield different ids with no error.
/// * `[…&&[^\p{Han}]]` is **character-class intersection**. `regex-syntax` does support `&&`,
///   which makes it look safe under a change of engine; it is pinned rather than trusted.
///
/// > **MEASURED 2026-08-17.** The intersections are invisible to *id* equality — not for want of
/// > cases, but because **no token in this vocabulary mixes Han with non-Han**, so no merge can
/// > cross the boundary and BPE reconstructs the split the clauses would have made. Removing one
/// > changes the pre-tokenizer (`"hello你好"` becomes one piece) and leaves ids identical,
/// > confirmed in python. Two gates still catch it: the string equality above, and
/// > `the_pat_str_compiles_under_fancy_regex` in `tiktoken/tests.rs`, which observes the *split*
/// > and is the stronger of the pair. `docs/investigations/k3-first-checkpoint.md` §7 carries
/// > the record.
pub const PAT_STR: &str = concat!(
    r"[\p{Han}]+",
    "|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*",
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    "|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+",
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    "|",
    r"\p{N}{1,3}",
    "|",
    r" ?[^\s\p{L}\p{N}]+[\r\n]*",
    "|",
    r"\s*[\r\n]+",
    "|",
    r"\s+(?!\S)",
    "|",
    r"\s+",
);

/// The Inkling 2 pre-tokenizer, alternative for alternative from the checkpoint's
/// `tokenizer.json` `Split` pre-tokenizer.
///
/// **A second pattern rather than a parameter**, because the two are not variations: `PAT_STR`
/// opens with a `\p{Han}` run and intersects every script class against it, while this one has
/// no Han alternative and lets the generic letter classes carry CJK. It carries the same
/// `\s+(?!\S)` lookahead, so `fancy-regex` is required here too — **pinned behaviourally** by
/// `tests/inkling_tokenizer.rs`: measured ids for `"a    b"` are `[64, 149862, 149963]`
/// (`["a", "   ", " b"]`), which no whole-run split reproduces.
pub const PAT_STR_INKLING: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*",
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    "|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+",
    r"[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    "|",
    // The tail repeats `PAT_STR`'s last five alternatives (with `/` added to the punctuation
    // run's trailing class) as one literal: as separate lines it would copy the pattern above
    // line for line, and `concat!` takes only literals, so the text cannot live in a `const`.
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
);

/// The single-digit pre-tokenizer: `tokenization_qwen4.py`'s `pat_str` class attribute, its seven
/// raw-string lines in their order.
///
/// **What separates it from both patterns above, each an id difference a K3-shaped load would
/// make silently:** `\p{N}` takes ONE digit (`2024` is four pieces, not `202`+`4`); letters are
/// one class with no case split (`JavaScript` is one piece, not `Java`+`Script`) and no Han
/// alternative (`hello你好` is one piece); and a contraction is its own leading alternative, so
/// `don't` is `don`+`'t`. Pinned EQUAL to the vendored file's bytes by
/// `crates/artifact/tests/qwen4_moe_tokenizer.rs`, which parses the class attribute rather than
/// comparing against anything this loader reads.
pub const PAT_STR_SINGLE_DIGIT: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// Where a vocabulary's special spellings live.
#[derive(Debug, Clone, Copy)]
pub enum SpecialLayout {
    /// `slots` ids above the base ranks, every one spellable: named from `added_tokens_decoder`
    /// where it names them and `<|reserved_token_{id}|>` otherwise.
    Positional {
        /// `num_reserved_special_tokens`.
        slots: usize,
    },
    /// The spellings are base tokens in `tiktoken.model`; nothing sits above the last rank.
    Inline,
}

/// One vocabulary family's shape, as one value.
#[derive(Debug, Clone, Copy)]
pub struct Shape {
    /// Where the specials live.
    pub layout: SpecialLayout,
    /// The pre-tokenizer.
    pub pattern: &'static str,
    /// Encode chunking; [`EncodeCaps::NONE`] when the reference has none.
    pub caps: EncodeCaps,
}

impl Shape {
    /// A 256-slot positional block, the Han-separating case-splitting pattern, both caps.
    pub const HAN_SPLIT_CHUNKED: Self = Self {
        layout: SpecialLayout::Positional {
            slots: SPECIAL_SLOTS,
        },
        pattern: PAT_STR,
        caps: EncodeCaps::CHUNKED,
    };

    /// Inline specials, the case-splitting pattern without a Han run, both caps.
    ///
    /// **The caps are inherited behaviour for this family, UNMEASURED against first party beyond
    /// their lengths.** Inkling 2's first-party ids came from an uncapped tokenizer and no case
    /// exceeds 25,000 characters, so a longer same-class run would chunk here and not there.
    pub const CASE_SPLIT_INLINE: Self = Self {
        layout: SpecialLayout::Inline,
        pattern: PAT_STR_INKLING,
        caps: EncodeCaps::CHUNKED,
    };

    /// A 276-slot positional block (`num_reserved_special_tokens = 276`,
    /// `tokenization_qwen4.py:30`; 248,044 ranks + 276 = 248,320, the file's own hard-coded
    /// size check), the single-digit pattern, no caps.
    pub const SINGLE_DIGIT_UNCHUNKED: Self = Self {
        layout: SpecialLayout::Positional { slots: 276 },
        pattern: PAT_STR_SINGLE_DIGIT,
        caps: EncodeCaps::NONE,
    };

    /// The shape a config's `tokenizer_class` declares, by [`FAMILIES`] alone.
    ///
    /// **Total, with no fallback arm.** An undeclared class and an absent one are both refusals:
    /// the defect this replaces was a vocabulary that loaded, encoded, and was wrong on digits
    /// and long runs because the loader's one shape was its default.
    pub fn declared_by(class: Option<&str>) -> Result<Self> {
        let known = FAMILIES.map(|(c, _)| c);
        let class = class.with_context(|| {
            format!(
                "tokenizer_config.json declares no string `tokenizer_class`, so this tiktoken \
                 vocabulary's shape (special slots, pre-tokenizer, encode caps) is unknown; \
                 declared families: {known:?}"
            )
        })?;
        FAMILIES
            .iter()
            .find(|(c, _)| *c == class)
            .map(|&(_, shape)| shape)
            .with_context(|| {
                format!(
                    "tokenizer_class {class:?} has no declared tiktoken vocabulary shape; \
                     declared families: {known:?}"
                )
            })
    }
}

/// The census: first-party `tokenizer_class` → shape. Membership is data here and nowhere else.
///
/// * `TikTokenTokenizer` — Kimi-K3 (`docs/investigations/k3-first-checkpoint.md` §3).
/// * `PreTrainedTokenizerFast` — Inkling 2 Mini and Small (both vendored configs say so). This is
///   HuggingFace's generic class name, not one Inkling owns: any tiktoken-only checkpoint that
///   declares it gets this family's pattern and caps.
/// * `Qwen4Tokenizer` — Qwen4-35B-A3B (the vendored `tokenizer_config.json`).
pub const FAMILIES: [(&str, Shape); 3] = [
    ("TikTokenTokenizer", Shape::HAN_SPLIT_CHUNKED),
    ("PreTrainedTokenizerFast", Shape::CASE_SPLIT_INLINE),
    ("Qwen4Tokenizer", Shape::SINGLE_DIGIT_UNCHUNKED),
];
