//! Qwen4-35B-A3B's first-party tokenizer fixture: the 36 ids the model's own README prints for
//! one chat conversation (stage Q5 of `docs/investigations/qwen4-35b-a3b-port.md`, identity
//! table in §2), parsed from the VENDORED bytes so the Rust tokenizer gate has an anchor that no
//! transliteration of ours produced.
//!
//! The README is a pinned upstream file (`qwen4_moe_pins.rs` holds its bytes), read here as
//! data: nothing is retyped except the handful of literals the assertions pin, and each of those
//! is checked against the parse rather than substituted for it.
//!
//! When the tokenizer gate lands, `README` and [`readme_ids`] move to a `tests/common` module
//! beside `pins.rs` and both files call them; until a second consumer exists they live here.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

/// Compiled in: the vendored file whose bytes the pin gate (`qwen4_moe_pins.rs`) hashes from
/// disk. 7,431 B, CRLF preserved.
const README: &str =
    include_str!("../../../docs/measurement/qwen4-35b-a3b-reference/README-tokenizer.md.upstream");

/// `tokenizer_config.json`, for the control id of `<think>`.
const TOKENIZER_CONFIG: &str =
    include_str!("../../../docs/measurement/qwen4-35b-a3b-reference/tokenizer_config.json");

/// The README's own sentence that introduces the printed ids; the block is the fenced region
/// right after it, so the anchor is text and survives an edit above it.
const BLOCK_OPENER: &str = "The following content should be printed:";

/// The ids of the README's printed example, in order. Each block line is `{id:>6} {repr}`, so the
/// id is the first whitespace-separated token. A missing opener or fence yields an empty vector,
/// which every caller must treat as a failure (see `the_parse_examined_a_block`).
fn readme_ids(text: &str) -> Vec<u32> {
    text.lines()
        .skip_while(|l| l.trim_end() != BLOCK_OPENER)
        .skip(2) // the opener itself and the ``` that opens the block
        .take_while(|l| !l.starts_with("```"))
        .map(|l| {
            let id = l.split_whitespace().next();
            id.and_then(|t| t.parse().ok())
                .unwrap_or_else(|| panic!("README block line is not `<id> <repr>`: {l:?}"))
        })
        .collect()
}

/// The id `tokenizer_config.json` gives the control token `<think>`.
fn think_control_id() -> u32 {
    let config: serde_json::Value = serde_json::from_str(TOKENIZER_CONFIG).expect("config JSON");
    let decoder = config["added_tokens_decoder"]
        .as_object()
        .expect("decoder map");
    let mut hits = decoder
        .iter()
        .filter(|(_, v)| v["content"] == "<think>")
        .map(|(k, _)| k.parse::<u32>().expect("numeric id key"));
    let id = hits.next().expect("config names a `<think>` control token");
    assert!(
        hits.next().is_none(),
        "`<think>` is ambiguous in the config"
    );
    id
}

#[test]
fn the_parse_examined_a_block() {
    // A zero-length parse would make every assertion below vacuously about nothing.
    assert!(
        !readme_ids(README).is_empty(),
        "README block not found or empty"
    );
    assert!(
        readme_ids("no printed block here\n").is_empty(),
        "parser invents ids"
    );
}

#[test]
fn readme_ships_36_ids_inside_the_vocabulary() {
    const VOCAB: u32 = 248_320; // plan Q5: 248,044 ranks + 276 specials
    let ids = readme_ids(README);
    assert_eq!(ids.len(), 36, "README id count");
    assert_eq!(ids.first(), Some(&248_045), "first id is <|im_start|>");
    assert_eq!(
        ids.last(),
        Some(&248_068),
        "last id is the generation prompt's <think>"
    );
    assert!(
        ids.iter().all(|&i| i < VOCAB),
        "an id is outside the vocabulary: {ids:?}"
    );
}

#[test]
fn user_typed_think_is_ordinary_text_the_prompt_one_is_control() {
    let ids = readme_ids(README);
    let control = think_control_id();
    assert!(
        ids.windows(3).any(|w| w == [361, 26_003, 29]),
        "user `<think>` is not 361 26003 29"
    );
    // The control id occurs once, as the final generation-prompt token; the user's own
    // `<think>` therefore did not become it.
    let at: Vec<usize> = ids
        .iter()
        .enumerate()
        .filter(|&(_, &i)| i == control)
        .map(|(p, _)| p)
        .collect();
    assert_eq!(at, [ids.len() - 1], "control id {control} positions");
}
