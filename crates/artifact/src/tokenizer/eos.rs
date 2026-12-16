//! The snapshot's stop ids: `generation_config.json`'s `eos_token_id`, and
//! `tokenizer_config.json`'s `eos_token` where the first file is absent. [`stop_ids`] is
//! [`super::Tokenizer::load`]'s.

use super::Vocabulary;
use anyhow::{Context, Result};
use serde_json::Value;

/// The snapshot's stop tokens, as the engine reads them: `generation_config.json`'s
/// `eos_token_id`, either an array of ints or a bare one.
///
/// **`pub` and free rather than private to [`super::Tokenizer`], because a second caller reads
/// this file the SAME way.** `crates/cli/src/bin/convert_glimmer.rs::eos_ids` refuses a
/// checkpoint whose ids are unusable — Muse Glimmer carries two (`[200001, 200008]`) and an
/// artifact with none cannot terminate a decode at all. A gate that reads the file differently
/// from the engine certifies a file the engine then rejects, or passes one it cannot use.
///
/// **A MISSING key is `Ok(vec![])`, not an error.** It is the same outcome as an empty array — no
/// stop tokens — and both callers act on the outcome rather than on how it was spelled. Only an
/// unreadable or non-JSON file is an `Err`, and each says which; an `Err` for a missing key would
/// give `Tokenizer::load` and the converter two messages for one condition.
pub fn eos_token_ids(dir: &str) -> Result<Vec<u32>> {
    let p = format!("{dir}/generation_config.json");
    let text = std::fs::read_to_string(&p).with_context(|| format!("read {p}"))?;
    let v: Value = serde_json::from_str(&text).with_context(|| format!("{p} is not JSON"))?;
    Ok(match v.get("eos_token_id") {
        Some(Value::Array(a)) => a
            .iter()
            .filter_map(|x| x.as_u64().map(|n| n as u32))
            .collect(),
        Some(other) => other.as_u64().map(|n| vec![n as u32]).unwrap_or_default(),
        None => Vec::new(),
    })
}

/// `tokenizer_config.json`'s `eos_token` (a string, or an `AddedToken` object's `content`)
/// resolved through `id_of`. Absent is `Ok(vec![])`, as [`eos_token_ids`] treats a missing key;
/// a name the vocabulary lacks is an `Err` — the two files disagree. **DeepSeek-V4.1 ships no
/// `generation_config.json`**, so without this a live serve request ran past
/// `<｜end▁of▁sentence｜>` to its budget (2026-12-09); `tests/v41_encoding_gold.rs` gates it.
fn tokenizer_config_eos(dir: &str, id_of: impl Fn(&str) -> Option<u32>) -> Result<Vec<u32>> {
    let p = format!("{dir}/tokenizer_config.json");
    let text = std::fs::read_to_string(&p).with_context(|| format!("read {p}"))?;
    let v: Value = serde_json::from_str(&text).with_context(|| format!("{p} is not JSON"))?;
    let name = match v.get("eos_token") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(s)) => s.as_str(),
        Some(other) => other
            .get("content")
            .and_then(Value::as_str)
            .with_context(|| format!("{p}: eos_token {other} has no string `content`"))?,
    };
    let id = id_of(name).with_context(|| format!("{p}: eos_token {name:?} not in the vocab"))?;
    Ok(vec![id])
}

/// The stop ids: [`eos_token_ids`] whenever `generation_config.json` exists — it stays the
/// authority, so a broken one is reported, not papered over — else [`tokenizer_config_eos`].
pub(super) fn stop_ids(dir: &str, vocab: &Vocabulary) -> Result<Vec<u32>> {
    if std::fs::metadata(format!("{dir}/generation_config.json")).is_ok() {
        return eos_token_ids(dir);
    }
    tokenizer_config_eos(dir, |name| match vocab {
        Vocabulary::Hf(t) => t.token_to_id(name),
        // The eos is a special token on this arm, and `special` is its only by-name lookup.
        Vocabulary::Tiktoken(v) => v.special(name),
    })
}

#[cfg(test)]
mod tests {
    // Crate-wide `unwrap`/`expect` are `deny`; a firing one IS the report.
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;

    /// A missing `eos_token_id` is `Ok(vec![])` and an unreadable file is an `Err` — the
    /// split this function's doc argues for, which only a test can hold apart
    /// (both spellings reach `Tokenizer::load` as "no stop tokens" and diverge only here).
    #[test]
    fn a_missing_eos_key_is_empty_and_an_absent_file_is_an_error() {
        // Salted by pid, and created FRESH: a fixed path poisons every later run if an
        // assertion panics after the first write, and this machine runs several test
        // trees concurrently against one /tmp (review 2026-08-16).
        let dir = std::env::temp_dir().join(format!("rivoli-tok-eos-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let d = dir.to_str().unwrap();
        assert!(eos_token_ids(d).is_err(), "no generation_config.json yet");

        let p = dir.join("generation_config.json");
        std::fs::write(&p, br#"{"pad_token_id": 1}"#).unwrap();
        assert_eq!(eos_token_ids(d).unwrap(), Vec::<u32>::new());

        // A bare int and an array are both the artifact's own spelling of the same fact.
        std::fs::write(&p, br#"{"eos_token_id": 7}"#).unwrap();
        assert_eq!(eos_token_ids(d).unwrap(), vec![7]);
        std::fs::write(&p, br#"{"eos_token_id": [7, 9]}"#).unwrap();
        assert_eq!(eos_token_ids(d).unwrap(), vec![7, 9]);

        std::fs::write(&p, b"not json").unwrap();
        assert!(eos_token_ids(d).is_err(), "unreadable content is an Err");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Both `eos_token` spellings, and the two outcomes that must stay distinct: absent is "no
    /// stop tokens", a name the vocabulary lacks is an error.
    #[test]
    fn tokenizer_config_eos_resolves_both_spellings_and_refuses_an_unknown_name() {
        let dir = std::env::temp_dir().join(format!("rivoli-tok-cfg-eos-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("tokenizer_config.json");
        for (cfg, want) in [
            (r#"{"eos_token": "<e>"}"#, Some(vec![1])),
            (r#"{"eos_token": {"content": "<e>"}}"#, Some(vec![1])),
            (r#"{"bos_token": "<b>"}"#, Some(vec![])),
            (r#"{"eos_token": "<nope>"}"#, None),
            (r#"{"eos_token": {"lstrip": false}}"#, None),
        ] {
            std::fs::write(&p, cfg).unwrap();
            let got = tokenizer_config_eos(dir.to_str().unwrap(), |t| (t == "<e>").then_some(1));
            assert_eq!(got.ok(), want, "{cfg}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
