//! [`rivoli_artifact::glm53_encoding::render`] against GLM-5.3-Flash's own
//! `chat_template.jinja`: `glm53_template_driver.py`, beside this file, renders the cases in a
//! sandbox and writes `glm53-chat-cases.json`. The strings are compared everywhere; the ids
//! need `tokenizer.json`, which is not vendored (`RIVOLI_GLM53_CKPT`). No GPU, no network.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;

use rivoli_artifact::glm53_encoding::{Glm53ChatOpts, render};
use rivoli_artifact::tokenizer::Tokenizer;
use serde_json::{Value, json};

const CASES: &str = include_str!("glm53-chat-cases.json");

/// Cases the template renders and the port refuses, each with what the refusal must name.
const REFUSED: &[(&str, &str)] = &[
    ("image_part", "`image`"),
    ("image_url_part", "`image_url`"),
    ("video_part", "`video`"),
    ("video_url_part", "`video_url`"),
    ("audio_part", "`audio`"),
    ("audio_url_part", "`audio_url`"),
    ("input_audio_part", "`input_audio`"),
    ("developer_role", "developer"),
    // The template refuses this one itself.
    ("tool_reference_no_tools", "needs `tools`"),
];

/// Every vendored case; the count is what keeps an emptied fixture from passing.
fn cases() -> Vec<Value> {
    let mut doc: Value = serde_json::from_str(CASES).unwrap();
    let Value::Array(all) = doc["cases"].take() else {
        panic!("cases is not a list");
    };
    assert_eq!(all.len(), 52);
    all
}

fn port(case: &Value) -> anyhow::Result<String> {
    let kwargs = &case["kwargs"];
    let opts = Glm53ChatOpts {
        reasoning_effort: kwargs["reasoning_effort"].as_str(),
        clear_thinking: kwargs["clear_thinking"].as_bool().unwrap_or(false),
        add_generation_prompt: kwargs["add_generation_prompt"].as_bool().unwrap_or(true),
    };
    let tools = Some(&case["tools"]).filter(|t| !t.is_null());
    render(case["messages"].as_array().unwrap(), tools, &opts)
}

fn refusal_of(name: &str) -> Option<&'static str> {
    REFUSED.iter().find(|r| r.0 == name).map(|r| r.1)
}

#[test]
fn renders_and_refuses_as_recorded() {
    let (mut rendered, mut refused) = (0, 0);
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        match refusal_of(name) {
            Some(fragment) => {
                let error = format!("{:#}", port(&case).expect_err(name));
                assert!(error.contains(fragment), "{name}: {error}");
                refused += 1;
            }
            None => {
                let expected = case["expected"].as_str().expect(name);
                assert_eq!(port(&case).expect(name), expected, "{name}");
                rendered += 1;
            }
        }
    }
    assert_eq!((rendered, refused), (43, REFUSED.len()));
}

/// The OpenAI wire form of a call's arguments renders as the object form does.
#[test]
fn string_arguments_are_parsed() {
    let turn = |arguments: Value| {
        let call = json!({"function": {"name": "f", "arguments": arguments}});
        let messages = [json!({"role": "assistant", "tool_calls": [call]})];
        render(&messages, None, &Glm53ChatOpts::default())
    };
    let object = json!({"city": "Oslo", "days": 3});
    assert_eq!(
        turn(json!(object.to_string())).unwrap(),
        turn(object).unwrap()
    );
    for bad in [json!("[1]"), json!(""), json!(7), Value::Null] {
        assert!(turn(bad.clone()).is_err(), "{bad}");
    }
}

#[test]
fn ids_match_the_reference_tokenizer() {
    let hole = "the ids of 43 rendered prompts";
    let Some(dir) = common::live::glm53_source("glm53 chat ids", hole) else {
        return;
    };
    let tok = Tokenizer::load(dir.to_str().unwrap()).unwrap();
    let mut scored = 0;
    for case in cases() {
        let name = case["name"].as_str().unwrap();
        if refusal_of(name).is_some() {
            continue;
        }
        let ids = tok.encode(&port(&case).expect(name)).unwrap();
        assert_eq!(json!(ids), case["ids"], "{name}");
        scored += 1;
    }
    assert_eq!(scored, 43);
    println!("  glm53 chat: {scored} prompts id-identical");
}
