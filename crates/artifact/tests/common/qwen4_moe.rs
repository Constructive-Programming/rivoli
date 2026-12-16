//! Qwen4-35B-A3B's vendored reference directory, shared by its tokenizer and chat gates.

use rivoli_artifact::tokenizer::Tokenizer;

/// The vendored reference directory, which holds `tiktoken.model` and its config and no
/// `tokenizer.json`, so `Tokenizer::load` opens it on the tiktoken arm as it would an artifact.
pub const REFERENCE_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../docs/measurement/qwen4-35b-a3b-reference"
);

/// The vendored tokenizer, through the public door.
pub fn reference_tokenizer() -> Tokenizer {
    Tokenizer::load(REFERENCE_DIR).expect("the vendored reference loads on the tiktoken arm")
}
