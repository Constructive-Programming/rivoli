//! First-party golden for the PLE n-gram token window, including EOS boundaries.

#![allow(clippy::expect_used)]

#[path = "../../oracles/tests/common/qwen_anchor_read.rs"]
mod anchor_read;

use rivoli_artifact::qwen_config::QwenConfig;
use rivoli_artifact::schema::parse_config;
use rivoli_engine::qwen::ngram::NgramHasher;

#[test]
fn hashed_ids_match_first_party_window_including_eos_boundaries() {
    let g = anchor_read::load(&anchor_read::NGRAM_REAL);
    let window = anchor_read::ints(&g, "window");
    let want = anchor_read::ints(&g, "ngram_ids");
    let cfg: QwenConfig = parse_config(anchor_read::REAL_CONFIG).expect("real Qwen config");
    let mut h = NgramHasher::new(&cfg.text).expect("hasher builds");
    let heads = h.n_heads();
    assert_eq!(want.len(), window.len() * heads);
    for (pos, &tok) in window.iter().enumerate() {
        let mut got = Vec::new();
        h.step(u32::try_from(tok).expect("window token id"), &mut got);
        let want_rows: Vec<u64> = want[pos * heads..(pos + 1) * heads]
            .iter()
            .map(|&v| u64::try_from(v).expect("non-negative ngram id"))
            .collect();
        assert_eq!(got, want_rows, "position {pos} token {tok}");
    }
}
