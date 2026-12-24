//! Layer-major chunked prefill against the token-sequential walk, on the SHIPPED artifact.
//!
//! **Opt-in, because an artifact is tens of GiB and the reference arm is a full sequential
//! prefill.** One test per member of the arm: set `RIVOLI_QWEN_ARTIFACT=<artifact dir>` for
//! Qwen3.8-Flash-Next and `RIVOLI_QWEN4_MOE_ARTIFACT=<artifact dir>` for Qwen4-35B-A3B. Unset,
//! a test prints a SKIP line naming its variable and returns, so a deviceless or artifact-less
//! run cannot mistake silence for evidence; `RIVOLI_QWEN4_MOE_ARTIFACT_REQUIRED=1` makes the
//! second test's skip a failure. `RIVOLI_QWEN_PREFILL_MEM_GIB` overrides the pin budget
//! (default: free memory less the CLI's 16 GiB OS reserve) and `RIVOLI_QWEN_PREFILL_CTX` the context ceiling (default 4096).
//!
//! # What it scores, and why each cell can go red
//!
//! 1. **The recorded first ids** (`tests/qwen-ngram.ids`, `tests/qwen-bench32.ids`): the chunked
//!    prefill's last-row argmax must be the recorded first generated id (1919 and 760). A
//!    chunked path that mis-orders a layer, a residual write or a rank fold moves this id.
//!    These ids are Qwen3.8-Flash-Next's own outputs. Qwen4-35B-A3B has no first-party first
//!    id recorded for any prompt yet, so it is held to the row width only.
//! 2. **Bitwise equivalence above the indexer's dense ceiling**: a prompt longer than
//!    `indexer_budget + compress_ratio - 1` walks QSA's SPARSE regime, where every query
//!    gathers a different selection; the chunked prefill's final logits must be bit-identical to
//!    the sequential walk's, and the argmax the same. "Close" is a failure: the tolerance is
//!    zero, and the assertion reports the first differing logit index.
//!
//! Both arms run the SAME engine instance (the pin is tens of GiB of expert streaming — building it
//! twice would dominate the run), reset between arms, and each cell asserts its own examined
//! count so a vacuous pass is impossible.

#![cfg(feature = "rocm")]
#![allow(clippy::expect_used)] // a gate: a broken fixture must panic, not return quietly

#[path = "../../artifact/tests/common/live.rs"]
mod live;

use rivoli_artifact::qwen_config::{Qwen4MoeConfig, QwenConfig, QwenTextConfig};

use rivoli_engine::device::mem_info;
use rivoli_engine::qwen::engine::QwenEngine;
use rivoli_engine::qwen::geometry::PREFILL_CHUNK;
use rivoli_engine::qwen::geometry::Speculative;
use rivoli_engine::qwen::indexer::IndexerGeom;
use rivoli_engine::qwen::pin::QwenPin;
use rivoli_engine::resident::PinCfg;
use rivoli_engine::seam::GenSpec;

/// `tests/qwen-ngram.ids`: the 45-token chat-framed n-gram prompt, and its recorded first id.
const NGRAM_PROMPT: [u32; 45] = [
    248045, 846, 198, 814, 20139, 3069, 48971, 2330, 2319, 321, 479, 47478, 12269, 8826, 506, 6000,
    799, 26370, 3357, 4779, 87363, 286, 440, 6000, 6942, 12204, 11, 321, 9845, 660, 2943, 18270,
    639, 53843, 59883, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271,
];
const NGRAM_FIRST_ID: u32 = 1919;

/// `tests/qwen-bench32.ids`: the 17-token bench prompt, and its recorded first id.
const BENCH_PROMPT: [u32; 17] = [
    248045, 846, 198, 760, 12515, 369, 6105, 1521, 248046, 198, 248045, 74455, 198, 248068, 271,
    248069, 271,
];
const BENCH_FIRST_ID: u32 = 760;

const MEMBER_ARTIFACT: &str = "RIVOLI_QWEN4_MOE_ARTIFACT";
const MEMBER_REQUIRED: &str = "RIVOLI_QWEN4_MOE_ARTIFACT_REQUIRED";

/// The prompt that crosses the indexer's dense ceiling: 2300 rows of the recorded n-gram prompt
/// cycled, so every token id is one the reference lane actually used.
const LONG_ROWS: usize = 2300;

/// Host argmax with the device kernel's tie-break: the lowest index wins a tie.
fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

/// Refuse any difference at all, naming the first logit that moved.
fn assert_bit_identical(seq: &[f32], chunked: &[f32], what: &str) {
    assert_eq!(seq.len(), chunked.len(), "{what}: logit row length");
    assert!(!seq.is_empty(), "{what}: empty logit row");
    for (i, (a, b)) in seq.iter().zip(chunked.iter()).enumerate() {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "{what}: logit {i} differs ({a} sequential vs {b} chunked)"
        );
    }
}

/// The chunked prefill through the production door: `decode` with a zero-token budget resets,
/// runs `prefill_chunked`, samples once and stops — leaving the prefill's logits in place.
fn chunked_logits(engine: &mut QwenEngine<'_>, prompt: &[u32]) -> Vec<f32> {
    let spec = GenSpec {
        prompt,
        ngen: 0,
        eos: &[],
        progress: false,
    };
    engine
        .decode(spec, &mut |_| true)
        .expect("decode-door chunked prefill");
    engine.logits().expect("decode-door chunked logits")
}

/// The chunked prefill driven DIRECTLY at a chosen chunk size — the arm that proves a chunk seam
/// is invisible to the arithmetic. `chunk` must not exceed `PREFILL_CHUNK` (the buffers' size),
/// which the engine refuses rather than overruns.
fn chunked_logits_with(engine: &mut QwenEngine<'_>, prompt: &[u32], chunk: usize) -> Vec<f32> {
    engine.reset().expect("reset");
    engine
        .prefill_chunked(prompt, chunk, false)
        .expect("direct chunked prefill");
    engine.logits().expect("direct chunked logits")
}

/// The two recorded prompts through the decode door's chunked prefill: where the member has
/// recorded first ids, the ids the shipped decode path was pinned against, so a chunk-seam
/// defect reddens here first.
fn recorded_first_ids(
    engine: &mut QwenEngine<'_>,
    vocab: usize,
    first_ids: Option<[u32; 2]>,
) -> usize {
    let mut rows = 0usize;
    for (i, (prompt, what)) in [(&NGRAM_PROMPT[..], "ngram"), (&BENCH_PROMPT[..], "bench32")]
        .into_iter()
        .enumerate()
    {
        let row = chunked_logits(engine, prompt);
        assert_eq!(row.len(), vocab, "{what}: logit row width");
        if let Some(want) = first_ids {
            assert_eq!(
                argmax(&row),
                want[i] as usize,
                "{what}: chunked prefill's first id differs from the recorded reference"
            );
        }
        rows += prompt.len();
    }
    rows
}

/// The equivalence cell: the sequential walk against a full-chunk prefill and against a
/// second chunk size, so the seam between chunks is scored and not just the dense/sparse
/// boundary — 2300 rows in 512-row chunks walk four seams, and every one of them must leave
/// the logits bit-identical to the sequential walk.
fn equivalence_cell(engine: &mut QwenEngine<'_>, long: &[u32], geom: IndexerGeom) -> usize {
    let dense_ceiling = geom.dense_token_ceiling();
    assert!(
        long.len() > dense_ceiling,
        "the equivalence cell must cross the indexer's dense ceiling ({dense_ceiling})"
    );
    let checkpoints = [
        NGRAM_PROMPT.len(),
        512,
        geom.token_budget,
        dense_ceiling,
        dense_ceiling + 1,
        long.len(),
    ];
    let mut seq = Vec::new();
    engine.reset().expect("reset before sequential checkpoints");
    for (pos, &tok) in long.iter().enumerate() {
        engine.forward(tok, pos).expect("sequential checkpoint row");
        let n = pos + 1;
        if checkpoints.contains(&n) {
            seq.push((n, engine.logits().expect("sequential checkpoint logits")));
        }
    }
    assert_eq!(seq.len(), checkpoints.len(), "checkpoint census");
    for &(n, ref want) in &seq {
        let got = chunked_logits_with(engine, &long[..n], PREFILL_CHUNK);
        assert_bit_identical(want, &got, &format!("prefix {n}"));
    }
    let (_, seq_last) = seq.last().expect("final checkpoint");
    let split = chunked_logits_with(engine, long, 512);
    assert_bit_identical(seq_last, &split, "long prompt, 512-row chunks");
    assert_eq!(argmax(seq_last), argmax(&split), "long prompt: argmax");
    let seams = long.len().div_ceil(512) - 1;
    assert!(
        seams >= 4,
        "the multi-chunk arm must cross chunk seams ({seams})"
    );
    long.len() + checkpoints.iter().sum::<usize>() + long.len()
}

/// Both cells on one engine built from `dir`, then the census.
fn score(dir: &str, cfg: &QwenTextConfig, first_ids: Option<[u32; 2]>) {
    let ctx: usize = std::env::var("RIVOLI_QWEN_PREFILL_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let capacity = match std::env::var("RIVOLI_QWEN_PREFILL_MEM_GIB") {
        Ok(gib) => (gib.parse::<usize>().expect("RIVOLI_QWEN_PREFILL_MEM_GIB")) << 30,
        Err(_) => {
            let (free, _total) = mem_info().expect("device memory");
            free.saturating_sub(16 << 30)
        }
    };

    let geom = IndexerGeom::from_config(cfg, ctx).expect("indexer geometry");
    let dense_ceiling = geom.dense_token_ceiling();
    // Both members' checkpoints: a budget of 2048 positions in blocks of 4.
    assert_eq!(dense_ceiling, 2051, "indexer dense ceiling");

    let pin = QwenPin::build(dir, cfg, PinCfg::stock(capacity), (ctx, Speculative(false)))
        .expect("qwen pin");
    let mut engine = QwenEngine::new(pin, cfg, ctx).expect("qwen engine");

    let long: Vec<u32> = (0..LONG_ROWS)
        .map(|i| NGRAM_PROMPT[i % NGRAM_PROMPT.len()])
        .collect();
    let mut rows_examined = recorded_first_ids(&mut engine, cfg.vocab, first_ids);
    rows_examined += equivalence_cell(&mut engine, &long, geom);

    // ── The census: loud, and non-vacuous by assertion ─────────────────────────────────────
    assert!(rows_examined > 2 * dense_ceiling, "examined rows");
    let chunked_rows = rows_examined - long.len() - NGRAM_PROMPT.len() - BENCH_PROMPT.len();
    eprintln!(
        "qwen_prefill: {} ({} layers, hidden {}, {} heads, top_k {}): examined \
         {rows_examined} prompt rows ({} sequential, {chunked_rows} \
         chunked across C={} and C=512, {} chunk seams), dense ceiling {dense_ceiling}, \
         R={}, zero differing logits",
        cfg.model_type,
        cfg.n_layers,
        cfg.hidden,
        cfg.n_heads,
        cfg.top_k,
        long.len(),
        rivoli_engine::qwen::geometry::PREFILL_CHUNK,
        long.len().div_ceil(512) - 1,
        rivoli_engine::qwen::geometry::PREFILL_ROWS,
    );
}

#[test]
fn chunked_prefill_is_bitwise_the_sequential_walk_on_the_shipped_artifact() {
    let Ok(dir) = std::env::var("RIVOLI_QWEN_ARTIFACT") else {
        eprintln!(
            "qwen_prefill: SKIP — RIVOLI_QWEN_ARTIFACT is unset; this gate needs the converted \
             artifact (its FP8 experts) and the sequential reference arm"
        );
        return;
    };
    let cfg = QwenConfig::load(&dir).expect("Qwen3.8-Flash-Next config");
    score(&dir, &cfg.text, Some([NGRAM_FIRST_ID, BENCH_FIRST_ID]));
}

#[test]
fn chunked_prefill_is_bitwise_the_sequential_walk_on_the_qwen4_moe_artifact() {
    let Some(dir) = std::env::var(MEMBER_ARTIFACT)
        .ok()
        .filter(|v| !v.is_empty())
    else {
        live::skip_unless_required(
            "qwen_prefill on Qwen4-35B-A3B",
            MEMBER_ARTIFACT,
            MEMBER_REQUIRED,
            "its chunked and sequential prefill rows",
        );
        return;
    };
    live::require_probe(MEMBER_ARTIFACT, dir.as_ref(), "manifest.json");
    let cfg = Qwen4MoeConfig::load(&dir).expect("Qwen4-35B-A3B config");
    score(&dir, &cfg.text, None);
}
