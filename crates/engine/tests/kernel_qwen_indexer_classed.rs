//! The QSA indexer's block keys and scores against the classed goldens' prefill: layer 3, whose
//! widths and key count are the member's own.
//!
//! The 17-token prompt closes four blocks. The reference's fifth group is a zero-padded tail that
//! the engine never pools, so every target is cut to the four complete blocks.

mod kernel_qwen_harness;

use kernel_qwen_harness as h;

// The sibling suite's oracles and launch sequence, so both members are scored by one arithmetic.
#[path = "common/indexer_launch.rs"]
mod indexer_launch;
use indexer_launch::{Pool, Score, block_scores, pool_norm, rope_rows};

// `duplicate_mod`: the harness already loads `common/scoring.rs`, which the umbrella loads again.
#[cfg(feature = "rocm")]
#[allow(clippy::duplicate_mod)]
mod common;

const TOKENS: usize = 17;
/// `indexer_compress_ratio`, `indexer_n_heads` and `indexer_head_dim`.
const RATIO: usize = 4;
const HEADS: usize = 4;
const DIM: usize = 26;
/// Complete blocks, and the groups the reference emits with the padded tail.
const BLOCKS: usize = TOKENS / RATIO;
const GROUPS: usize = TOKENS.div_ceil(RATIO);

/// The worst the three targets read over both draws on the host, measured 2026-12-22 in f64 on the
/// vendored bytes.
const WORST: f32 = 1.4499e-7;

/// One captured indexer call: what the pipeline reads and the three records it has to reproduce.
struct Site {
    /// `[TOKENS][DIM]` raw keys: the last [`DIM`] columns of each `index_qk_proj` row.
    keys: Vec<f32>,
    /// The norm weight as the kernel takes it, `1 + w`.
    weight: Vec<f32>,
    /// `[TOKENS][HEADS][DIM]` roped queries.
    queries: Vec<f32>,
    /// Pooled keys, roped block keys and scores, each cut to the complete blocks.
    targets: [(String, Vec<f32>); 3],
}

fn sites(d: &h::classed::ClassedDraw) -> Vec<Site> {
    let site = |(layer, call): (&str, usize)| {
        let x = format!("{layer}.self_attn.indexer");
        let qk = d.flat(
            &format!("{x}.index_qk_proj.out#{call}"),
            TOKENS * (HEADS + 1) * DIM,
        );
        let weight = d.param(&format!("{x}.k_layernorm.weight"), DIM);
        let complete = |part: &str| {
            let record = format!("{x}.{part}#{call}");
            let want = d.flat(&record, GROUPS * DIM)[..BLOCKS * DIM].to_vec();
            (record, want)
        };
        let scores = format!("{x}.select.in.scores#{call}");
        let want_scores = d
            .flat(&scores, TOKENS * GROUPS)
            .chunks_exact(GROUPS)
            .flat_map(|row| row[..BLOCKS].to_vec())
            .collect();
        Site {
            keys: qk
                .chunks_exact((HEADS + 1) * DIM)
                .flat_map(|row| row[HEADS * DIM..].to_vec())
                .collect(),
            weight: weight.iter().map(|w| 1.0 + w).collect(),
            queries: d.flat(&format!("{x}.rope_q.out#{call}"), TOKENS * HEADS * DIM),
            targets: [
                complete("k_layernorm.out"),
                complete("rope_group_k.out"),
                (scores, want_scores),
            ],
        }
    };
    d.sites(".self_attn.indexer.k_layernorm.out")
        .into_iter()
        .map(site)
        .collect()
}

/// Each block's first token position.
fn block_starts() -> Vec<usize> {
    (0..BLOCKS).map(|block| block * RATIO).collect()
}

fn rotary(d: &h::classed::ClassedDraw) -> h::Rotary {
    h::Rotary {
        rd: d.rotary_width(),
        theta: d.rope_theta(),
    }
}

/// Hold the three results, in [`Site::targets`]' order.
fn hold(d: &h::classed::ClassedDraw, at: &str, site: &Site, got: [Vec<f32>; 3]) {
    for ((record, want), got) in site.targets.iter().zip(&got) {
        d.bar(record, WORST).site(at).hold(record, got, want);
    }
}

#[test]
fn the_host_block_keys_and_scores_match_the_classed_goldens() {
    for d in h::classed::draws("prefill") {
        for site in sites(&d) {
            let pooled = pool_norm(&site.keys, &site.weight, (RATIO, BLOCKS), Pool::Reference);
            let keys = rope_rows(&pooled, &block_starts(), rotary(&d));
            let scores = site
                .queries
                .chunks_exact(HEADS * DIM)
                .flat_map(|q| block_scores(q, &keys, DIM, Score::Reference))
                .collect();
            hold(&d, d.label, &site, [pooled, keys, scores]);
        }
    }
}

#[cfg(feature = "rocm")]
#[test]
fn the_device_block_keys_and_scores_match_the_classed_goldens() {
    use common::{back, dev, f32b, f32v, stream};
    use indexer_launch::device::{pool_keys, rope_block_keys, score_blocks};
    use rivoli_backend::abi::ScoreDims;

    let s = stream();
    for d in h::classed::draws("prefill") {
        for site in sites(&d) {
            let mut kbar = pool_keys(&s, &site.keys, &site.weight, RATIO);
            let pooled = f32v(&back(&kbar));
            rope_block_keys(&mut kbar, DIM, &block_starts(), rotary(&d));
            let keys = f32v(&back(&kbar));
            let dims = ScoreDims {
                s: TOKENS,
                n_comp: BLOCKS,
                heads: HEADS,
                hd: DIM,
            };
            let scores = score_blocks(&s, &dev(&f32b(&site.queries)), &kbar, dims);
            let at = format!("device {}", d.label);
            hold(&d, &at, &site, [pooled, keys, scores]);
        }
    }
}
