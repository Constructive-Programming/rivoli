//! trace_union — how many distinct experts a k-row verify step would read, from a `--trace` v2
//! capture of a SERIAL greedy decode.
//!
//! Speculative decoding verifies k drafted tokens in one forward. The dense weights are then read
//! once, but each layer visit reads the UNION of the k rows' routed experts, and on Inkling 2 Mini
//! the experts are ~1.6 GB of a serial token's reads (`docs/investigations/inkling-drafting.md`,
//! D1). So the union over k consecutive tokens, per visit, is the term that decides whether a
//! k-row step costs less than k serial steps (P5) — and it is measurable today, from the routing
//! the serial decode already chose, with no batched forward. A serial trace prices exactly the
//! verify step that accepts all k drafts: a rejected row is fed a wrong draft token, its routing
//! is not in any serial trace, and with rejections the real union is unmeasured.
//!
//! Every window of k consecutive decoded tokens is scored (sliding, not tiled: a verify step can
//! start at any position). The counts it examined are printed beside every figure, and a figure
//! over zero windows is an error rather than a zero.

use anyhow::{Context, Result, ensure};
use clap::Parser;
use std::collections::HashSet;

// NOTE: doc comments on the FIELDS below are USER-FACING — clap renders them as `--help`.
#[derive(Parser)]
#[command(about = "Per-visit expert union over k consecutive tokens of a --trace v2 capture")]
struct Args {
    /// The `--trace` v2 file of a serial greedy decode.
    trace: String,
    /// Layer visits per token: the routed layers one token passes through, loop passes counted
    /// (Inkling 2 Mini: 48 = 6 + 3 x 12 + 6; Small: its layer count).
    #[arg(long)]
    visits: usize,
    /// Leading tokens to drop before windowing — the prompt, so only decoded positions count.
    #[arg(long, default_value_t = 0)]
    skip: usize,
    /// Largest window; every k in 2..=max-k is reported.
    #[arg(long, default_value_t = 8)]
    max_k: usize,
}

fn main() -> Result<()> {
    let a = Args::parse();
    let text = std::fs::read_to_string(&a.trace).with_context(|| format!("read {}", a.trace))?;
    let all = tokens(&text, a.visits)?;
    ensure!(
        a.skip < all.len(),
        "--skip {} leaves no tokens of the {} captured",
        a.skip,
        all.len()
    );
    ensure!(a.max_k >= 2, "--max-k {} scores no window width", a.max_k);
    let toks = &all[a.skip..];
    let one = union(toks, 1);
    println!(
        "trace_union: {} tokens captured, {} skipped, {} scored x {} visits = {} (token, visit) \
         selections, {:.3} experts per selection",
        all.len(),
        a.skip,
        toks.len(),
        a.visits,
        one.pairs,
        one.mean
    );
    println!("k  windows  pairs  mean_union  max  x_one_row  of_k_serial");
    for k in 2..=a.max_k {
        let u = union(toks, k);
        ensure!(
            u.windows > 0,
            "k={k}: zero windows over {} scored tokens — nothing examined",
            toks.len()
        );
        println!(
            "{k}  {}  {}  {:.3}  {}  {:.3}  {:.3}",
            u.windows,
            u.pairs,
            u.mean,
            u.max,
            u.mean / one.mean,
            u.mean / (k as f64 * one.mean)
        );
    }
    Ok(())
}

/// `toks[token][visit]` = the experts that visit selected, as `expert_key`s.
type Tokens = Vec<Vec<Vec<u32>>>;

/// One line's demand keys: the selected experts, before the `|` that opens the candidate window.
fn demand(line: &str) -> Result<Vec<u32>> {
    let head = line.split_once('|').map_or(line, |(h, _)| h);
    let keys = head
        .split_whitespace()
        .map(|t| {
            t.parse::<u32>()
                .with_context(|| format!("bad expert key {t:?}"))
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        !keys.is_empty(),
        "a trace line with no selected experts: {line:?}"
    );
    Ok(keys)
}

/// The smallest period of the per-line layer labels — one token's visit schedule. A looped
/// schedule (Mini: 0..6, then 6..18 three times, then 18..24) has no shorter period, so this is
/// the visit count, and a `--visits` that is a MULTIPLE of it is caught here where a mere
/// "labels repeat every `visits` lines" check would accept it.
fn period(labels: &[u32]) -> usize {
    (1..labels.len())
        .find(|&p| {
            labels.len().is_multiple_of(p) && labels.iter().zip(&labels[p..]).all(|(a, b)| a == b)
        })
        .unwrap_or(labels.len())
}

/// Split the capture into tokens of `visits` lines, refusing a capture whose layer-label period is
/// not `visits` — what a wrong `--visits` or a short capture looks like, either of which would
/// silently mis-assign every window.
///
/// ponytail: the v2 line format is parsed here a second time, apart from its writer
/// (`rivoli_engine::routed::trace::write_trace`), because that module exists only in the rocm
/// build and this reader must run deviceless; the header check below is what reddens on a
/// format bump. Share the parser if the writer ever leaves the rocm gate.
fn tokens(text: &str, visits: usize) -> Result<Tokens> {
    let header = text.lines().next().unwrap_or_default();
    let top_k: usize = header
        .strip_prefix("# rivoli-trace v2 top_k=")
        .and_then(|r| r.split_whitespace().next())
        .and_then(|n| n.parse().ok())
        .with_context(|| format!("not a --trace v2 capture: header {header:?}"))?;
    let lines = text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .map(demand)
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        lines.iter().all(|l| l.len() == top_k),
        "a line whose selection is not the header's top_k={top_k}"
    );
    ensure!(
        visits > 0 && lines.len().is_multiple_of(visits),
        "{} trace lines is not a whole number of {visits}-visit tokens — a short capture or a \
         wrong --visits",
        lines.len()
    );
    // `expert_key` packs the stored layer in the high half of every key.
    let labels: Vec<u32> = lines.iter().map(|l| l[0] >> 16).collect();
    let found = period(&labels);
    ensure!(
        found == visits,
        "this capture's layer schedule repeats every {found} lines, not --visits {visits}"
    );
    Ok(lines.chunks(visits).map(<[_]>::to_vec).collect())
}

/// The union statistics for one window width, with the counts they were computed over.
struct Union {
    windows: usize,
    pairs: usize,
    mean: f64,
    max: usize,
}

/// Every window of `k` consecutive tokens, every visit: the size of the union of selections.
fn union(toks: &[Vec<Vec<u32>>], k: usize) -> Union {
    let windows = (toks.len() + 1).saturating_sub(k);
    let (mut sum, mut max, mut pairs) = (0usize, 0usize, 0usize);
    let mut set = HashSet::new();
    for start in 0..windows {
        let win = &toks[start..start + k];
        for v in 0..win[0].len() {
            set.clear();
            set.extend(win.iter().flat_map(|t| t[v].iter().copied()));
            sum += set.len();
            max = max.max(set.len());
            pairs += 1;
        }
    }
    Union {
        windows,
        pairs,
        mean: sum as f64 / pairs as f64,
        max,
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used)] // a harness that cannot parse its own fixture should panic
    use super::*;

    /// A v2 capture: `sel(token, visit)` gives each line's experts. The visit schedule is
    /// loop-shaped like Mini's — layer 0, the core 1..3 twice, then 3 — so it has no sub-period.
    const SCHEDULE: [u32; 6] = [0, 1, 2, 1, 2, 3];

    fn capture(n_tok: usize, sel: impl Fn(usize, usize) -> Vec<u32>) -> String {
        let mut s = format!("# rivoli-trace v2 top_k={} window=32\n", sel(0, 0).len());
        for t in 0..n_tok {
            for (v, &l) in SCHEDULE.iter().enumerate() {
                let keys: Vec<String> = sel(t, v)
                    .iter()
                    .map(|e| ((l << 16) | e).to_string())
                    .collect();
                s += &format!("{} | {}:0.5\n", keys.join(" "), keys[0]);
            }
        }
        s
    }

    /// The two bounds: identical routing unions to one row's 2 experts, disjoint routing to k
    /// rows' worth. Over 5 tokens and 6 visits, k = 4 has 2 windows and k = 3 has 3.
    #[test]
    fn union_spans_one_row_to_k_rows() {
        let same = |_: usize, _: usize| vec![1, 2];
        let disjoint = |t: usize, _: usize| vec![2 * t as u32, 2 * t as u32 + 1];
        for (text, k, want) in [
            (capture(5, same), 4, (2, 12, 2.0, 2)),
            (capture(5, disjoint), 3, (3, 18, 6.0, 6)),
        ] {
            let u = union(&tokens(&text, 6).unwrap(), k);
            assert_eq!((u.windows, u.pairs, u.mean, u.max), want, "k={k}");
        }
    }

    /// Overlap is counted per VISIT: token t+1 picks at visit v what token t picked at visit v+1,
    /// so a per-token union would see total overlap where every visit has none.
    #[test]
    fn union_is_per_visit_not_per_token() {
        let toks = tokens(&capture(2, |t, v| vec![(t + v) as u32]), 6).unwrap();
        assert_eq!(union(&toks, 2).mean, 2.0);
    }

    #[test]
    fn too_few_tokens_examine_nothing() {
        let toks = tokens(&capture(2, |_, _| vec![1]), 6).unwrap();
        assert_eq!(union(&toks, 3).windows, 0);
    }

    #[test]
    fn a_short_capture_is_refused() {
        let mut text = capture(3, |_, _| vec![1]);
        text.truncate(text.trim_end().rfind('\n').unwrap() + 1);
        assert!(
            tokens(&text, 6)
                .unwrap_err()
                .to_string()
                .contains("whole number")
        );
    }

    /// 24 lines divide by 3, 6 and 12, so only the period check can refuse a too-short count
    /// (3) and a MULTIPLE of the true one (12) while accepting the true 6.
    #[test]
    fn a_wrong_visit_count_is_refused() {
        let text = capture(4, |_, _| vec![1]);
        assert!(tokens(&text, 6).is_ok());
        for wrong in [3, 12] {
            let err = tokens(&text, wrong).unwrap_err().to_string();
            assert!(err.contains("repeats every 6 lines"), "{wrong}: {err}");
        }
    }

    #[test]
    fn a_file_that_is_not_a_v2_capture_is_refused() {
        let text = capture(2, |_, _| vec![1]);
        assert!(tokens(&text.replacen("v2", "v1", 1), 6).is_err());
        assert!(tokens(&text.replacen("top_k=1", "top_k=2", 1), 6).is_err());
    }

    #[test]
    fn the_candidate_window_is_not_counted() {
        assert_eq!(
            demand("65537 65538 | 65539:0.9 65540:0.1").unwrap(),
            [65537, 65538]
        );
    }
}
