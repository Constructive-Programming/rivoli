//! QSA attention's query-to-KV head grouping, scored against the classed goldens at the member's
//! ratio of 8 query heads to a KV head.
//!
//! The engine attends through two launchers and both are scored on the operands it hands them:
//! * a decoded token runs `gqa_attend` over its visible K/V rows made contiguous, one query row at
//!   `start_pos = visible - 1`;
//! * a prefill tile runs `gqa_selected_attend` over the whole cache and each row's block ids.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.

#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod kernel_qwen_harness;

// The shared host softmax, by path because this suite's host half runs without `rocm` and declares
// `common` only with it. `dead_code`: the file serves many suites and this one needs three items.
#[allow(dead_code)]
#[path = "common/reference.rs"]
mod reference;

use kernel_qwen_harness::classed::{ClassedDraw, draws};
use kernel_qwen_harness::rel;
use reference::{AttendCase, AttendSpan, attend_head};

const PART: &str = ".self_attn.attention.out.0";

/// The prefill goldens' prompt length; every record's element count is checked against it.
const TOKENS: usize = 17;

/// The sibling model's query heads per KV head, 24 over 2.
const SIBLING_GROUP: usize = 12;

/// The worst [`host`] reads over both draws of both runs, measured 2026-12-22 in fp32 numpy on the
/// vendored bytes. The row's tolerance is 2.30e-5.
const WORST: f32 = 3.1804e-7;

/// One captured attention call, in the engine's layouts.
struct Site {
    /// The record the output is held to.
    out: String,
    hq: usize,
    hkv: usize,
    d: usize,
    /// `[row][hq][d]`.
    q: Vec<f32>,
    /// `[position][hkv][d]`.
    k: Vec<f32>,
    v: Vec<f32>,
    /// The positions each query row attends, ascending.
    visible: Vec<Vec<usize>>,
}

/// The reference's `[head][position][d]` as the engine's `[position][head][d]`.
fn by_position(x: &[f32], heads: usize, d: usize) -> Vec<f32> {
    let n = x.len() / (heads * d);
    (0..n)
        .flat_map(|p| (0..heads).flat_map(move |head| &x[(head * n + p) * d..][..d]))
        .copied()
        .collect()
}

impl Site {
    /// Call `call` of `layer`: `rows` query rows over a cache of `len` positions.
    fn of(d: &ClassedDraw, (layer, call): (&str, usize), [rows, len]: [usize; 2]) -> Self {
        let (hq, hkv) = (d.c("num_attention_heads"), d.c("num_key_value_heads"));
        let hd = d.c("head_dim");
        let input = |name: &str, n: usize| {
            d.flat(&format!("{layer}.self_attn.attention.in.{name}#{call}"), n)
        };
        let cache = |name: &str| by_position(&input(name, hkv * len * hd), hkv, hd);
        let attended =
            |mask: &[f32]| -> Vec<usize> { (0..len).filter(|p| mask[*p] == 0.0).collect() };
        Self {
            out: format!("{layer}{PART}#{call}"),
            hq,
            hkv,
            d: hd,
            q: by_position(&input("query", hq * rows * hd), hq, hd),
            k: cache("key"),
            v: cache("value"),
            visible: input("attention_mask", rows * len)
                .chunks_exact(len)
                .map(attended)
                .collect(),
        }
    }

    /// The K and V rows at `positions`, made contiguous.
    fn gathered(&self, positions: &[usize]) -> [Vec<f32>; 2] {
        let width = self.hkv * self.d;
        [&self.k, &self.v].map(|cache| {
            positions
                .iter()
                .flat_map(|p| &cache[p * width..][..width])
                .copied()
                .collect()
        })
    }
}

/// Run `check` on every attention call of both draws of `run`, `"decode"` or `"prefill"`.
fn each_site(run: &str, check: impl Fn(&ClassedDraw, &Site)) {
    for d in draws(run) {
        for (layer, call) in d.sites(PART) {
            let extent = match run {
                "decode" => [1, d.decode_positions().start + call + 1],
                _ => [TOKENS; 2],
            };
            check(&d, &Site::of(&d, (layer, call), extent));
        }
    }
}

/// Every query row's output `[row][hq][d]`, `group` query heads reading each KV head.
fn host(s: &Site, group: usize) -> Vec<f32> {
    let row = |(r, seen): (usize, &Vec<usize>)| -> Vec<f32> {
        let [k, v] = s.gathered(seen);
        let case = AttendCase {
            q: &s.q,
            k: &k,
            v: &v,
            hkv: s.hkv,
            d: s.d,
        };
        let head = |head: usize| {
            let span = AttendSpan {
                n: r * s.hq + head,
                kvh: head / group,
                span: (0, seen.len() - 1),
            };
            attend_head(&case, span)
        };
        (0..s.hq).flat_map(head).collect()
    };
    s.visible.iter().enumerate().flat_map(row).collect()
}

/// The member's grouping reproduces every golden, and the sibling's on the same operands does not:
/// at 12 to one, query heads 8 to 11 read the other KV head.
#[test]
fn the_host_attention_scores_at_the_members_group_only() {
    for run in ["decode", "prefill"] {
        each_site(run, |d, s| {
            d.hold(&s.out, &host(s, s.hq / s.hkv), WORST);
            let want = d.flat(&s.out, s.q.len());
            d.bar(&s.out, WORST).site(d.label).separates(
                "the sibling's query:KV ratio",
                rel(&host(s, SIBLING_GROUP), &want),
            );
        });
    }
}

// Under `rocm` this loads `scoring.rs` and `reference.rs` a second time; each is one file on disk.
#[cfg(feature = "rocm")]
#[allow(clippy::duplicate_mod)]
mod common;

#[cfg(feature = "rocm")]
mod device {
    use super::common::{AttendIo, attend_launch, back, dev, f32b, f32v, ok, zeros};
    use super::reference::attn_scale;
    use super::{Site, WORST, each_site};
    use rivoli_backend::hip::{launch_gqa_attend, launch_gqa_selected_attend};
    use rivoli_engine::device::as_le_bytes;

    /// Rows per prefill launch: short of the prompt, so that two of the three tiles start past
    /// position 0.
    const TILE: usize = 8;

    /// A decoded token's launch, as `QsaDeviceState::step_token` makes it.
    fn attend_token(s: &Site) -> Vec<f32> {
        let [seen] = s.visible.as_slice() else {
            panic!("{}: a decode call has one query row", s.out);
        };
        let q = dev(&f32b(&s.q));
        let [k, v] = s.gathered(seen).map(|rows| dev(&f32b(&rows)));
        let mut out = zeros(s.q.len() * size_of::<f32>());
        let dims = [s.hq, s.hkv, s.d, 1, seen.len() - 1, 0, 0];
        // SAFETY: `q` and `out` hold one `hq * d` row, `k` and `v` hold `start_pos + 1` rows of
        // `hkv * d`, no two alias, and all live past the join in `back`.
        let launched = unsafe {
            let io = AttendIo::new(&q, &k, &v, &mut out);
            attend_launch(launch_gqa_attend, io, dims, attn_scale(s.d))
        };
        ok(launched, "gqa_attend");
        f32v(&back(&out))
    }

    /// The complete blocks query row `pos` attends, ascending and padded to `topk` ids.
    fn block_ids(s: &Site, pos: usize, [ratio, topk]: [usize; 2]) -> Vec<u32> {
        let complete = (pos + 1) / ratio;
        let mut ids: Vec<u32> = (0..complete)
            .filter(|block| s.visible[pos].contains(&(block * ratio)))
            .map(|block| block as u32)
            .collect();
        assert_eq!(ids.len(), complete.min(topk), "{}: row {pos}", s.out);
        ids.resize(topk, 0);
        ids
    }

    /// The prefill launch for the tile at `pos0`, as `QsaDeviceState::step_tile` makes it: the
    /// cache already holds every row, later ones included.
    fn attend_tile(s: &Site, pos0: usize, [ratio, topk]: [usize; 2]) -> Vec<f32> {
        let rows = TILE.min(s.visible.len() - pos0);
        let width = s.hq * s.d;
        let ids: Vec<u32> = (pos0..pos0 + rows)
            .flat_map(|pos| block_ids(s, pos, [ratio, topk]))
            .collect();
        let q = dev(&f32b(&s.q[pos0 * width..][..rows * width]));
        let [k, v] = [&s.k, &s.v].map(|cache| dev(&f32b(cache)));
        let blocks = dev(as_le_bytes(&ids));
        let mut out = zeros(rows * width * size_of::<f32>());
        // SAFETY: `q` and `out` hold `rows * hq * d` f32, `k` and `v` every position up to the
        // tile's last, `blocks` `rows * topk` ids of complete blocks; no two alias, and all live
        // past the join in `back`.
        let launched = unsafe {
            launch_gqa_selected_attend(
                q.ptr().cast(),
                k.ptr().cast(),
                v.ptr().cast(),
                blocks.ptr().cast(),
                s.hq,
                s.hkv,
                s.d,
                rows,
                pos0,
                ratio,
                topk,
                attn_scale(s.d),
                out.ptr_mut().cast(),
                std::ptr::null_mut(),
            )
        };
        ok(launched, "gqa_selected_attend");
        f32v(&back(&out))
    }

    #[test]
    fn the_decode_launch_groups_heads_as_the_member_does() {
        each_site("decode", |d, s| d.hold(&s.out, &attend_token(s), WORST));
    }

    #[test]
    fn the_prefill_launch_groups_heads_as_the_member_does() {
        each_site("prefill", |d, s| {
            let ratio = d.c("indexer_compress_ratio");
            let select = [ratio, d.c("indexer_budget") / ratio];
            let got: Vec<f32> = (0..s.visible.len())
                .step_by(TILE)
                .flat_map(|pos0| attend_tile(s, pos0, select))
                .collect();
            d.hold(&s.out, &got, WORST);
        });
    }
}
