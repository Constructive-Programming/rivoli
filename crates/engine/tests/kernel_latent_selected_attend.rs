//! `launch_latent_selected_attend`: absorbed queries over selected groups of one shared bf16 latent
//! cache, scored against an f64 oracle that finds each row's tokens by testing every position.
//!
//! **Tolerance.** [`Kind::floor`] is the operator's own fp32 floor: [`attend_f32`] against
//! [`attend_f64`], the same formula in both types, worst `max|err| / max|want|` of any (row, head)
//! over [`cases`], 64 seeds and the engine's full shape. Recorded 2026-12-25, before the kernel existed. The bar is ten
//! times it at two significant figures, the K3 kernel table's rule, and
//! [`the_bars_follow_from_the_fp32_floor`] re-measures it on every run.
//!
//! **Adversarial.** A group no row selects and every token past the last row are bf16 NaN, an id
//! slot past a row's count is `u32::MAX`, and the logits come at three sizes ([`Kind`]).
//! [`every_defect_clears_its_bar`] shows, without a device, that the fixtures separate what the
//! kernel could get wrong.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

mod common;
use common::{Got, Mix, Want, worst_rel};
use rivoli_core::num::{bf16_to_f32, f32_to_bf16};
use std::collections::HashSet;

const D: usize = 512;
const RATIO: usize = 4;
const SCALE: f32 = 0.0625;
const NAN_BF16: u16 = 0x7fc0;
/// NaN tokens after the last row's own, for a read past its limit to find.
const PAST: usize = 40;

/// How large the logits are.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Kind {
    /// A standard deviation near 6: many tokens share the weight.
    Spread,
    /// Near 50, so a few tokens in the hundreds take it all.
    Sharp,
    /// `Spread` plus 4096, or minus it in the odd heads: `exp` of a raw logit is infinite or zero.
    Offset,
}

impl Kind {
    const ALL: [Kind; 3] = [Kind::Spread, Kind::Sharp, Kind::Offset];

    /// `(floor, bar)`, see the module note.
    fn floor(self) -> (f32, f32) {
        match self {
            Kind::Spread => (1.4390e-5, 1.4e-4),
            Kind::Sharp => (7.1798e-5, 7.2e-4),
            Kind::Offset => (5.7650e-3, 5.8e-2),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Case {
    kind: Kind,
    heads: usize,
    rows: usize,
    pos0: usize,
    topk: usize,
    seed: u64,
    /// Every how many heads one is scored.
    head_step: usize,
}

/// A case's operands and the groups each row selects.
struct Draw {
    c: Case,
    q: Vec<f32>,
    /// `[tokens + PAST][D]`, and the same widened.
    cache: Vec<u16>,
    wide: Vec<f32>,
    groups: Vec<Vec<usize>>,
}

/// `need` of `0..n` ascending, each subset equally likely.
fn sample(m: &mut Mix, n: usize, need: usize) -> Vec<usize> {
    let mut left = need.min(n);
    (0..n)
        .filter(|g| {
            let take = m.next() % ((n - g) as u64) < left as u64;
            left -= usize::from(take);
            take
        })
        .collect()
}

impl Case {
    fn draw(self) -> Draw {
        let mut m = Mix(self.seed);
        let gain = if self.kind == Kind::Sharp { 64.0 } else { 8.0 };
        let tokens = self.pos0 + self.rows;
        let mut d = Draw {
            c: self,
            q: (0..self.rows * self.heads * D)
                .map(|_| m.unit() * gain)
                .collect(),
            cache: (0..tokens * D)
                .map(|_| f32_to_bf16(m.unit() * 1.7))
                .collect(),
            wide: Vec::new(),
            groups: (0..self.rows)
                .map(|r| sample(&mut m, (self.pos0 + r + 1) / RATIO, self.topk))
                .collect(),
        };
        if self.kind == Kind::Offset {
            d.offset_logits();
        }
        d.poison_unread();
        d.wide = d.cache.iter().map(|&b| bf16_to_f32(b)).collect();
        d
    }
}

impl Draw {
    /// Column 0 adds 4096 to every logit of an even head and takes it from an odd one's.
    fn offset_logits(&mut self) {
        for (head, row) in self.q.chunks_mut(D).enumerate() {
            row[0] = if head % 2 == 0 { 65536.0 } else { -65536.0 };
        }
        self.cache
            .iter_mut()
            .step_by(D)
            .for_each(|l| *l = f32_to_bf16(1.0));
    }

    /// NaN in every token no row attends, and in [`PAST`] more.
    fn poison_unread(&mut self) {
        let read: HashSet<usize> = (0..self.c.rows).flat_map(|r| self.attended(r)).collect();
        self.cache
            .resize((self.c.pos0 + self.c.rows + PAST) * D, NAN_BF16);
        let rows = self.cache.chunks_mut(D).enumerate();
        rows.filter(|(p, _)| !read.contains(p))
            .for_each(|(_, row)| row.fill(NAN_BF16));
    }

    /// The positions row `r` attends: of those up to its own, a token of a complete group when the
    /// group is selected, and every token of the unfinished group.
    fn attended(&self, r: usize) -> Vec<usize> {
        let pos = self.c.pos0 + r;
        (0..=pos)
            .filter(|p| {
                let last_of_group = p / RATIO * RATIO + RATIO - 1;
                last_of_group > pos || self.groups[r].contains(&(p / RATIO))
            })
            .collect()
    }

    fn query(&self, r: usize, head: usize) -> &[f32] {
        &self.q[(r * self.c.heads + head) * D..][..D]
    }

    fn want(&self, r: usize, head: usize) -> Vec<f32> {
        attend_f64(self.query(r, head), &self.wide, &self.attended(r), SCALE)
    }
}

/// `softmax(scale * q . L_p) . L` over `at`, in `$t`, every sum in index order.
macro_rules! attend {
    ($name:ident, $t:ty) => {
        fn $name(q: &[f32], latents: &[f32], at: &[usize], scale: f32) -> Vec<f32> {
            let wide = |x: &f32| <$t>::from(*x);
            let row = |p: &usize| &latents[p * D..][..D];
            let logit = |p: &usize| -> $t {
                let dot: $t = q.iter().zip(row(p)).map(|(a, b)| wide(a) * wide(b)).sum();
                dot * wide(&scale)
            };
            let s: Vec<$t> = at.iter().map(logit).collect();
            let top = s.iter().copied().fold(<$t>::NEG_INFINITY, <$t>::max);
            let e: Vec<$t> = s.iter().map(|s| (s - top).exp()).collect();
            let sum: $t = e.iter().sum();
            let mut out = vec![0.0; D];
            for (p, e) in at.iter().zip(&e) {
                let w = e / sum;
                out.iter_mut()
                    .zip(row(p))
                    .for_each(|(o, l)| *o += w * wide(l));
            }
            out.into_iter().map(|o: $t| o as f32).collect()
        }
    };
}
attend!(attend_f64, f64);
attend!(attend_f32, f32);

/// The engine's shape past its budget: 512 of 703 groups, then an unfinished group of 0 to 3
/// tokens. One head of each workgroup is scored.
const FULL: Case = Case {
    kind: Kind::Spread,
    heads: 64,
    rows: 4,
    pos0: 2811,
    topk: 512,
    seed: 0xF511,
    head_step: 21,
};

/// Tiles from no complete group (1 to 3 tokens) to 37 of them, starting before, on and after a group
/// boundary and the boundary of a 16-token load, at 1 to 8 rows, where a `topk` of 512 is never
/// filled; then [`FULL`].
fn cases() -> Vec<Case> {
    const POS0: [usize; 11] = [0, 1, 2, 3, 6, 7, 12, 15, 62, 63, 140];
    (0..64)
        .map(|s| Case {
            kind: Kind::ALL[s % 3],
            heads: [16, 32, 64, 16, 16][s % 5],
            rows: s % 8 + 1,
            pos0: POS0[s % 11],
            topk: [512, 4, 9, 1][s / 8 % 4],
            seed: 0xA77E + s as u64,
            head_step: 1,
        })
        .chain([FULL])
        .collect()
}

/// The worst relative error of `got(r, head)` over every row and head of `d`.
fn worst(d: &Draw, got: impl Fn(usize, usize) -> Vec<f32>) -> f32 {
    let heads = (0..d.c.heads).step_by(d.c.head_step);
    let site = |r| heads.clone().map(move |head| (r, head));
    (0..d.c.rows)
        .flat_map(site)
        .map(|(r, head)| worst_rel(Got(&got(r, head)), Want(&d.want(r, head))))
        .fold(0.0, f32::max)
}

/// The operator's fp32 floor over the cases of `kind`.
fn fp32_floor(kind: Kind) -> f32 {
    let draws = cases()
        .into_iter()
        .filter(|c| c.kind == kind)
        .map(Case::draw);
    let worsts: Vec<f32> = draws
        .map(|d| {
            worst(&d, |r, head| {
                attend_f32(d.query(r, head), &d.wide, &d.attended(r), SCALE)
            })
        })
        .collect();
    assert!(worsts.len() >= 2, "{kind:?}: one draw is not a floor");
    let floor = worsts.iter().copied().fold(0.0, f32::max);
    println!("{kind:?}: floor {floor:.4e} over {} draws", worsts.len());
    floor
}

#[test]
fn the_bars_follow_from_the_fp32_floor() {
    let measured = Kind::ALL.map(fp32_floor);
    for (kind, measured) in Kind::ALL.into_iter().zip(measured) {
        let (floor, bar) = kind.floor();
        assert!(
            (0.98..1.02).contains(&(measured / floor)),
            "{kind:?}: measured {measured:e}, recorded {floor:e}"
        );
        assert!((9.5..=10.6).contains(&(bar / floor)), "{kind:?}: {bar:e}");
    }
}

/// What a kernel could do instead, as the `(positions, head, scale)` it would use.
type Defect = fn(&Draw, usize, usize) -> (Vec<usize>, usize, f32);

const DEFECTS: [(&str, Defect); 7] = [
    ("the unfinished group is dropped", |d, r, head| {
        let whole = (d.c.pos0 + r + 1) / RATIO * RATIO;
        let at = d.attended(r).into_iter().filter(|&p| p < whole).collect();
        (at, head, SCALE)
    }),
    ("the first selected group is dropped", |d, r, head| {
        let first = d.groups[r].first().copied();
        let at = d.attended(r).into_iter();
        let at = at.filter(|p| Some(p / RATIO) != first).collect();
        (at, head, SCALE)
    }),
    ("the row's own token is dropped", |d, r, head| {
        let mut at = d.attended(r);
        at.pop();
        (at, head, SCALE)
    }),
    ("the next token is seen", |d, r, head| {
        let mut at = d.attended(r);
        at.extend((r + 1 < d.c.rows).then_some(d.c.pos0 + r + 1));
        (at, head, SCALE)
    }),
    ("every row reads row 0's groups", |d, _, head| {
        (d.attended(0), head, SCALE)
    }),
    ("a head reads its neighbour's query", |d, r, head| {
        (d.attended(r), head ^ 1, SCALE)
    }),
    ("the scale is the latent width's", |d, r, head| {
        (d.attended(r), head, 1.0 / (D as f32).sqrt())
    }),
];

/// The weakest worst-error a defect leaves on the `draws` whose tokens, query or scale it changes.
fn weakest(draws: &[Draw], (what, defect): (&str, Defect)) -> f32 {
    let changes = |d: &&Draw| (0..d.c.rows).any(|r| defect(d, r, 0) != (d.attended(r), 0, SCALE));
    let moved: Vec<f32> = draws
        .iter()
        .filter(changes)
        .map(|d| {
            worst(d, |r, head| {
                let (at, head, scale) = defect(d, r, head);
                attend_f64(d.query(r, head), &d.wide, &at, scale)
            })
        })
        .collect();
    let weakest = moved.iter().copied().fold(f32::INFINITY, f32::min);
    println!("{what}: weakest {weakest:.3e} of {} cases", moved.len());
    assert!(moved.len() >= 2, "{what}: no case shows it");
    weakest
}

/// Every defect moves every `Spread` case it changes past thirty bars, the K3 table's margin. A
/// case of one token is left out: its answer is that token at any query and scale.
#[test]
fn every_defect_clears_its_bar() {
    let draws: Vec<Draw> = cases()
        .into_iter()
        .filter(|c| c.kind == Kind::Spread && c.heads == 16 && c.pos0 + c.rows > 1)
        .map(Case::draw)
        .collect();
    let (_, bar) = Kind::Spread.floor();
    let all = DEFECTS.map(|defect| weakest(&draws, defect));
    for ((what, _), weakest) in DEFECTS.into_iter().zip(all) {
        assert!(weakest > 30.0 * bar, "{what}: {weakest:e} at bar {bar:e}");
    }
}

#[cfg(feature = "rocm")]
mod device {
    use super::common::{
        DeviceBuf, assert_bits, assert_guards, dev, f32b, launch_to_f32, median, ok, stream,
        time_on, u16b, zeros,
    };
    use super::{Case, D, Draw, FULL, Kind, RATIO, SCALE, cases, worst};
    use rivoli_backend::NULL_STREAM;
    use rivoli_backend::hip::{LatentSelected, SelectedBlocks, launch_latent_selected_attend};
    use rivoli_engine::device::as_le_bytes;
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};

    /// A draw's operands on the device: the queries, the cache, and `topk` ids a row, those past
    /// its count `u32::MAX`.
    struct Loaded<'a> {
        d: &'a Draw,
        q: DeviceBuf,
        latents: DeviceBuf,
        ids: DeviceBuf,
    }

    impl<'a> Loaded<'a> {
        fn of(d: &'a Draw) -> Self {
            let mut ids = vec![u32::MAX; d.c.rows * d.c.topk];
            for (slots, groups) in ids.chunks_mut(d.c.topk).zip(&d.groups) {
                for (slot, &group) in slots.iter_mut().zip(groups) {
                    *slot = group as u32;
                }
            }
            Self {
                d,
                q: dev(&f32b(&d.q)),
                latents: dev(&u16b(&d.cache)),
                ids: dev(as_le_bytes(&ids)),
            }
        }

        /// Rows `first .. first + rows` in one launch.
        fn launch(
            &self,
            (first, rows): (usize, usize),
            out: *mut f32,
            stream: *mut c_void,
        ) -> anyhow::Result<()> {
            let c = self.d.c;
            // SAFETY: the rows are inside the case's `q` and ids, the cache holds every position up
            // to the last row's, and every caller's `out` holds `rows` rows until it syncs.
            unsafe {
                let a = LatentSelected {
                    out,
                    q: self.q.ptr().cast::<f32>().add(first * c.heads * D),
                    latents: self.latents.ptr().cast(),
                    sel: SelectedBlocks {
                        blocks: self.ids.ptr().cast::<u32>().add(first * c.topk),
                        pos0: (c.pos0 + first) as i32,
                        ratio: RATIO as i32,
                        block_topk: c.topk as i32,
                    },
                    h: c.heads as i32,
                    d: D as i32,
                    scale: SCALE,
                };
                launch_latent_selected_attend(a, rows, stream)
            }
        }

        /// [`Self::launch`]'s output, which must stop at its last row.
        fn attend(&self, first: usize, rows: usize) -> Vec<f32> {
            let width = self.d.c.heads * D;
            let out = launch_to_f32((rows + 1) * width, |out, stream| {
                self.launch((first, rows), out, stream)
            });
            let mut out = ok(out, "latent_selected_attend");
            let past = out.split_off(rows * width);
            assert!(
                past.iter().all(|v| *v == 0.0),
                "{:?}: wrote past its rows",
                self.d.c
            );
            out
        }
    }

    #[test]
    fn every_case_is_inside_its_bar_of_the_f64_oracle() {
        for kind in Kind::ALL {
            let (_, bar) = kind.floor();
            let draws = cases()
                .into_iter()
                .filter(|c| c.kind == kind)
                .map(Case::draw);
            let errs: Vec<(f32, Case)> = draws
                .map(|d| {
                    let got = Loaded::of(&d).attend(0, d.c.rows);
                    let at = |r, head| got[(r * d.c.heads + head) * D..][..D].to_vec();
                    (worst(&d, at), d.c)
                })
                .collect();
            let top = errs.iter().map(|e| e.0).fold(0.0, f32::max);
            println!(
                "{kind:?}: worst {top:.3e} of {} cases, bar {bar:e}",
                errs.len()
            );
            let over: Vec<_> = errs.iter().filter(|e| e.0 > bar).collect();
            assert!(
                !errs.is_empty() && over.is_empty(),
                "past {bar:e}: {over:?}"
            );
        }
    }

    /// A tile is its rows launched alone, so no row sees another's ids, position or query.
    #[test]
    fn a_tile_is_its_rows_bit_for_bit() {
        let tiles = cases().into_iter().filter(|c| c.rows > 1);
        for d in tiles.map(Case::draw) {
            let on = Loaded::of(&d);
            let alone: Vec<f32> = (0..d.c.rows).flat_map(|r| on.attend(r, 1)).collect();
            assert_bits(&alone, &on.attend(0, d.c.rows), &format!("{:?}", d.c));
        }
    }

    /// The refusals, each before anything is read.
    #[test]
    fn bad_shapes_are_refused() {
        let refused = |code, what, rows, edit: fn(&mut LatentSelected)| {
            let mut a = LatentSelected {
                out: null_mut(),
                q: null(),
                latents: null(),
                sel: SelectedBlocks {
                    blocks: null(),
                    pos0: 0,
                    ratio: 4,
                    block_topk: 512,
                },
                h: 64,
                d: D as i32,
                scale: SCALE,
            };
            edit(&mut a);
            // SAFETY: refused before a launch, so no pointer is read.
            let r = unsafe { launch_latent_selected_attend(a, rows, NULL_STREAM) };
            (code, what, r)
        };
        assert_guards([
            refused(1001, "no rows", 0, |_| ()),
            refused(1001, "no heads", 1, |a| a.h = 0),
            refused(1001, "no width", 1, |a| a.d = 0),
            refused(1001, "a negative position", 2, |a| a.sel.pos0 = -1),
            refused(1001, "a last row past int", 2, |a| a.sel.pos0 = i32::MAX),
            refused(1001, "no ratio", 1, |a| a.sel.ratio = 0),
            refused(1001, "no budget", 1, |a| a.sel.block_topk = 0),
            refused(1002, "another width", 1, |a| a.d = 256),
            refused(1003, "a part-filled workgroup", 1, |a| a.h = 24),
        ]);
    }

    /// The engine's decode and tile shapes, timed: a figure for a witnessed run, not an assertion.
    #[test]
    fn full_shape_time() {
        let d = FULL.draw();
        let on = Loaded::of(&d);
        let mut out = zeros(FULL.rows * FULL.heads * D * size_of::<f32>());
        let (out, s) = (out.ptr_mut().cast(), stream());
        for rows in [1, FULL.rows] {
            let one =
                || time_on(s.raw(), || ok(on.launch((0, rows), out, s.raw()), "timed")).event_us;
            one();
            let us = median((0..32).map(|_| one()).collect());
            println!("latent_selected_attend, {rows} rows of 2048 to 2051 tokens: {us:.0} us");
        }
    }
}
