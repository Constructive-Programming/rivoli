//! The sparse layer in f64, as the reference writes it: every cached latent expanded into keys and
//! values. `glm53_sparse.rs` holds it to the first party's goldens before it scores the device.

use super::common::{rbf16, w8a8_qdq};
use rivoli_core::num::{e4m3_to_f32, f32_to_e4m3};

/// Tokens per block, and the reference's literal epsilon of the key's layernorm.
pub const GROUP: usize = 4;
const KEY_EPS: f64 = 1e-6;
/// The quantiser's tile; every width here is at most one.
const TILE: usize = 128;

/// `[o][i]`, row-major.
#[derive(Clone)]
pub struct Mat {
    pub o: usize,
    pub i: usize,
    pub v: Vec<f64>,
}

impl Mat {
    pub fn row(&self, r: usize) -> &[f64] {
        &self.v[r * self.i..][..self.i]
    }

    pub fn mul(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.i);
        (0..self.o).map(|r| dot(self.row(r), x)).collect()
    }

    /// The one-tile e4m3 codes of the matrix and their scale. A matrix that is `codes · scale`
    /// already gives itself back.
    pub fn fp8(&self) -> (Vec<u8>, f32) {
        assert!(self.o <= TILE && self.i <= TILE);
        let amax = self.v.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        let scale = (amax / 448.0) as f32;
        let code = |x: &f64| f32_to_e4m3((x / f64::from(scale)) as f32);
        (self.v.iter().map(code).collect(), scale)
    }

    fn stored_as_fp8(self) -> Self {
        let (codes, scale) = self.fp8();
        let value = |&c: &u8| f64::from(e4m3_to_f32(c)) * f64::from(scale);
        Self {
            v: codes.iter().map(value).collect(),
            ..self
        }
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub fn rms_norm(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let rms = (dot(x, x) / x.len() as f64 + eps).sqrt();
    x.iter().zip(w).map(|(x, w)| x / rms * w).collect()
}

fn softmax(x: &[f64]) -> Vec<f64> {
    let top = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = x.iter().map(|x| (x - top).exp()).collect();
    let sum: f64 = e.iter().sum();
    e.iter().map(|e| e / sum).collect()
}

/// `Σ_t p[t] · rows[t]`, `width` wide.
fn blend<'a>(p: &[f64], rows: impl Iterator<Item = &'a [f64]>, width: usize) -> Vec<f64> {
    let mut out = vec![0.0; width];
    for (p, row) in p.iter().zip(rows) {
        out.iter_mut().zip(row).for_each(|(o, x)| *o += p * x);
    }
    out
}

/// A sparse layer's weights and sizes, under the snapshot's own layout.
#[derive(Clone)]
pub struct Layer {
    pub heads: usize,
    pub head_dim: usize,
    /// Blocks a row selects.
    pub budget: usize,
    pub eps: f64,
    pub q_a: Mat,
    pub q_norm: Vec<f64>,
    pub q_b: Mat,
    pub kv_a: Mat,
    pub kv_norm: Vec<f64>,
    pub kv_b: Mat,
    pub out: Mat,
    pub key: Mat,
    pub gate: Mat,
    pub head_weights: Mat,
    pub index_q: Mat,
    pub key_norm: [Vec<f64>; 2],
    pub place: Mat,
}

/// A wrong model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Plant {
    /// The open block's tokens are not attended.
    TailHidden,
    GateAndKeySwapped,
    /// Every head of the index weighs one.
    HeadsAlike,
    PlaceDropped,
    /// A block that an earlier tile opened is pooled from the closing tile's rows alone.
    StraddlerCut,
}

impl Plant {
    pub const ALL: [Plant; 5] = [
        Plant::TailHidden,
        Plant::GateAndKeySwapped,
        Plant::HeadsAlike,
        Plant::PlaceDropped,
        Plant::StraddlerCut,
    ];
}

/// Which arithmetic, and which model.
#[derive(Clone, Copy, Default)]
pub struct Rules {
    /// What every fp8 weight reads is rounded to bf16 and quantised.
    pub quantised: bool,
    /// Round to bf16 wherever the engine stores bf16 values.
    pub rounded: bool,
    pub plant: Option<Plant>,
}

impl Rules {
    fn is(&self, plant: Plant) -> bool {
        self.plant == Some(plant)
    }

    fn store(&self, mut x: Vec<f64>) -> Vec<f64> {
        if self.rounded {
            x.iter_mut().for_each(|x| *x = rbf16(*x as f32).into());
        }
        x
    }

    /// What an fp8 weight reads of `x`.
    fn read(&self, x: &[f64]) -> Vec<f64> {
        if !self.quantised {
            return x.to_vec();
        }
        let mut tile: Vec<f32> = x.iter().map(|&x| rbf16(x as f32)).collect();
        tile.resize(TILE, 0.0);
        let q = w8a8_qdq(&tile);
        q[..x.len()].iter().map(|&x| x.into()).collect()
    }
}

/// What a run leaves.
pub struct Run {
    /// `[complete blocks][index head_dim]`.
    pub keys: Vec<f32>,
    /// The tokens each row attends, ascending.
    pub selected: Vec<Vec<usize>>,
    /// `[rows][heads · head_dim]`, before the output projection.
    pub heads: Vec<f32>,
    /// `[rows][hidden]`.
    pub out: Vec<f32>,
}

/// One token's rows.
struct Token {
    q: Vec<f64>,
    /// `kv_b` of its latent: per head, a key then a value.
    kv: Vec<f64>,
    key: Vec<f64>,
    gate: Vec<f64>,
    /// What it weighs each index head by.
    head_weights: Vec<f64>,
}

impl Layer {
    /// The layer with the weights that upstream stores as fp8 stored so.
    pub fn stored_as_fp8(self) -> Self {
        Self {
            q_a: self.q_a.stored_as_fp8(),
            q_b: self.q_b.stored_as_fp8(),
            kv_a: self.kv_a.stored_as_fp8(),
            out: self.out.stored_as_fp8(),
            ..self
        }
    }

    /// Rows `x` from an empty cache, in `tiles` rows at a time.
    pub fn run(&self, x: &[Vec<f64>], tiles: &[usize], r: Rules) -> Run {
        let tokens: Vec<Token> = x.iter().map(|x| self.token(x, &r)).collect();
        let keys: Vec<Vec<f64>> = (0..x.len() / GROUP)
            .map(|b| self.pool(&tokens, pooled_from(b, tiles, &r)..(b + 1) * GROUP, &r))
            .collect();
        let selected: Vec<Vec<usize>> = (0..x.len())
            .map(|t| self.select(&tokens[t], &keys[..(t + 1) / GROUP], (t, &r)))
            .collect();
        let heads: Vec<Vec<f64>> = (0..x.len())
            .map(|t| r.store(self.attend(&tokens[..=t], &selected[t], &r)))
            .collect();
        let out = heads.iter().map(|h| r.store(self.out.mul(&r.read(h))));
        Run {
            out: flat(out),
            keys: flat(keys.iter().cloned()),
            selected,
            heads: flat(heads.iter().cloned()),
        }
    }

    fn token(&self, x: &[f64], r: &Rules) -> Token {
        let xq = r.read(x);
        let normed =
            |w: &Mat, norm: &[f64]| r.store(rms_norm(&r.store(w.mul(&xq)), norm, self.eps));
        let latent = normed(&self.kv_a, &self.kv_norm);
        let (key, gate) = (r.store(self.key.mul(x)), r.store(self.gate.mul(x)));
        let key = r.store(self.norm_key(&key));
        let (key, gate) = if r.is(Plant::GateAndKeySwapped) {
            (gate, key)
        } else {
            (key, gate)
        };
        Token {
            q: normed(&self.q_a, &self.q_norm),
            kv: self.kv_b.mul(&latent),
            key,
            gate,
            head_weights: r.store(self.head_weights.mul(x)),
        }
    }

    fn norm_key(&self, x: &[f64]) -> Vec<f64> {
        let n = x.len() as f64;
        let mean = x.iter().sum::<f64>() / n;
        let var = x.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n;
        let [w, b] = &self.key_norm;
        let at = |(i, x): (usize, &f64)| (x - mean) / (var + KEY_EPS).sqrt() * w[i] + b[i];
        x.iter().enumerate().map(at).collect()
    }

    /// One block's key from the rows `of`, which are all of it unless a plant cuts them.
    fn pool(&self, tokens: &[Token], of: std::ops::Range<usize>, r: &Rules) -> Vec<f64> {
        let channel = |c: usize| {
            let logit = |t: usize| {
                let place = self.place.row(t % GROUP)[c];
                tokens[t].gate[c]
                    + if r.is(Plant::PlaceDropped) {
                        0.0
                    } else {
                        place
                    }
            };
            let p = softmax(&of.clone().map(logit).collect::<Vec<_>>());
            of.clone().zip(p).map(|(t, p)| p * tokens[t].key[c]).sum()
        };
        r.store((0..self.key.o).map(channel).collect())
    }

    /// The best blocks of `keys` by score, the lower id first among equals, then the open block.
    fn select(&self, token: &Token, keys: &[Vec<f64>], (t, r): (usize, &Rules)) -> Vec<usize> {
        let q = r.store(self.index_q.mul(&token.q));
        let mut weights = token.head_weights.clone();
        if r.is(Plant::HeadsAlike) {
            weights.fill(1.0);
        }
        let score = |key: &Vec<f64>| -> f64 {
            let heads = q.chunks_exact(key.len()).zip(&weights);
            heads.map(|(q, w)| w * dot(q, key).max(0.0)).sum()
        };
        let scores: Vec<f64> = keys.iter().map(score).collect();
        let mut best: Vec<usize> = (0..keys.len()).collect();
        best.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        if keys.len() > self.budget {
            let m = scores.iter().fold(0.0f64, |m, x| m.max(x.abs()));
            println!(
                "margin rounded={} q={} t={t} {:.2e}",
                r.rounded,
                r.quantised,
                (scores[best[self.budget - 1]] - scores[best[self.budget]]) / m
            );
        }
        best.truncate(self.budget);
        best.sort_unstable();
        let blocks = best.iter().flat_map(|b| b * GROUP..(b + 1) * GROUP);
        let open = if r.is(Plant::TailHidden) {
            t + 1
        } else {
            keys.len() * GROUP
        };
        blocks.chain(open..t + 1).collect()
    }

    /// The last of `tokens` over the ones it has `seen`.
    fn attend(&self, tokens: &[Token], seen: &[usize], r: &Rules) -> Vec<f64> {
        let q = &tokens[tokens.len() - 1].q;
        let q = r.store(self.q_b.mul(&r.read(q)));
        let d = self.head_dim;
        let scale = 1.0 / (d as f64).sqrt();
        let head = |h: usize| {
            let part = |at: usize| seen.iter().map(move |&t| &tokens[t].kv[at..at + d]);
            let of = 2 * h * d;
            let logits: Vec<f64> = part(of).map(|k| scale * dot(&q[h * d..][..d], k)).collect();
            blend(&softmax(&logits), part(of + d), d)
        };
        (0..self.heads).flat_map(head).collect()
    }
}

/// The first row block `b` is pooled from.
fn pooled_from(b: usize, tiles: &[usize], r: &Rules) -> usize {
    let starts = tiles.iter().scan(0, |at, n| {
        *at += n;
        Some(*at)
    });
    let within = |s: &usize| (b * GROUP..(b + 1) * GROUP).contains(s);
    match starts.filter(within).last() {
        Some(cut) if r.is(Plant::StraddlerCut) => cut,
        _ => b * GROUP,
    }
}

fn flat(rows: impl Iterator<Item = Vec<f64>>) -> Vec<f32> {
    rows.flatten().map(|x| x as f32).collect()
}
