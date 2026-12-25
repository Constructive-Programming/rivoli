//! The linear-attention sublayer on the tiny first-party snapshots: layer 2, its captured normed
//! input in, its captured output out.
//!
//! `bf16-1` has both taps for the prefill and the six decode steps, so the golden is scored there,
//! each run within the table's `bf16` distance of `attn.out` (the first party's own bf16 run from
//! its fp32 one). `bf16-2` has no prefill input for the layer, so its weights are scored only by
//! the tile against row-by-row differential, over `bf16-1`'s inputs.
//!
//! PLANTED wrong models, each scored by the golden's own rule over the same data, each to fail it:
//! the rows of a call processed in reverse, the forget and output gates' pairs swapped, one head's
//! `dt_bias` used for every head. A host emulation puts the right chain at 3e-3..5e-3 and the
//! plants at 0.24..1.6, against a limit of 0.095.
//!
//! Device tests: `-- --test-threads=1` under `flock /var/run/sys-gpu.lock`.
#![allow(clippy::unwrap_used, clippy::expect_used)] // tests: panic-on-failure is the idiom

use rivoli_artifact::glm53_config::Glm53TextConfig;
use rivoli_engine::glm53::geometry::Dims;
use rivoli_engine::glm53::linear::{scratch_bytes, state_bytes};

/// Rows of the captured prefill, the widest call.
const PREFILL: usize = 23;

fn directory(cell: &str) -> String {
    let tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/../oracles/tests");
    format!("{tiny}/glm53-flash-tiny/{cell}")
}

/// The tiny snapshot's shape. Its `text_config` alone: `Glm53Config::parse` refuses tiny widths,
/// and the bf16 snapshots carry no quantisation.
fn dims(cell: &str) -> Dims {
    let text = std::fs::read_to_string(format!("{}/config.json", directory(cell))).unwrap();
    let mut config: serde_json::Value = serde_json::from_str(&text).unwrap();
    let cfg: Glm53TextConfig = serde_json::from_value(config["text_config"].take()).unwrap();
    Dims::new(&cfg, 64, PREFILL).unwrap()
}

/// Two heads of 32 and 4 taps, over 23 rows: per row 194 projected, a middle of 32, two gates of
/// 64 and five tiles of 64.
#[test]
fn the_buffers_are_the_extents_written_out() {
    let d = dims("bf16-1");
    assert_eq!(scratch_bytes(&d), 23 * (194 + 32 + 2 * 64 + 5 * 64) * 4);
    let carry = (64 * 32 + 3 * 64 * 4) * 4;
    assert_eq!(state_bytes(&d, false), carry);
    // And the inputs of two rows of 48.
    assert_eq!(state_bytes(&d, true), 2 * carry + 2 * 48 * 4);
}

#[cfg(feature = "rocm")]
mod common;
#[cfg(feature = "rocm")]
#[path = "../../oracles/tests/common/golden_read.rs"]
mod golden_read;

#[cfg(feature = "rocm")]
mod device {
    use super::common::{Got, Want, back, dev, f32b, f32v, nan_class_diff, ok, zeros};
    use super::{PREFILL, dims, directory};
    use rivoli_artifact::format::tensors::Safetensors;
    use rivoli_core::legality::Arch;
    use rivoli_engine::device::{DeviceBuf, DeviceTier};
    use rivoli_engine::glm53::geometry::{Dims, FP8_BLOCK};
    use rivoli_engine::glm53::linear::{
        LinearRows, LinearScratch, LinearState, forward, rollback, scratch_bytes, state_bytes,
    };
    use rivoli_engine::glm53::weights::LinearPin;
    use rivoli_engine::resident::Fp8Source;

    use super::golden_read::{float, read_member};

    const LAYER: &str = "model.language_model.layers.2.";
    const GOLDEN: &[u8] = include_bytes!("../../oracles/tests/glm53-flash-anchor-bf16-1.bin");
    const TABLE: &str = include_str!("../../oracles/tests/glm53-flash-anchor-tolerance.json");
    /// The captured runs in the order the state passes through them.
    const RUNS: [&str; 7] = [
        "prefill", "decode0", "decode1", "decode2", "decode3", "decode4", "decode5",
    ];

    /// One tap of the layer over every run, and each run's rows.
    fn tap(name: &str) -> (Vec<f32>, Vec<usize>) {
        let golden = read_member(Arch::Glm5Next, GOLDEN).unwrap();
        let (mut all, mut rows) = (Vec::new(), Vec::new());
        for run in RUNS {
            let (shape, values) = float(&golden, &format!("{run}.layers.2.{name}"));
            all.extend_from_slice(values);
            rows.push(shape[0]);
        }
        (all, rows)
    }

    /// A snapshot's layer on the device. `tier` owns what `pin` points at.
    struct Tiny {
        d: Dims,
        st: Safetensors,
        pin: LinearPin,
        _tier: DeviceTier,
    }

    fn load(cell: &str) -> Tiny {
        let st = Safetensors::open_indexed(&directory(cell), |_| true).unwrap();
        let mut tier = ok(DeviceTier::new(4 << 20), "a tiny tier");
        let mut src = Fp8Source::new(&mut tier, &st, FP8_BLOCK);
        let pin = ok(LinearPin::place(&mut src, LAYER), "place the layer");
        Tiny {
            d: dims(cell),
            st,
            pin,
            _tier: tier,
        }
    }

    /// The layer with a state of its own, zeroed at first.
    struct Fed<'a> {
        t: &'a Tiny,
        state: LinearState,
        sc: LinearScratch,
    }

    impl<'a> Fed<'a> {
        fn new(t: &'a Tiny, rollback: bool) -> Self {
            let mut state = ok(LinearState::new(&t.d, rollback), "state");
            let sc = ok(LinearScratch::new(&t.d), "scratch");
            assert_eq!(sc.bytes(), scratch_bytes(&t.d));
            assert_eq!(state.live_bytes(), state_bytes(&t.d, false));
            Self { t, state, sc }
        }

        /// The rows of `x` in one call.
        fn call(&mut self, x: &[f32]) -> Vec<f32> {
            let input: DeviceBuf = dev(&f32b(x));
            let mut out = zeros(size_of_val(x));
            let rows = LinearRows {
                x: input.ptr().cast(),
                n: x.len() / self.t.d.hidden,
                out: out.ptr_mut().cast(),
            };
            // SAFETY: `input` and `out` hold the rows, and `t` holds the weights.
            ok(
                unsafe { forward(&self.t.pin, &mut self.state, &mut self.sc, rows) },
                "forward",
            );
            f32v(&back(&out))
        }

        /// Keep the first `kept` rows of the last call.
        fn keep(&mut self, kept: usize) -> anyhow::Result<()> {
            // SAFETY: the weights of that call, still held.
            unsafe { rollback(&self.t.pin, &mut self.state, &mut self.sc, kept) }
        }
    }

    /// `x` through the layer from a zeroed state, in consecutive calls of `calls` rows.
    fn run(t: &Tiny, x: &[f32], calls: &[usize], rollback: bool) -> Vec<f32> {
        let mut fed = Fed::new(t, rollback);
        let mut got = Vec::with_capacity(x.len());
        let mut rest = x;
        for &n in calls {
            let (now, later) = rest.split_at(n * t.d.hidden);
            got.extend(fed.call(now));
            rest = later;
        }
        assert!(rest.is_empty(), "calls of {calls:?} rows leave input over");
        got
    }

    /// The rows of every call of `v` in reverse order.
    fn reversed(v: &[f32], calls: &[usize], width: usize) -> Vec<f32> {
        let mut rest = v;
        let mut out = Vec::with_capacity(v.len());
        for &n in calls {
            let (now, later) = rest.split_at(n * width);
            now.chunks_exact(width)
                .rev()
                .for_each(|row| out.extend_from_slice(row));
            rest = later;
        }
        out
    }

    /// `max|got - want| / max|want|` of the worst run.
    fn worst(got: &[f32], want: &[f32], calls: &[usize], width: usize) -> f32 {
        assert_eq!(got.len(), want.len());
        let max = |v: &mut dyn Iterator<Item = f32>| v.fold(0.0f32, |a, b| a.max(b.abs()));
        let mut at = 0;
        let mut worst = 0.0f32;
        for &n in calls {
            let span = at..at + n * width;
            at = span.end;
            let (g, w) = (&got[span.clone()], &want[span]);
            let off = max(&mut g.iter().zip(w).map(|(a, b)| a - b));
            let rel = off / max(&mut w.iter().copied());
            // A NaN must not vanish into `max`.
            assert!(g.iter().all(|v| v.is_finite()), "a non-finite output");
            worst = worst.max(rel);
        }
        worst
    }

    fn limit() -> f32 {
        let table: serde_json::Value = serde_json::from_str(TABLE).unwrap();
        table["families"]["attn.out"]["bf16"].as_f64().unwrap() as f32
    }

    /// The one head's `dt_bias` repeated for every head, on the device.
    fn first_heads_bias(t: &Tiny) -> DeviceBuf {
        let name = format!("{LAYER}self_attn.dt_bias");
        let (bytes, _) = t.st.f32_bytes(&name).unwrap();
        let head = &bytes[..t.d.linear.head_dim * size_of::<f32>()];
        dev(&head.repeat(t.d.linear.heads))
    }

    #[test]
    fn the_layer_is_the_first_partys_and_no_planted_model_is() {
        let ((x, calls), (want, _)) = (tap("attn.in"), tap("attn.out"));
        assert_eq!(calls[0], PREFILL);
        let mut t = load("bf16-1");
        let (hidden, limit) = (t.d.hidden, limit());
        let score = |got: &[f32]| worst(got, &want, &calls, hidden);
        let right = score(&run(&t, &x, &calls, false));
        println!("attn.out: {right:e} off, limit {limit:e}");
        assert!(right <= limit, "{right:e} off, limit {limit:e}");

        let caught = |plant: &str, off: f32| {
            println!("planted {plant}: {off:e} off, limit {limit:e}");
            assert!(off > limit, "the gate passes {plant} at {off:e}");
        };
        let backwards = run(&t, &reversed(&x, &calls, hidden), &calls, false);
        caught(
            "reversed rows",
            score(&reversed(&backwards, &calls, hidden)),
        );

        std::mem::swap(&mut t.pin.forget, &mut t.pin.gate);
        caught("swapped gates", score(&run(&t, &x, &calls, false)));
        std::mem::swap(&mut t.pin.forget, &mut t.pin.gate);

        let bias = first_heads_bias(&t);
        t.pin.chain.dt_bias = bias.ptr().cast();
        caught("one head's dt_bias", score(&run(&t, &x, &calls, false)));
    }

    /// Steps of two to four rows after a prompt: each row is a one-row call's, and dropping any
    /// tail of them leaves the state of never having run it.
    #[test]
    fn a_cut_step_goes_on_as_if_its_tail_never_ran() {
        const PROMPT: usize = 9;
        let (x, _) = tap("attn.in");
        let t = load("bf16-1");
        let rows = |r: std::ops::Range<usize>| &x[r.start * t.d.hidden..r.end * t.d.hidden];
        let after = PROMPT + 8;
        let fresh = run(&t, rows(0..after), &[1; PROMPT + 8], false);
        let want = |r: std::ops::Range<usize>| &fresh[r.start * t.d.hidden..r.end * t.d.hidden];
        let off = |got: &[f32], r| nan_class_diff(Want(want(r)), Got(got)).differing;
        for (n, kept) in (2..=4).flat_map(|n| (1..=n).map(move |kept| (n, kept))) {
            let mut fed = Fed::new(&t, true);
            fed.call(rows(0..PROMPT));
            let step = fed.call(rows(PROMPT..PROMPT + n));
            assert_eq!(off(&step, PROMPT..PROMPT + n), 0, "{n} rows in one step");
            ok(fed.keep(kept), "rollback");
            let on = PROMPT + kept..after;
            let went_on = fed.call(rows(on.clone()));
            assert_eq!(off(&went_on, on.clone()), 0, "{kept} of {n} rows kept");
            // The kept rows' state is what the next rows read: one row more or less moves them.
            if kept < n {
                let mut uncut = Fed::new(&t, true);
                uncut.call(rows(0..PROMPT + n));
                assert!(off(&uncut.call(rows(on.clone())), on) > 0, "{kept} of {n}");
            }
        }
        let mut long = Fed::new(&t, true);
        long.call(rows(0..PROMPT));
        let refused = long.keep(2).expect_err("a prompt's inputs are not kept");
        assert!(refused.to_string().contains("were not kept"), "{refused}");
    }

    /// One call per run, rows one at a time, and rows one at a time under a saved carry leave the
    /// same words; the rows in reverse do not.
    #[test]
    fn a_tile_is_its_rows_one_at_a_time_bit_for_bit() {
        let (x, calls) = tap("attn.in");
        let ones = vec![1; calls.iter().sum()];
        for cell in ["bf16-1", "bf16-2"] {
            let t = load(cell);
            let rows = run(&t, &x, &ones, false);
            assert!(rows.iter().any(|v| v.is_finite() && *v != 0.0));
            let off = |got: &[f32]| nan_class_diff(Want(&rows), Got(got)).differing;
            for rollback in [false, true] {
                let tiles = run(&t, &x, &calls, rollback);
                assert_eq!(off(&tiles), 0, "{cell}: a tile is off its rows");
            }
            let hidden = t.d.hidden;
            let backwards = run(&t, &reversed(&x, &calls, hidden), &calls, false);
            let red = off(&reversed(&backwards, &calls, hidden));
            assert!(red > 0, "{cell}: cannot see reversed rows");
            println!("{cell}: identical; reversed rows move {red} words");
        }
    }
}
