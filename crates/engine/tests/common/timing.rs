//! Device timing for the on-demand benchmarks: one event pair and one host wall around the same
//! launches, so each suite reads the figure it reports without spelling the bracket itself.

/// Microseconds of one timed body: `event` between the two events recorded on its stream, `wall`
/// on the host from before the first launch through the `device_sync` after the last.
#[derive(Clone, Copy, Debug)]
pub struct Timing {
    pub event_us: f64,
    pub wall_us: f64,
}

/// Time `body`'s launches on `stream`. The device is synced first, so earlier work is not counted
/// and the start event fires as soon as it is enqueued: the event pair therefore includes the
/// host's enqueue of the first launch (and, on a process's first launch, the module load), not
/// device time alone. `wall` adds the final `device_sync`.
#[cfg(feature = "rocm")]
pub fn time_on(stream: *mut std::ffi::c_void, body: impl FnOnce()) -> Timing {
    use rivoli_backend::{Event, hip::device_sync};
    let (a, b) = (Event::new().expect("event"), Event::new().expect("event"));
    device_sync().expect("sync before");
    let t = std::time::Instant::now();
    a.record(stream).expect("record start");
    body();
    b.record(stream).expect("record end");
    device_sync().expect("sync after");
    let wall_us = t.elapsed().as_secs_f64() * 1e6;
    Timing {
        event_us: f64::from(Event::elapsed_ms(&a, &b).expect("elapsed")) * 1e3,
        wall_us,
    }
}

/// The middle of `v` once sorted (the upper middle for an even count).
pub fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Median device µs of 20 runs on the null stream, after three warm ones.
#[cfg(feature = "rocm")]
pub fn timed(mut run: impl FnMut() -> anyhow::Result<()>) -> f64 {
    let mut once = || {
        let launch = || super::ok(run(), "timed launch");
        time_on(rivoli_backend::NULL_STREAM, launch).event_us
    };
    (0..3).for_each(|_| _ = once());
    median((0..20).map(|_| once()).collect())
}
