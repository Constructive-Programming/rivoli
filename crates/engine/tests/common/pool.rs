//! A routed pool over a synthetic expert set.

use rivoli_core::cache::TwoQSplit;
use rivoli_engine::routed::{PoolCfg, RoutedGeom, RoutedPool};
use std::path::{Path, PathBuf};

/// A fresh directory for `tag` on a file system that takes O_DIRECT, which `/tmp` does not.
pub fn scratch_dir(tag: &str) -> PathBuf {
    let root = Path::new("/var/cache/rivoli/scratch");
    assert!(root.is_dir(), "missing O_DIRECT-capable scratch root");
    let dir = root.join(format!("{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

/// An LRU pool of `budget` bytes taking batches of `max_batch`, with the smallest ring they need.
pub fn lru_pool(geom: RoutedGeom, budget: usize, max_batch: usize) -> RoutedPool {
    pool_under("lru", geom, (budget, max_batch))
}

/// [`lru_pool`] under another eviction `policy`.
pub fn pool_under(policy: &str, geom: RoutedGeom, room: (usize, usize)) -> RoutedPool {
    pool_reading(None, policy, geom, room)
}

/// [`pool_under`] with a fetch ring of `ring`, more than its batches need.
pub fn pool_reading(
    ring: Option<usize>,
    policy: &str,
    geom: RoutedGeom,
    (budget, max_batch): (usize, usize),
) -> RoutedPool {
    let fetch = geom.fetch_shape(max_batch).charge(ring);
    let cfg = PoolCfg {
        budget,
        top_k: 1,
        max_batch,
        policy,
        two_q: TwoQSplit::default(),
        trace: None,
        arena_refresh: false,
        copy_via_cpu: false,
        fetch: fetch.expect("the batch's ring"),
    };
    RoutedPool::new(cfg, geom).expect("routed pool")
}
