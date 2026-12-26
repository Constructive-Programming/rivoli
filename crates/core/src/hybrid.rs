//! Byte-aware routed-expert policies for the format hybrid. Unlike the single-format
//! [`cache`](crate::cache) policies (which count uniform slots), these manage TWO tiers
//! of DIFFERENT byte sizes — COLD (int3-VQ) and HOT (int4) — against a byte budget, so
//! the split between them FLOATS with the workload (and, for ARC, with the adaptive
//! `p`). The pin backs them with the two-ended [`arena`](crate::arena); this module is
//! pure bookkeeping (host-testable).
//!
//! Contract: `hit` reports and RECORDS an access, keeping the key in its tier (a resident
//! expert never migrates format without a refetch). `admit` handles a MISS — it places the key in a
//! tier and evicts (by the policy's own rule) until the incoming slot's bytes fit the
//! budget, returning every victim. The pin frees each victim's slot, then places the new
//! one (compacting the arena as needed).

use crate::cache::{OrderedSet, Tier};
use std::collections::{HashMap, HashSet};

/// The result of admitting a miss: which tier the key landed in, and every resident key
/// evicted to make its bytes fit (possibly several, since the tiers differ in size).
pub struct Admission {
    pub tier: Tier,
    pub evicted: Vec<u32>,
}

pub trait HybridPolicy {
    /// The shared geometry and per-batch pin set. Every policy owns one, and treats it
    /// identically, which is why the two batch methods below are defaults over it rather
    /// than the same four lines written out once per policy.
    fn geom(&mut self) -> &mut TierGeomAndBudget;
    fn contains(&self, k: u32) -> bool;
    /// Record an access and report whether it landed. A hit refreshes recency IN its tier
    /// and returns true; a miss changes nothing and returns false — `admit` is its other half.
    fn hit(&mut self, k: u32) -> bool;
    /// Admit a known-miss key: pick its tier, evict until it fits the byte budget.
    fn admit(&mut self, k: u32) -> Admission;
    /// Bytes currently resident — the pin/tests check this never exceeds the budget.
    fn resident_bytes(&self) -> usize;

    /// Start a new batch (`RoutedPool::submit`): clears the per-batch pin set so the
    /// next batch's evictions may reclaim the previous batch's keys again.
    fn begin_batch(&mut self) {
        self.geom().pinned.clear();
    }
    /// Pin a just-hit key for the rest of this batch — eviction must not take it, else
    /// the pin can't resolve its slot ("expert not resident after alloc"). Touching to
    /// MRU is NOT enough: `hit` already promotes the access to its tier's MRU end, and a
    /// big/skewed batch can still drain a whole tier past that end.
    fn protect(&mut self, k: u32) {
        self.pin(k);
    }
    /// Keep `k` from eviction for the rest of this batch and leave its recency alone: for a key
    /// that nothing has used.
    fn pin(&mut self, k: u32) {
        self.geom().pinned.insert(k);
    }
    /// Undo [`Self::protect`] for `keys`, for a caller whose other keys stay protected across
    /// batches: [`Self::begin_batch`] would make it protect every one of them again.
    fn unprotect(&mut self, keys: &HashSet<u32>) {
        let pinned = &mut self.geom().pinned;
        for k in keys {
            pinned.remove(k);
        }
    }
}

/// Byte geometry + the per-batch pin set: the state every policy carries identically.
///
/// `pub` only because [`HybridPolicy::geom`] is — every field is private and every method
/// is module-local, so nothing outside this file can do anything with one. It exists so
/// `begin_batch`/`protect` are written once instead of once per policy.
pub struct TierGeomAndBudget {
    budget: usize,
    cold_stride: usize,
    hot_stride: usize,
    /// Keys touched (hit or admitted) in the CURRENT batch. Eviction skips these — see
    /// [`HybridPolicy::protect`] and `OrderedSet::pop_lru_skip`.
    pinned: HashSet<u32>,
}
impl TierGeomAndBudget {
    fn stride(&self, tier: Tier) -> usize {
        match tier {
            Tier::Cold => self.cold_stride,
            Tier::Hot => self.hot_stride,
        }
    }
    /// A budget's worth of the SMALLER slot — the key count 2Q's and ARC's ghosts bound to.
    fn slots(&self) -> usize {
        self.budget / self.cold_stride.min(self.hot_stride)
    }
    /// Close an admission: the new key is pinned for the rest of the batch, because the
    /// pin allocates every miss slot BEFORE resolving final addresses and a key evicted
    /// by a LATER miss in the same batch could not then be resolved.
    fn admitted(&mut self, k: u32, tier: Tier, evicted: Vec<u32>) -> Admission {
        self.pinned.insert(k);
        Admission { tier, evicted }
    }
}

/// Emit [`HybridPolicy::geom`] for a policy that carries its [`TierGeomAndBudget`] as field `b`.
///
/// Three tokens of glue that cannot be a trait default — a default body cannot name a
/// field — so all three policies wrote it out, and `cargo fmt` made the three copies
/// literal (jscpd caught them fused to the head of `contains`, which follows in each
/// impl). This macro is the single place the "field `b`" convention is stated; the
/// alternative, storing `TierGeomAndBudget` outside the policy, would reshape the trait and every
/// call site in `pin.rs` for no behaviour change.
macro_rules! impl_geom {
    () => {
        fn geom(&mut self) -> &mut TierGeomAndBudget {
            &mut self.b
        }
    };
}

/// `Hot` iff the policy's promotion test passed, `Cold` otherwise.
///
/// Every `admit` opens with this branch — LRU on its frequency counter, 2Q on an A1out
/// ghost hit — and the two were the same five lines once rustfmt expanded the `if/else`
/// (it exceeds `single_line_if_else_max_width`). Naming the branch says what it decides.
fn tier_if_hot(promote: bool) -> Tier {
    if promote { Tier::Hot } else { Tier::Cold }
}

/// Everything an admission writes into: the shared geometry (which carries the batch pin
/// set) and the policy's own two resident sets. One value rather than three positional
/// `&mut`s, because a policy never has one of the three without the other two.
struct AdmitInto<'a> {
    b: &'a mut TierGeomAndBudget,
    cold: &'a mut OrderedSet,
    hot: &'a mut OrderedSet,
}

/// Borrow one: geometry (field `b`, per [`impl_geom`]'s convention) plus the policy's own
/// COLD and HOT sets, named.
///
/// A macro for [`impl_geom`]'s reason — nothing but a macro can name another type's fields.
/// Spelling the three borrows out at both call sites instead is what CodeScene reported as
/// duplication (2026-08-15); one token of glue keeps each `admit` four lines.
macro_rules! admit_into {
    ($p:ident, $cold:ident, $hot:ident) => {
        AdmitInto {
            b: &mut $p.b,
            cold: &mut $p.$cold,
            hot: &mut $p.$hot,
        }
    };
}

/// Close an admission: put `k` into `tier`'s resident set and record the victims.
///
/// The tier→set dispatch plus [`TierGeomAndBudget::admitted`] is the tail of both the LRU and the 2Q
/// `admit`; only the two sets differ, in the same way [`touch_either`]'s two do. ARC does
/// not use it — its tier is decided inside the ghost branches, which touch their set there.
fn place_in_tier(into: AdmitInto<'_>, k: u32, tier: Tier, evicted: Vec<u32>) -> Admission {
    match tier {
        Tier::Cold => into.cold.touch(k),
        Tier::Hot => into.hot.touch(k),
    }
    into.b.admitted(k, tier, evicted)
}

/// The eviction half of every `admit`: shed victims by the policy's own `reclaim` rule
/// until `incoming` bytes fit `budget`, or until nothing unpinned is left to shed.
///
/// One copy of the LOOP, three victim rules. The `None => break` is the load-bearing part:
/// a batch whose keys are all pinned has no legal victim, and a copy that dropped it would
/// spin rather than admit over budget.
fn evict_until_fits<P: HybridPolicy>(
    p: &mut P,
    incoming: usize,
    budget: usize,
    reclaim: impl Fn(&mut P) -> Option<u32>,
) -> Vec<u32> {
    let mut evicted = Vec::new();
    while p.resident_bytes() + incoming > budget {
        match reclaim(p) {
            Some(v) => evicted.push(v),
            None => break,
        }
    }
    evicted
}

/// A hit refreshes recency IN whichever of the two resident tiers holds `k` — a resident
/// expert never migrates format without a refetch. Shared by LRU and ARC, whose tier pairs
/// differ only in name.
fn touch_either(a: &mut OrderedSet, b: &mut OrderedSet, k: u32) -> bool {
    for s in [a, b] {
        if s.contains(k) {
            s.touch(k);
            return true;
        }
    }
    false
}

/// The two tiers' slot sizes in BYTES — COLD (int3-VQ) and HOT (int4). Never meaningful
/// apart: every byte sum here spends both, and `slots` divides by the smaller of them.
#[derive(Clone, Copy, Debug)]
pub struct TierStrides {
    pub cold: usize,
    pub hot: usize,
}

/// Construct a byte-aware hybrid policy. `split` is 2Q's Kin/Kout (ignored by lru/arc);
pub fn policy_for(
    policy: &str,
    budget: usize,
    strides: TierStrides,
    split: crate::cache::TwoQSplit,
) -> Option<Box<dyn HybridPolicy>> {
    // Strides clamped to ≥1 exactly as `Arena::new` clamps them: `slots` divides by the
    // smaller of the two, and the policy's byte accounting has to agree with the arena's.
    let g = TierGeomAndBudget {
        budget,
        cold_stride: strides.cold.max(1),
        hot_stride: strides.hot.max(1),
        pinned: HashSet::new(),
    };
    match policy {
        "lru" => Some(Box::new(HybridLru::new(g))),
        // Three policies, three implementations. (`top-m` was a fourth NAME over the same
        // LRU with router substitution switched on; it was removed 2026-07-30 because
        // steering EVICTION rather than SELECTION is output-neutral, which top-m was
        // not: +3.63% ppl on int3-vq, +12.7% on int4. See docs/investigations/cache-conditional-routing.md.)
        // This repo deleted three duplicate
        // policy families in 08db745; a copy-pasted `HybridTopM` would be that mistake
        // with a new name.
        "2q" => Some(Box::new(HybridTwoQ::new(g, split))),
        "arc" => Some(Box::new(HybridArc::new(g))),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// LRU — recency eviction, frequency-counter admission (LRU has no native hot/cold
// signal). See docs/reference/modes.md.
// ---------------------------------------------------------------------------
const LRU_HOT_THRESHOLD: u32 = 2;
/// Halve `freq` every this many accesses so the count tracks RECENT frequency (a cooled
/// expert drops below threshold). ~7 tokens at ~600 routed accesses/token; independent
/// of budget so it scopes "recent" by workload time, not pool size.
const LRU_DECAY: u64 = 4096;

struct HybridLru {
    b: TierGeomAndBudget,
    cold: OrderedSet,
    hot: OrderedSet,
    freq: HashMap<u32, u32>,
    accesses: u64,
}
impl HybridLru {
    fn new(b: TierGeomAndBudget) -> Self {
        Self {
            b,
            cold: OrderedSet::default(),
            hot: OrderedSet::default(),
            freq: HashMap::new(),
            accesses: 0,
        }
    }
    fn bump(&mut self, k: u32) {
        *self.freq.entry(k).or_insert(0) += 1;
        self.accesses += 1;
        if self.accesses.is_multiple_of(LRU_DECAY) {
            self.freq.retain(|_, v| {
                *v /= 2;
                *v > 0
            });
        }
    }
    /// Evict the older of the two tiers' LRU keys. NOTE: `cold` and `hot` are separate
    /// OrderedSets with independent clocks, so this is NOT a true global LRU — the tick
    /// comparison drifts by the cold:hot access ratio, biasing eviction toward the less
    /// frequently touched tier. That segments recency per tier (protecting the busier
    /// HOT tier), which is fine here; a true global LRU would need a shared clock.
    fn evict_lru(&mut self) -> Option<u32> {
        // Skip keys pinned this batch (peek AND pop), so a same-batch key is never evicted.
        let pin = &self.b.pinned;
        match (self.cold.peek_lru_skip(pin), self.hot.peek_lru_skip(pin)) {
            (Some((tc, _)), Some((th, _))) => {
                if tc <= th {
                    self.cold.pop_lru_skip(&self.b.pinned)
                } else {
                    self.hot.pop_lru_skip(&self.b.pinned)
                }
            }
            (Some(_), None) => self.cold.pop_lru_skip(&self.b.pinned),
            (None, Some(_)) => self.hot.pop_lru_skip(&self.b.pinned),
            (None, None) => None,
        }
    }
}
impl HybridPolicy for HybridLru {
    impl_geom!();
    fn contains(&self, k: u32) -> bool {
        self.cold.contains(k) || self.hot.contains(k)
    }
    fn hit(&mut self, k: u32) -> bool {
        self.bump(k);
        touch_either(&mut self.cold, &mut self.hot, k)
    }
    fn admit(&mut self, k: u32) -> Admission {
        let tier = tier_if_hot(self.freq.get(&k).copied().unwrap_or(0) >= LRU_HOT_THRESHOLD);
        let (incoming, budget) = (self.b.stride(tier), self.b.budget);
        let evicted = evict_until_fits(self, incoming, budget, HybridLru::evict_lru);
        place_in_tier(admit_into!(self, cold, hot), k, tier, evicted)
    }

    fn resident_bytes(&self) -> usize {
        self.cold.len() * self.b.cold_stride + self.hot.len() * self.b.hot_stride
    }
}

// ---------------------------------------------------------------------------
// 2Q — A1in probation (COLD) bounded by Kin bytes; Am (HOT) absorbs the rest and
// floats; A1out ghost promotes a returning key to HOT on its next miss.
// ---------------------------------------------------------------------------
struct HybridTwoQ {
    b: TierGeomAndBudget,
    kin_bytes: usize, // A1in (cold) byte bound
    kout: usize,      // A1out ghost length bound
    a1in: OrderedSet,
    am: OrderedSet,
    a1out: OrderedSet,
}
impl HybridTwoQ {
    fn new(b: TierGeomAndBudget, split: crate::cache::TwoQSplit) -> Self {
        let kin_bytes = (b.budget * split.kin_pct() as usize / 100).max(b.cold_stride);
        let kout = (b.slots() * split.kout_pct() as usize / 100).max(1);
        Self {
            b,
            kin_bytes,
            kout,
            a1in: OrderedSet::default(),
            am: OrderedSet::default(),
            a1out: OrderedSet::default(),
        }
    }
    fn a1in_bytes(&self) -> usize {
        self.a1in.len() * self.b.cold_stride
    }
    fn trim_a1in(&mut self) -> Option<u32> {
        let v = self.a1in.pop_lru_skip(&self.b.pinned);
        if let Some(v) = v {
            self.a1out.touch(v); // ghost is key-only (not resident) — no pin skip needed
            while self.a1out.len() > self.kout {
                self.a1out.pop_lru();
            }
        }
        v
    }
    /// Free one resident (never a key pinned this batch). Evict Am (HOT) while A1in is
    /// WITHIN its Kin bound (protects the frequent tier); otherwise trim A1in probation
    /// into the ghost. Each branch falls back to the other if its preferred segment has
    /// only pinned keys left, so a pinned-heavy batch can't stall the eviction.
    fn reclaim(&mut self) -> Option<u32> {
        if self.a1in_bytes() < self.kin_bytes {
            self.am
                .pop_lru_skip(&self.b.pinned)
                .or_else(|| self.trim_a1in())
        } else {
            self.trim_a1in()
                .or_else(|| self.am.pop_lru_skip(&self.b.pinned))
        }
    }
}
impl HybridPolicy for HybridTwoQ {
    impl_geom!();
    fn contains(&self, k: u32) -> bool {
        self.am.contains(k) || self.a1in.contains(k)
    }
    fn hit(&mut self, k: u32) -> bool {
        if self.am.contains(k) {
            self.am.touch(k);
            return true;
        }
        self.a1in.contains(k) // A1in hit stays put (FIFO); ghosts are not resident
    }
    fn admit(&mut self, k: u32) -> Admission {
        // A second distinct access (via the ghost) promotes to Am/HOT; else A1in/COLD.
        let tier = tier_if_hot(self.a1out.remove(k));
        let (incoming, budget) = (self.b.stride(tier), self.b.budget);
        let evicted = evict_until_fits(self, incoming, budget, HybridTwoQ::reclaim);
        place_in_tier(admit_into!(self, a1in, am), k, tier, evicted)
    }
    fn protect(&mut self, k: u32) {
        self.pin(k);
        // A1in is a FIFO and `get` leaves hits in place, so also move an actively-used
        // key to the young end (the 2Q recency intent, beyond the batch pin).
        if self.a1in.contains(k) {
            self.a1in.touch(k);
        }
    }

    fn resident_bytes(&self) -> usize {
        self.a1in.len() * self.b.cold_stride + self.am.len() * self.b.hot_stride
    }
}

// ---------------------------------------------------------------------------
// ARC — adaptive split. T1 (recency, COLD) / T2 (frequency, HOT) resident; B1/B2
// key-only ghosts drive the target `p` (in BYTES), which chooses the eviction tier.
// ---------------------------------------------------------------------------
struct HybridArc {
    b: TierGeomAndBudget,
    p: usize, // target BYTES for T1 (cold); floats with the ghost hits
    t1: OrderedSet,
    t2: OrderedSet,
    b1: OrderedSet,
    b2: OrderedSet,
}
impl HybridArc {
    fn new(b: TierGeomAndBudget) -> Self {
        Self {
            b,
            p: 0,
            t1: OrderedSet::default(),
            t2: OrderedSet::default(),
            b1: OrderedSet::default(),
            b2: OrderedSet::default(),
        }
    }
    fn t1_bytes(&self) -> usize {
        self.t1.len() * self.b.cold_stride
    }
    /// Take the LRU unpinned key from the preferred tier, falling back to the other when
    /// that one has no legal victim (empty OR all pinned this batch) — the fallback is what
    /// keeps it from stalling or evicting a batch key. Reports whether the victim came from
    /// COLD, which is the only thing the caller still needs: it picks the ghost.
    fn take_unpinned(&mut self, prefer_cold: bool) -> Option<(u32, bool)> {
        let (pin, t1, t2) = (&self.b.pinned, &mut self.t1, &mut self.t2);
        let (first, second) = if prefer_cold { (t1, t2) } else { (t2, t1) };
        match first.pop_lru_skip(pin) {
            Some(v) => Some((v, prefer_cold)),
            None => second.pop_lru_skip(pin).map(|v| (v, !prefer_cold)),
        }
    }
    /// Remember a victim in the ghost for the tier it came from, bounded to a budget's
    /// worth of keys (cheap; remembers returns).
    fn remember_in_ghost(&mut self, v: u32, from_cold: bool) {
        let bound = self.b.slots();
        let ghost = if from_cold {
            &mut self.b1
        } else {
            &mut self.b2
        };
        ghost.touch(v);
        while ghost.len() > bound {
            ghost.pop_lru();
        }
    }
    /// Evict one UNPINNED resident to a ghost, choosing the tier by `p`: shed COLD (T1)
    /// while it exceeds the target `p`, else shed HOT (T2). `in_b2` biases toward T1 at
    /// the tie.
    fn replace(&mut self, in_b2: bool) -> Option<u32> {
        let t1b = self.t1_bytes();
        let prefer_cold = t1b > self.p || (in_b2 && t1b == self.p);
        let (v, from_cold) = self.take_unpinned(prefer_cold)?;
        self.remember_in_ghost(v, from_cold);
        Some(v)
    }
}
impl HybridPolicy for HybridArc {
    impl_geom!();
    fn contains(&self, k: u32) -> bool {
        self.t1.contains(k) || self.t2.contains(k)
    }
    fn hit(&mut self, k: u32) -> bool {
        // A hit STAYS in its tier (no slab migration); refresh recency in-place.
        touch_either(&mut self.t1, &mut self.t2, k)
    }
    fn admit(&mut self, k: u32) -> Admission {
        // Geometry read up front: `evict_until_fits` takes `&mut self`.
        let (cold, hot, budget) = (self.b.cold_stride, self.b.hot_stride, self.b.budget);
        // A ghost hit is a returning key → promote to T2/HOT and adapt `p`.
        let (tier, evicted) = if self.b1.remove(k) {
            let delta = (self.b2.len() * hot / self.b1.len().max(1)).max(cold);
            self.p = (self.p + delta).min(budget);
            let ev = evict_until_fits(self, hot, budget, |s| s.replace(false));
            self.t2.touch(k);
            (Tier::Hot, ev)
        } else if self.b2.remove(k) {
            let delta = (self.b1.len() * cold / self.b2.len().max(1)).max(hot);
            self.p = self.p.saturating_sub(delta);
            let ev = evict_until_fits(self, hot, budget, |s| s.replace(true));
            self.t2.touch(k);
            (Tier::Hot, ev)
        } else {
            // Fresh miss → T1/COLD probation.
            let ev = evict_until_fits(self, cold, budget, |s| s.replace(false));
            self.t1.touch(k);
            (Tier::Cold, ev)
        };
        self.b.admitted(k, tier, evicted)
    }

    fn resident_bytes(&self) -> usize {
        self.t1.len() * self.b.cold_stride + self.t2.len() * self.b.hot_stride
    }
}

#[cfg(test)]
pub(crate) mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]
    use super::*;
    use crate::cache::TwoQSplit;

    // The spec harness: drive a policy through a workload two-pass-per-key (get, then
    // admit on miss) while an independent tally tracks every resident key's tier. After
    // each admit it asserts the load-bearing invariants:
    //   1. byte accounting agrees (policy.resident_bytes == tally) and never exceeds budget
    //   2. every evicted key was resident and is now gone
    //   3. the admitted key is resident
    struct Spec {
        budget: usize,
        cs: usize,
        hs: usize,
        at: HashMap<u32, Tier>,
    }
    impl Spec {
        fn new(budget: usize, cs: usize, hs: usize) -> Self {
            Spec {
                budget,
                cs,
                hs,
                at: HashMap::new(),
            }
        }
        fn bytes(&self) -> usize {
            self.at
                .values()
                .map(|t| if *t == Tier::Hot { self.hs } else { self.cs })
                .sum()
        }
        fn access(&mut self, p: &mut dyn HybridPolicy, k: u32) -> Option<Tier> {
            p.begin_batch(); // each access is its own 1-key batch in this harness
            if p.hit(k) {
                assert!(
                    self.at.contains_key(&k),
                    "hit on a key the tally thinks is gone: {k}"
                );
                return None;
            }
            let Admission { tier, evicted } = p.admit(k);
            for e in &evicted {
                assert!(self.at.remove(e).is_some(), "evicted {e} was not resident");
                assert!(!p.contains(*e), "evicted {e} still contained");
            }
            self.at.insert(k, tier);
            assert!(p.contains(k), "admitted {k} not resident");
            assert_eq!(self.bytes(), p.resident_bytes(), "byte accounting drift");
            assert!(
                self.bytes() <= self.budget,
                "over budget: {} > {}",
                self.bytes(),
                self.budget
            );
            Some(tier)
        }
    }

    /// An unprotected key is evictable again, and the keys still protected are not.
    #[test]
    fn unprotect_frees_one_key_and_leaves_the_rest() {
        for (name, mut p) in each_policy(2, TierStrides { cold: 1, hot: 1 }) {
            for k in [1, 2] {
                p.admit(k);
            }
            assert!(
                p.admit(3).evicted.is_empty(),
                "{name}: both keys are protected"
            );
            p.unprotect(&HashSet::from([2]));
            assert_eq!(p.admit(4).evicted, [2], "{name}");
        }
    }

    /// One 1-key batch: the pin's protocol in miniature (begin, then hit-or-admit).
    fn touch(p: &mut dyn HybridPolicy, k: u32) {
        p.begin_batch();
        if !p.hit(k) {
            p.admit(k);
        }
    }

    /// The strides every test here runs at: 3-byte COLD slots, 4-byte HOT ones.
    const STRIDES: TierStrides = TierStrides { cold: 3, hot: 4 };

    pub(crate) fn each_policy(
        budget: usize,
        strides: TierStrides,
    ) -> Vec<(&'static str, Box<dyn HybridPolicy>)> {
        ["lru", "2q", "arc"]
            .iter()
            .map(|&n| {
                let p = policy_for(n, budget, strides, TwoQSplit::default());
                (n, p.expect("known policy"))
            })
            .collect()
    }

    #[test]
    fn byte_budget_and_residency_hold_for_all() {
        for (name, mut p) in each_policy(100, STRIDES) {
            let mut s = Spec::new(100, 3, 4);
            // churny skewed workload well past capacity: a small hot core + rotating tail
            for i in 0..2000u32 {
                let k = if i % 3 == 0 { i % 7 } else { 100 + i };
                s.access(&mut *p, k);
            }
            assert!(!s.at.is_empty(), "{name}: policy emptied itself");
        }
    }

    #[test]
    fn fresh_is_cold_returning_is_hot() {
        // 2q and arc must place a first-seen key COLD and a returning (evicted then
        // re-missed) key HOT. Budget = 1 cold slot so the second key evicts the first.
        for name in ["2q", "arc"] {
            // budget 5 holds exactly one hot slot (4) — small enough that the 2nd admit
            // evicts the 1st, big enough that a HOT slot fits.
            let mut p = policy_for(name, 5, STRIDES, TwoQSplit::default()).unwrap();
            p.begin_batch();
            assert!(!p.hit(10));
            assert_eq!(
                p.admit(10).tier,
                Tier::Cold,
                "{name}: first-seen must be COLD"
            );
            p.begin_batch();
            assert!(!p.hit(20)); // evicts 10 (cold slot reused)
            let _ = p.admit(20);
            assert!(!p.contains(10), "{name}: 10 should have been evicted");
            p.begin_batch();
            assert!(!p.hit(10)); // 10 returns via the ghost
            assert_eq!(
                p.admit(10).tier,
                Tier::Hot,
                "{name}: a returning key must be HOT"
            );
        }
    }

    #[test]
    fn lru_admits_by_frequency() {
        // LRU has no ghost: placement is the decaying counter. First-seen COLD; a key
        // re-accessed after eviction crosses the threshold → HOT.
        let mut p = policy_for("lru", 5, STRIDES, TwoQSplit::default()).unwrap();
        p.begin_batch();
        assert!(!p.hit(10));
        assert_eq!(p.admit(10).tier, Tier::Cold);
        p.begin_batch();
        assert!(!p.hit(20));
        let _ = p.admit(20); // evicts 10
        p.begin_batch();
        assert!(!p.hit(10)); // second access → freq 2
        assert_eq!(p.admit(10).tier, Tier::Hot, "re-accessed key must be HOT");
    }

    #[test]
    fn arc_p_adapts_toward_frequency() {
        // A frequency-skewed workload (a hot core hit via the ghost) must drive ARC's
        // `p` DOWN from 0-start toward HOT... p rises on B1 hits (recency), falls on B2.
        // Here we just assert the hot core stays resident under churn (adaptivity works).
        let mut p = policy_for("arc", 60, STRIDES, TwoQSplit::default()).unwrap();
        let core: Vec<u32> = (0..5).collect();
        for round in 0..50u32 {
            for &k in &core {
                touch(&mut *p, k);
            }
            // churn distinct tail keys to pressure the cache
            for t in 0..8u32 {
                touch(&mut *p, 1000 + round * 8 + t);
            }
        }
        let core_resident = core.iter().filter(|&&k| p.contains(k)).count();
        assert!(
            core_resident >= 3,
            "frequent core evaporated: {core_resident}/5 resident"
        );
    }

    // Mirrors `RoutedPool::submit`'s BATCH protocol (hit()+protect() every hit, THEN
    // admit() every miss). A miss's eviction must never drop a key touched earlier in
    // the SAME batch, else the pin can't resolve its slot ("expert not resident after
    // alloc"). The other tests drive keys one-at-a-time, so they never hit this.

    /// xorshift64: deterministic and dependency-free, so a batch that fails replays.
    fn xorshift(r: &mut u64) -> u64 {
        *r ^= *r << 13;
        *r ^= *r >> 7;
        *r ^= *r << 17;
        *r
    }

    /// Draw one batch of DISTINCT keys, ~half of them re-drawn from what is already
    /// resident — that skew is what makes same-batch hits (and so same-batch pins) common.
    fn draw_batch(rng: &mut u64, resident: &[u32]) -> Vec<u32> {
        const KEYS: usize = 9;
        let mut batch: Vec<u32> = Vec::new();
        while batch.len() < KEYS {
            let k = if !resident.is_empty() && xorshift(rng).is_multiple_of(2) {
                resident[xorshift(rng) as usize % resident.len()]
            } else {
                (xorshift(rng) % 200) as u32
            };
            if !batch.contains(&k) {
                batch.push(k);
            }
        }
        batch
    }

    /// One policy under the batch protocol plus the independent residency tally its
    /// assertions are checked against. A struct so each pass stays a small method instead
    /// of a helper threading `name` through purely for the failure message.
    struct BatchRun {
        name: &'static str,
        p: Box<dyn HybridPolicy>,
        resident: HashSet<u32>,
    }
    impl BatchRun {
        fn new(name: &'static str) -> Self {
            Self {
                name,
                p: policy_for(name, 60, STRIDES, TwoQSplit::default()).expect("known policy"),
                resident: HashSet::new(),
            }
        }
        /// Pass 1: hit-and-protect everything that lands; returns the misses, in order.
        fn hit_pass(&mut self, batch: &[u32]) -> Vec<u32> {
            self.p.begin_batch();
            let mut misses = Vec::new();
            for &k in batch {
                if self.p.hit(k) {
                    self.p.protect(k);
                } else {
                    misses.push(k);
                }
            }
            misses
        }
        /// Pass 2: admit every miss. THE assertion — no admission may evict a key this
        /// same batch already touched, or the pin cannot resolve its slot.
        fn admit_pass(&mut self, batch: &[u32], misses: &[u32]) {
            for &k in misses {
                let a = self.p.admit(k);
                for e in &a.evicted {
                    assert!(
                        !batch.contains(e),
                        "{}: evicted {e}, a key touched in the current batch",
                        self.name
                    );
                    self.resident.remove(e);
                }
                self.resident.insert(k);
            }
        }
        fn one_batch(&mut self, rng: &mut u64) {
            let rv: Vec<u32> = self.resident.iter().copied().collect();
            let batch = draw_batch(rng, &rv);
            let misses = self.hit_pass(&batch);
            self.admit_pass(&batch, &misses);
            for &k in &batch {
                assert!(
                    self.p.contains(k),
                    "{}: batch key {k} not resident after its batch",
                    self.name
                );
            }
        }
    }

    #[test]
    fn batch_never_evicts_a_key_touched_this_batch() {
        for name in ["lru", "2q", "arc"] {
            let mut run = BatchRun::new(name);
            let mut rng = 0x1234_5678u64;
            for _ in 0..5000 {
                run.one_batch(&mut rng);
            }
        }
    }
}
