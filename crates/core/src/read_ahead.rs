//! The reads a pool started on a guess, before the layer that may want them has chosen.
//!
//! The reads of a selection join the list when a guess is made while they are in flight
//! ([`ReadAhead::follow`]).
//!
//! The policy counts such an expert as resident from the moment its slot is placed, and its bytes
//! land later. Until they have, three things hold, and this is their one author:
//! - its slot is no one else's: every batch opens with it pinned ([`ReadAhead::open_batch`]);
//! - whoever selects it gets its read's own ticket ([`ReadAhead::ticket`]);
//! - its first use is a miss, not a hit ([`ReadAhead::claim`]): the run paid a read for it.
//!
//! A read that lands before anything uses it leaves the list, and a later use of its expert is a
//! hit. So the misses count a little low, and `started - claimed` is an upper bound of the waste.
//!
//! A read stays listed until it has landed, whatever became of the pass that started it, so a pass
//! that failed half way leaves nothing to clean up.

use crate::hybrid::HybridPolicy;

/// One read: its expert's pool key, and `T`, what its consumer waits on.
struct Early<T> {
    key: u32,
    ticket: T,
    claimed: bool,
}

/// The guessed reads that may still be in flight, and the count of all of them.
pub struct ReadAhead<T> {
    reads: Vec<Early<T>>,
    started: u64,
    claimed: u64,
}

impl<T> Default for ReadAhead<T> {
    fn default() -> Self {
        Self {
            reads: Vec::new(),
            started: 0,
            claimed: 0,
        }
    }
}

impl<T: Copy> ReadAhead<T> {
    /// List `reads`, just started, of keys that are not listed.
    pub fn start(&mut self, reads: impl IntoIterator<Item = (u32, T)>) {
        let before = self.reads.len();
        self.reads
            .extend(reads.into_iter().map(|(key, ticket)| Early {
                key,
                ticket,
                claimed: false,
            }));
        self.started += (self.reads.len() - before) as u64;
    }

    /// List the reads of a selection, which counted them itself. One already listed stays as it is.
    pub fn follow(&mut self, reads: impl IntoIterator<Item = (u32, T)>) {
        for (key, ticket) in reads {
            if self.ticket(key).is_none() {
                self.reads.push(Early {
                    key,
                    ticket,
                    claimed: true,
                });
            }
        }
    }

    pub fn len(&self) -> usize {
        self.reads.len()
    }

    pub fn is_empty(&self) -> bool {
        self.reads.is_empty()
    }

    /// `[started, claimed]` over the run: the difference was used by nothing while it was
    /// listed.
    pub fn counts(&self) -> [u64; 2] {
        [self.started, self.claimed]
    }

    /// The tickets of every listed read.
    pub fn tickets(&self) -> impl Iterator<Item = T> + '_ {
        self.reads.iter().map(|r| r.ticket)
    }

    /// What a consumer of `key` waits on; `None` when no guessed read of it is listed.
    pub fn ticket(&self, key: u32) -> Option<T> {
        self.reads.iter().find(|r| r.key == key).map(|r| r.ticket)
    }

    /// Note a use of `key`: true for the first one of a listed read.
    pub fn claim(&mut self, key: u32) -> bool {
        let read = self.reads.iter_mut().find(|r| r.key == key && !r.claimed);
        let first = read.map(|r| r.claimed = true).is_some();
        self.claimed += u64::from(first);
        first
    }

    /// Take the reads that have `landed` off the list, except of the keys to `keep`, and return
    /// their keys.
    pub fn retire(&mut self, keep: impl Fn(u32) -> bool, landed: impl Fn(T) -> bool) -> Vec<u32> {
        let done = |r: &mut Early<T>| !keep(r.key) && landed(r.ticket);
        self.reads.extract_if(.., done).map(|r| r.key).collect()
    }

    /// Open `policy`'s next batch with every listed read's slot pinned.
    pub fn open_batch(&self, policy: &mut dyn HybridPolicy) {
        policy.begin_batch();
        self.reads.iter().for_each(|r| policy.pin(r.key));
    }
}

#[cfg(test)]
mod tests;
