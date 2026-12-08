//! The addresses that show one physical page, in the order they were noted:
//! `victory-hle`'s books of where the title sees its pages (`xmem`'s
//! `Shown`) and the GPU side's books of the title's views (`crate::inplace`).
//!
//! A page is mostly shown at one address or a few. The title maps one
//! constant page into every empty tile of its tiled heaps (the "one page
//! repeated" ranges of `CopyPageMappings`), so that page's list grows to tens
//! of thousands of addresses, and moving each tile off it scanned the whole
//! list (`Vec::retain`), in both books: O(pages x list) in one call, seconds
//! in one frame during area loads.
//!
//! With `VICTORY_SHOWN_SETS=1` (off by default: a plain list, as before) a
//! list longer than [`LONG`] becomes [`Indexed`]: the same entries in the
//! same order (an address noted twice is there twice), but adding one and
//! taking an address out cost O(log n), not a scan.

use std::collections::{BTreeMap, HashMap};

/// Whether long lists are indexed (`VICTORY_SHOWN_SETS=1`; off by default),
/// read once.
pub fn sets_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_SHOWN_SETS").is_ok_and(|v| v == "1"))
}

/// Entries a list holds before it is indexed (with the switch on).
pub const LONG: usize = 16;

/// The addresses that show one page, in the order noted, each as often as
/// it was noted and not taken out since.
pub enum Addrs {
    /// A plain list: every take-out scans it.
    List(Vec<usize>),
    /// A long one, indexed by address.
    Indexed(Box<Indexed>),
}

impl Default for Addrs {
    fn default() -> Self {
        Addrs::List(Vec::new())
    }
}

/// The entries in order of noting (by a number that only grows), and where
/// each address is in that order.
#[derive(Default)]
pub struct Indexed {
    next: u64,
    order: BTreeMap<u64, usize>,
    at: HashMap<usize, Seqs>,
}

/// An address's places in [`Indexed::order`]: one, nearly always.
enum Seqs {
    One(u64),
    More(Vec<u64>),
}

impl Indexed {
    fn push(&mut self, address: usize) {
        let seq = self.next;
        self.next += 1;
        self.order.insert(seq, address);
        match self.at.get_mut(&address) {
            None => {
                self.at.insert(address, Seqs::One(seq));
            }
            Some(Seqs::One(first)) => {
                let first = *first;
                self.at.insert(address, Seqs::More(vec![first, seq]));
            }
            Some(Seqs::More(seqs)) => seqs.push(seq),
        }
    }

    fn remove(&mut self, address: usize) {
        match self.at.remove(&address) {
            None => {}
            Some(Seqs::One(seq)) => {
                self.order.remove(&seq);
            }
            Some(Seqs::More(seqs)) => {
                for seq in seqs {
                    self.order.remove(&seq);
                }
            }
        }
    }
}

/// The entries of an [`Addrs`], in order.
pub enum Iter<'a> {
    List(std::slice::Iter<'a, usize>),
    Indexed(std::collections::btree_map::Values<'a, u64, usize>),
}

impl Iterator for Iter<'_> {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        match self {
            Iter::List(it) => it.next().copied(),
            Iter::Indexed(it) => it.next().copied(),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Iter::List(it) => it.size_hint(),
            Iter::Indexed(it) => it.size_hint(),
        }
    }
}

impl Addrs {
    /// Notes `address` at the end; `sets`: a list longer than [`LONG`] is
    /// indexed ([`sets_on`]).
    pub fn push(&mut self, address: usize, sets: bool) {
        match self {
            Addrs::List(list) if sets && list.len() >= LONG => {
                let mut indexed = Indexed::default();
                for &at in list.iter() {
                    indexed.push(at);
                }
                indexed.push(address);
                *self = Addrs::Indexed(Box::new(indexed));
            }
            Addrs::List(list) => list.push(address),
            Addrs::Indexed(indexed) => indexed.push(address),
        }
    }

    /// Takes every entry of `address` out (as `retain` of the others did);
    /// how many entries were looked at for it.
    pub fn remove(&mut self, address: usize) -> usize {
        match self {
            Addrs::List(list) => {
                let looked = list.len();
                list.retain(|&at| at != address);
                looked
            }
            Addrs::Indexed(indexed) => {
                indexed.remove(address);
                1
            }
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Addrs::List(list) => list.len(),
            Addrs::Indexed(indexed) => indexed.order.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The entries, in the order noted.
    pub fn iter(&self) -> Iter<'_> {
        match self {
            Addrs::List(list) => Iter::List(list.iter()),
            Addrs::Indexed(indexed) => Iter::Indexed(indexed.order.values()),
        }
    }

    pub fn to_vec(&self) -> Vec<usize> {
        self.iter().collect()
    }
}

/// A small random source for the tests here and in the books that use this
/// (xorshift; the same sequence each run). Public only for `victory-hle`'s
/// tests; nothing else uses it.
#[doc(hidden)]
pub struct Steps(u64);

impl Steps {
    pub fn new(seed: u64) -> Self {
        Steps(seed | 1)
    }

    /// A number below `n`.
    pub fn below(&mut self, n: u64) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 % n.max(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same random notes and take-outs, with many addresses of one page
    /// and some noted twice, on the plain list as before and on [`Addrs`]
    /// with the switch on: the same entries in the same order after every
    /// step, and the same counts.
    #[test]
    fn an_indexed_list_holds_what_the_plain_list_holds() {
        for seed in [1, 2, 3, 0x5eed] {
            let mut steps = Steps::new(seed);
            let mut plain: Vec<usize> = Vec::new();
            let mut indexed = Addrs::default();
            let mut was_indexed = false;
            for step in 0..20_000 {
                // A few hundred addresses: long lists, and repeats.
                let address = 0x1_0000_0000 + steps.below(400) as usize * 0x1_0000;
                if steps.below(3) < 2 {
                    plain.push(address);
                    indexed.push(address, true);
                } else {
                    plain.retain(|&at| at != address);
                    indexed.remove(address);
                }
                was_indexed |= matches!(indexed, Addrs::Indexed(_));
                assert_eq!(indexed.len(), plain.len(), "seed {seed}, step {step}");
                if step % 97 == 0 || plain.len() < 3 {
                    assert_eq!(indexed.to_vec(), plain, "seed {seed}, step {step}");
                }
            }
            assert_eq!(indexed.to_vec(), plain, "seed {seed}");
            assert!(was_indexed, "the list grew past {LONG}");
        }
    }

    /// With the switch off a list stays a plain one, however long.
    #[test]
    fn off_it_stays_a_list() {
        let mut addrs = Addrs::default();
        for k in 0..1000 {
            addrs.push(k * 0x1_0000, false);
        }
        assert!(matches!(addrs, Addrs::List(_)));
        assert_eq!(addrs.remove(0), 1000);
        assert_eq!(addrs.len(), 999);
    }
}
