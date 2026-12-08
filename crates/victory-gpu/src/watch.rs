//! Which title memory the title wrote since a host copy took it (decision
//! 0007, "Copies of title memory"). The runtime reserves title GPU memory
//! with write watching (`victory-hle` xmem), so the kernel keeps a dirty bit
//! per 4 KiB page; asking for a range's written pages also clears them. Host
//! copies of the same memory can overlap (nested buffers, textures in
//! buffers), so what one asks is kept here for the others: a journal of
//! each page's last write, numbered by the asking.
//!
//! Physical-page views (xmem's sections) cannot be write-watched. There a
//! copy leaves each 64 KiB block it took read-only, and our vectored handler
//! takes the first write to it: it notes the block as written and gives the
//! write access back. The runtime tells us when it maps or unmaps views
//! ([`title_memory_remapped`]), which resets their protection. Blocks found
//! wholly uncommitted are skipped while they remain so; one query can
//! confirm a whole region, including ordinary reservations between views.
//!
//! The title shows one physical page at several addresses, and writes it
//! through one while the card reads it at another. So a block is clean, and
//! known by its bit, only while every view of its page is read-only
//! ([`cover`]): a write through any of them faults, opens them all and takes
//! clean and bit from all of them ([`open`]). A view mapped anew of a page
//! that is guarded elsewhere has the others looked at again
//! ([`views_mapped`]). What we write ourselves is told at one address and
//! counts at all ([`writing`], [`landed_beside`], [`wrote`]). Not so for a
//! page shown in more than [`MANY_VIEWS`] places (what the title shows where
//! it has nothing). `VICTORY_VIEW_GUARD=0`: each address for itself, as
//! before.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Bound, RangeBounds};
use std::sync::{Condvar, Mutex, RwLock};

/// The unit tracked and copied: 64 KiB, the console's page (the kernel's
/// 4 KiB pages fold into it). Finer units made the checks of the world's
/// big buffers cost more than the copies they saved.
pub(crate) const PAGE: usize = 64 << 10;
/// The kernel's page, the unit of its answers.
const KERNEL_PAGE: usize = 4096;

/// The parts of a page.
const PARTS: usize = PAGE / KERNEL_PAGE;
/// All of them.
const WHOLE: u16 = u16::MAX;

/// Whether the parts of a page that the kernel names are kept, and a refresh
/// copies those (`VICTORY_PAGE_PARTS=0`: the 64 KiB page, as before).
///
/// The kernel says which 4 KiB pages were written, and a copy took the 64 KiB
/// around each: 29 MB a frame written so were most of 114 MB copied, and as
/// much sent up and hashed again on the card (session play-1125-0203, run
/// cpu-2). What is checked is as before, a page.
fn parts_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PAGE_PARTS").is_none_or(|v| v != "0"))
}

impl Journal {
    /// Page `page` was found written by asking `now`: the parts in `parts`
    /// (a bit each). The asking that found it written before (0: none).
    fn note(&mut self, page: usize, parts: u16, now: u64) -> u64 {
        self.turn = self.turn.wrapping_add(1);
        let before = self.written.note(page, now);
        if parts == WHOLE || !parts_on() {
            self.parts.remove(&page);
            return before;
        }
        let all = self.parts.entry(page).or_insert([before; PARTS]);
        for (k, at) in all.iter_mut().enumerate() {
            if parts >> k & 1 != 0 {
                *at = now;
            }
        }
        before
    }

    /// The parts of `page` written by an asking after `taken`.
    fn parts_since(&self, page: usize, taken: u64) -> u16 {
        match self.parts.get(&page) {
            Some(all) => all.iter().enumerate().filter(|(_, at)| **at > taken).fold(0, |m, (k, _)| m | 1 << k),
            None => WHOLE,
        }
    }
}

/// Of the pages of a copy that were written after it took them (page number,
/// the asking it took the page at): the parts to take again, a bit for each
/// 4 KiB, in the same order.
pub(crate) fn parts_written(pages: &[(usize, u64)]) -> Vec<u16> {
    // (Most refreshes take pages they never took before: none to look at, and
    // no lock for the look.)
    if pages.is_empty() {
        return Vec::new();
    }
    let j = journal();
    pages.iter().map(|&(page, taken)| j.parts_since(page, taken)).collect()
}

/// Numbers the askings; 0 is "never". Counted up with the journal held
/// (shared will do: what notes an answer holds it alone).
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn next_asking() -> u64 {
    ASKED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// A title-memory range whose changed pages another subsystem needs to read.
pub(crate) struct Tracked {
    start: usize,
    end: usize,
    seen: Mutex<BTreeMap<usize, u64>>,
}

/// Tracks a runtime GPU-memory range, including physical-page views when
/// `views` is true. Other process memory is not tracked.
pub(crate) fn track(start: usize, len: usize, views: bool) -> Option<Tracked> {
    let end = start.checked_add(len)?;
    if len == 0 || writes(start, end, views).is_none() {
        return None;
    }
    Some(Tracked {
        start,
        end,
        seen: Mutex::default(),
    })
}

/// Whether the journal keeps the pages' askings in a `BTreeMap`
/// (`VICTORY_JOURNAL_TREE=1`: as before the pieces), for a run that compares
/// the two.
fn tree() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_JOURNAL_TREE"))
}

/// The askings that last found each page written: page number → the asking
/// (0: never, as far as we know), in pieces of [`Written::PAGES`] pages made
/// when first needed.
///
/// This was a `BTreeMap` of every page ever written. It holds some 100,000 of
/// them by the end of an hour (the title writes 7,000 pages a frame and the
/// map is never cut back), so every question about a range walked four to six
/// of its nodes, a cache miss each: the ~8,000 refreshes a frame that were
/// told "nothing new" (85 % of them) paid as much as the copies of the 53 MB
/// that did change (report-copies, section 3). A piece is one array read, and
/// the pages of a copy — 1.6 KB of a 64 KiB page — are in one piece, in cache.
struct Written {
    pieces: std::collections::HashMap<usize, Box<[u64]>, std::hash::BuildHasherDefault<PageHash>>,
    /// The map this was, kept for [`tree`]; only one of the two holds
    /// anything.
    tree: BTreeMap<usize, u64>,
}

impl Written {
    /// The pages of a piece: 32 MiB of title memory, a 4 KiB array.
    const PAGES: usize = 512;

    const fn new() -> Written {
        Written {
            pieces: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            tree: BTreeMap::new(),
        }
    }

    /// The asking that last found `page` written (0: none known).
    #[cfg(test)]
    fn get(&self, page: usize) -> u64 {
        if tree() {
            return self.tree.get(&page).copied().unwrap_or(0);
        }
        self.piece_get(page)
    }

    #[cfg(test)]
    fn piece_get(&self, page: usize) -> u64 {
        self.pieces.get(&(page / Self::PAGES)).map_or(0, |piece| piece[page % Self::PAGES])
    }

    /// `page` was found written by asking `now`: the asking that found it
    /// written before (0: none).
    fn note(&mut self, page: usize, now: u64) -> u64 {
        if tree() {
            return self.tree.insert(page, now).unwrap_or(0);
        }
        self.pieces_note(page, now)
    }

    fn pieces_note(&mut self, page: usize, now: u64) -> u64 {
        let (piece, at) = (page / Self::PAGES, page % Self::PAGES);
        let words = self.pieces.entry(piece).or_insert_with(|| vec![0u64; Self::PAGES].into_boxed_slice());
        let before = words[at];
        words[at] = now;
        before
    }

    /// The pages of `[first, last)` written at some time, in page order, into
    /// `out`: as `range(first..last)` of the map this was. (A piece is looked
    /// up once, whatever the range's length: a texture's 16 MiB is one.)
    fn range_into(&self, first: usize, last: usize, out: &mut Vec<(usize, u64)>) {
        out.clear();
        if tree() {
            out.extend(self.tree.range(first..last).map(|(&page, &write)| (page, write)));
            return;
        }
        self.pieces_into(first, last, out);
    }

    fn pieces_into(&self, first: usize, last: usize, out: &mut Vec<(usize, u64)>) {
        out.clear();
        if first >= last {
            return;
        }
        for piece in first / Self::PAGES..=(last - 1) / Self::PAGES {
            let Some(words) = self.pieces.get(&piece) else {
                continue;
            };
            let base = piece * Self::PAGES;
            let lo = first.max(base) - base;
            let hi = last.min(base + Self::PAGES) - base;
            for (at, &write) in words[lo..hi].iter().enumerate() {
                if write != 0 {
                    out.push((base + lo + at, write));
                }
            }
        }
    }

    /// Whether no page of `[first, last)` was written after it was taken: by
    /// an asking later than `taken`'s (by page, from `first`) or, for all of
    /// them, `ranged`. As `range(first..last).all(..)` of the map this was.
    fn all_taken(&self, first: usize, last: usize, taken: &[u64], ranged: u64) -> bool {
        if tree() {
            return self.tree.range(first..last).all(|(&page, &write)| write <= taken[page - first].max(ranged));
        }
        self.pieces_all_taken(first, last, taken, ranged)
    }

    fn pieces_all_taken(&self, first: usize, last: usize, taken: &[u64], ranged: u64) -> bool {
        if first >= last {
            return true;
        }
        for piece in first / Self::PAGES..=(last - 1) / Self::PAGES {
            let Some(words) = self.pieces.get(&piece) else {
                continue;
            };
            let base = piece * Self::PAGES;
            let lo = first.max(base) - base;
            let hi = last.min(base + Self::PAGES) - base;
            for (at, &write) in words[lo..hi].iter().enumerate() {
                if write != 0 && write > taken[base + lo + at - first].max(ranged) {
                    return false;
                }
            }
        }
        true
    }
}

struct Journal {
    /// Page number → the asking that last found it written.
    written: Written,
    /// The same for each of a page's sixteen parts ([`KERNEL_PAGE`]), where
    /// the parts are known ([`parts_on`]); a page that is not here was
    /// written whole, as far as anyone knows.
    parts: std::collections::HashMap<usize, [u64; PARTS], std::hash::BuildHasherDefault<PageHash>>,
    /// Page ranges asked ahead for a submission's refreshes ([`ask_ahead`])
    /// and the asking that did: `writes` answers for a range inside one
    /// from the journal, without another kernel call.
    ahead: Vec<(usize, usize)>,
    ahead_asked: u64,
    /// The ahead asking stands for a whole submission ([`ask_once`]): no
    /// other ahead asking is made, and `ahead` stays, until
    /// [`ask_once_end`].
    kept: bool,
    /// Counted up on every change of `written` or `ahead`: a [`Snapshot`]
    /// that sees it move does not answer any more (the next question takes
    /// the journal again).
    turn: u64,
}

/// Read by many threads at once (a submission's refreshes run on several),
/// written only to note an answer: the kernel is asked, and view memory
/// guarded, with the range held in [`ASKING`] and not under this lock. Under
/// one lock for all of it those threads ran one at a time: 22 of 96 looks at
/// the submitting thread, and one in six of those at the six threads beside
/// it, found it waiting for that lock (run pooloff1).
static JOURNAL: RwLock<Journal> = RwLock::new(Journal {
    written: Written::new(),
    parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
    ahead: Vec::new(),
    ahead_asked: 0,
    kept: false,
    turn: 0,
});

fn journal() -> std::sync::RwLockReadGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_read() {
        return j;
    }
    waited(1, || JOURNAL.read().unwrap_or_else(|e| e.into_inner()))
}

fn journal_mut() -> std::sync::RwLockWriteGuard<'static, Journal> {
    if let Ok(j) = JOURNAL.try_write() {
        return j;
    }
    waited(2, || JOURNAL.write().unwrap_or_else(|e| e.into_inner()))
}

/// Since the last line: waits and nanoseconds of waiting, of all threads, for
/// the ranges held ([`ASKING`]), the journal to read it, the journal to note
/// in it, and the guards (faults of the title's among them).
#[cfg(feature = "diagnostics")]
static WAITS: [[std::sync::atomic::AtomicU64; 2]; 4] = [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 4];

#[cfg(feature = "diagnostics")]
fn waited<T>(what: usize, f: impl FnOnce() -> T) -> T {
    use std::sync::atomic::Ordering::Relaxed;
    let began = std::time::Instant::now();
    let got = f();
    WAITS[what][0].fetch_add(1, Relaxed);
    WAITS[what][1].fetch_add(began.elapsed().as_nanos() as u64, Relaxed);
    got
}

#[cfg(not(feature = "diagnostics"))]
fn waited<T>(_: usize, f: impl FnOnce() -> T) -> T {
    f()
}

/// [`WAITS`], taken, for the log: per frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn lock_waits(frames: f64) -> String {
    let of = |what: usize| {
        let [n, ns] = [0, 1].map(|i| WAITS[what][i].swap(0, std::sync::atomic::Ordering::Relaxed));
        format!("{:.0} {:.2} ms", n as f64 / frames, ns as f64 / 1e6 / frames)
    };
    let [locked, waiting, holding, unlocked, opening, fell] =
        std::array::from_fn(|i| FAULTS[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / frames);
    format!(
        "ranges held {}, journal read {}, journal noted in {}, guards {}; write faults opened under the guards' lock {locked:.0} \
         ({:.2} ms waiting for it, {:.2} ms holding it), without it {unlocked:.0} ({:.2} ms), going the locked way after all \
         {fell:.0} (VICTORY_FAULT_UNLOCKED)",
        of(0),
        of(1),
        of(2),
        of(3),
        waiting / 1e6,
        holding / 1e6,
        opening / 1e6
    )
}

/// The page ranges some thread is asking about: asking forgets what it
/// answers, so until the answer is in the journal no other thread may ask
/// about any of the same pages (it would be told they were not written).
/// Taken before the journal's lock, never under it.
static ASKING: (Mutex<Vec<(usize, usize)>>, Condvar) = (Mutex::new(Vec::new()), Condvar::new());

/// Pages `[first, last)` held in [`ASKING`] until dropped.
struct Asking(usize, usize);

impl Asking {
    fn hold(first: usize, last: usize) -> Asking {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if held.iter().any(|&(a, b)| a < last && first < b) {
            held = waited(0, || {
                let mut held = held;
                while held.iter().any(|&(a, b)| a < last && first < b) {
                    held = ASKING.1.wait(held).unwrap_or_else(|e| e.into_inner());
                }
                held
            });
        }
        held.push((first, last));
        Asking(first, last)
    }

    /// Everything: an asking for a whole submission.
    fn hold_all() -> Asking {
        Asking::hold(0, usize::MAX)
    }
}

impl Drop for Asking {
    fn drop(&mut self) {
        let mut held = ASKING.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = held.iter().position(|&r| r == (self.0, self.1)) {
            held.swap_remove(i);
        }
        drop(held);
        ASKING.1.notify_all();
    }
}

thread_local! {
    /// Room for the kernel's answer.
    static FOUND: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
    /// Ranges (first page, past the last) the kernel refused this thread,
    /// the [`refusals_stand`] they stand under, and how many of the ranges
    /// in [`GIVEN`] it has looked at.
    static REFUSED: std::cell::RefCell<(u64, u64, std::collections::HashSet<(usize, usize)>)> =
        std::cell::RefCell::new((u64::MAX, 0, Default::default()));
}

/// Memory the title was given near a refused range (pages, first and past
/// the last), the last [`GIVEN_KEPT`] of it, and how many were ever put in.
static GIVEN: Mutex<(u64, std::collections::VecDeque<(usize, usize)>)> = Mutex::new((0, std::collections::VecDeque::new()));
/// [`GIVEN`]'s count, read with no lock.
static GIVEN_TOLD: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
const GIVEN_KEPT: usize = 256;

/// The MiB of address space a refused range touched, hashed to one bit
/// each: memory given anywhere else is not put in [`GIVEN`].
static NEAR: [std::sync::atomic::AtomicU64; 128] = [const { std::sync::atomic::AtomicU64::new(0) }; 128];

/// The bits of [`NEAR`] for the MiB of `[at, end)`, `f` called on each
/// (word, bit) until it says to stop; all of them past 8,192 MiB.
fn near_bits(at: usize, end: usize, mut f: impl FnMut(usize, u64) -> bool) {
    let (from, to) = (at >> 20, end.saturating_sub(1).max(at) >> 20);
    if to - from >= 8192 {
        for word in 0..NEAR.len() {
            if !f(word, u64::MAX) {
                return;
            }
        }
        return;
    }
    for mib in from..=to {
        let hash = (mib as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 51;
        if !f(hash as usize / 64, 1 << (hash % 64)) {
            return;
        }
    }
}

/// Whether a range the kernel refused is left unasked for a while
/// (`VICTORY_REFUSED_KEEP=0`: every asking goes to the kernel, as before).
fn keep_refusals() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFUSED_KEEP").is_none_or(|v| v != "0"))
}

/// What a refusal stands under: the 64 frames it was made in. Inside that
/// it stands until the title is given memory over it ([`refusals_given`]):
/// only memory allocated write-watched turns a refusal into an answer.
/// Freed memory, and views mapped or unmapped, stay refused.
///
/// In a 20 s stretch of a title's intro, 65 askings a frame were refused
/// (ranges across reservations, and views), the same ranges again every
/// frame though nothing about them changed, 2.6 ms of kernel calls a
/// frame. Each thread keeps its own, so asking takes no lock all threads
/// share. A refusal kept by mistake costs time, not correctness: the range
/// is guarded, as any range the kernel refuses, and the asking after
/// finds every page written since. Every 64 frames all are asked again, in
/// case memory changed with nobody telling.
fn refusals_stand() -> u64 {
    crate::frame::current() / 64
}

/// The title was given memory at `[at, at + len)`: refusals of ranges that
/// overlap it are asked again.
fn refusals_given(at: usize, len: usize) {
    use std::sync::atomic::Ordering::{Relaxed, Release};
    if len == 0 || !keep_refusals() {
        return;
    }
    let mut near = false;
    near_bits(at, at.saturating_add(len), |word, bit| {
        near = NEAR[word].load(Relaxed) & bit != 0;
        !near
    });
    if !near {
        return;
    }
    let mut g = GIVEN.lock().unwrap_or_else(|e| e.into_inner());
    g.1.push_back((at / PAGE, at.saturating_add(len).div_ceil(PAGE)));
    if g.1.len() > GIVEN_KEPT {
        g.1.pop_front();
    }
    g.0 += 1;
    GIVEN_TOLD.store(g.0, Release);
}

/// This thread's refusals as they stand now: all gone with a new
/// [`refusals_stand`], those the title was given memory over since gone.
fn refusals<T>(f: impl FnOnce(&mut std::collections::HashSet<(usize, usize)>) -> T) -> T {
    use std::sync::atomic::Ordering::Acquire;
    let stand = refusals_stand();
    REFUSED.with(|r| {
        let mut r = r.borrow_mut();
        let (at, seen, ranges) = &mut *r;
        if *at != stand {
            *at = stand;
            *seen = GIVEN_TOLD.load(Acquire);
            ranges.clear();
        } else if GIVEN_TOLD.load(Acquire) != *seen {
            let g = GIVEN.lock().unwrap_or_else(|e| e.into_inner());
            let new = (g.0 - *seen) as usize;
            if new > g.1.len() {
                ranges.clear();
            } else {
                for &(a, b) in g.1.iter().skip(g.1.len() - new) {
                    ranges.retain(|&(first, last)| b <= first || last <= a);
                }
            }
            *seen = g.0;
        }
        f(ranges)
    })
}

/// The pages of `[first, last)` the kernel says were written since it was
/// last asked, in order, each once, with their written parts; `None` if the range is not write-watched
/// memory of one reservation. The caller holds the range ([`Asking`]).
fn kernel_written(first: usize, last: usize) -> Option<Vec<(usize, u16)>> {
    let mut pages = Vec::new();
    kernel_written_onto(first, last, &mut pages).then_some(pages)
}

/// [`kernel_written`], its pages put behind those `pages` holds (each found
/// page once, joined only with pages found by this call); whether the range
/// is write-watched (if not, `pages` is as it was).
fn kernel_written_onto(first: usize, last: usize, pages: &mut Vec<(usize, u16)>) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    const WRITE_WATCH_FLAG_RESET: u32 = 1;
    let from = pages.len();
    if keep_refusals() && refusals(|r| r.contains(&(first, last))) {
        return false;
    }
    FOUND.with(|found| {
        let mut found = found.borrow_mut();
        let mut count = (last - first) * PAGE / KERNEL_PAGE;
        if found.len() < count {
            found.resize(count, 0);
        }
        let mut granularity = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: the answer buffer holds `count` entries.
        let asked = std::time::Instant::now();
        let failed = unsafe {
            GetWriteWatch(
                WRITE_WATCH_FLAG_RESET,
                (first * PAGE) as *const _,
                (last - first) * PAGE,
                found.as_mut_ptr().cast(),
                &mut count,
                &mut granularity,
            )
        } != 0;
        KERNEL[0].fetch_add(asked.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        KERNEL[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if crate::classmeter::on() {
            crate::classmeter::watched(first * PAGE, asked, if failed { 0 } else { count as u64 });
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(10, u64::from(failed));
            tally(11, started.elapsed().as_nanos() as u64);
        }
        if failed {
            if keep_refusals() {
                near_bits(first * PAGE, last * PAGE, |word, bit| {
                    NEAR[word].fetch_or(bit, std::sync::atomic::Ordering::Relaxed);
                    true
                });
                refusals(|r| r.insert((first, last)));
            }
            return false;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(12, count as u64);
            use crate::copystat::{C, add};
            add(C::Watches, 1);
            add(C::WatchUs, started.elapsed().as_micros() as u64);
            slow(started.elapsed().as_micros() as u64);
            tally(0, 1);
            tally(1, ((last - first) * (PAGE >> 10)) as u64);
        }
        for &at in &found[..count] {
            let (page, part) = (at / PAGE, 1u16 << (at % PAGE / KERNEL_PAGE));
            match pages[from..].last_mut() {
                Some((last, parts)) if *last == page => *parts |= part,
                _ => pages.push((page, part)),
            }
        }
        true
    })
}

/// Ranges of one submission closer than this are asked about together:
/// walking the pages between them costs less than another kernel call (a
/// call that resets written pages costs 30-70 microseconds whatever the
/// range).
const AHEAD_GAP: usize = (8 << 20) / PAGE;
/// The most one asking covers (its answer needs 8 bytes per 4 KiB page).
const AHEAD_MAX: usize = (1 << 30) / PAGE;

/// Asks the kernel about many ranges `(start, end)` at once, before the
/// [`writes`] of each: ranges close together are one asking, and `writes`
/// then answers from the journal until [`ask_ahead_done`]. The world's
/// submissions refresh thousands of host copies (6,664 askings a frame,
/// 456 ms, in run 14). Ranges that are not write-watched, or lie alone, are
/// left to `writes`.
pub(crate) fn ask_ahead(ranges: &[(usize, usize)]) {
    // The submission's one asking stands ([`ask_once`]): nothing to gather.
    if journal().kept {
        return;
    }
    let wanted = || {
        ranges
            .iter()
            // Not view memory known by its bits: the kernel would refuse the
            // asking (and, asked together with others, theirs).
            .filter(|r| r.0 < r.1 && !published(r.0, r.1))
            .map(|&(start, end)| (start / PAGE, end.div_ceil(PAGE)))
    };
    if crate::switch::submit_reuse() {
        return ask_ahead_kept(wanted());
    }
    let mut pieces: Vec<(usize, usize)> = wanted().collect();
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    // The submission's one asking stands ([`ask_once`]): what it does not
    // hold is left to `writes`.
    if journal().kept {
        return;
    }
    // `VICTORY_ASK_GROUP=1`: runs kept within one reservation. Off: finding
    // the reservation asks `VirtualQuery`, which walks the title's big pools
    // (asking the write watch went 2.5 -> 55 ms a frame).
    if crate::switch::lane_cuts() && std::env::var_os("VICTORY_ASK_GROUP").is_some_and(|v| v == "1") {
        // (Before the ranges are held: nothing of this asks the kernel about
        // writes.)
        let runs = ahead_runs(&pieces, reservation_of());
        let _all = Asking::hold_all();
        let (mut asked, mut written) = (Vec::new(), Vec::new());
        for (i, k) in runs {
            ask_run(&pieces[i..k], &mut asked, &mut written);
        }
        note_hot(&written);
        let mut j = journal_mut();
        j.ahead_asked = next_asking();
        j.ahead = asked;
        let now = j.ahead_asked;
        for (page, parts) in written {
            j.note(page, parts, now);
        }
        return;
    }
    let _all = Asking::hold_all();
    let (mut asked, mut written) = (Vec::new(), Vec::new());
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(&pieces[i..k], &mut asked, &mut written);
        i = k;
    }
    note_hot(&written);
    let mut j = journal_mut();
    j.turn = j.turn.wrapping_add(1);
    j.ahead_asked = next_asking();
    // (In page order for `covers`.)
    asked.sort_unstable();
    j.ahead = asked;
    let now = j.ahead_asked;
    for (page, parts) in written {
        j.note(page, parts, now);
    }
}

crate::scratch_slots! {
    static AHEAD_PIECES: (usize, usize);
    static AHEAD_ASKED: (usize, usize);
    static AHEAD_WRITTEN: (usize, u16);
}

/// [`ask_ahead`] from `wanted` (its pieces, as it finds them) with buffers
/// kept per thread (`VICTORY_SUBMIT_REUSE=1`): the same askings, in the same
/// order, and the same notes. The journal's `ahead` is swapped with the
/// buffer the asked ranges were put in, not replaced by a new one.
fn ask_ahead_kept(wanted: impl Iterator<Item = (usize, usize)>) {
    use crate::scratch::Scratch;
    let mut pieces = Scratch::take(&AHEAD_PIECES);
    pieces.extend(wanted);
    if pieces.len() < 2 {
        return;
    }
    pieces.sort_unstable();
    if journal().kept {
        return;
    }
    let (mut asked, mut written) = (Scratch::take(&AHEAD_ASKED), Scratch::take(&AHEAD_WRITTEN));
    if crate::switch::lane_cuts() && std::env::var_os("VICTORY_ASK_GROUP").is_some_and(|v| v == "1") {
        let runs = ahead_runs(&pieces, reservation_of());
        let _all = Asking::hold_all();
        for (i, k) in runs {
            ask_run(&pieces[i..k], &mut asked, &mut written);
        }
        note_hot(&written);
        let mut j = journal_mut();
        j.ahead_asked = next_asking();
        std::mem::swap(&mut j.ahead, &mut *asked);
        let now = j.ahead_asked;
        for &(page, parts) in written.iter() {
            j.note(page, parts, now);
        }
        return;
    }
    let _all = Asking::hold_all();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let mut k = i + 1;
        while k < pieces.len()
            && pieces[k].0 <= last + AHEAD_GAP
            && last.max(pieces[k].1) - first <= AHEAD_MAX
        {
            last = last.max(pieces[k].1);
            k += 1;
        }
        ask_run(&pieces[i..k], &mut asked, &mut written);
        i = k;
    }
    note_hot(&written);
    let mut j = journal_mut();
    j.ahead_asked = next_asking();
    std::mem::swap(&mut j.ahead, &mut *asked);
    let now = j.ahead_asked;
    for &(page, parts) in written.iter() {
        j.note(page, parts, now);
    }
}

/// With `VICTORY_LANE_CUTS=1`: pieces of one reservation closer than this
/// are asked about together ([`ahead_runs`]). A kernel call costs 30-70
/// microseconds whatever the range; what the pages between cost is the few
/// the title wrote there, and those are noted as any found written (and
/// would have been found by the next asking that holds them).
const RESERVATION_GAP: usize = (32 << 20) / PAGE;

/// [`ask_ahead`]'s runs of `pieces` (page ranges, in order), as index
/// ranges `[i, k)`, with `VICTORY_LANE_CUTS=1`: a run never goes from one
/// reservation into another, where the kernel refuses the asking (and
/// [`ask_run`] asked again by halves, each half that lies in one
/// reservation a call of its own); within one reservation pieces up to
/// [`RESERVATION_GAP`] apart join. Where the reservation of a piece is not
/// known, as without the switch: up to [`AHEAD_GAP`] apart. `reservation`:
/// the reservation (allocation base) a page lies in, if known; asked about
/// each run's first piece and each piece that might join it.
fn ahead_runs(pieces: &[(usize, usize)], mut reservation: impl FnMut(usize) -> Option<usize>) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < pieces.len() {
        let first = pieces[i].0;
        let mut last = pieces[i].1;
        let base = reservation(first);
        let mut k = i + 1;
        while k < pieces.len() && last.max(pieces[k].1) - first <= AHEAD_MAX {
            let at = pieces[k].0;
            let joins = match (base, if at <= last + RESERVATION_GAP { reservation(at) } else { None }) {
                (Some(a), Some(b)) => a == b,
                _ => at <= last + AHEAD_GAP,
            };
            if !joins {
                break;
            }
            last = last.max(pieces[k].1);
            k += 1;
        }
        runs.push((i, k));
        i = k;
    }
    runs
}

/// The reservation (allocation base) a page lies in, if it lies in one:
/// through `VirtualQuery`, the last region found kept (pieces come in
/// order, and most lie in a few big regions).
fn reservation_of() -> impl FnMut(usize) -> Option<usize> {
    use windows_sys::Win32::System::Memory::{MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
    // The region last found: its start, end, and the reservation it is of.
    let mut known: Option<(usize, usize, usize)> = None;
    move |page: usize| {
        let at = page * PAGE;
        if let Some((from, to, base)) = known
            && from <= at
            && at < to
        {
            return Some(base);
        }
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 || info.State == MEM_FREE {
            return None;
        }
        let (from, base) = (info.BaseAddress as usize, info.AllocationBase as usize);
        known = Some((from, from.saturating_add(info.RegionSize), base));
        Some(base)
    }
}

/// Since the last frame line: the kernel askings that took a millisecond
/// or more, their microseconds, and the longest asking's. An asking walks
/// page tables, some ten microseconds for most ranges; in run 75 the 2,644
/// askings of a frame took 219 ms in the lines where the pass over the
/// heap's views ran long, 25-50 ms in the others. These numbers say
/// whether a few askings wait for something or all of them are slow.
#[cfg(feature = "diagnostics")]
static SLOW: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

#[cfg(feature = "diagnostics")]
fn slow(us: u64) {
    use std::sync::atomic::Ordering::Relaxed;
    if us >= 1000 {
        SLOW[0].fetch_add(1, Relaxed);
        SLOW[1].fetch_add(us, Relaxed);
    }
    SLOW[2].fetch_max(us, Relaxed);
}

/// [`SLOW`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn slow_asks() -> [u64; 3] {
    [0, 1, 2].map(|i| SLOW[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// Whether a thread asks, between a submission's askings, about the memory
/// they found written (`VICTORY_ASK_EARLY=<ms>` between its rounds; off
/// unless given: in run cpu-2 the submissions' own askings were none the
/// cheaper for its 650 a frame, 12 to 18 ms where 9 were).
///
/// An asking's cost is the pages it finds written and resets, some 1.4
/// microseconds each, and the title writes 7,000 a frame: the first
/// submission that refreshes its 174 MB heap stood 8 to 10 ms in one call
/// (session play-1125-0203). Asked a little at a time while the title
/// records, the same pages are in the journal when the submission comes, and
/// its own asking finds those written since.
///
/// Nothing is seen later than before: a page goes into the journal as found
/// written by an asking of its own number, as from any thread that asks, and
/// the submission still asks for itself. A page the title writes again after
/// such a round faults once more.
fn early() -> Option<std::time::Duration> {
    static EVERY: std::sync::OnceLock<Option<std::time::Duration>> = std::sync::OnceLock::new();
    *EVERY.get_or_init(|| {
        let ms = match std::env::var("VICTORY_ASK_EARLY") {
            Ok(v) => v.trim().parse::<f64>().unwrap_or(2.0),
            Err(_) => 0.0,
        };
        std::time::Duration::try_from_secs_f64(ms / 1000.0).ok().filter(|d| !d.is_zero())
    })
}

/// The pieces of memory (by [`EARLY_PIECE`] pages) that submissions' askings
/// found written lately: how many pages each, halved every round of 64.
static HOT: Mutex<BTreeMap<usize, u32>> = Mutex::new(BTreeMap::new());
/// The pieces asked in a round, at most.
const EARLY_MOST: usize = 24;
/// The pages of a piece: 2 MiB.
const EARLY_PIECE: usize = (2 << 20) / PAGE;
/// Told when a submission asked.
static HOT_MOVED: Condvar = Condvar::new();

/// Since the last frame line: pieces asked early, the microseconds of it.
static EARLY: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`EARLY`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn early_asks() -> [u64; 2] {
    [0, 1].map(|i| EARLY[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A submission's asking found `written` (pages).
fn note_hot(written: &[(usize, u16)]) {
    let Some(every) = early() else {
        return;
    };
    let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
    for (page, _) in written {
        let n = hot.entry(page / EARLY_PIECE).or_default();
        *n = (*n + 1).min(1 << 10);
    }
    HOT_MOVED.notify_one();
    drop(hot);
    static STARTED: std::sync::Once = std::sync::Once::new();
    STARTED.call_once(|| {
        let _ = std::thread::Builder::new().name("victory-ask-early".into()).spawn(move || ask_early(every));
    });
}

fn ask_early(every: std::time::Duration) {
    use std::sync::atomic::Ordering::Relaxed;
    // So many rounds without a submission's asking: wait for one.
    const IDLE: u32 = 100;
    let mut round = 0u32;
    let mut idle = 0;
    let mut last = 0u64;
    loop {
        std::thread::sleep(every);
        let pieces: Vec<usize> = {
            let mut hot = HOT.lock().unwrap_or_else(|e| e.into_inner());
            let now = ASKED.load(Relaxed);
            idle = if now == last { idle + 1 } else { 0 };
            while idle > IDLE {
                hot = HOT_MOVED.wait(hot).unwrap_or_else(|e| e.into_inner());
                idle = 0;
            }
            round += 1;
            if round % 64 == 0 {
                hot.retain(|_, n| {
                    *n /= 2;
                    *n > 0
                });
            }
            // The most written: a piece with a few pages is as dear to ask as
            // one with many.
            let mut most: Vec<(u32, usize)> = hot.iter().filter(|h| *h.1 >= 16).map(|(&p, &n)| (n, p)).collect();
            most.sort_unstable_by(|a, b| b.cmp(a));
            most.into_iter().take(EARLY_MOST).map(|(_, p)| p).collect()
        };
        let began = std::time::Instant::now();
        let mut asked = 0;
        for piece in pieces {
            // (A submission's asking stands: what it holds is answered from
            // the journal, and costs nothing here.)
            if published(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE) {
                continue;
            }
            asked += 1;
            let _ = writes(piece * EARLY_PIECE * PAGE, (piece + 1) * EARLY_PIECE * PAGE, false);
        }
        EARLY[0].fetch_add(asked, Relaxed);
        EARLY[1].fetch_add(began.elapsed().as_micros() as u64, Relaxed);
        last = ASKED.load(Relaxed);
    }
}

/// The submission's refreshes are done: `writes` asks the kernel again.
pub(crate) fn ask_ahead_done() {
    let mut j = journal_mut();
    if !j.kept {
        j.turn = j.turn.wrapping_add(1);
        j.ahead.clear();
    }
}

/// Whether a submission asks the kernel once, before its first refresh,
/// about every range its lists refresh (`VICTORY_ASK_ONCE=1`; off by
/// default).
///
/// A submission's refreshes are done in groups, between the title's own
/// buffer copies (each copy flushes the refreshes recorded before it), and
/// every group asked the kernel again: 2,644 askings a frame, 70 a
/// submission. With the switch the journal answers all of them from one
/// asking made when the submission starts.
///
/// What changes: memory the title's other threads write while the
/// submission is being prepared is seen by the next submission's asking,
/// not by this one's later groups. What this submission's lists read was
/// written before they were submitted, so before the asking. Our own
/// writes into title memory while preparing are told to the journal
/// ([`wrote`]) or end the asking ([`ask_once_end`]).
pub(crate) fn once() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default since run 81 (with card buffers: 375-450 ms a frame
    // against 573-647, the picture unchanged over four minutes);
    // `VICTORY_ASK_ONCE=0` asks per range, as before.
    *ON.get_or_init(|| std::env::var_os("VICTORY_ASK_ONCE").is_none_or(|v| v != "0"))
}

/// With [`once`]: asks about `ranges` (everything a submission's lists
/// refresh) as [`ask_ahead`] does, and lets that asking stand until
/// [`ask_once_end`].
pub(crate) fn ask_once(ranges: &[(usize, usize)]) {
    if !once() {
        return;
    }
    ask_once_end();
    ask_ahead(ranges);
    ask_rest(ranges);
}

/// `VICTORY_ASK_FIRST=1` (off by default; with [`once`]): a submission's one
/// asking is begun as soon as the submission has the lock, on a thread kept
/// for it ([`ask_first`]), beside the planning of the steps done on the card
/// and the look at the flights in the air; the submission waits for it where
/// it asked before, and asks for more there if it has to ([`ask_more`]).
/// Port of upstream edbf86e8 (1mosce); sixmoon 90340c5 (srmoon) turned it on
/// with `ASK_EARLY=2` (RTX 5090: 24.0 -> 26.6 fps in the middle band).
///
/// Why: the asking is the kernel resetting the pages found written, 4 to 5
/// ms a frame on the thread a frame waits for, and it reads nothing the
/// steps before it make (session: 4.3 to 5.4 ms of asking,
/// 5.8 to 18.5 ms of planning ahead of it, a frame).
///
/// What changes: the asking is made a few hundred microseconds earlier in
/// the submission. Memory the title's other threads write in that time is
/// seen by the next submission's asking, as what they write while the
/// refreshes run is today ([`once`]); what this submission's lists read was
/// written before they were submitted. What does not change: after a wait
/// for flights (what they landed is title memory written) or a settle for
/// the sweep, the asking is made again, whole, where it was made before;
/// and the ranges of the list of steps done on the card, which is made after
/// the asking was begun, are asked there. Landings meanwhile on the relay's
/// thread are what they were: the flights' stale ranges are looked at after
/// the asking, as before (`stale_under_flights`).
pub(crate) fn first() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| once() && std::env::var_os("VICTORY_ASK_FIRST").is_some_and(|v| v == "1"))
}

/// A submission's one asking, begun by [`ask_first`]: whether it is made.
pub(crate) struct AskedFirst(std::sync::Arc<(Mutex<bool>, Condvar)>);

impl AskedFirst {
    /// Until that asking is made (or has given up: [`ask_more`] finds out).
    pub(crate) fn wait(self) {
        let done = &*self.0;
        let mut made = done.0.lock().unwrap_or_else(|e| e.into_inner());
        while !*made {
            made = done.1.wait(made).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// [`ask_once`] of `ranges`, begun on the thread kept for it ([`first`]);
/// here and now if there is no such thread.
pub(crate) fn ask_first(ranges: Vec<(usize, usize)>) -> AskedFirst {
    type Job = Box<dyn FnOnce() + Send>;
    static THREAD: std::sync::OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> = std::sync::OnceLock::new();
    let done = std::sync::Arc::new((Mutex::new(false), Condvar::new()));
    let told = done.clone();
    let job: Job = Box::new(move || {
        // (However it ends, the submission that waits goes on: where no
        // asking stands it makes its own.)
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| ask_once(&ranges)));
        *told.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        told.1.notify_all();
    });
    let thread = THREAD.get_or_init(|| {
        let (send, jobs) = std::sync::mpsc::channel::<Job>();
        std::thread::Builder::new()
            .name("victory-ask".into())
            .spawn(move || {
                crate::cores::keep_on_fast_cores("victory-ask");
                // (The submitting thread waits for it.)
                let mut priority = crate::cores::Priority::new();
                jobs.into_iter().for_each(|job| {
                    priority.keep();
                    job()
                })
            })
            .ok()
            .map(|_| Mutex::new(send))
    });
    match thread {
        Some(send) => {
            if let Err(job) = send.lock().unwrap_or_else(|e| e.into_inner()).send(job) {
                (job.0)();
            }
        }
        None => job(),
    }
    AskedFirst(done)
}

/// After [`ask_first`] was waited for: asks about what of `ranges` the
/// asking that stands does not hold, and it stands on; all of them, as
/// [`ask_once`] does, if none stands (the first found nothing to hold, or
/// gave up). Whether anything was asked.
pub(crate) fn ask_more(ranges: &[(usize, usize)]) -> bool {
    if !once() {
        return false;
    }
    let held = {
        let j = journal();
        j.kept.then(|| j.ahead.clone())
    };
    let Some(held) = held else {
        ask_once(ranges);
        return true;
    };
    // (Outside the journal's lock: `published` has locks of its own.)
    let all_held = ranges.iter().all(|&(start, end)| {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        start >= end || published(start, end) || held.iter().any(|&(a, b)| a <= first && last <= b)
    });
    if all_held {
        return false;
    }
    ask_rest(ranges);
    true
}

/// [`ask_once`] after its [`ask_ahead`]: what that left to `writes`, and the
/// asking stands.
fn ask_rest(ranges: &[(usize, usize)]) {
    let _all = Asking::hold_all();
    let mut ahead = {
        let mut j = journal_mut();
        std::mem::take(&mut j.ahead)
    };
    // `ask_ahead` leaves a range that lies alone to `writes`, which asks
    // once per flush: with one asking for the submission that was every
    // such range asked again at each of its 70 flushes (run 76: 2,300
    // askings a frame with the switch on, as without it). They are asked
    // here, once; what is not write-watched stays with `writes`.
    // (`VICTORY_SUBMIT_REUSE=1`: in a buffer kept per thread, the kernel's
    // pages put straight into it.)
    crate::scratch_slots! {
        static REST_WRITTEN: (usize, u16);
    }
    let reuse = crate::switch::submit_reuse();
    let (mut kept, mut fresh);
    let written: &mut Vec<(usize, u16)> = if reuse {
        kept = crate::scratch::Scratch::take(&REST_WRITTEN);
        &mut kept
    } else {
        fresh = Vec::new();
        &mut fresh
    };
    // View memory guarded here, once for the submission ([`guard_once`]).
    let mut guarded = Vec::new();
    for &(start, end) in ranges {
        if start >= end || published(start, end) {
            continue;
        }
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        if ahead.iter().any(|&(a, b)| a <= first && last <= b) {
            continue;
        }
        let found = if reuse {
            kernel_written_onto(first, last, written)
        } else if let Some(pages) = kernel_written(first, last) {
            written.extend(pages);
            true
        } else {
            false
        };
        if found {
            ahead.push((first, last));
        } else if guard_once() {
            // As `writes` does for view memory, with the range held by this
            // asking (`hold_all` above).
            if soft().is_none() {
                materialize(start, end - start);
            }
            if let Some(pages) = guard(first * PAGE, last * PAGE) {
                guarded.extend(pages.iter().copied());
                written.extend(pages.into_iter().map(|p| (p, WHOLE)));
                ahead.push((first, last));
            }
        }
    }
    note_hot(written);
    let mut j = journal_mut();
    // A number of its own, and the one this asking stands under: between
    // the two parts another thread may have asked about a range of the
    // second, copied it, and the title written it since. Under the first
    // part's number that write was older than the copy, and never copied.
    let now = next_asking();
    j.turn = j.turn.wrapping_add(1);
    j.ahead_asked = now;
    for &(page, parts) in written.iter() {
        j.note(page, parts, now);
    }
    j.kept = !ahead.is_empty();
    // (In page order for `covers`.)
    ahead.sort_unstable();
    j.ahead = ahead;
    drop(j);
    // Noted: what the guards made clean of it is known by its bits from now on.
    if !guarded.is_empty() && light() {
        publish(&guarded);
    }
}

/// Whether [`ask_once`] also asks about the view memory a submission refreshes
/// (the guards, [`guard`]) once, for all its flushes (`VICTORY_GUARD_ONCE=1`;
/// off by default). Without it each flush guards its ranges again: 252 times a
/// frame in the opening on S, 20 ms of the threads' time, most of it waiting
/// for the guards' lock. What changes is what [`once`] changes for
/// write-watched memory: a write made while the submission is prepared is seen
/// by the next submission's asking.
pub(crate) fn guard_once() -> bool {
    #[cfg(test)]
    if GUARD_ONCE_IN_TEST.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_ONCE").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// [`guard_once`], for this thread's askings.
    static GUARD_ONCE_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The submission's one asking stands no longer: its refreshes are done,
/// or title memory was written in a way the journal was not told.
pub(crate) fn ask_once_end() {
    let mut j = journal_mut();
    if j.kept {
        j.kept = false;
        j.turn = j.turn.wrapping_add(1);
        j.ahead.clear();
    }
}

/// We wrote title memory `[at, at + len)` while a submission's one asking
/// stands (the title's buffer copies, done at submission): its pages count
/// as written after that asking, so the refreshes that follow copy them.
pub(crate) fn wrote(at: usize, len: usize) {
    let mut j = journal_mut();
    if !j.kept || len == 0 {
        return;
    }
    let now = next_asking();
    // What is copied from now on counts as copied after these writes (fork
    // PR 410): answers older than the writes in them made every refresh
    // until the next asking copy the pages again.
    j.ahead_asked = now;
    for page in at / PAGE..at.saturating_add(len).div_ceil(PAGE) {
        j.note(page, WHOLE, now);
    }
    for (_, others) in elsewhere(at, len) {
        for other in others {
            j.note(other / PAGE, WHOLE, now);
        }
    }
}

/// The blocks of `[at, at + len)` whose pages the title shows at other
/// addresses too, and there.
/// The other addresses the title shows `[at, at + len)`'s pages at, as whole
/// blocks there ([`elsewhere`]); `None` when they are not known (no view
/// guards, `VICTORY_VIEW_GUARD=0`).
pub(crate) fn shown_elsewhere_ranges(at: usize, len: usize) -> Option<Vec<(usize, usize)>> {
    if !view_guard() {
        return None;
    }
    Some(elsewhere(at, len).into_iter().flat_map(|(_, others)| others.into_iter().map(|o| (o, o + BLOCK))).collect())
}

fn elsewhere(at: usize, len: usize) -> Vec<(usize, Vec<usize>)> {
    if !view_guard() || len == 0 {
        return Vec::new();
    }
    crate::inplace::shown_elsewhere(at / BLOCK * BLOCK, at.saturating_add(len))
}

/// One kernel asking for `pieces` (page ranges in order); by halves if it
/// fails, as a run across two reservations or into memory that is not
/// write-watched does. A piece alone is left to [`writes`]. Adds what was
/// asked to `asked` and the pages found written to `written`.
fn ask_run(pieces: &[(usize, usize)], asked: &mut Vec<(usize, usize)>, written: &mut Vec<(usize, u16)>) {
    if pieces.len() < 2 {
        return;
    }
    let first = pieces[0].0;
    let last = pieces.iter().map(|p| p.1).max().unwrap_or(first);
    // (`VICTORY_SUBMIT_REUSE=1`: the pages straight into `written`, the same
    // as put behind it.)
    if crate::switch::submit_reuse() {
        if kernel_written_onto(first, last, written) {
            asked.push((first, last));
            return;
        }
    } else if let Some(pages) = kernel_written(first, last) {
        written.extend(pages);
        asked.push((first, last));
        return;
    }
    let (a, b) = pieces.split_at(pieces.len() / 2);
    ask_run(a, asked, written);
    ask_run(b, asked, written);
}

/// Whether `[first, last)` (pages) lies in one asked-ahead range of `ahead`
/// ([`ask_ahead`], [`ask_once`]).
///
/// `ahead` is kept sorted by page ([`ask_ahead`], [`ask_rest`]): of the ranges
/// whose start is at or before `first`, only the last can hold it, and the
/// ~8,000 questions a frame about ranges this answers need no walk over every
/// range a submission asked about. (Ranges that overlap or are out of order
/// make it answer no where the walk would have said yes: it never says yes
/// where no range holds the pages, which is the way it must not be wrong.)
fn covers(ahead: &[(usize, usize)], first: usize, last: usize) -> bool {
    let at = ahead.partition_point(|&(a, _)| a <= first);
    // (The start is compared again: a list out of order would still never
    // say yes for a range that no one range holds.)
    at > 0 && ahead[at - 1].0 <= first && ahead[at - 1].1 >= last
}

/// What [`writes`] would say of `[start, end)` from the journal alone, if
/// the range lies in one asked ahead ([`ask_ahead`], [`ask_once`]): the
/// pages written since tracking began and the asking that last found each
/// written, with the number of the asking that stands (as [`writes`] gives
/// it). `None` if the kernel would have to be asked.
pub(crate) fn asked(start: usize, end: usize) -> Option<(u64, Vec<(usize, u64)>)> {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    covers(&j.ahead, first, last).then(|| {
        let mut pages = Vec::new();
        j.written.range_into(first, last, &mut pages);
        (j.ahead_asked, pages)
    })
}

/// [`asked`], the pages put into `written` (emptied first), a buffer of the
/// caller's (`VICTORY_SUBMIT_REUSE=1`).
pub(crate) fn asked_into(start: usize, end: usize, written: &mut Vec<(usize, u64)>) -> Option<u64> {
    written.clear();
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let j = journal();
    covers(&j.ahead, first, last).then(|| {
        j.written.range_into(first, last, written);
        j.ahead_asked
    })
}

/// The pages of `[start, end)` (whole pages) as last written, for pages
/// written since tracking began: `(page number, asking)` in page order, and
/// this asking's number, which is higher than any in the list but those the
/// kernel just reported. `None` if the memory is not write-watched (nor,
/// with `guarded`, view memory, which is then guarded).
/// Since the last frame-rate line, inside [`writes`], all threads, ns: 0 the ahead/published answers,
/// 1 waiting to hold the range, 2 the kernel's answer, 3 guarding, 4 noting in the journal;
/// 5.. counts: 5 ahead, 6 published, 7 asked the kernel, 8 guarded.
pub(crate) static WRITES_PARTS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

fn writes_part(i: usize, since: std::time::Instant) {
    WRITES_PARTS[i].fetch_add(since.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

/// Since the last frame-rate line: [`guard`] calls made through [`writes`], by
/// the caller of `writes` (file, line): count and nanoseconds.
pub(crate) static GUARD_CALLERS: Mutex<Vec<(&'static str, u32, u64, u64)>> = Mutex::new(Vec::new());

fn guard_caller(caller: &'static std::panic::Location<'static>, ns: u64) {
    let mut all = GUARD_CALLERS.lock().unwrap_or_else(|e| e.into_inner());
    match all.iter_mut().find(|c| c.0 == caller.file() && c.1 == caller.line()) {
        Some(c) => {
            c.2 += 1;
            c.3 += ns;
        }
        None => all.push((caller.file(), caller.line(), 1, ns)),
    }
}

#[track_caller]
pub(crate) fn writes(start: usize, end: usize, guarded: bool) -> Option<(u64, Vec<(usize, u64)>)> {
    let mut written = Vec::new();
    let now = writes_of(start, end, guarded, std::panic::Location::caller(), false, &mut written)?;
    Some((now, written))
}

/// [`writes`], the pages put into `written` (emptied first), a buffer of
/// the caller's (`VICTORY_SUBMIT_REUSE=1`): the number of the asking, or
/// `None` as `writes` says it (`written` is then empty or as the journal
/// had it, and says nothing).
#[track_caller]
pub(crate) fn writes_into(start: usize, end: usize, guarded: bool, written: &mut Vec<(usize, u64)>) -> Option<u64> {
    writes_of(start, end, guarded, std::panic::Location::caller(), true, written)
}

/// Of [`writes`] and [`writes_into`]: `reuse`, the kernel's answer goes into
/// a buffer kept per thread, not a new one.
fn writes_of(
    start: usize,
    end: usize,
    guarded: bool,
    caller: &'static std::panic::Location<'static>,
    reuse: bool,
    out: &mut Vec<(usize, u64)>,
) -> Option<u64> {
    out.clear();
    let began = std::time::Instant::now();
    // Guarding asks Windows about the pages and protects them: a lazy view
    // is none to it yet. (Not so a view in the books alone, which is
    // guarded there: [`use_soft_views`].)
    if guarded && soft().is_none() {
        materialize(start, end.saturating_sub(start));
    }
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    let of = |j: &Journal, out: &mut Vec<(usize, u64)>| j.written.range_into(first, last, out);
    // Asked ahead with the submission's other ranges: the journal has it.
    let ahead = |j: &Journal, out: &mut Vec<(usize, u64)>| {
        covers(&j.ahead, first, last).then(|| {
            of(j, out);
            j.ahead_asked
        })
    };
    if let Some(known) = ahead(&journal(), out) {
        writes_part(0, began);
        WRITES_PARTS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return Some(known);
    }
    // Read-only since an asking noted it: the bits first, then the journal.
    if guarded && published(start, end) {
        #[cfg(feature = "diagnostics")]
        {
            tally(2, 1);
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 0);
        }
        let j = journal();
        let now = next_asking();
        of(&j, out);
        writes_part(0, began);
        WRITES_PARTS[6].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return Some(now);
    }
    // Asked, and the answer noted, with the range held: nothing else asks
    // about any of it in between.
    let holding = std::time::Instant::now();
    let _range = Asking::hold(first, last);
    writes_part(1, holding);
    if let Some(known) = ahead(&journal(), out) {
        return Some(known);
    }
    let mut guards_asked = false;
    // (View memory read-only by our hand: the kernel would refuse.)
    let refused = guarded && light() && PROTECTED.any(first, last);
    let asking = std::time::Instant::now();
    crate::scratch_slots! {
        static KERNEL_PAGES: (usize, u16);
    }
    let from_kernel = if refused {
        None
    } else if reuse {
        let mut pages = crate::scratch::Scratch::take(&KERNEL_PAGES);
        kernel_written_onto(first, last, &mut pages).then_some(Pages::Kept(pages))
    } else {
        kernel_written(first, last).map(Pages::New)
    };
    writes_part(2, asking);
    WRITES_PARTS[7].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let guarding_all = std::time::Instant::now();
    let pages = match from_kernel {
        Some(pages) => pages,
        None => {
            guards_asked = true;
            if !guarded {
                return None;
            }
            #[cfg(feature = "diagnostics")]
            let guarding = std::time::Instant::now();
            let written = guard(first * PAGE, last * PAGE).map(|pages| pages.into_iter().map(|p| (p, WHOLE)).collect::<Vec<_>>());
            #[cfg(feature = "diagnostics")]
            {
                use crate::copystat::{C, add};
                let us = guarding.elapsed().as_micros() as u64;
                add(C::GuardUs, us);
                if written.is_some() {
                    add(C::Watches, 1);
                    add(C::WatchUs, us);
                    slow(us);
                }
            }
            WRITES_PARTS[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            writes_part(3, guarding_all);
            guard_caller(caller, guarding_all.elapsed().as_nanos() as u64);
            Pages::New(written?)
        }
    };
    if pages.is_empty() {
        // Nothing to note: the others may go on reading.
        let j = journal();
        let now = next_asking();
        of(&j, out);
        return Some(now);
    }
    let noting = std::time::Instant::now();
    let answer = {
        let mut j = journal_mut();
        let now = next_asking();
        for &(page, parts) in pages.iter() {
            j.note(page, parts, now);
        }
        of(&j, out);
        now
    };
    writes_part(4, noting);
    // Noted: what the guards made clean of it is known by its bits from
    // now on. (The range is still held: no other asking of any of it came
    // between.)
    if guards_asked && light() {
        publish(&pages.iter().map(|p| p.0).collect::<Vec<_>>());
    }
    Some(answer)
}

/// The pages [`writes_of`] found written: a new buffer, or the thread's
/// ([`crate::scratch`]).
enum Pages {
    New(Vec<(usize, u16)>),
    Kept(crate::scratch::Scratch<(usize, u16)>),
}

impl std::ops::Deref for Pages {
    type Target = [(usize, u16)];
    fn deref(&self) -> &[(usize, u16)] {
        match self {
            Pages::New(v) => v,
            Pages::Kept(v) => v,
        }
    }
}

/// Whether nothing of `[start, end)` was written that a copy with the notes
/// `copied` (the asking after which each page from page `base` on was taken)
/// and `ranged` (the asking after which a range that holds this one was
/// taken whole, or 0) does not hold, as [`writes`] would answer with nothing
/// asked: the submission's asking covers the range, or its blocks are known
/// by their bits. `false` if something would have to be asked.
pub(crate) fn nothing_new(start: usize, end: usize, base: usize, copied: &[u64], ranged: u64) -> bool {
    nothing_new_in(&journal(), start, end, base, copied, ranged)
}

/// [`nothing_new`] in `j`.
fn nothing_new_in(
    j: &Journal,
    start: usize,
    end: usize,
    base: usize,
    copied: &[u64],
    ranged: u64,
) -> bool {
    let (first, last) = (start / PAGE, end.div_ceil(PAGE));
    // The submission's asking first: it answers most of the ~8,000 refreshes a
    // frame that are told "nothing new" (ASK_ONCE keeps one range for every
    // range the submission refreshes), and the blocks' bits are two pieces of
    // 256 KB bit arrays, a cache miss each, read only when it does not.
    if !covers(&j.ahead, first, last) {
        let known = published(start, end);
        #[cfg(feature = "diagnostics")]
        if known {
            crate::faultbook::note(crate::faultbook::What::Known, first, last, 1);
        }
        if !known {
            return false;
        }
    }
    let Some(taken) = first.checked_sub(base).and_then(|from| copied.get(from..last - base)) else {
        return false;
    };
    (ranged != 0 || taken.iter().all(|&at| at != 0)) && j.written.all_taken(first, last, taken, ranged)
}

/// The journal, as it is now, for many questions at once: a flush's ranges
/// are then answered from one take of the global lock, not one each (see
/// [`Snapshot::nothing_new`]).
pub(crate) struct Snapshot {
    journal: std::sync::RwLockReadGuard<'static, Journal>,
    /// [`Journal::turn`] when this was taken: once it moves, the journal has
    /// been told of a write this look does not hold, and no answer is given
    /// from it any more.
    turn: u64,
}

/// The journal as it is now ([`Snapshot`]).
pub(crate) fn snapshot() -> Snapshot {
    let journal = journal();
    let turn = journal.turn;
    Snapshot { journal, turn }
}

impl Snapshot {
    /// [`nothing_new`] of `[start, end)` answered from this look at the
    /// journal: one lock for all of a flush's ranges, where [`nothing_new`]
    /// takes it for each. `None` if the journal was told of a write since the
    /// look: the range is then treated as stale and [`Shadow::update`] asks
    /// exactly.
    ///
    /// While a submission's one asking stands ([`ask_once`]) no other thread
    /// asks about the ranges it covers (the kernel askings hold them), and
    /// our own writes into title memory are told to the journal by [`wrote`]
    /// — which moves `turn` and ends this way of answering. A note of any
    /// other kind moves it too, and the answer goes through the exact path:
    /// no answer is ever given from a look that a write has outrun.
    ///
    /// [`Shadow::update`]: crate::shadow::Shadow::update
    pub(crate) fn nothing_new(
        &self,
        start: usize,
        end: usize,
        base: usize,
        copied: &[u64],
        ranged: u64,
    ) -> Option<bool> {
        if self.journal.turn != self.turn {
            return None;
        }
        Some(nothing_new_in(&self.journal, start, end, base, copied, ranged))
    }
}

impl Tracked {
    /// Takes changed pages of `[from, to)`, cut to the tracked range. A
    /// partial page stays changed so a later take can read its other bytes.
    pub(crate) fn take(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        let (from, to) = (from.max(self.start), to.min(self.end));
        if from >= to {
            return Vec::new();
        }
        let Some((_, pages)) = writes(from, to, true) else {
            return Vec::new();
        };
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        let mut new: Vec<(usize, u64)> = Vec::new();
        for (page, write) in pages {
            let last = seen.get(&page).copied();
            if last.is_some_and(|last| last >= write) || (page * PAGE).max(from) >= ((page + 1) * PAGE).min(to) {
                continue;
            }
            // Keep partial pages dirty: the caller has not taken the rest.
            if (page * PAGE).max(self.start) >= from
                && ((page + 1) * PAGE).min(self.end) <= to
            {
                seen.insert(page, write);
            }
            new.push((page, last.unwrap_or(0)));
        }
        // Of a page taken before, the parts written since, where they are
        // known (`VICTORY_TAKE_PARTS=0`: the page).
        let parts = if crate::toggled!("VICTORY_TAKE_PARTS") { parts_written(&new) } else { vec![WHOLE; new.len()] };
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for (&(page, last), &parts) in new.iter().zip(&parts) {
            let mut parts = if last == 0 { WHOLE } else { parts };
            while parts != 0 {
                let first = parts.trailing_zeros() as usize;
                let past = first + (!(parts >> first)).trailing_zeros() as usize;
                parts &= if past >= PARTS { 0 } else { u16::MAX << past };
                let (start, end) = ((page * PAGE + first * KERNEL_PAGE).max(from), (page * PAGE + past.min(PARTS) * KERNEL_PAGE).min(to));
                if start >= end {
                    continue;
                }
                match ranges.last_mut() {
                    Some((_, last)) if *last == start => *last = end,
                    _ => ranges.push((start, end)),
                }
            }
        }
        ranges
    }
}

/// Guarded blocks of view memory.
const BLOCK: usize = PAGE;

/// Whether the refreshes of host copies go the light way
/// (`VICTORY_LIGHT_REFRESH=0`: as before): view memory nothing wrote since
/// it was last asked about is known by its bits ([`PUBLISHED`]), a copy
/// nothing of whose range changed is told so before any thread is woken
/// for it (`crate::host`, `Shadow::nothing_new`), and the ends of a range,
/// pages the range holds in part, are not copied again at every refresh
/// (`Shadow::copy_stale`).
///
/// A frame asked about view memory some 1,500 times, for nearly all of it
/// to hear that nothing was written, on up to seven threads at once, each
/// asking under the guards' one lock and behind [`ASKING`]'s: 94 ms a frame
/// of all threads' time (run record-1), most of it waiting.
pub(crate) fn light() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIGHT_REFRESH").is_none_or(|v| v != "0"))
}

/// A bit per block of the address space, in pieces made when first needed
/// and never let go.
struct Bits([std::sync::atomic::AtomicPtr<BitsPiece>; Bits::PIECES]);

/// The bits of 4 GiB.
type BitsPiece = [std::sync::atomic::AtomicU64; Bits::WORDS];

impl Bits {
    const WORDS: usize = 1 << 10;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 15;

    const fn new() -> Bits {
        Bits([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Bits::PIECES])
    }

    fn piece(&self, word: usize) -> Option<&BitsPiece> {
        let piece = self.0.get(word / Bits::WORDS)?.load(std::sync::atomic::Ordering::Acquire);
        // SAFETY: null, or a piece made by `set`, which is never freed.
        unsafe { piece.as_ref() }
    }

    fn set(&self, block: usize) {
        self.swap_on(block);
    }

    /// Sets it; whether it was set already (so too of a block outside the
    /// address space, which has no bit).
    fn swap_on(&self, block: usize) -> bool {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, SeqCst};
        let word = block / 64;
        let Some(place) = self.0.get(word / Bits::WORDS) else {
            return true;
        };
        if place.load(Acquire).is_null() {
            let piece: Box<BitsPiece> = Box::new([const { std::sync::atomic::AtomicU64::new(0) }; Bits::WORDS]);
            let piece = Box::into_raw(piece);
            if place.compare_exchange(std::ptr::null_mut(), piece, AcqRel, Acquire).is_err() {
                // SAFETY: made just now, and another thread's is there.
                drop(unsafe { Box::from_raw(piece) });
            }
        }
        let bit = 1 << (block % 64);
        self.piece(word).is_none_or(|piece| piece[word % Bits::WORDS].fetch_or(bit, SeqCst) & bit != 0)
    }

    /// Sixty-four of them.
    fn word(&self, word: usize) -> u64 {
        self.piece(word).map_or(0, |piece| piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst))
    }

    /// Whether it was set, and is no more.
    fn take(&self, block: usize) -> bool {
        self.any(block, block + 1) && {
            let (word, bit) = (block / 64, 1 << (block % 64));
            self.piece(word)
                .is_some_and(|piece| piece[word % Bits::WORDS].fetch_and(!bit, std::sync::atomic::Ordering::SeqCst) & bit != 0)
        }
    }

    fn clear(&self, block: usize) {
        let word = block / 64;
        if let Some(piece) = self.piece(word) {
            // Ahead of the protection's change, and seen by whoever the
            // writer tells of its write.
            piece[word % Bits::WORDS].fetch_and(!(1 << (block % 64)), std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Clears those of `[first, last)`.
    fn clear_all(&self, first: usize, last: usize) {
        // (No bit past the address space's end.)
        let last = last.min(Bits::PIECES * Bits::WORDS * 64);
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    piece[word % Bits::WORDS].fetch_and(!mask, std::sync::atomic::Ordering::SeqCst);
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
    }

    /// Whether a bit of `[first, last)` is set.
    fn any(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            match self.piece(word) {
                Some(piece) => {
                    if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::SeqCst) & mask != 0 {
                        return true;
                    }
                    block = until;
                }
                // None of the piece's.
                None => block = (word / Bits::WORDS + 1) * Bits::WORDS * 64,
            }
        }
        false
    }

    /// Whether the bits of all of `[first, last)` are set (not so of none).
    fn all(&self, first: usize, last: usize) -> bool {
        let mut block = first;
        while block < last {
            let word = block / 64;
            let until = ((word + 1) * 64).min(last);
            let mask = (u64::MAX >> (64 - (until - block))) << (block % 64);
            let Some(piece) = self.piece(word) else {
                return false;
            };
            if piece[word % Bits::WORDS].load(std::sync::atomic::Ordering::Acquire) & mask != mask {
                return false;
            }
            block = until;
        }
        first < last
    }
}

/// The blocks that are read-only by our hand, not written since, and of
/// which the journal holds every write from before that: for those, what
/// [`writes`] answers is in the journal, and neither the kernel, nor the
/// guards' lock, nor [`ASKING`] need be asked.
///
/// Why that is so: a block's bit is set under the guards' lock while the
/// block is clean, by the asking that made it clean, after that asking noted
/// in the journal what it found ([`publish`]). It is cleared under the same
/// lock, before the block becomes writable again ([`open`]) or is forgotten
/// ([`title_memory_remapped`]). So while the bit is set nothing can have
/// written the block through this address, and who sees the bit and looks
/// at the journal after that finds every earlier write in it. A write that
/// comes while the bit is looked at is no different from one that comes just
/// after an asking: the next asking finds the block open.
///
/// So too for the blocks of placeholders that were copied as zeros
/// (`Guards::held`): nothing can be there before the runtime maps it, and
/// it tells of that ([`title_memory_remapped`]) before the title is.
static PUBLISHED: Bits = Bits::new();

/// The blocks read-only by our hand, or about to be: set under the guards'
/// lock ahead of the protection, cleared under it when the block is open
/// again. Who finds none set has no guard to open and need not wait for the
/// lock ([`writing`]): some 700 pieces a frame are landed in memory that is
/// no view.
static PROTECTED: Bits = Bits::new();

/// The blocks the title's bytes were put in beside their guards
/// ([`put_beside`]) and that no asking has told as written since. Such a
/// block is as it was else: read-only, clean, and an asking that finds its
/// bit here takes the bit and tells it as written.
///
/// The bit is set when the bytes are in, at every view of the page, and
/// [`PUBLISHED`]'s is cleared after that. So an asking either finds the bit
/// or came before the title's thread went on from its write; and who takes
/// the bit reads the bytes after.
///
/// A write fault that opens a block without the guards' lock
/// ([`open_unlocked`]) sets it as well, for the block and for every other
/// view of its page, before the block can be written: those are told as
/// written by the next asking that finds them, as these are, whatever the
/// guards' notes of them still say. A change of what the address shows
/// ([`title_memory_remapped`], [`title_memory_unmapping`]) forgets the bit:
/// the block is told as written then anyway.
static BESIDE: Bits = Bits::new();

/// The blocks a write fault is opening, or has opened, without the guards'
/// lock ([`open_unlocked`]), until the next holder of the lock has brought
/// the guards' notes of them up to date ([`settle`]); the fault that sets a
/// block's bit owns it, and a fault that finds it set goes the locked way.
/// Such a block is told as written at every asking and left as it is: it is
/// not made read-only, nor noted clean or published, nor counted read-only
/// for another view of its page ([`protect_alias`]).
///
/// Why no write is missed: the fault sets this bit and [`BESIDE`]'s, and
/// clears [`PUBLISHED`]'s, all before the block is writable. Until the notes
/// are settled the guards may still have the block read-only and clean: who
/// relies on those notes under the lock (an asking, [`publish`], a guard of
/// another view) looks at this bit first, and who notes the block published
/// looks at it after, and takes the note back if it is set, as for
/// `BESIDE`. Whoever asks by the bits alone finds `PUBLISHED`'s cleared or
/// `BESIDE`'s set, as for bytes put in beside the guard. The fault is
/// settled under the lock by whoever takes it next, before anything else
/// (`guards`): a write the title makes after the fault, and before it asks
/// for anything to be taken, is in the guards' notes when the asking is.
static OPENING: Bits = Bits::new();

/// The other views of the pages of the blocks in [`OPENING`]: written by way
/// of a view a fault opened, and read-only still. Told as written at every
/// asking, and not noted clean or published, until the fault is settled,
/// which takes their clean notes.
static TOLD: Bits = Bits::new();

/// Blocks noted guarded and clean whose protection is being changed outside
/// the guards' lock ([`guard_outside`]): told as written by every [`guard`]
/// until the change is done, so a write made before it is never missed.
static PROTECTING: Bits = Bits::new();

/// Whether [`guard`] changes the protection of the blocks it guards with the
/// guards' lock let go (`VICTORY_GUARD_OUTSIDE=1`; off by default): it notes
/// them guarded and clean under the lock, ahead of the change ([`PROTECTING`]),
/// and takes the lock again only for the other views of their pages and for a
/// change that failed. With the lock held across VirtualProtect, the refresh
/// threads waited ~13 ms a frame for it (S, the opening).
fn guard_outside() -> bool {
    #[cfg(test)]
    if GUARD_OUTSIDE_IN_TEST.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GUARD_OUTSIDE").is_some_and(|v| v == "1"))
}

#[cfg(test)]
thread_local! {
    /// [`guard_outside`], for this thread's askings.
    static GUARD_OUTSIDE_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// [`protect`] of `[from, to)`, or with [`guard_outside`] its notes only, the
/// change left to the caller after the lock is let go (`deferred`).
fn protect_or_defer(g: &mut Locked, from: usize, to: usize, deferred: &mut Vec<(usize, usize)>) {
    // Not for pages shown at other addresses too: a write through another
    // view between the notes and the change would not fault, and that view's
    // copies would not take it (`no_write_through_another_view_is_lost`).
    if guard_outside()
        && soft_runs(from * BLOCK, (to - from) * BLOCK).is_empty()
        && !ALIASED.any(from, to)
        && elsewhere(from * BLOCK, (to - from) * BLOCK).is_empty()
    {
        for block in from..to {
            PROTECTING.set(block);
            PROTECTED.set(block);
        }
        for (a, b) in segments(from, to) {
            let s = g.of_mut(a);
            s.protected.insert_all(a..b);
            s.clean.insert_all(a..b);
        }
        deferred.push((from, to));
    } else {
        protect(g, from, to);
    }
}

/// The protection changes [`protect_or_defer`] left, with the guards' lock
/// let go; then, under it, the other views of their pages ([`cover`]), and a
/// run whose change failed done again the old way, block by block.
fn protect_deferred(deferred: &[(usize, usize)]) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    if deferred.is_empty() {
        return;
    }
    let mut failed = Vec::new();
    for &(from, to) in deferred {
        let mut old = 0;
        // SAFETY: title view memory; only its protection changes.
        let mut done = unsafe { timed_protect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READONLY, &mut old) != 0 };
        if done && !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            // SAFETY: as above: what was there is put back.
            unsafe { timed_protect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
            done = false;
        }
        if !done {
            failed.push((from, to));
        }
    }
    let mut g = timed(|| Locked::shards(deferred.iter().flat_map(|&(from, to)| shards_of(from, to)).collect()));
    for &(from, to) in &failed {
        for block in from..to {
            let s = g.of_mut(block);
            s.protected.remove(block);
            s.clean.remove(block);
        }
        protect_here(&mut g, from, to);
    }
    for &(from, to) in deferred {
        if !failed.contains(&(from, to)) {
            cover(&mut g, from, to);
        }
    }
    for &(from, to) in deferred {
        PROTECTING.clear_all(from, to);
    }
}

/// The port guard (`VICTORY_PORT_GUARD=1`; off by default; with one shard of
/// the guards' notes only, [`shard_count`]): a refresh makes the blocks it
/// guards read-only, and the other views of their pages, with the guards'
/// lock let go. Port of dyshay's ca21195 (VIctory-NVIDIA) by way of sixmoon's
/// c9aaf15 + fc26203 (srmoon), where it is `SIXMOON_PORT_GUARD`; by hand,
/// our guards being cut into shards ([`Locked`]) and having
/// `VICTORY_GUARD_OUTSIDE` beside it.
///
/// Why: the guards' lock was held ~13 ms a frame on S by the refreshes (the
/// floor of their rounds), ~6 ms of it in their `VirtualProtect` calls, and
/// waited for by the title's write faults, our own writes, the runtime's
/// changes of mapping and other refreshes.
///
/// How: under the lock a refresh *claims* each block it is to change
/// ([`BUSY`], a bit each, only tried: a block whose claim another holds is
/// left as it is, written, and told so at the next asking), notes it
/// guarded (and those of its own runs clean) ahead of the change, and plans
/// the change ([`Planned`]). Then it lets the lock go, changes the
/// protections ([`Planned::make`]), and lets the claims go. What could not
/// be done (a block not there, not ours, an alias that would not go
/// read-only) is put right under the lock by its next holder, the claims it
/// concerns held until then ([`apply_fixes`]).
///
/// Why no write is lost, and nothing is left read-only behind anyone's back
/// (the ordering argument):
/// 1. A write between the notes and the protection does not fault, but its
///    block is one `guard` returns as written, and the caller copies after
///    `guard` returns, so after [`Planned::make`]: the copy takes it, as it
///    takes a write made just before the protection under the lock.
/// 2. A write after the protection faults, and finds the block noted
///    guarded already (the notes came first): the locked fault path
///    ([`open`]) opens it and takes its clean note away. This is the
///    order the 11-29 note asked for ("note under the lock, then protect";
///    "protect, then note" would lose such a fault). A fault that comes
///    while the claim is still held waits for it inside `open`
///    ([`wait_claims`]), not for anything the refresh does under a lock.
/// 3. While a block is claimed nobody relies on its early notes: every
///    asking tells it as written and leaves it alone ([`unsettled`]), and
///    [`publish`] does not publish it, so neither the journal nor the bits
///    ([`PUBLISHED`]) answer for it until the protection is really there
///    (or its failure is put right).
/// 4. Whoever changes a guarded block's protection or forgets its notes
///    under the lock waits for its claim first: [`open`] (the locked write
///    fault, our own writes [`writing`], [`kernel_writing`], the page
///    writes, [`title_memory_made_real`]), [`unguard`] ([`views_mapped`]),
///    the runtime's changes of mapping ([`title_memory_changed`],
///    [`title_memory_splitting`]), memory freed or allocated
///    ([`title_memory_freed`], [`title_memory_allocated`]) and the holes
///    looked at. So a refresh's `VirtualProtect(READONLY)` never lands
///    after such an opener made the block writable (a kernel read into it
///    would fail, a title write fault would find no guard and crash), nor
///    on memory mapped there after an unmapping. (`VICTORY_GUARD_OUTSIDE`
///    has no claims, and that hole: it stays as it is, and is not used
///    when this is on.)
/// 5. Failure: until the next lock holder notes it ([`apply_fixes`]) the
///    block is still claimed, so by 3 told as written; the caller copied
///    it anyway (1). A block noted clean on the strength of another view
///    that turned out not read-only is un-cleaned the same way
///    ([`Fix::NotClean`], for every block that leant on it).
///
/// Why nothing waits forever (no deadlock with the fault handler): a
/// claimant holds no lock while it holds claims, and never waits for the
/// guards' lock while it holds one: it takes claims only while it holds the
/// lock and only tries them (the refresh), or holding no lock at all (a
/// write fault that takes none, [`open_unlocked`], which only tries for 200
/// microseconds and then goes the locked way); it lets them go after a few
/// `VirtualProtect` calls, or hands them to [`FIXES`] and only then takes
/// the lock to put them right. Who waits for a claim holds the lock and puts
/// pending fixes right itself as it waits, so every claim is let go in
/// finite time: by its claimant, or by the waiter. The refresh never
/// touches title memory while it holds claims, so its own thread never
/// faults into a wait for its own claim.
///
/// How it differs from `VICTORY_FAULT_UNLOCKED` (stalls and a hang on
/// 11-30, run bench-fu): that one moved the *fault handler's* opening out of
/// the lock, and relies on the next lock holder settling the notes
/// ([`settle`]) while every asking meanwhile tells the block (and its other
/// views, [`TOLD`]) as written; this one moves only the refreshes' own
/// protection changes out, faults keep the locked way (unless both are
/// asked for), and the notes are made before the change, under the lock.
/// Nothing is left for a later holder to settle on the good path: claims
/// go as soon as the change is made.
///
/// With shards (`VICTORY_GUARD_SHARDS` above 1) it stays off: the fixes of
/// one block and of the other views of its page would lie in different
/// shards, and a waiter could not put them right with its own shards.
fn port_guard() -> bool {
    #[cfg(test)]
    if PORT_GUARD_IN_TEST.get() {
        return shard_count() == 1;
    }
    crate::asked_for!("VICTORY_PORT_GUARD") && shard_count() == 1
}

#[cfg(test)]
thread_local! {
    /// [`port_guard`], for what this thread guards.
    static PORT_GUARD_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The blocks whose protection or notes a thread is changing without the
/// guards' lock: a refresh guarding them ([`port_guard`]), or a write fault
/// opening them ([`open_unlocked`]). A bit each, set by whoever changes it.
static BUSY: Bits = Bits::new();

/// Diagnostics since the last line ([`port_guard_line`]): blocks made
/// read-only outside the lock, other views made so, nanoseconds of that;
/// blocks left written because another held their claim; waits for claims
/// with the lock held, their nanoseconds; faults' waits for claims, their
/// nanoseconds; things put right after ([`apply_fixes`]).
static PORT_GUARD_COUNTS: [std::sync::atomic::AtomicU64; PG_COUNTS] = [const { std::sync::atomic::AtomicU64::new(0) }; PG_COUNTS];
const PG_BLOCKS: usize = 0;
const PG_ALIASES: usize = 1;
const PG_NS: usize = 2;
const PG_MISSED: usize = 3;
const PG_WAITS: usize = 4;
const PG_WAIT_NS: usize = 5;
const PG_FAULT_WAITS: usize = 6;
const PG_FAULT_WAIT_NS: usize = 7;
const PG_FIXES: usize = 8;
const PG_COUNTS: usize = 9;

fn pg_count(what: usize, n: u64) {
    PORT_GUARD_COUNTS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// Claims `block` if nobody holds its claim ([`BUSY`]); whether it did.
fn claim(block: usize) -> bool {
    !BUSY.swap_on(block)
}

/// Waits, with the guards' shards `g` held, until no block of
/// `[first, last)` is claimed ([`BUSY`]): a refresh making it read-only
/// outside the lock is done, and what it could not do is put right (by this,
/// as it waits: [`apply_fixes`]); a fault opening it is done.
fn wait_claims(g: &mut Locked, first: usize, last: usize) {
    if first >= last || !BUSY.any(first, last) {
        return;
    }
    wait_busy(first, last, || {
        for s in g.each() {
            apply_fixes(s);
        }
    });
}

/// [`wait_claims`] with one shard's notes held, as [`lock_shard`] gives them.
fn wait_claims_in(g: &mut Guards, first: usize, last: usize) {
    if first >= last || !BUSY.any(first, last) {
        return;
    }
    wait_busy(first, last, || apply_fixes(g));
}

/// [`wait_claims`] of each of `blocks`.
fn wait_claims_of(g: &mut Locked, blocks: &[usize]) {
    for &block in blocks {
        wait_claims(g, block, block + 1);
    }
}

fn wait_busy(first: usize, last: usize, mut fix: impl FnMut()) {
    let began = std::time::Instant::now();
    let mut tries = 0u32;
    loop {
        fix();
        if !BUSY.any(first, last) {
            break;
        }
        tries += 1;
        if tries < 64 {
            std::hint::spin_loop();
        } else if tries < 256 {
            // A `VirtualProtect` on another thread.
            std::thread::yield_now();
        } else {
            // (A claimant of lower priority than this, on a busy core, is
            // not run by a yield: a millisecond's sleep lets it finish.)
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    pg_count(PG_WAITS, 1);
    pg_count(PG_WAIT_NS, began.elapsed().as_nanos() as u64);
}

/// What a refresh planned with the guards' lock held, for [`Planned::make`]
/// to do without it ([`port_guard`]): every block named here is claimed by
/// it, and noted guarded (and those of `runs` clean) ahead.
#[derive(Default)]
struct Planned {
    /// Blocks to make read-only, runs of them.
    runs: Vec<(usize, usize)>,
    /// Other views' blocks to make read-only, each with the block whose
    /// page it shows (noted clean on the strength of it).
    aliases: Vec<(usize, usize)>,
    /// Blocks noted clean on the strength of another view this plan makes
    /// read-only already (in `runs` or `aliases`): (that view, the block).
    leans: Vec<(usize, usize)>,
    /// The claims held: of all of the above, and of the guarded blocks
    /// covered (made clean on the strength of their other views).
    claims: Vec<usize>,
}

impl Planned {
    /// Whether this holds the claim of `block`.
    fn holds(&self, block: usize) -> bool {
        self.claims.contains(&block)
    }

    /// Changes the protections planned, with the guards' lock not held, and
    /// lets the claims go; what could not be done goes to [`FIXES`] with the
    /// claims it concerns, which are let go when it is put right.
    fn make(&mut self) {
        if self.claims.is_empty() {
            return;
        }
        let began = std::time::Instant::now();
        #[cfg(test)]
        make_hook(MakeStage::Before);
        let mut fixes: Vec<Fix> = Vec::new();
        // The blocks that are not read-only after all.
        let mut failed: Vec<usize> = Vec::new();
        for &(from, to) in &self.runs {
            pg_count(PG_BLOCKS, (to - from) as u64);
            if make_read_only(from, to) {
                continue;
            }
            // Block by block, as `protect_here` does: those that fail are
            // not guarded, those not there noted absent (not one question a
            // block of a region that is not there).
            let mut uncommitted_until = from;
            for block in from..to {
                if block >= uncommitted_until && make_read_only(block, block + 1) {
                    continue;
                }
                if block >= uncommitted_until {
                    uncommitted_until = uncommitted_end(block);
                    #[cfg(feature = "diagnostics")]
                    tally(9, 1);
                }
                let absent = block < uncommitted_until;
                failed.push(block);
                fixes.push(Fix::Run { block, absent, held: absent && known_holes() && placeholder(block) });
            }
        }
        let mut made: Vec<(usize, bool)> = Vec::new();
        for &(alias, _) in &self.aliases {
            if made.iter().any(|m| m.0 == alias) {
                continue;
            }
            pg_count(PG_ALIASES, 1);
            let ours = protect_one_alias(alias);
            made.push((alias, ours));
            if !ours {
                failed.push(alias);
                fixes.push(Fix::Alias { block: alias });
            }
        }
        // Every block noted clean on the strength of a view that failed.
        for &(view, block) in self.aliases.iter().chain(&self.leans) {
            if failed.contains(&view) && !fixes.iter().any(|f| matches!(*f, Fix::NotClean { block: b } if b == block)) {
                fixes.push(Fix::NotClean { block });
            }
        }
        #[cfg(test)]
        make_hook(MakeStage::After);
        pg_count(PG_NS, began.elapsed().as_nanos() as u64);
        self.runs.clear();
        self.aliases.clear();
        self.leans.clear();
        let mut claims = std::mem::take(&mut self.claims);
        claims.sort_unstable();
        claims.dedup();
        if fixes.is_empty() {
            for block in claims {
                BUSY.clear(block);
            }
            return;
        }
        // The claims of what is right go now; those of what is to be put
        // right go with the fixes.
        claims.retain(|&block| {
            let keep = fixes.iter().any(|fix| fix.block() == block);
            if !keep {
                BUSY.clear(block);
            }
            keep
        });
        // (A fix's block is always one of the claims: run blocks and
        // aliases are claimed when planned, blocks noted clean before.)
        {
            let mut pending = FIXES.lock().unwrap_or_else(|e| e.into_inner());
            pending.push((fixes, claims));
            TO_FIX.store(pending.len(), std::sync::atomic::Ordering::SeqCst);
        }
        // Put right now, before the caller publishes anything: the lock is
        // taken (its taking puts them right, [`lock_shard`]). The claims are
        // the fixes' now, not this thread's: a holder of the lock that waits
        // for them puts them right itself and lets them go
        // ([`wait_claims`]), so this wait for the lock waits for nobody who
        // waits for this thread. (As `guard` takes the lock again after this
        // between its runs.)
        drop(timed(|| lock_shard(0)));
    }
}

/// Makes another view's `block` read-only for [`Planned::make`]: whether it
/// is read-only by our hand now (not if what is there is not ours to guard,
/// which keeps its protection, or is not there).
fn protect_one_alias(block: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { timed_protect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    #[cfg(feature = "diagnostics")]
    {
        tally(5, 1);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    let ours = done && matches!(old, PAGE_READWRITE | PAGE_READONLY);
    if done && !ours {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { timed_protect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
    }
    #[cfg(feature = "diagnostics")]
    if ours {
        crate::faultbook::note(crate::faultbook::What::Alias, block, 0, 0);
    }
    ours
}

/// What a refresh could not do outside the guards' lock ([`Planned::make`]),
/// for the lock's next holder to note.
enum Fix {
    /// A block of a run that is not read-only: not there (`absent`; in a
    /// placeholder, `held`), or not ours to guard.
    Run { block: usize, absent: bool, held: bool },
    /// Another view's block that is not read-only.
    Alias { block: usize },
    /// A block noted clean on the strength of a view that is not read-only.
    NotClean { block: usize },
}

impl Fix {
    fn block(&self) -> usize {
        match *self {
            Fix::Run { block, .. } | Fix::Alias { block } | Fix::NotClean { block } => block,
        }
    }
}

/// Those not put right yet, with the claims they hold, and how many.
static FIXES: Mutex<Vec<(Vec<Fix>, Vec<usize>)>> = Mutex::new(Vec::new());
static TO_FIX: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Notes what refreshes could not do outside the lock ([`FIXES`]), as
/// `protect_here` and `protect_alias` note it under the lock, and lets their
/// claims go. Done by whoever holds the lock (one shard only: see
/// [`port_guard`]): at its taking ([`lock_shard`]), waiting for claims
/// ([`wait_claims`]), by the refresh itself if it can.
fn apply_fixes(g: &mut Guards) {
    use std::sync::atomic::Ordering::SeqCst;
    if TO_FIX.load(SeqCst) == 0 {
        return;
    }
    let pending = {
        let mut pending = FIXES.lock().unwrap_or_else(|e| e.into_inner());
        TO_FIX.store(0, SeqCst);
        std::mem::take(&mut *pending)
    };
    for (fixes, claims) in pending {
        pg_count(PG_FIXES, fixes.len() as u64);
        for fix in fixes {
            match fix {
                Fix::Run { block, absent, held } => {
                    g.protected.remove(block);
                    g.clean.remove(block);
                    PUBLISHED.clear(block);
                    PROTECTED.clear(block);
                    if absent {
                        g.absent.insert(block);
                        if held {
                            g.held.insert(block);
                        }
                    }
                }
                Fix::Alias { block } => {
                    g.protected.remove(block);
                    PROTECTED.clear(block);
                }
                Fix::NotClean { block } => {
                    g.clean.remove(block);
                    PUBLISHED.clear(block);
                }
            }
        }
        for block in claims {
            BUSY.clear(block);
        }
    }
}

/// Makes blocks `[from, to)` read-only; whether it did (not if what is there
/// is not for us to guard, which keeps its protection, or is not there).
fn make_read_only(from: usize, to: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let mut done = unsafe { timed_protect((from * BLOCK) as *const _, (to - from) * BLOCK, PAGE_READONLY, &mut old) != 0 };
    if done && !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        // What is there is not for us to guard (code, or memory the title
        // protects itself): as it was.
        // SAFETY: as above.
        unsafe { timed_protect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
        done = false;
    }
    #[cfg(feature = "diagnostics")]
    {
        tally(5, (to - from) as u64);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    done
}

/// The port guard's [`protect`] ([`port_guard`]): blocks `[from, to)` are
/// claimed where they can be (a block whose claim another holds is left as
/// it is, written), noted guarded and clean ahead, and their other views
/// covered ([`cover_planned`]), all planned for [`Planned::make`], which
/// changes the protections with the lock let go.
fn plan_protect(g: &mut Locked, from: usize, to: usize, planned: &mut Planned) {
    let mut start = None;
    for block in from..=to {
        let got = block < to && {
            let got = claim(block);
            // (A fault that opened it took its claim before its bits: seen
            // here once the claim is had.)
            if got && unsettled_but_claimed(block) {
                BUSY.clear(block);
                false
            } else {
                got
            }
        };
        if got {
            planned.claims.push(block);
            start.get_or_insert(block);
            continue;
        }
        if block < to {
            pg_count(PG_MISSED, 1);
        }
        if let Some(s) = start.take() {
            plan_run(g, s, block, planned);
        }
    }
}

/// Whether `block`, which this thread has just claimed, is being opened by
/// a fault or told as written by one ([`unsettled`] but for the claim).
fn unsettled_but_claimed(block: usize) -> bool {
    OPENING.any(block, block + 1) || TOLD.any(block, block + 1)
}

/// [`plan_protect`] of a run of blocks claimed.
fn plan_run(g: &mut Locked, from: usize, to: usize, planned: &mut Planned) {
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
    // Ahead of the protection (`PROTECTED`), and noted ahead: until the
    // claims are let go nobody relies on the notes (`unsettled`), and a
    // write before the protection is copied after it, by the caller.
    (from..to).for_each(|block| PROTECTED.set(block));
    let soft = soft_runs(from * BLOCK, (to - from) * BLOCK);
    let in_books = |block: usize| soft.iter().any(|&(at, n)| at <= block * BLOCK && (block + 1) * BLOCK <= at + n);
    let mut piece: Option<(usize, usize)> = None;
    for block in from..to {
        let s = g.of_mut(block);
        s.protected.insert(block);
        s.clean.insert(block);
        if in_books(block) {
            // Guarded in the books, with no call to the host (as in
            // `protect_here`).
            SOFT_GUARDS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if let Some(p) = piece.take() {
                planned.runs.push(p);
            }
            continue;
        }
        piece = Some((piece.map_or(block, |p| p.0), block + 1));
    }
    if let Some(p) = piece {
        planned.runs.push(p);
    }
    cover_planned(g, from, to, planned);
}

/// [`cover`] with the port guard: the other views' blocks are claimed and
/// planned ([`protect_alias_planned`]); one whose claim another holds is not
/// covered (its block is not clean, and is told as written).
fn cover_planned(g: &mut Locked, from: usize, to: usize, planned: &mut Planned) -> bool {
    let mut all = true;
    for (page, others) in elsewhere(from * BLOCK, (to - from) * BLOCK) {
        let block = page / BLOCK;
        if !g.of(block).protected.contains(block) {
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.of_mut(block).alias(block);
        let mut covered = true;
        for other in others {
            let other = other / BLOCK;
            covered &= match g.reach(other) {
                Some(o) => protect_alias_planned(o, other, block, planned),
                // (Not with one shard.)
                None => false,
            };
        }
        if !covered {
            all = false;
            g.of_mut(block).clean.remove(block);
        }
    }
    all
}

/// [`protect_alias`] with the port guard: planned for [`Planned::make`],
/// the block claimed and noted guarded ahead; `primary`, the block whose
/// cover it is. Whether it is (or is to be) read-only.
fn protect_alias_planned(g: &mut Guards, block: usize, primary: usize, planned: &mut Planned) -> bool {
    g.alias(block);
    // (After its `ALIASED` bit, as in `protect_alias`.) Being opened:
    // writable, whatever the notes say.
    if OPENING.any(block, block + 1) {
        return false;
    }
    let ours = planned.holds(block);
    // Another's to change now (being made read-only outside the lock, which
    // may fail, or opened): not to be counted on.
    if BUSY.any(block, block + 1) && !ours {
        pg_count(PG_MISSED, 1);
        return false;
    }
    if g.protected.contains(block) {
        if ours {
            // Read-only once this plan is made, if it can be: the primary
            // leans on it, and is un-cleaned with it if not.
            planned.leans.push((block, primary));
        }
        return true;
    }
    if g.left_alone(block) {
        return false;
    }
    if soft_block(block) {
        PROTECTED.set(block);
        g.protected.insert(block);
        SOFT_GUARDS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    if g.rests(block, rest()) {
        return false;
    }
    if !claim(block) {
        pg_count(PG_MISSED, 1);
        return false;
    }
    if OPENING.any(block, block + 1) {
        BUSY.clear(block);
        return false;
    }
    planned.claims.push(block);
    // Ahead of the protection.
    PROTECTED.set(block);
    g.protected.insert(block);
    planned.aliases.push((block, primary));
    true
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum MakeStage {
    /// The notes are made, the lock let go, no protection changed yet.
    Before,
    /// The protections are changed, the claims not let go yet.
    After,
}

#[cfg(test)]
thread_local! {
    /// Tests: called by this thread's [`Planned::make`] at each stage.
    static MAKE_HOOK: std::cell::RefCell<Option<Box<dyn FnMut(MakeStage)>>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
fn make_hook(stage: MakeStage) {
    let hook = MAKE_HOOK.with(|h| h.borrow_mut().take());
    if let Some(mut hook) = hook {
        hook(stage);
        MAKE_HOOK.with(|h| {
            let mut h = h.borrow_mut();
            if h.is_none() {
                *h = Some(hook);
            }
        });
    }
}

/// The port guard's line for the log, per frame ([`PORT_GUARD_COUNTS`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn port_guard_line(frames: f64) -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let frames = frames.max(1.0);
    let c: [u64; PG_COUNTS] = std::array::from_fn(|i| PORT_GUARD_COUNTS[i].swap(0, Relaxed));
    let per = |i: usize| c[i] as f64 / frames;
    let ms = |i: usize| c[i] as f64 / 1e6 / frames;
    format!(
        "VICTORY_PORT_GUARD {}: blocks made read-only outside the guards' lock {:.0} and other views {:.0} in {:.2} ms, \
         blocks left written for want of their claim {:.1}, waits for claims holding the lock {:.1} ({:.3} ms), \
         faults' waits for claims {:.1} ({:.3} ms), notes put right after {:.1}",
        if port_guard() { "on" } else { "off" },
        per(PG_BLOCKS),
        per(PG_ALIASES),
        ms(PG_NS),
        per(PG_MISSED),
        per(PG_WAITS),
        ms(PG_WAIT_NS),
        per(PG_FAULT_WAITS),
        ms(PG_FAULT_WAIT_NS),
        per(PG_FIXES),
    )
}

/// The blocks in `Guards::aliased`, for a fault that takes no lock: one that
/// finds its block's bit here tells the other views of its page as written,
/// as [`open`] does; one that does not, opens its block alone. The bit is
/// set before [`protect_alias`] looks at [`OPENING`]'s, and a fault sets that
/// before it looks here: of a fault and a guard that counts the block
/// read-only for another view, one sees the other.
static ALIASED: Bits = Bits::new();

/// A block a write fault opened without the guards' lock, when, the other
/// views of its page it told as written ([`TOLD`]), and [`hot`] as the
/// faulting thread found it.
struct Opened {
    block: usize,
    at: std::time::Instant,
    others: Vec<usize>,
    hot: Option<std::time::Duration>,
}

// Those whose notes are not settled yet are kept by the block's shard
// ([`Shard::settle`], [`settle`]).

/// Whether a write fault opens a guarded block without the guards' lock
/// (`VICTORY_FAULT_UNLOCKED=1`; off unless asked for, or flipped while the
/// title runs by `VICTORY_AB`).
///
/// Under the lock the title's threads waited for it more than they did
/// anything else in a fault: of 281 ms in the handler in 14 frames of play
/// (2,729 faults), 252 ms were waits for the guards' lock, up to 5 ms at a
/// time, most of them behind other faults that were waiting too, the rest
/// behind refreshes guarding; the faults themselves took 8 microseconds at
/// the median (timeline tl.190; tl.130 and tl2's tl.185 the same). Here the
/// fault changes the protection and the bits itself, and the guards' notes
/// of the block are brought up to date by the next holder of the lock
/// ([`settle`]); [`OPENING`] says why that misses nothing. A fault on a
/// block another thread is opening waits for that one (100 microseconds at
/// most), and one with every view of its page to open
/// (`VICTORY_OPEN_ONE_VIEW=0`) goes the locked way.
fn unlocked() -> bool {
    #[cfg(test)]
    if UNLOCKED_IN_TEST.get() {
        return true;
    }
    crate::asked_for!("VICTORY_FAULT_UNLOCKED")
}

#[cfg(test)]
thread_local! {
    /// [`unlocked`], for this thread's faults.
    static UNLOCKED_IN_TEST: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Diagnostics, since the last line: write faults opened under the lock,
/// nanoseconds waiting for it, nanoseconds holding it; opened without it,
/// nanoseconds of that; and those that went the locked way after all.
#[cfg(feature = "diagnostics")]
static FAULTS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// Opens guarded block `block` for a write fault without the guards' lock
/// ([`unlocked`]); whether it is writable now. `false`: the caller opens it
/// under the lock, as before, with nothing changed here but what that does
/// again (another thread is opening it, every view is to be opened, or its
/// protection could not be changed).
fn open_unlocked(block: usize) -> bool {
    // The block's claim while it is opened ([`BUSY`]): a refresh making it
    // read-only outside the lock ([`port_guard`]) is done first, and none
    // begins meanwhile; one that claims it after finds its `OPENING` bit.
    // (Waited for 200 microseconds at most, then the locked way, whose
    // holder puts right what such a refresh could not do.) Without the port
    // guard only another fault on the block holds it: the locked way at
    // once, as its `OPENING` bit would send it.
    if !claim(block) {
        if !port_guard() {
            return false;
        }
        let began = std::time::Instant::now();
        let mut tries = 0u32;
        let got = loop {
            if claim(block) {
                break true;
            }
            tries += 1;
            if began.elapsed().as_micros() >= 200 {
                break false;
            }
            if tries < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        };
        pg_count(PG_FAULT_WAITS, 1);
        pg_count(PG_FAULT_WAIT_NS, began.elapsed().as_nanos() as u64);
        if !got {
            return false;
        }
    }
    let opened = open_unlocked_claimed(block);
    BUSY.clear(block);
    opened
}

/// [`open_unlocked`], the block's claim held.
fn open_unlocked_claimed(block: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    if OPENING.swap_on(block) {
        return false;
    }
    // (Looked at after the bit above is set: see `ALIASED`.)
    let others: Vec<usize> = if ALIASED.any(block, block + 1) {
        if !open_one_view() {
            // Nothing done yet: as if the bit had never been set.
            OPENING.clear(block);
            return false;
        }
        crate::inplace::pages_of(block * BLOCK).into_iter().map(|page| page / BLOCK).filter(|&other| other != block).collect()
    } else {
        Vec::new()
    };
    // All told as written before the first can be.
    for &other in &others {
        TOLD.set(other);
        BESIDE.set(other);
    }
    BESIDE.set(block);
    for &other in &others {
        PUBLISHED.clear(other);
    }
    PUBLISHED.clear(block);
    put_count(block).store(0, Relaxed);
    let at = std::time::Instant::now();
    let mut old = 0;
    // SAFETY: a block we made read-only.
    let mut done = unsafe { timed_protect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) } != 0;
    if done && !matches!(old, PAGE_READONLY | PAGE_READWRITE) {
        // Not what we left there (as in `unguard`): other memory's, which
        // keeps its protection.
        // SAFETY: as above.
        unsafe { timed_protect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
        done = false;
    }
    #[cfg(feature = "diagnostics")]
    let told = others.len();
    // After the protection: who settles it may let the block be guarded again.
    to_settle(block, Settle::Opened(Opened { block, at, others, hot: hot() }));
    #[cfg(feature = "diagnostics")]
    {
        tally(8, at.elapsed().as_nanos() as u64);
        if done {
            let ns = began.elapsed().as_nanos() as u64;
            FAULTS[3].fetch_add(1, Relaxed);
            FAULTS[4].fetch_add(ns, Relaxed);
            crate::faultbook::note(crate::faultbook::What::Unlocked, block, told, ns);
        }
    }
    done
}

/// Brings into the guards' notes the blocks faults opened without their lock
/// ([`open_unlocked`]): as [`open`] and [`unguard`] do for a block a write
/// fault opened, but for the protection, which is changed already. Done by
/// whoever takes the lock of its shard, `s`, before anything else
/// ([`lock_shard`]); and the other views of written pages that another
/// shard's holder told of ([`tell_elsewhere`]). Only this shard's notes are
/// touched: of another view of the page in another shard, that shard's next
/// holder is told the same way.
fn settle(s: usize, g: &mut Guards) {
    use std::sync::atomic::Ordering::SeqCst;
    let shard = &shards()[s];
    if shard.to_settle.load(SeqCst) == 0 {
        return;
    }
    let all = {
        let mut all = shard.settle.lock().unwrap_or_else(|e| e.into_inner());
        shard.to_settle.store(0, SeqCst);
        std::mem::take(&mut *all)
    };
    for entry in all {
        let Opened { block, at, mut others, hot } = match entry {
            Settle::Opened(opened) => opened,
            Settle::Told { block, open } => {
                g.clean.remove(block);
                PUBLISHED.clear(block);
                if open {
                    g.unalias(block);
                    if g.protected.remove(block) {
                        g.clean.remove(block);
                        unprotect(&[block]);
                    }
                }
                TOLD.clear(block);
                continue;
            }
        };
        if g.aliased.contains(block) {
            if others.is_empty() {
                // Guarded with its other views after the fault looked: they
                // were not clean then (one is made so only with every other
                // view read-only and none being opened), and are not now.
                others = crate::inplace::pages_of(block * BLOCK)
                    .into_iter()
                    .map(|page| page / BLOCK)
                    .filter(|&other| other != block)
                    .collect();
            }
            g.unalias(block);
        }
        // Those of other shards: by their holders, who clear their bits
        // there. (No bit is set here: the fault set those it found, and such
        // a view may be unmapped by now, its bits forgotten,
        // `title_memory_changed`.)
        others.retain(|&other| {
            let here = shard_of(other) == s;
            if !here {
                PUBLISHED.clear(other);
                to_settle(other, Settle::Told { block: other, open: false });
            }
            here
        });
        for &other in &others {
            g.clean.remove(other);
            PUBLISHED.clear(other);
        }
        if g.protected.remove(block) {
            g.clean.remove(block);
            PUBLISHED.clear(block);
            PROTECTED.clear(block);
        }
        g.opened_at(block, at, hot);
        // (Another fault may have told the same views: they are not clean
        // now, and its own block keeps them so, `protect_alias`.)
        for &other in &others {
            TOLD.clear(other);
        }
        OPENING.clear(block);
    }
}

/// Whether a block of `[first, last)` is being opened by a fault without the
/// guards' lock, or is another view of such a block's page, and the guards'
/// notes of it are not settled yet.
fn unsettled(first: usize, last: usize) -> bool {
    // (Or claimed: its state is being changed outside the lock, [`BUSY`].
    // No bit is ever set without `VICTORY_PORT_GUARD` or
    // `VICTORY_FAULT_UNLOCKED`.)
    OPENING.any(first, last) || TOLD.any(first, last) || BUSY.any(first, last)
}

/// How much was put into a block beside its guard since it was last told as
/// written (`crate::titlewrite::MOST`), by a few bits of its number.
static PUT: [std::sync::atomic::AtomicU32; 1 << 13] = [const { std::sync::atomic::AtomicU32::new(0) }; 1 << 13];

fn put_count(block: usize) -> &'static std::sync::atomic::AtomicU32 {
    &PUT[block % PUT.len()]
}

/// Whether [`put_beside`] put it there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Beside {
    Done,
    /// The block has had its share.
    Full,
    /// Not guarded, or there is no other way to its page, or the runtime is
    /// changing a mapping.
    Cannot,
}

/// Whether a block of `[at, at + len)` is (or is about to be) read-only by
/// our hand. `len` is not 0.
#[inline]
pub(crate) fn guards_any(at: usize, len: usize) -> bool {
    PROTECTED.any(at / BLOCK, (at.saturating_add(len) - 1) / BLOCK + 1)
}

/// The title's bytes for a guarded block, put in by `put` at our own view of
/// the same page: it is given what to add to an address of the block (as by
/// `wrapping_add`). `weight`: how much of the block's share it is.
pub(crate) fn put_beside(block: usize, weight: u32, put: impl FnOnce(usize)) -> Beside {
    use std::sync::atomic::Ordering::Relaxed;
    // (Being opened by a fault that took no lock: guarded no more.)
    if !light() || !view_guard() || !PROTECTED.any(block, block + 1) || OPENING.any(block, block + 1) {
        return Beside::Cannot;
    }
    let count = put_count(block);
    if count.load(Relaxed) + weight > crate::titlewrite::MOST {
        return Beside::Full;
    }
    // No mapping changes until all is told: a view of the page that came
    // after the look at them would not be.
    let Some(_reading) = title_memory_reading_now() else {
        return Beside::Cannot;
    };
    let Some((page, shown)) = crate::inplace::beside_page(block * BLOCK) else {
        return Beside::Cannot;
    };
    put(page.wrapping_sub(block * BLOCK));
    count.fetch_add(weight, Relaxed);
    for view in shown.iter().filter(|&&view| view != 0) {
        BESIDE.set(view / BLOCK);
    }
    for view in shown.iter().filter(|&&view| view != 0) {
        PUBLISHED.clear(view / BLOCK);
    }
    Beside::Done
}

/// A faulting store of the title's leaves `block` as it is: whether it may be
/// left out (until that has been so often, since the block was taken, that
/// the faults cost more than opening it).
pub(crate) fn nothing_put(block: usize) -> bool {
    use std::sync::atomic::Ordering::Relaxed;
    let count = put_count(block);
    count.load(Relaxed) < crate::titlewrite::MOST && count.fetch_add(1, Relaxed) < crate::titlewrite::MOST
}

/// The title is about to write block by block around `at`: as by a fault.
pub(crate) fn opened_for_writing(at: usize) {
    let mut g = Locked::at(at / BLOCK);
    if open(&mut g, at, at + 1) != 0 {
        g.of_mut(at / BLOCK).opened(at / BLOCK);
    }
}

/// An asking made blocks of `pages` clean and noted them in the journal.
fn publish(pages: &[usize]) {
    let g = Locked::blocks(pages);
    for &page in pages {
        let s = g.of(page);
        if (s.clean.contains(page) || s.held.contains(page)) && !unsettled(page, page + 1) {
            PUBLISHED.set(page);
            // (Put there since, or opened by a fault since: whoever did
            // clears the bit after this is set, or its own bit is found
            // here.)
            if BESIDE.any(page, page + 1) || unsettled(page, page + 1) {
                PUBLISHED.clear(page);
            }
        }
    }
}

/// Whether placeholders are known for what they are (`VICTORY_KNOWN_HOLES=0`:
/// every hole is looked at at every asking, as before).
///
/// Most ranges asked about have holes, reservations the title maps its pages
/// into as it streams (231,000 regions, 1,125 of a frame's 1,530 asked view
/// ranges, run next1-1). Such a range was never known whole: each asking put
/// a question to Windows for each of its holes, under the guards' lock, and
/// 111 ms a frame of all threads' time went into waiting for that lock.
fn known_holes() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KNOWN_HOLES").is_none_or(|v| v != "0") && light())
}

/// Whether `block` lies in a placeholder: a reservation in which pages come
/// to be only by mapping a view (or an allocation) in its place, which an
/// ordinary commit cannot do.
fn placeholder(block: usize) -> bool {
    /// `MEMORY_REGION_INFORMATION` (ntddk).
    #[repr(C)]
    #[derive(Default)]
    struct Region {
        allocation_base: usize,
        allocation_protect: u32,
        region_type: u32,
        region_size: usize,
        commit_size: usize,
        partition_id: usize,
        node_preference: usize,
    }
    #[link(name = "ntdll", kind = "raw-dylib")]
    unsafe extern "system" {
        fn NtQueryVirtualMemory(
            process: *mut std::ffi::c_void,
            at: *const std::ffi::c_void,
            class: u32,
            out: *mut std::ffi::c_void,
            len: usize,
            returned: *mut usize,
        ) -> i32;
    }
    // (Class 3 answers with the kind of memory in that word, not the flags.)
    const MEMORY_REGION_INFORMATION_EX: u32 = 7;
    const PLACEHOLDER_RESERVATION: u32 = 1 << 8;
    let mut region = Region::default();
    // SAFETY: the answer's room and its size.
    let status = unsafe {
        NtQueryVirtualMemory(
            windows_sys::Win32::System::Threading::GetCurrentProcess(),
            (block * BLOCK) as *const _,
            MEMORY_REGION_INFORMATION_EX,
            (&raw mut region).cast(),
            size_of::<Region>(),
            std::ptr::null_mut(),
        )
    };
    status >= 0 && region.region_type & PLACEHOLDER_RESERVATION != 0
}

/// The runtime gave the title memory at `[at, at + len)`, allocated or
/// committed: what was known of holes there is asked again.
pub fn title_memory_allocated(at: usize, len: usize) {
    refusals_given(at, len);
    if len == 0 || !known_holes() {
        return;
    }
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    let mut g = Locked::range(first, last);
    // (A refresh that found a hole there outside the lock notes it first,
    // [`port_guard`]: not after this.)
    wait_claims(&mut g, first, last);
    let blocks: Vec<usize> = g.collect(|g| &g.held, first, last);
    for block in blocks {
        g.of_mut(block).held.remove(block);
        PUBLISHED.clear(block);
    }
}

/// Once a frame: a hundredth of the known holes are looked at, in case one
/// was filled with nobody telling ([`title_memory_allocated`],
/// [`title_memory_remapped`]), which no title we know does.
pub(crate) fn look_at_holes() {
    const PARTS: usize = 100;
    if !known_holes() {
        return;
    }
    // (Where each shard's look left off.)
    static FROM: [std::sync::atomic::AtomicUsize; MAX_SHARDS] = [const { std::sync::atomic::AtomicUsize::new(0) }; MAX_SHARDS];
    for s in 0..shard_count() {
        look_at_holes_of(s, &FROM[s], PARTS);
    }
}

/// [`look_at_holes`] of shard `s`'s holes, from where `from` says.
fn look_at_holes_of(s: usize, from: &std::sync::atomic::AtomicUsize, parts: usize) {
    let blocks: Vec<usize> = {
        let g = lock_shard(s);
        let at = from.load(std::sync::atomic::Ordering::Relaxed);
        let part: Vec<usize> = g.held.range(at..).take(g.held.len() / parts + 1).collect();
        from.store(part.last().map_or(0, |b| b + 1), std::sync::atomic::Ordering::Relaxed);
        part
    };
    let mut until = 0;
    for block in blocks {
        if block >= until {
            until = uncommitted_end(block);
        }
        if block >= until {
            // (Or unmapped memory was mapped since the part was taken: told
            // already, and forgotten.)
            let mut g = lock_shard(s);
            wait_claims_in(&mut g, block, block + 1);
            if g.held.remove(block) {
                PUBLISHED.clear(block);
                static SAID: std::sync::Once = std::sync::Once::new();
                SAID.call_once(|| {
                    tracing::warn!(
                        address = format_args!("{:#x}", block * BLOCK),
                        "a placeholder of the title's was filled with nobody telling (VICTORY_KNOWN_HOLES=0 asks every time)"
                    );
                });
            }
        }
    }
}

/// Whether a block of `[start, end)` is view memory read-only by our hand:
/// the kernel keeps no written pages of it and would refuse an asking.
pub(crate) fn guarded(start: usize, end: usize) -> bool {
    PROTECTED.any(start / BLOCK, end.div_ceil(BLOCK))
}

/// Whether nothing of `[start, end)` can have been written since an asking
/// noted it in the journal ([`PUBLISHED`]).
fn published(start: usize, end: usize) -> bool {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    // (In this order: who puts something in beside a guard sets the one bit,
    // then clears the other, which an asking that is publishing the block may
    // just be setting.)
    light() && PUBLISHED.all(first, last) && !BESIDE.any(first, last)
}

/// Since the last frame line: what asking about title memory was. Kernel
/// askings and the KiB they walked; view ranges answered by their bits, by
/// the guards whole clean, and block by block; blocks made read-only; blocks
/// opened by ourselves; nanoseconds waiting for the guards' lock and
/// nanoseconds of changing protections (all threads); questions to Windows
/// about holes; kernel askings refused; nanoseconds in kernel askings; the
/// 4 KiB pages they found written.
#[cfg(feature = "diagnostics")]
static ASKS: [std::sync::atomic::AtomicU64; 13] = [const { std::sync::atomic::AtomicU64::new(0) }; 13];

#[cfg(feature = "diagnostics")]
fn tally(what: usize, n: u64) {
    ASKS[what].fetch_add(n, std::sync::atomic::Ordering::Relaxed);
}

/// [`ASKS`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn asks() -> [u64; 13] {
    std::array::from_fn(|i| ASKS[i].swap(0, std::sync::atomic::Ordering::Relaxed))
}

/// A set of blocks, a bit each: a fault, or a look at a range of thousands of
/// blocks, is a few words of it and no walk through a tree of every guarded
/// block there is.
struct Blocks(BTreeMap<usize, Box<[u64; Blocks::WORDS]>>);

impl Blocks {
    /// The words of 4 GiB.
    const WORDS: usize = 1 << 10;
    const IN_PIECE: usize = Blocks::WORDS * 64;

    const fn new() -> Blocks {
        Blocks(BTreeMap::new())
    }

    fn word(&self, word: usize) -> u64 {
        self.0.get(&(word / Blocks::WORDS)).map_or(0, |piece| piece[word % Blocks::WORDS])
    }

    fn contains(&self, block: usize) -> bool {
        self.word(block / 64) >> (block % 64) & 1 != 0
    }

    /// Whether it was not there.
    fn insert(&mut self, block: usize) -> bool {
        let piece = self.0.entry(block / Blocks::IN_PIECE).or_insert_with(|| Box::new([0; Blocks::WORDS]));
        let word = &mut piece[block % Blocks::IN_PIECE / 64];
        let was = *word;
        *word |= 1 << (block % 64);
        was != *word
    }

    /// Whether it was there.
    fn remove(&mut self, block: usize) -> bool {
        let Some(piece) = self.0.get_mut(&(block / Blocks::IN_PIECE)) else {
            return false;
        };
        let word = &mut piece[block % Blocks::IN_PIECE / 64];
        let was = *word;
        *word &= !(1 << (block % 64));
        was != *word
    }

    fn insert_all(&mut self, blocks: std::ops::Range<usize>) {
        for block in blocks {
            self.insert(block);
        }
    }

    /// Those of `range`, in order.
    /// How many blocks of `[first, last)` are in the set: a word at a time.
    fn count(&self, first: usize, last: usize) -> usize {
        if first >= last {
            return 0;
        }
        let mut n = 0;
        for word in first / 64..last.div_ceil(64) {
            n += (self.word(word) & in_word(word * 64, first, last)).count_ones() as usize;
        }
        n
    }

    fn range(&self, range: impl RangeBounds<usize>) -> impl Iterator<Item = usize> + '_ {
        let first = match range.start_bound() {
            Bound::Included(&first) => first,
            Bound::Excluded(&before) => before.saturating_add(1),
            Bound::Unbounded => 0,
        };
        // (Exclusive. No block's number is near the top.)
        let last = match range.end_bound() {
            Bound::Included(&last) => last.saturating_add(1),
            Bound::Excluded(&last) => last,
            Bound::Unbounded => usize::MAX,
        }
        .max(first);
        self.0.range(first / Blocks::IN_PIECE..=last / Blocks::IN_PIECE).flat_map(move |(&piece, words)| {
            let base = piece * Blocks::IN_PIECE;
            let from = first.max(base) - base;
            let to = last.min(base + Blocks::IN_PIECE).saturating_sub(base);
            let words = if from < to { &words[from / 64..to.div_ceil(64)] } else { &[][..] };
            words.iter().enumerate().flat_map(move |(k, &bits)| {
                let at = (from / 64 + k) * 64;
                BitsOf(bits & in_word(at, from, to)).map(move |bit| base + at + bit)
            })
        })
    }

    fn len(&self) -> usize {
        self.0.values().flat_map(|piece| piece.iter()).map(|word| word.count_ones() as usize).sum()
    }
}

/// Of the 64 blocks from `at` on, those in `[from, to)`, a bit each.
fn in_word(at: usize, from: usize, to: usize) -> u64 {
    let low = from.saturating_sub(at).min(64);
    let high = to.saturating_sub(at).min(64);
    if low >= high { 0 } else { (u64::MAX >> (64 - (high - low))) << low }
}

/// The bits of a word that are set, by number.
struct BitsOf(u64);

impl Iterator for BitsOf {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        let bit = (self.0 != 0).then(|| self.0.trailing_zeros() as usize)?;
        self.0 &= self.0 - 1;
        Some(bit)
    }
}

/// Whether a write fault opens the view that was written and leaves the
/// page's other views read-only, not clean any more
/// (`VICTORY_OPEN_ONE_VIEW=0`: opens them all, as before).
///
/// The others were opened (a change of protection each, under the guards'
/// lock, with other faults waiting) and made read-only again when the page
/// was next taken, though the title writes through one of them: 586 faults a
/// frame opened 880 blocks (run faults-1). A write through one left as it was
/// faults, and opens it.
fn open_one_view() -> bool {
    crate::toggled!("VICTORY_OPEN_ONE_VIEW")
}

/// How long a block the title has just opened by a write is left open by
/// those that take it (`VICTORY_GUARD_REST=<microseconds>`, 3,000 unless
/// given; `0`: not at all, as before).
///
/// 220 of a frame's 586 faults came within 3 ms after a refresh had taken the
/// block and made it read-only, while the title was still writing it, and
/// what a refresh takes is asked about again by the next within a millisecond
/// (run faults-1): made read-only, written, opened, up to a dozen times a
/// frame. A block that rests counts as written at each asking, so nothing is
/// missed; it is read-only at the first asking after its rest, which the
/// title's later writes are seen by.
fn rest() -> std::time::Duration {
    #[cfg(test)]
    {
        REST_IN_TEST.get()
    }
    #[cfg(not(test))]
    {
        static US: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        if !crate::toggled!("VICTORY_GUARD_REST") {
            return std::time::Duration::ZERO;
        }
        let us = *US.get_or_init(|| {
            std::env::var("VICTORY_GUARD_REST").ok().and_then(|v| v.trim().parse().ok()).filter(|us| *us > 1).unwrap_or(3000)
        });
        std::time::Duration::from_micros(us)
    }
}

#[cfg(test)]
thread_local! {
    /// [`rest`], for what this thread asks.
    static REST_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
    /// [`hot`], for this thread's faults.
    static HOT_IN_TEST: std::cell::Cell<std::time::Duration> = const { std::cell::Cell::new(std::time::Duration::ZERO) };
}

/// How long a block the title writes again and again is left open
/// (`VICTORY_GUARD_HOT=<milliseconds>`; off unless given, 50 when only
/// `VICTORY_AB` names it, which turns it on and off): a block that a write
/// fault opens within that time after its last rest ended rests that long.
///
/// Nearly every block a frame makes read-only is written again and faults:
/// 321 to 1,017 blocks made read-only and 323 to 331 guard faults a frame
/// in play (logs coolfox-20261126-155824 and -172435), each fault a change
/// of protection on a title thread and each guarding one on ours, with the
/// guards' lock held. A block that rests counts as written at every asking,
/// as for [`rest`], so nothing is missed: it is copied at each refresh that
/// takes it while it rests, with no fault and no change of protection.
fn hot() -> Option<std::time::Duration> {
    #[cfg(test)]
    {
        let keep = HOT_IN_TEST.get();
        (!keep.is_zero()).then_some(keep)
    }
    #[cfg(not(test))]
    {
        static HOT: std::sync::OnceLock<(std::time::Duration, Option<u32>)> = std::sync::OnceLock::new();
        let &(keep, _bit) = HOT.get_or_init(|| {
            let ms = std::env::var("VICTORY_GUARD_HOT").ok().and_then(|v| v.trim().parse::<f64>().ok()).filter(|ms| *ms > 0.0);
            #[cfg(feature = "diagnostics")]
            let bit = crate::ab::bit("VICTORY_GUARD_HOT");
            #[cfg(not(feature = "diagnostics"))]
            let bit = None;
            let ms = ms.or(bit.map(|_| 50.0)).unwrap_or(0.0);
            (std::time::Duration::from_secs_f64(ms.min(1e6) / 1000.0), bit)
        });
        #[cfg(feature = "diagnostics")]
        if _bit.is_some_and(|bit| !crate::ab::on(bit)) {
            return None;
        }
        (!keep.is_zero()).then_some(keep)
    }
}

struct Guards {
    /// Blocks we made read-only.
    protected: Blocks,
    /// Of those, the ones not written since a copy took them.
    clean: Blocks,
    /// Blocks already copied as zeros. While they remain wholly uncommitted,
    /// the copy can skip hundreds of MB of failing kernel reads per world frame.
    absent: Blocks,
    /// Of those, the ones in placeholders ([`known_holes`]).
    held: Blocks,
    /// Blocks that were absent and turned out to be other memory than views
    /// when something was there again: never guarded, copied every time.
    foreign: BTreeSet<usize>,
    /// Blocks (first, past the last) the kernel writes now
    /// ([`kernel_writing`]), and blocks the runtime has unmapped in a change
    /// not yet done ([`title_memory_unmapping`]). Not in the sets above, and
    /// left as they are by [`guard`], which reports them written.
    kernel: Vec<(usize, usize)>,
    changing: Vec<(usize, usize)>,
    /// Blocks whose page is shown at other addresses too and that were made
    /// read-only together with those (which are in it as well): what opens
    /// one opens them all. (A write's range can be huge, `fread`'s, so only
    /// these are looked up.)
    aliased: Blocks,
    /// Blocks opened by a write fault, when ([`rest`]), and how long they
    /// rest for being written again and again ([`hot`]; zero if not).
    opened: std::collections::HashMap<usize, (std::time::Instant, std::time::Duration), std::hash::BuildHasherDefault<PageHash>>,
}

impl Guards {
    fn left_alone(&self, block: usize) -> bool {
        self.kernel.iter().chain(&self.changing).any(|&(first, last)| (first..last).contains(&block))
    }

    /// Whether `block` is left open for now: the title has just written it.
    fn rests(&self, block: usize, rest: std::time::Duration) -> bool {
        self.opened.get(&block).is_some_and(|&(at, hot)| at.elapsed() < rest.max(hot))
    }

    /// A write fault opened `block`.
    fn opened(&mut self, block: usize) {
        self.opened_at(block, std::time::Instant::now(), hot());
    }

    /// A write fault opened `block` at `at`; `hot`, as the faulting thread
    /// found [`hot`].
    fn opened_at(&mut self, block: usize, at: std::time::Instant, hot: Option<std::time::Duration>) {
        const MANY: usize = 1 << 13;
        if self.opened.len() >= MANY {
            self.opened.retain(|_, (at, hot)| at.elapsed() < (*hot).max(std::time::Duration::from_millis(50)));
            if self.opened.len() >= MANY {
                self.opened.clear();
            }
        }
        put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        // Opened again within that time after its last rest: it rests that
        // long now.
        let hot = hot
            .filter(|&keep| {
                self.opened.get(&block).is_some_and(|&(before, rested)| at.saturating_duration_since(before) < rested.max(rest()) + keep)
            })
            .unwrap_or_default();
        self.opened.insert(block, (at, hot));
    }

    /// `block`'s page is guarded together with its other views ([`ALIASED`]
    /// first).
    fn alias(&mut self, block: usize) {
        ALIASED.set(block);
        self.aliased.insert(block);
    }

    fn unalias(&mut self, block: usize) {
        if self.aliased.remove(block) {
            ALIASED.clear(block);
        }
    }
}

impl Guards {
    const fn new() -> Guards {
        Guards {
            protected: Blocks::new(),
            clean: Blocks::new(),
            absent: Blocks::new(),
            held: Blocks::new(),
            foreign: BTreeSet::new(),
            kernel: Vec::new(),
            changing: Vec::new(),
            aliased: Blocks::new(),
            opened: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
        }
    }
}

/// How many pieces the guards' notes are cut into by address, each behind a
/// lock of its own (`VICTORY_GUARD_SHARDS=<n>`; 1 unless given: one lock for
/// all, as before). A block's notes are in the shard of the 1 GiB region it
/// lies in ([`shard_of`]).
///
/// With one lock it was held ~13 ms a frame by the refresh threads (S, the
/// opening; `VICTORY_GUARD_OUTSIDE` shortened each hold and the frame rate
/// did not move): the floor under all their rounds, however many threads
/// there are. The ranges a refresh asks about are a few hundred MB at most,
/// so nearly always one shard's, and different copies' refreshes (other
/// heaps, other textures) go on at once.
///
/// How the locks are taken, so that no two threads wait for each other:
/// whoever holds shards waits only for one above all it holds ([`Locked`]):
/// a range's shards are taken in ascending order, all of them before the
/// range is looked at. Another view of a page (`cover`) may lie in any
/// shard: one above those held is waited for, one below is taken only if it
/// is free at once, and else that page counts as not covered for the moment
/// (its block not clean), and is covered again when the guard has let go of
/// its locks, with the shards taken in order ([`cover_again`]). A write
/// fault, and [`settle`], take the faulting
/// block's shard alone: what a write does to the notes of another view in
/// another shard is left to that shard's next holder ([`tell_elsewhere`]),
/// the view told as written by its bits meanwhile, as a fault that takes no
/// lock does ([`TOLD`]).
///
/// The notes that are not of single blocks, the kernel's ranges and those of
/// a change of mapping (`Guards::kernel`, `Guards::changing`), are kept in
/// every shard a range touches, whole, put there and taken away with all
/// those shards held: [`Guards::left_alone`] asks the block's own shard, and
/// finds the range whenever it would have with one lock. `Guards::foreign`
/// is of single blocks, and in their shards like the rest.
fn shard_count() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("VICTORY_GUARD_SHARDS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(1)
            .min(MAX_SHARDS)
    })
}

/// At most this many shards ([`shard_count`]).
const MAX_SHARDS: usize = 256;

/// A shard's region: 2^8 blocks of 64 KiB, 16 MiB. (A multiple of 64: a
/// word of [`Blocks`] or [`Bits`] is one shard's.) With 1 GiB regions the
/// title's 174 MB heap was one shard's, and the refresh threads waited 3.4 ms
/// a frame on its lock in their clean checks (world, no RT); with
/// 16 MiB ones and 256 shards 0.45 ms, 26.6 -> 28.3 fps.
const SHARD_SHIFT: u32 = 8;

/// The shard of `block`'s notes.
#[inline]
fn shard_of(block: usize) -> usize {
    let n = shard_count();
    if n == 1 { 0 } else { (block >> SHARD_SHIFT) % n }
}

/// The shards of the blocks `[first, last)`, in ascending order.
fn shards_of(first: usize, last: usize) -> Vec<usize> {
    let n = shard_count();
    if first >= last {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }
    let (from, to) = (first >> SHARD_SHIFT, (last - 1) >> SHARD_SHIFT);
    if to - from + 1 >= n {
        return (0..n).collect();
    }
    let mut all: Vec<usize> = (from..=to).map(|region| region % n).collect();
    all.sort_unstable();
    all.dedup();
    all
}

/// `[from, to)` cut where shards' regions end.
fn segments(from: usize, to: usize) -> impl Iterator<Item = (usize, usize)> {
    let mut at = from;
    std::iter::from_fn(move || {
        if at >= to {
            return None;
        }
        let end = (((at >> SHARD_SHIFT) + 1) << SHARD_SHIFT).min(to);
        let piece = (at, end);
        at = end;
        Some(piece)
    })
}

/// One shard of the guards' notes ([`shard_count`]): the notes, and what is
/// to be brought into them by its next holder ([`settle`]).
struct Shard {
    guards: Mutex<Guards>,
    settle: Mutex<Vec<Settle>>,
    /// How many are in `settle`.
    to_settle: std::sync::atomic::AtomicUsize,
}

fn shards() -> &'static [Shard] {
    static ALL: std::sync::OnceLock<Box<[Shard]>> = std::sync::OnceLock::new();
    ALL.get_or_init(|| {
        (0..shard_count())
            .map(|_| Shard {
                guards: Mutex::new(Guards::new()),
                settle: Mutex::new(Vec::new()),
                to_settle: std::sync::atomic::AtomicUsize::new(0),
            })
            .collect()
    })
}

/// What a shard's next holder brings into its notes ([`settle`]).
enum Settle {
    /// A block of the shard's a write fault opened without its lock.
    Opened(Opened),
    /// A block of the shard's whose page was written through a view in
    /// another shard: not clean any more, and with `open` opened as well
    /// ([`open_one_view`] off). Its [`TOLD`] bit is set until then.
    Told { block: usize, open: bool },
}

/// `entry` for the next holder of `block`'s shard.
fn to_settle(block: usize, entry: Settle) {
    let shard = &shards()[shard_of(block)];
    let mut all = shard.settle.lock().unwrap_or_else(|e| e.into_inner());
    all.push(entry);
    shard.to_settle.store(all.len(), std::sync::atomic::Ordering::SeqCst);
}

/// Another view `other` of a page that is written now through a view whose
/// shard is held, while `other`'s is not (and is not waited for: see
/// [`shard_count`]). As a fault that takes no lock tells the other views of
/// its page ([`open_unlocked`]): told as written by its bits before the
/// write can be made ([`TOLD`]: every asking tells it, and none notes it
/// clean or published), and its notes brought up to date by the next holder
/// of its shard ([`Settle::Told`]), which clears the bit after.
fn tell_elsewhere(other: usize, open: bool) {
    TOLD.set(other);
    PUBLISHED.clear(other);
    to_settle(other, Settle::Told { block: other, open });
}

/// Shard `s`'s lock, with what is to be settled in it settled first
/// ([`settle`]).
fn lock_shard(s: usize) -> std::sync::MutexGuard<'static, Guards> {
    let shard = &shards()[s];
    let mut g = match shard.guards.try_lock() {
        Ok(g) => g,
        // (Held by this, whoever panicked with it: not to be asked for again.)
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => waited(3, || shard.guards.lock().unwrap_or_else(|e| e.into_inner())),
    };
    settle(s, &mut g);
    // What refreshes could not guard outside the lock ([`port_guard`]: one
    // shard only, so it is this one's).
    apply_fixes(&mut g);
    g
}

/// Settles every shard that has something to settle ([`settle`]), one at a
/// time, with no other held. (What one tells another is settled by that
/// one's next holder.)
fn settle_all() {
    for (s, shard) in shards().iter().enumerate() {
        if shard.to_settle.load(std::sync::atomic::Ordering::SeqCst) != 0 {
            drop(timed(|| lock_shard(s)));
        }
    }
}

/// The lock of `block`'s shard ([`lock_shard`]).
#[cfg(test)]
fn guards_at(block: usize) -> std::sync::MutexGuard<'static, Guards> {
    lock_shard(shard_of(block))
}

/// The shards of the guards' notes a thread holds, in ascending order
/// ([`shard_count`] says how they are taken).
struct Locked(Vec<(usize, std::sync::MutexGuard<'static, Guards>)>);

impl Locked {
    /// Shards `wanted`, taken in ascending order.
    fn shards(mut wanted: Vec<usize>) -> Locked {
        wanted.sort_unstable();
        wanted.dedup();
        let mut locked = Locked(Vec::with_capacity(wanted.len()));
        for s in wanted {
            locked.0.push((s, lock_shard(s)));
        }
        // What settling one told another of those held (`tell_elsewhere`).
        if locked.0.len() > 1 {
            for (s, g) in &mut locked.0 {
                settle(*s, g);
            }
        }
        locked
    }

    /// The shards of blocks `[first, last)`.
    fn range(first: usize, last: usize) -> Locked {
        Locked::shards(shards_of(first, last))
    }

    /// The shard of `block`.
    fn at(block: usize) -> Locked {
        Locked::shards(vec![shard_of(block)])
    }

    /// The shards of `blocks`.
    fn blocks(blocks: &[usize]) -> Locked {
        Locked::shards(blocks.iter().map(|&block| shard_of(block)).collect())
    }

    fn index(&self, block: usize) -> Option<usize> {
        let s = shard_of(block);
        self.0.iter().position(|e| e.0 == s)
    }

    fn has(&self, block: usize) -> bool {
        self.index(block).is_some()
    }

    /// The notes of `block`, whose shard is held.
    fn of(&self, block: usize) -> &Guards {
        let i = self.index(block).expect("the shard of the block is held");
        &self.0[i].1
    }

    fn of_mut(&mut self, block: usize) -> &mut Guards {
        let i = self.index(block).expect("the shard of the block is held");
        &mut self.0[i].1
    }

    /// The notes of `block`, its shard taken too if it is not held: waited
    /// for if it is above every shard held, else only if it is free now
    /// (`None` if not).
    fn reach(&mut self, block: usize) -> Option<&mut Guards> {
        let s = shard_of(block);
        let i = match self.0.binary_search_by_key(&s, |e| e.0) {
            Ok(i) => i,
            Err(i) => {
                let g = if i == self.0.len() {
                    lock_shard(s)
                } else {
                    let mut g = match shards()[s].guards.try_lock() {
                        Ok(g) => g,
                        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
                        Err(std::sync::TryLockError::WouldBlock) => return None,
                    };
                    settle(s, &mut g);
                    g
                };
                self.0.insert(i, (s, g));
                i
            }
        };
        Some(&mut self.0[i].1)
    }

    /// The blocks of `[first, last)` in a set of the notes, in order.
    fn collect(&self, set: impl Fn(&Guards) -> &Blocks, first: usize, last: usize) -> Vec<usize> {
        let mut all: Vec<usize> = Vec::new();
        for (_, g) in &self.0 {
            all.extend(set(g).range(first..last));
        }
        if self.0.len() > 1 {
            all.sort_unstable();
        }
        all
    }

    /// How many blocks of `[first, last)` are in a set of the notes.
    fn count(&self, set: impl Fn(&Guards) -> &Blocks, first: usize, last: usize) -> usize {
        if self.0.len() == 1 {
            return set(&self.0[0].1).count(first, last);
        }
        segments(first, last).map(|(from, to)| set(self.of(from)).count(from, to)).sum()
    }

    /// Each shard held.
    fn each(&mut self) -> impl Iterator<Item = &mut Guards> {
        self.0.iter_mut().map(|(_, g)| &mut **g)
    }
}

/// `f`, the wait for the guards' locks in it counted.
fn timed<T>(f: impl FnOnce() -> T) -> T {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    let r = f();
    #[cfg(feature = "diagnostics")]
    tally(7, started.elapsed().as_nanos() as u64);
    r
}

/// The 4 KiB pages of title memory that what shaders wrote was put into,
/// and the frame it last was: in pieces made when first needed and never let
/// go. Some 20,000 pages a frame are noted by the relay and the landing
/// threads: in a map behind one lock that was 309 waits for it and 280 looks
/// at its table in the 40 s of a profile, as many as all else of the landings'
/// notes (run faults-5).
struct Landed([std::sync::atomic::AtomicPtr<LandedPiece>; Landed::PIECES]);

/// Of 256 MiB: the frame (its low 31 bits and one), 0 for never.
type LandedPiece = [std::sync::atomic::AtomicU32; Landed::PAGES];

impl Landed {
    const PAGES: usize = 1 << 16;
    /// 128 TiB, what a process has.
    const PIECES: usize = 1 << 19;

    fn stamp(frame: u64) -> u32 {
        (frame as u32 & 0x7fff_ffff) + 1
    }

    fn note(&self, page: usize, frame: u64) {
        use std::sync::atomic::Ordering::{AcqRel, Acquire, Relaxed};
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return;
        };
        let mut piece = place.load(Acquire);
        if piece.is_null() {
            let made: Box<LandedPiece> = Box::new([const { std::sync::atomic::AtomicU32::new(0) }; Landed::PAGES]);
            let made = Box::into_raw(made);
            piece = match place.compare_exchange(std::ptr::null_mut(), made, AcqRel, Acquire) {
                Ok(_) => made,
                Err(there) => {
                    // SAFETY: made just now, and another thread's is there.
                    drop(unsafe { Box::from_raw(made) });
                    there
                }
            };
        }
        // SAFETY: a piece, which is never freed.
        let at = unsafe { &(&*piece)[page % Landed::PAGES] };
        let stamp = Landed::stamp(frame);
        // (Most are noted several times a frame: no write then.)
        if at.load(Relaxed) != stamp {
            at.store(stamp, Relaxed);
        }
    }

    /// Whether `page` was noted in a frame from `since` on, up to `now`.
    fn since(&self, page: usize, since: u64, now: u64) -> bool {
        let Some(place) = self.0.get(page / Landed::PAGES) else {
            return false;
        };
        // SAFETY: null, or a piece, which is never freed.
        let Some(piece) = (unsafe { place.load(std::sync::atomic::Ordering::Acquire).as_ref() }) else {
            return false;
        };
        let stamp = piece[page % Landed::PAGES].load(std::sync::atomic::Ordering::Relaxed);
        stamp != 0 && u64::from(Landed::stamp(now).wrapping_sub(stamp) & 0x7fff_ffff) <= now.saturating_sub(since)
    }
}

static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);

/// A page's number, spread.
#[derive(Default)]
struct PageHash(u64);

impl std::hash::Hasher for PageHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.write_u64(u64::from(byte));
        }
    }
    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(26).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}

/// What shaders wrote is about to go into title memory at `[at, at + len)`.
pub(crate) fn landing(at: usize, len: usize) {
    {
        let frame = crate::frame::current();
        let (first, last) = (at / KERNEL_PAGE, (at + len.max(1) - 1) / KERNEL_PAGE);
        (first..=last).for_each(|page| LANDED.note(page, frame));
        for (block, others) in elsewhere(at, len) {
            let block = block / KERNEL_PAGE;
            let here = first.max(block)..=last.min(block + BLOCK / KERNEL_PAGE - 1);
            for other in others {
                here.clone().for_each(|page| LANDED.note(page - block + other / KERNEL_PAGE, frame));
            }
        }
    }
    writing(at, len);
}


/// What shaders wrote went into title memory through another view of the
/// same pages (`crate::inplace::beside`): `pages` (of 4 KiB, by number)
/// hold some of it, all of them in `spans` (address, bytes).
///
/// Nothing faulted and no guard was opened. A guarded block stays read-only,
/// clean, and known by its bit ([`PUBLISHED`]), all of which say that the
/// title wrote nothing there: our write is an entry of the journal, which
/// every answer about the block comes from, the quick ones and the guards'
/// alike (a block whose guard is off they report anyway). So neither the
/// guards' lock nor a protection is touched here, or by the next refresh.
/// Noted after the bytes are in, never before: a copy that read the block
/// before they were did so with the number of an asking made before that,
/// which is under the one given here, and takes it again; noted before, a
/// copy could read the older bytes with a number above the note's.
///
/// Returns the note's number, and for each 64 KiB block noted the number of
/// the block's last write before (0: none is known).
pub(crate) fn landed_beside(pages: &[usize], spans: &[(usize, usize)]) -> (u64, Vec<(usize, u64)>) {
    let mut before = Vec::with_capacity(spans.len());
    let noted;
    // The same pages at other addresses: copies of the memory there have not
    // what was put in either.
    let elsewhere: Vec<(usize, Vec<usize>)> = spans.iter().flat_map(|&(at, len)| elsewhere(at, len)).collect();
    {
        let frame = crate::frame::current();
        for &page in pages {
            LANDED.note(page, frame);
        }
        for (block, others) in &elsewhere {
            let first = block / KERNEL_PAGE;
            for &page in pages.iter().filter(|&&page| (first..first + BLOCK / KERNEL_PAGE).contains(&page)) {
                others.iter().for_each(|other| LANDED.note(page - first + other / KERNEL_PAGE, frame));
            }
        }
    }
    {
        let mut j = journal_mut();
        let now = next_asking();
        noted = now;
        let mut blocks: Vec<(usize, u16)> = Vec::with_capacity(spans.len());
        for &page in pages {
            let (block, part) = (page / PARTS, 1u16 << (page % PARTS));
            match blocks.last_mut() {
                Some((last, parts)) if *last == block => *parts |= part,
                _ => blocks.push((block, part)),
            }
        }
        for (block, parts) in blocks {
            before.push((block, j.note(block, parts, now)));
        }
        for (_, others) in &elsewhere {
            for other in others {
                j.note(other / PAGE, WHOLE, now);
            }
        }
    }
    for &(at, len) in spans {
        // A placed texture there changes with no descriptor written.
        crate::descriptor::host::remapped(at, len);
    }
    for other in elsewhere.into_iter().flat_map(|(_, others)| others) {
        crate::descriptor::host::remapped(other, BLOCK);
    }
    (noted, before)
}

/// Whether every write of the title's to 64 KiB block `block` so far is in
/// the journal ([`PUBLISHED`]).
pub(crate) fn block_published(block: usize) -> bool {
    published(block * BLOCK, (block + 1) * BLOCK)
}

/// Whether shaders' writes went into a page of `[at, at + len)` in the last
/// `frames` frames.
pub(crate) fn landed_lately(at: usize, len: usize, frames: u64) -> bool {
    let now = crate::frame::current();
    (at / 4096..=(at + len.max(1) - 1) / 4096).any(|page| LANDED.since(page, now.saturating_sub(frames), now))
}

/// Whether every block of `[at, at + len)` is view memory written since a
/// host copy last took it: guarded then, and the guard is off. (Written by
/// the title, or by us putting a flight's shader writes into it, if not
/// beside the guard, [`landed_beside`].) Not for
/// blocks no copy ever took, which were never guarded: the caller's range
/// lies in a copy a flight was given, which took all of it. (Nor for blocks
/// read-only by way of another view of their page: whether they were written
/// since is not known.)
pub(crate) fn written_since_taken(at: usize, len: usize) -> bool {
    if len == 0 {
        return false;
    }
    let (first, last) = (at / BLOCK, (at + len - 1) / BLOCK + 1);
    let g = Locked::range(first, last);
    (first..last).all(|b| {
        let g = g.of(b);
        !g.clean.contains(b) && !g.absent.contains(b) && !g.protected.contains(b)
    })
}

/// For view memory: the pages of `[start, end)`'s blocks written since
/// they were last guarded (all of a block's pages), guarding them again
/// before the caller copies them. `None` if the memory is not a view.
/// Since the last frame-rate line, inside [`guard`], all threads, ns: 0 whether it is a view, 1 the
/// clean check and the holes asked about, 2 waiting for the guards' lock before the loop, 3 the loop
/// (protections, covers).
pub(crate) static GUARD_PARTS: [std::sync::atomic::AtomicU64; 10] = [const { std::sync::atomic::AtomicU64::new(0) }; 10];

fn guard_part(i: usize, since: std::time::Instant) {
    GUARD_PARTS[i].fetch_add(since.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
}

fn guard(start: usize, end: usize) -> Option<Vec<usize>> {
    let began = std::time::Instant::now();
    // A range whose first block the guards hold already (read-only by our
    // hand, or noted absent) is a view: no question to Windows. The
    // question walks the page tables to the end of the pages that share the
    // first one's state, and a guarded view is one long run of read-only
    // pages: 0.6 ms for the title's 174 MB heap, 16 times a frame, and most
    // of the 68 ms a frame of "guards" (run 58).
    // `VICTORY_GUARD_ASK=1` asks every time, as before.
    static ASK: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    let known = !*ASK.get_or_init(|| std::env::var_os("VICTORY_GUARD_ASK").is_some_and(|v| v == "1"))
        && (PROTECTED.any(first, first + 1) || {
            let g = timed(|| lock_shard(shard_of(first)));
            g.protected.contains(first) || g.absent.contains(first)
        });
    if !known && !is_view(start, end) {
        guard_part(0, began);
        return None;
    }
    guard_part(0, began);
    let checking = std::time::Instant::now();
    install();
    // A fault that took no lock opened another view of a page of the range,
    // and its notes are in a shard the range's are not: settled first, as
    // the holder of one lock for all does (else the range's view is only
    // told as written, and the other is left writable, until that shard's
    // next holder settles it).
    if shard_count() > 1 && unsettled(first, last) {
        settle_all();
    }
    // The holes that an ordinary commit may have filled, with no word of the
    // runtime's. Windows is asked with the lock not held (the range is, no
    // other thread asks about it: `ASKING`); what the runtime tells meanwhile
    // takes the block out of the set, and it is looked at as any other.
    let unsure: Vec<usize> = {
        let locking = std::time::Instant::now();
        let g = timed(|| Locked::range(first, last));
        guard_part(9, locking);
        if g.count(|g| &g.clean, first, last) == last - first
            && !BESIDE.any(first, last)
            && !unsettled(first, last)
            && !PROTECTING.any(first, last)
        {
            // Nothing written, mapped or new since the range was last taken.
            #[cfg(feature = "diagnostics")]
            tally(3, 1);
            return Some(Vec::new());
        }
        g.collect(|g| &g.absent, first, last).into_iter().filter(|&block| !g.of(block).held.contains(block)).collect()
    };
    guard_part(4, checking);
    let holes = std::time::Instant::now();
    GUARD_PARTS[6].fetch_add(unsure.len() as u64, std::sync::atomic::Ordering::Relaxed);
    let mut came: Vec<(usize, bool)> = Vec::new();
    let mut uncommitted_until = first;
    for block in unsure {
        // One question for the blocks of a region.
        if block >= uncommitted_until {
            GUARD_PARTS[7].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            uncommitted_until = uncommitted_end(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block >= uncommitted_until {
            // The hole may have been given up, and its address be the
            // title's heap's, or code's, now: not ours to guard.
            GUARD_PARTS[8].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            came.push((block, is_view(block * BLOCK, (block + 1) * BLOCK)));
        }
    }
    guard_part(5, holes);
    let rest = rest();
    guard_part(1, checking);
    let locking = std::time::Instant::now();
    let mut g = timed(|| Locked::range(first, last));
    guard_part(2, locking);
    let looping = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    tally(4, 1);
    for &(block, view) in &came {
        let s = g.of_mut(block);
        if s.absent.remove(block) && !view {
            s.foreign.insert(block);
        }
    }
    // The range's blocks that are neither clean nor known to be holes. A
    // frame asks about some 10 GB of view memory, 150,000 blocks, nearly all
    // clean.
    let mut written = Vec::new();
    for word in first / 64..last.div_ceil(64) {
        // (A word is one shard's: `SHARD_SHIFT`.)
        let s = g.of(word * 64);
        let known = (s.clean.word(word) & !BESIDE.word(word) | s.absent.word(word))
            & !OPENING.word(word)
            & !TOLD.word(word)
            & !PROTECTING.word(word)
            // (Claimed by another, [`BUSY`]: its clean note may be one made
            // ahead of a protection not made yet; told as written, and left
            // as it is below.)
            & !BUSY.word(word);
        written.extend(BitsOf(!known & in_word(word * 64, first, last)).map(|bit| word * 64 + bit));
    }
    let mut run: Option<(usize, usize)> = None;
    let mut deferred: Vec<(usize, usize)> = Vec::new();
    // The port guard: the protections are planned with the lock held and
    // changed with it let go ([`Planned::make`]). (It decides over
    // `VICTORY_GUARD_OUTSIDE`, which has no claims.)
    let port = port_guard();
    let mut planned = Planned::default();
    let take = |g: &mut Locked, from: usize, to: usize, deferred: &mut Vec<(usize, usize)>, planned: &mut Planned| {
        if port {
            plan_protect(g, from, to, planned);
        } else {
            protect_or_defer(g, from, to, deferred);
        }
    };
    for &block in &written {
        if let Some((from, to)) = run
            && to != block
        {
            take(&mut g, from, to, &mut deferred, &mut planned);
            run = None;
            // Faults of the title's wait for the lock: each block is done on
            // its own, and looked at anew below.
            drop(g);
            planned.make();
            g = timed(|| Locked::range(first, last));
        }
        // Opened by a fault that took no lock, or another view of such a
        // block's page, and not settled yet: told as written, and left as it
        // is (`OPENING`). (Or claimed by another, or by this for a cover
        // planned before: [`BUSY`].)
        if unsettled(block, block + 1) {
            if let Some((from, to)) = run.take() {
                take(&mut g, from, to, &mut deferred, &mut planned);
            }
            continue;
        }
        // Told as written by this, and read by the caller after.
        if BESIDE.take(block) {
            put_count(block).store(0, std::sync::atomic::Ordering::Relaxed);
        }
        if g.of(block).protected.contains(block) {
            // Read-only by way of another view of its page, or not clean
            // because one could not be made so. (Or clean, and bytes were put
            // in beside the guard: it stays.)
            if let Some((from, to)) = run.take() {
                take(&mut g, from, to, &mut deferred, &mut planned);
            }
            if g.of(block).clean.contains(block) {
                continue;
            }
            if !port {
                if cover(&mut g, block, block + 1) {
                    g.of_mut(block).clean.insert(block);
                }
            } else if claim(block) {
                // Its claim while its other views are made read-only and it
                // is noted clean on the strength of that.
                planned.claims.push(block);
                if !unsettled_but_claimed(block) && cover_planned(&mut g, block, block + 1, &mut planned) {
                    g.of_mut(block).clean.insert(block);
                }
            } else {
                // Another changes it: left as it is, written.
                pg_count(PG_MISSED, 1);
            }
        } else if !g.of(block).foreign.contains(&block) && !g.of(block).left_alone(block) && !g.of(block).rests(block, rest) {
            run = Some((run.map_or(block, |r| r.0), block + 1));
        } else if let Some((from, to)) = run.take() {
            take(&mut g, from, to, &mut deferred, &mut planned);
        }
    }
    if let Some((from, to)) = run {
        take(&mut g, from, to, &mut deferred, &mut planned);
    }
    guard_part(3, looping);
    drop(g);
    // (Before the caller copies: see [`port_guard`], 1.)
    planned.make();
    protect_deferred(&deferred);
    if crate::classmeter::on() {
        crate::classmeter::covered(start, looping);
    }
    // (None with one shard.)
    let missed = MISSED.with(|missed| std::mem::take(&mut *missed.borrow_mut()));
    for block in missed {
        cover_again(block);
    }
    // (What those missed again is left to the next asking.)
    MISSED.with(|missed| missed.borrow_mut().clear());
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Asked, first, last, written.len() as u64);
    Some(written)
}

/// Whether `[start, end)` is view memory. The title's views lie in
/// placeholders, mapped and unmapped block by block as it streams, so a
/// range can begin in a block that is not mapped right now: the first
/// pages of the range that are there decide. A range with nothing there
/// counts as a view (its blocks are noted absent, and looked at again when
/// the runtime maps them).
///
/// Looking at the first address only took such a range for "not a view":
/// its copy was marked not watched for good and copied whole at every
/// refresh, around its unmapped pages (run 54: 300 such ranges, 570 MB
/// copied a frame for them, 255 copies a frame reading around holes).
/// `VICTORY_GUARD_HOLES=0` looks at the first address only, as before.
fn is_view(start: usize, end: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    static HOLES: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let holes = *HOLES.get_or_init(|| std::env::var_os("VICTORY_GUARD_HOLES").is_none_or(|v| v != "0"));
    let mut at = start;
    loop {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
        if n == 0 {
            return false;
        }
        if info.Type == MEM_MAPPED {
            return true;
        }
        // Committed memory that is no view (the title's heaps, ours), or
        // the answer as it was before.
        if info.State == MEM_COMMIT || !holes {
            return false;
        }
        // A hole (a placeholder, or free): on to what follows it.
        let next = (info.BaseAddress as usize).saturating_add(info.RegionSize);
        if next <= at || next >= end {
            return true;
        }
        at = next;
    }
}

/// Makes blocks `[from, to)` read-only and notes them guarded and clean;
/// block by block if they span views, leaving out any that fail, and
/// noting those not committed (unmapped) absent. The same physical pages
/// at every other view of them are made read-only too: a write through
/// one of those is this memory written, and only a fault can say so.
/// `VICTORY_VIEW_GUARD=0` leaves the other views as they are, as before.
fn protect(g: &mut Locked, from: usize, to: usize) {
    #[cfg(feature = "diagnostics")]
    crate::faultbook::note(crate::faultbook::What::Taken, from, to, 0);
    protect_here(g, from, to);
    cover(g, from, to);
}

/// Views of one page past which its views are not guarded together.
pub(crate) const MANY_VIEWS: usize = 64;

/// Whether all the views of a guarded page are guarded together
/// (`VICTORY_VIEW_GUARD`).
fn view_guard() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_VIEW_GUARD").is_none_or(|v| v != "0"))
}

/// Diagnostics: blocks guarded together with their other views, blocks
/// opened because another view of theirs was written, and blocks opened
/// because a view of theirs was mapped; since the start.
#[cfg(feature = "diagnostics")]
pub(crate) static ALIASES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the blocks `[from, to)`, which are read-only by our hand where they
/// can be: every other view of their pages is made read-only too. Where one
/// cannot be (the kernel writes through it now, or the runtime is changing
/// it), a write through it would not be seen: that block is not clean, and
/// told as written at every asking, until it can. Whether all are covered.
///
/// The other views may lie in shards not held: one above them all is taken
/// too, one below only if it is free now, else that view is not covered
/// ([`shard_count`]) and the block is done again by [`guard`] with its
/// shards taken in order ([`cover_again`]). Those taken stay held with the
/// rest.
fn cover(g: &mut Locked, from: usize, to: usize) -> bool {
    let mut all = true;
    for (page, others) in elsewhere(from * BLOCK, (to - from) * BLOCK) {
        let block = page / BLOCK;
        if !g.of(block).protected.contains(block) {
            continue; // not there, or not ours to guard
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        g.of_mut(block).alias(block);
        let mut covered = true;
        let mut busy = false;
        for other in others {
            let other = other / BLOCK;
            covered &= match g.reach(other) {
                Some(o) => protect_alias(o, other),
                None => {
                    busy = true;
                    false
                }
            };
        }
        if !covered {
            all = false;
            g.of_mut(block).clean.remove(block);
            if busy {
                MISSED.with(|missed| missed.borrow_mut().push(block));
            }
        }
    }
    all
}

thread_local! {
    /// Blocks [`cover`] could not cover because a shard of their other
    /// views was held by another thread, for this thread's [`guard`] to do
    /// again ([`cover_again`]).
    static MISSED: std::cell::RefCell<Vec<usize>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// [`cover`] of `block` again, with its shard and those of its page's
/// other views taken in ascending order: one that its guard (still under
/// way, the caller's copy not made yet) left not clean only because a
/// shard was busy is made clean as that guard would have. Not one that was
/// opened, or is being opened, since.
fn cover_again(block: usize) {
    let mut wanted: Vec<usize> =
        elsewhere(block * BLOCK, BLOCK).into_iter().flat_map(|(_, others)| others).map(|other| shard_of(other / BLOCK)).collect();
    wanted.push(shard_of(block));
    let mut g = timed(|| Locked::shards(wanted));
    let s = g.of(block);
    if s.protected.contains(block)
        && !s.clean.contains(block)
        && !unsettled(block, block + 1)
        && !PROTECTING.any(block, block + 1)
        && cover(&mut g, block, block + 1)
    {
        g.of_mut(block).clean.insert(block);
    }
}

/// Makes `block` read-only: another view of a page a copy is about to take
/// through its own, so that a write through this one faults too. It is not
/// noted clean: the copies of title memory at this view have not taken the
/// page ([`guard`] tells such a block as written, then notes it clean).
/// One that is clean stays so: had the page been written since its copies
/// took it, [`open`] would have opened it. Whether it is read-only now.
fn protect_alias(g: &mut Guards, block: usize) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    g.alias(block);
    // (After its `ALIASED` bit: a fault that did not see that one is seen
    // here.) Being opened: writable, whatever the notes say.
    if OPENING.any(block, block + 1) {
        return false;
    }
    // Claimed by a refresh guarding outside the lock ([`port_guard`]): noted
    // guarded ahead of a protection that may not be made yet, or opened by a
    // fault that takes no lock. Not to be counted on (this guard holds no
    // claim: the switch may differ between threads, or change at a present).
    if BUSY.any(block, block + 1) {
        return false;
    }
    if g.protected.contains(block) {
        return true;
    }
    if g.left_alone(block) {
        return false;
    }
    // A view in the runtime's books alone ([`use_soft_views`]): nothing
    // writes through it before a fault makes it a mapping of the host's,
    // which opens it and every other view of its page
    // ([`title_memory_made_real`]). Guarded in the books, with no call to
    // the host, which has a placeholder there and would refuse: then the
    // view guarded with it was never clean and copied again at every asking
    // (run xw-lazy, `VICTORY_LAZY_VIEWS=1`: 2.4 to 3.4 GB of copies a frame,
    // 2 fps).
    if soft_block(block) {
        PROTECTED.set(block);
        g.protected.insert(block);
        SOFT_GUARDS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    if g.rests(block, rest()) {
        return false;
    }
    // Ahead of the protection.
    PROTECTED.set(block);
    let mut old = 0;
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: title view memory; only its protection changes.
    let done = unsafe { timed_protect((block * BLOCK) as *const _, BLOCK, PAGE_READONLY, &mut old) } != 0;
    #[cfg(feature = "diagnostics")]
    {
        tally(5, 1);
        tally(8, started.elapsed().as_nanos() as u64);
    }
    if done && matches!(old, PAGE_READWRITE | PAGE_READONLY) {
        g.protected.insert(block);
        #[cfg(feature = "diagnostics")]
        crate::faultbook::note(crate::faultbook::What::Alias, block, 0, 0);
        return true;
    }
    if done {
        // Not for us to guard: as it was.
        // SAFETY: as above.
        unsafe { timed_protect((block * BLOCK) as *const _, BLOCK, old, &mut old) };
    }
    PROTECTED.clear(block);
    false
}

/// [`protect`] for one range, without the other views of its pages.
fn protect_here(g: &mut Locked, from: usize, to: usize) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    let set = |from: usize, to: usize| {
        let mut old = 0;
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        // SAFETY: title view memory; only its protection changes.
        let mut done = unsafe {
            timed_protect(
                (from * BLOCK) as *const _,
                (to - from) * BLOCK,
                PAGE_READONLY,
                &mut old,
            ) != 0
        };
        if done && !matches!(old, PAGE_READWRITE | PAGE_READONLY) {
            // What is there is not for us to guard (code, or memory the
            // title protects itself): as it was.
            // SAFETY: as above.
            unsafe { timed_protect((from * BLOCK) as *const _, (to - from) * BLOCK, old, &mut old) };
            done = false;
        }
        #[cfg(feature = "diagnostics")]
        {
            tally(5, (to - from) as u64);
            tally(8, started.elapsed().as_nanos() as u64);
        }
        done
    };
    let note = |g: &mut Locked, from: usize, to: usize| {
        for (a, b) in segments(from, to) {
            let s = g.of_mut(a);
            s.protected.insert_all(a..b);
            s.clean.insert_all(a..b);
        }
    };
    // Ahead of the protection (`PROTECTED`).
    (from..to).for_each(|block| PROTECTED.set(block));
    // Views in the runtime's books alone ([`use_soft_views`]) are guarded
    // there: the host has a placeholder at their addresses, would refuse,
    // and the block would count as not there. Nothing writes through one
    // before a fault makes it real, which opens it
    // ([`title_memory_made_real`]).
    let soft = soft_runs(from * BLOCK, (to - from) * BLOCK);
    let in_books = |block: usize| soft.iter().any(|&(at, n)| at <= block * BLOCK && (block + 1) * BLOCK <= at + n);
    if soft.is_empty() && set(from, to) {
        note(g, from, to);
        return;
    }
    let mut uncommitted_until = from;
    for block in from..to {
        if in_books(block) {
            note(g, block, block + 1);
            SOFT_GUARDS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            continue;
        }
        // (Not one question a block of a region that is not there.)
        if block >= uncommitted_until && set(block, block + 1) {
            note(g, block, block + 1);
            continue;
        }
        PROTECTED.clear(block);
        if block >= uncommitted_until {
            uncommitted_until = uncommitted_end(block);
            #[cfg(feature = "diagnostics")]
            tally(9, 1);
        }
        if block < uncommitted_until {
            let s = g.of_mut(block);
            s.absent.insert(block);
            if known_holes() && placeholder(block) {
                s.held.insert(block);
            }
        }
    }
}

/// The end (exclusive) of the whole uncommitted blocks starting at `block`.
fn uncommitted_end(block: usize) -> usize {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery((block * BLOCK) as *const _, &mut info, size_of_val(&info)) };
    if n != 0 && matches!(info.State, MEM_RESERVE | MEM_FREE) {
        (info.BaseAddress as usize).saturating_add(info.RegionSize) / BLOCK
    } else {
        block
    }
}

/// Gives write access back to the guarded blocks of `[start, end)` and
/// notes them written; how many there were. The same physical pages at
/// every other view of them are written by that too (the write that faulted,
/// or is ours, `crate::host::copy_mapped`, goes through one view): they are
/// clean no longer, whether they are opened as well ([`open_one_view`]) or
/// not.
///
/// The shards of `[start, end)` are held; another view in a shard that is
/// not is told as written by its bits, and its notes left to that shard's
/// next holder ([`tell_elsewhere`]): its lock is not waited for here, where
/// a write fault may be waiting ([`shard_count`]).
fn open(g: &mut Locked, start: usize, end: usize) -> usize {
    let (first, last) = (start / BLOCK, end.div_ceil(BLOCK));
    if first >= last {
        return 0;
    }
    // What a refresh is making read-only outside the lock is done first
    // ([`port_guard`]), and its notes are right.
    wait_claims(g, first, last);
    let mut blocks: Vec<usize> = g.collect(|g| &g.protected, first, last);
    let here = blocks.len();
    let aliased: Vec<usize> = g.collect(|g| &g.aliased, first, last);
    if !aliased.is_empty() {
        let one = open_one_view();
        #[cfg(feature = "diagnostics")]
        let mut told = 0;
        for block in aliased {
            g.of_mut(block).unalias(block);
            for other in crate::inplace::pages_of(block * BLOCK) {
                let other = other / BLOCK;
                if !g.has(other) {
                    // (Before the first can be written, as below.)
                    tell_elsewhere(other, !one);
                    #[cfg(feature = "diagnostics")]
                    {
                        told += usize::from(!one);
                    }
                    continue;
                }
                let o = g.of_mut(other);
                if one {
                    // Before the first can be written.
                    o.clean.remove(other);
                    PUBLISHED.clear(other);
                    continue;
                }
                o.unalias(other);
                if !(first..last).contains(&other) && o.protected.contains(other) {
                    blocks.push(other);
                }
            }
        }
        #[cfg(feature = "diagnostics")]
        ALIASES[1].fetch_add((blocks.len() - here + told) as u64, std::sync::atomic::Ordering::Relaxed);
    }
    unguard(g, &blocks);
    here
}

/// Gives write access back to `blocks`, guarded ones.
fn unguard(g: &mut Locked, blocks: &[usize]) {
    // (Other views' blocks a refresh is making read-only outside the lock:
    // after it, [`port_guard`].)
    wait_claims_of(g, blocks);
    // All of them before the first can be written: a write through one is a
    // write of the others' bytes.
    for &block in blocks {
        let s = g.of_mut(block);
        s.protected.remove(block);
        s.clean.remove(block);
        PUBLISHED.clear(block);
    }
    unprotect(blocks);
}

/// Gives write access back to `blocks`, guarded ones whose notes say so no
/// more ([`unguard`]).
fn unprotect(blocks: &[usize]) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE};
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    for &block in blocks {
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe {
            if timed_protect((block * BLOCK) as *const _, BLOCK, PAGE_READWRITE, &mut old) != 0
                && !matches!(old, PAGE_READONLY | PAGE_READWRITE)
            {
                // Not what we left there: the address is other memory's
                // (code's, say), which keeps its protection.
                timed_protect((block * BLOCK) as *const _, BLOCK, old, &mut old);
            }
        }
        PROTECTED.clear(block);
    }
    #[cfg(feature = "diagnostics")]
    if !blocks.is_empty() {
        tally(8, started.elapsed().as_nanos() as u64);
    }
}

/// Before our own write into title memory `[at, at + len)` through the
/// kernel (which does not fault into our handler): opens its guarded blocks.
/// The runtime calls it (as `kernel_will_write`) before the title's kernel
/// reads into its own memory.
pub fn writing(at: usize, len: usize) {
    // The length is the title's (`fread`'s size times count, saturated).
    let last = at.saturating_add(len).div_ceil(BLOCK);
    if !light() || PROTECTED.any(at / BLOCK, last) {
        let mut g = timed(|| Locked::range(at / BLOCK, last));
        let opened = open(&mut g, at, at.saturating_add(len));
        #[cfg(feature = "diagnostics")]
        {
            tally(6, opened as u64);
            crate::faultbook::note(crate::faultbook::What::Ours, at / BLOCK, last, opened as u64);
        }
        let _ = opened;
    }
    // A placed texture there changes with no descriptor written.
    crate::descriptor::host::remapped(at, len);
}

/// The kernel writes title memory `[at, at + len)` until what this returns
/// is dropped ([`kernel_writing`]).
pub struct KernelWrite(usize, usize);

/// The runtime is about to have the kernel write title memory
/// `[at, at + len)` (a file read): its guarded blocks are opened, as by
/// [`writing`], and no refresh guards them again before what this returns is
/// dropped, at the end of that call. One that did would make the kernel's
/// write fail (the kernel does not fault into our handler): a read cut
/// short, which the title takes for what the file holds.
pub fn kernel_writing(at: usize, len: usize) -> KernelWrite {
    // The kernel's write does not fault into the handler.
    materialize(at, len);
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    {
        let mut g = timed(|| Locked::range(first, last));
        open(&mut g, at, at.saturating_add(len));
        if len != 0 {
            // Nothing known of them stands while they are left alone.
            let absent: Vec<usize> = g.collect(|g| &g.absent, first, last);
            for block in absent {
                let s = g.of_mut(block);
                s.absent.remove(block);
                if s.held.remove(block) {
                    PUBLISHED.clear(block);
                }
            }
            // (In each shard of the range: [`shard_count`].)
            for s in g.each() {
                s.kernel.push((first, last));
            }
        }
    }
    crate::descriptor::host::remapped(at, len);
    KernelWrite(first, if len == 0 { first } else { last })
}

impl Drop for KernelWrite {
    fn drop(&mut self) {
        if self.0 == self.1 {
            return;
        }
        let mut g = Locked::range(self.0, self.1);
        for g in g.each() {
            if let Some(i) = g.kernel.iter().position(|&r| r == (self.0, self.1)) {
                g.kernel.swap_remove(i);
            }
        }
    }
}

/// What `VICTORY_PAGE_WRITES` asks to be done with a write the guards do
/// not see once its bytes are there ([`title_memory_written`]), as bits:
/// 1, the guarded blocks under it are opened and count as written (host
/// copies of buffers and textures read through tables take them again);
/// 2, the placed textures picked by index that lie under it are due again;
/// 4, both also for reads to plain addresses when they have finished.
/// Unset or `guards`: bit 1 alone. `0`: nothing, counted only (the default
/// until run 199). `1`: bits 1 and 2. `slots`: bit 2 alone. `all`:
/// everything.
/// (Bit 1 by default: in every run 10,000 to 50,000 guarded blocks of host
/// copies lay under such writes and kept the bytes from before; runs 197
/// and 198 opened them, 9,766 and 10,796 blocks, with nothing worse for
/// it. Bit 2 makes texture slots due and is the one that flooded the
/// queue in an earlier form: still asked for by name.)
pub(crate) fn page_writes() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("VICTORY_PAGE_WRITES").as_deref().map(str::trim) {
        Ok("0") => 0,
        Ok("1") => 3,
        Ok("slots") => 2,
        Ok("all") => 7,
        _ => 1,
    })
}

/// Since the start: writes into physical pages through the runtime's own
/// views that landed at addresses the title has mapped (one for each run
/// of addresses); their bytes; guarded blocks that lay under them (host
/// copies that would otherwise keep the bytes from before); reads to
/// plain addresses that finished.
pub(crate) static WRITTEN: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The bytes of a write the guards do not see are there: title memory
/// `[at, at + len)`. `pages`: DirectStorage wrote them into physical pages
/// through a view of the runtime's own, and this is an address where the
/// title has those pages mapped (no title address faulted, nothing was
/// mapped or unmapped; the shortcut this file's header names). Otherwise a
/// read to a plain address has finished, of which [`writing`] was told
/// before it began.
///
/// Upstream's c75fdba does the same for its trackers (its `Writing` marks
/// the pages once more when dropped; page destinations are reported at
/// each address showing them). Here it is counted always and acted on as
/// [`page_writes`] says. Called without the runtime's page-table lock;
/// takes the guards' lock, then, alone, the lock of the ranges kept for
/// the texture pass.
pub fn title_memory_written(at: usize, len: usize, pages: bool) {
    use std::sync::atomic::Ordering::Relaxed;
    if len == 0 {
        return;
    }
    let mode = page_writes();
    let end = at.saturating_add(len);
    if pages {
        WRITTEN[0].fetch_add(1, Relaxed);
        WRITTEN[1].fetch_add(len as u64, Relaxed);
    } else {
        WRITTEN[3].fetch_add(1, Relaxed);
        if mode & 4 == 0 {
            return;
        }
    }
    {
        let mut g = Locked::range(at / BLOCK, end.div_ceil(BLOCK));
        let guarded = g.each().map(|g| g.protected.range(at / BLOCK..end.div_ceil(BLOCK)).count() as u64).sum::<u64>();
        if pages {
            WRITTEN[2].fetch_add(guarded, Relaxed);
        }
        if mode & 1 != 0 && guarded != 0 {
            open(&mut g, at, end);
        }
    }
    // A placed texture there changed with no descriptor written.
    crate::descriptor::host::page_written(at, len);
}

/// The runtime mapped a view of the physical bytes `[offset, offset + len)`
/// of `section` (`crate::inplace::title_memory_view`): the view is
/// writable, so the same bytes guarded at another view must be checked
/// again - and are, the pages noted written, which also has the next check
/// guard the new view ([`cover`]).
pub(crate) fn views_mapped(section: usize, offset: u64, len: usize) {
    if !view_guard() {
        return;
    }
    let ranges = crate::inplace::views_of_section(section, offset, len);
    // (A block is noted in `PROTECTED` ahead of the look at its page's views
    // that did not find this one yet.)
    if !ranges.iter().any(|&(at, n)| PROTECTED.any(at / BLOCK, (at + n).div_ceil(BLOCK))) {
        return;
    }
    // All of them, once one is guarded: another may have been made clean
    // since that look, relying on those that are opened here. And all
    // together: none may be writable while another is clean (who asks about
    // that one by its bits takes no lock).
    let mut g = Locked::shards(ranges.iter().flat_map(|&(at, n)| shards_of(at / BLOCK, (at + n).div_ceil(BLOCK))).collect());
    let blocks: Vec<usize> =
        ranges.iter().flat_map(|&(at, n)| g.collect(|g| &g.protected, at / BLOCK, (at + n).div_ceil(BLOCK))).collect();
    #[cfg(feature = "diagnostics")]
    ALIASES[2].fetch_add(blocks.len() as u64, std::sync::atomic::Ordering::Relaxed);
    unguard(&mut g, &blocks);
}

/// The runtime is about to unmap a view of which it maps a part again at
/// once ([`title_memory_unmapping`] of all of it comes next): the title's
/// threads may write through that part before we are told of it
/// ([`views_mapped`]). What is guarded of its pages at other views is opened,
/// and not guarded again before the change is done ([`Remapping`]).
pub fn title_memory_splitting(at: usize, len: usize) {
    let others: Vec<usize> = elsewhere(at, len).into_iter().flat_map(|(_, others)| others).collect();
    if others.is_empty() {
        return;
    }
    let mut shards = shards_of(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    shards.extend(others.iter().map(|&other| shard_of(other / BLOCK)));
    let mut g = Locked::shards(shards);
    // (After a refresh making them read-only outside the lock,
    // [`port_guard`].)
    wait_claims_of(&mut g, &others.iter().map(|&other| other / BLOCK).collect::<Vec<_>>());
    // (The view itself too: the part that stays is read-only until then. And
    // all of them told as written before the first is writable.)
    for &other in &others {
        g.of_mut(other / BLOCK).clean.remove(other / BLOCK);
        PUBLISHED.clear(other / BLOCK);
    }
    open(&mut g, at, at.saturating_add(len));
    for other in others {
        open(&mut g, other, other + BLOCK);
        if CHANGING.get().0 {
            CHANGING.set((true, true));
            g.of_mut(other / BLOCK).changing.push((other / BLOCK, other / BLOCK + 1));
        }
    }
}

/// Held shared by a read of title memory in place, and alone by the runtime
/// while it changes what title memory shows.
///
/// The runtime does not change a mapping in one step. To unmap one page of
/// a view it unmaps the whole view and maps what stays again
/// (`xmem.rs` `unmap`), and a view it maps is a reservation until the next
/// call commits it (`map`, then `commit`). For that moment pages the title
/// never gave up are "reserved, never committed", and a thread reading
/// them in place takes an access violation: run 71 in `Layout::detile`,
/// run 74 in the hash before it, both under `Staging::refresh_now`, which
/// had asked whether the texture was all mapped and been told yes. Asking
/// cannot help; not changing the mapping while such a read is under way
/// does.
static MAPPING: std::sync::RwLock<()> = std::sync::RwLock::new(());

/// What the runtime holds while it changes what title memory shows
/// ([`title_memory_remapping`]). With `VICTORY_HWRT_FREE_BATCH=1`, ray
/// tracing's books are told of what the change unmapped once, as it ends
/// (`crate::hwrt::FreeBatch`), with the lock still held.
pub struct Remapping(#[allow(dead_code)] std::sync::RwLockWriteGuard<'static, ()>, FreeBatch);

#[cfg(windows)]
type FreeBatch = crate::hwrt::FreeBatch;

#[cfg(not(windows))]
struct FreeBatch;

#[cfg(not(windows))]
impl FreeBatch {
    fn end(&mut self) {}
}

fn free_batch_begin() -> FreeBatch {
    #[cfg(windows)]
    {
        crate::hwrt::free_batch_begin()
    }
    #[cfg(not(windows))]
    {
        FreeBatch
    }
}

impl Drop for Remapping {
    fn drop(&mut self) {
        // What was unmapped, before a read in place or the title meets it.
        self.1.end();
        // The change is done: what is there now may be guarded.
        if CHANGING.replace((false, false)).1 {
            for s in 0..shard_count() {
                lock_shard(s).changing.clear();
            }
        }
        CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

/// How often the runtime began or ended a change of what title memory
/// shows: odd while one is under way.
static CHANGES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

thread_local! {
    /// This thread holds [`Remapping`]; and put blocks in
    /// [`Guards::changing`].
    static CHANGING: std::cell::Cell<(bool, bool)> = const { std::cell::Cell::new((false, false)) };
}

/// For [`again_after_change`]: to be asked before what may fail.
pub(crate) fn changes() -> u64 {
    CHANGES.load(std::sync::atomic::Ordering::SeqCst)
}

/// `f` failed to read or write title memory, at some time since [`changes`]
/// said `since`. If the runtime changed a mapping in that time, the pages
/// may have been away for that moment only ([`MAPPING`]): again, when the
/// change is done. Whether `f` did it.
pub(crate) fn again_after_change(since: u64, mut f: impl FnMut() -> bool) -> bool {
    let mut since = since;
    for _ in 0..4 {
        let now = change_done();
        if now == since {
            return false;
        }
        since = now;
        if f() {
            return true;
        }
    }
    false
}

/// Returns when the change of a mapping that is under way, if one is, is
/// over (or has been going on for 2 ms): pages it took away for its moment
/// are back. Another may have begun.
pub(crate) fn change_over() {
    let now = changes();
    if now.is_multiple_of(2) {
        return;
    }
    let started = std::time::Instant::now();
    while changes() == now && started.elapsed().as_millis() < 2 {
        for _ in 0..50 {
            std::hint::spin_loop();
        }
    }
}

/// [`changes`], when no change is under way (or one has been for a second).
fn change_done() -> u64 {
    let mut tries = 0;
    let mut started = None;
    loop {
        let now = changes();
        if now.is_multiple_of(2) {
            return now;
        }
        tries += 1;
        if tries < 100 {
            std::hint::spin_loop();
            continue;
        }
        if started.get_or_insert_with(std::time::Instant::now).elapsed().as_secs() >= 1 {
            return now;
        }
        // SAFETY: gives the processor to another thread.
        unsafe { windows_sys::Win32::System::Threading::Sleep(u32::from(tries > 200)) };
    }
}

/// Faults of title threads that met a change of mapping and went on after
/// it ([`came_back`]).
static MET: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A title thread's access to `at` (`write`: a write) faulted. Whether it
/// can be made now: if a change of mapping is under way, after it.
///
/// The console changes one page's mapping and no other's. Here the rest of
/// a view is unmapped and mapped again ([`MAPPING`]), and a title thread that
/// uses a page of it just then, which the title never gave up, faulted
/// ("reserved, never committed", or read-only for the moment between our
/// forgetting a guarded block and its unmapping). It waits here instead.
/// Memory that is not there with no change under way is not waited for.
fn came_back(at: usize, write: bool) -> bool {
    let there = || {
        if !write {
            return readable_view(at);
        }
        // (A refresh may have guarded the page that came back.)
        open(&mut Locked::at(at / BLOCK), at, at + 1) != 0 || writable(at)
    };
    let before = changes();
    if there() || again_after_change(before, there) {
        MET.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        return true;
    }
    false
}

/// Whether `at` is in a committed page of a view that can be read.
fn readable_view(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_MAPPED, MEMORY_BASIC_INFORMATION, PAGE_READONLY, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0
        && info.State == MEM_COMMIT
        && info.Type == MEM_MAPPED
        && matches!(info.Protect, PAGE_READONLY | PAGE_READWRITE)
}

/// Title memory that could not be written with what was to go there (what a
/// shader wrote, a title's copy): counted, and said at the 1st, 2nd, 4th, 8th
/// and so on. A page the title unmapped loses nothing by it; a page that is
/// there does.
pub(crate) fn lost(what: &'static str, at: usize, len: usize) {
    static LOST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = LOST.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if n.is_power_of_two() {
        let there = writable(at);
        tracing::warn!(n, what, at = format_args!("{at:#x}"), len, there, "title memory not written");
    }
}


/// The runtime is about to map, unmap or move physical pages of title
/// memory: until what it returns is dropped, no read of title memory in
/// place is under way and none begins ([`title_memory_reading`]). Taken
/// around the whole change, the unmapping and the mapping again.
pub fn title_memory_remapping() -> Remapping {
    // For the title's own threads ([`came_back`]).
    install();
    let met = MET.load(std::sync::atomic::Ordering::Relaxed);
    if met != 0 {
        static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if met >= 2 * SAID.load(std::sync::atomic::Ordering::Relaxed) {
            SAID.store(met, std::sync::atomic::Ordering::Relaxed);
            tracing::info!(met, "accesses of title threads that waited for a change of mapping");
        }
    }
    let changing = MAPPING.write().unwrap_or_else(|e| e.into_inner());
    CHANGES.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    CHANGING.set((true, false));
    Remapping(changing, free_batch_begin())
}

/// What a read of title memory in place holds ([`title_memory_reading`]).
pub struct Reading(#[allow(dead_code)] std::sync::RwLockReadGuard<'static, ()>);

/// For reading title memory in place: until what it returns is dropped,
/// the runtime changes no mapping, so memory found mapped stays mapped.
/// Not to be taken twice by one thread, nor held across anything that
/// maps title memory.
pub fn title_memory_reading() -> Reading {
    Reading(MAPPING.read().unwrap_or_else(|e| e.into_inner()))
}

/// [`title_memory_reading`] if it can be had at once: `None` while the
/// runtime changes a mapping (or waits to), for a caller that has another
/// way to read and would rather not wait.
pub fn title_memory_reading_now() -> Option<Reading> {
    match MAPPING.try_read() {
        Ok(guard) => Some(Reading(guard)),
        Err(std::sync::TryLockError::Poisoned(e)) => Some(Reading(e.into_inner())),
        Err(std::sync::TryLockError::WouldBlock) => None,
    }
}

/// The runtime mapped title memory `[at, at + len)`: what it shows is new,
/// so it is no longer guarded (nor known unmapped), and read-write.
///
/// The view is there before we are told of it, and a copy's refresh on
/// another thread may have guarded its blocks in between (it finds blocks
/// it knew absent committed, and holds their shard of the guards, which we wait for).
/// Forgetting such a block and leaving it read-only would make the title's
/// next write to it an access violation nobody takes (`on_write` finds it
/// neither guarded nor writable) and a kernel read into it fail, so the
/// write access is given back.
pub fn title_memory_remapped(at: usize, len: usize) {
    crate::texback::remapped(at, len);
    open(&mut title_memory_changed(at, len), at, at.saturating_add(len));
}

/// The runtime is about to unmap title memory `[at, at + len)`: it is
/// nothing of ours any more. Its protection goes with it. Until the change
/// is done ([`Remapping`]) no refresh guards what is there: one that did
/// before the unmapping would leave the address guarded, clean and known by
/// its bits ([`PUBLISHED`]) with no view behind it.
pub fn title_memory_unmapping(at: usize, len: usize) {
    crate::texback::remapped(at, len);
    #[cfg(windows)]
    crate::hwrt::title_memory_freed(at, len);
    let mut g = title_memory_changed(at, len);
    let (first, last) = (at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    if CHANGING.get().0 && len != 0 {
        CHANGING.set((true, true));
        // (In each shard of the range: [`shard_count`].)
        for g in g.each() {
            match g.changing.last_mut() {
                Some(before) if before.1 == first => before.1 = last,
                _ => g.changing.push((first, last)),
            }
        }
    }
    let blocks: Vec<usize> = g.collect(|g| &g.protected, first, last);
    for block in blocks {
        let s = g.of_mut(block);
        s.protected.remove(block);
        s.clean.remove(block);
        PUBLISHED.clear(block);
        PROTECTED.clear(block);
    }
}

/// The title is about to free or decommit memory of its own,
/// `[at, at + len)`, or with no length the whole allocation at `at`: what
/// was noted of its blocks (guarded, clean, absent) would be taken for true
/// of the next memory at the address.
pub fn title_memory_freed(at: usize, len: usize) {
    crate::shadow::write_combined_freed(at, len);
    let first = at / BLOCK;
    let noted = |g: &Guards| {
        [g.protected.range(first..).next(), g.absent.range(first..).next(), g.foreign.range(first..).next().copied()]
            .into_iter()
            .flatten()
            .min()
    };
    // With shards, the first noted block is looked for in each, one at a
    // time, and the range's shards are taken after: what is noted in it
    // meanwhile is forgotten with the rest (as is what is noted there just
    // after, with one lock).
    let (noted, g) = if shard_count() == 1 {
        let g = Locked::at(first);
        (noted(g.of(first)), Some(g))
    } else {
        ((0..shard_count()).filter_map(|s| noted(&lock_shard(s))).min(), None)
    };
    let Some(noted) = noted else {
        return;
    };
    let end = if len != 0 {
        at.saturating_add(len).div_ceil(BLOCK)
    } else {
        allocation_end(at, noted * BLOCK).div_ceil(BLOCK)
    };
    if noted >= end {
        return;
    }
    let mut g = g.unwrap_or_else(|| Locked::range(first, end));
    // (A refresh's notes of it outside the lock first, [`port_guard`].)
    wait_claims(&mut g, first, end);
    let absent: Vec<usize> = g.collect(|g| &g.absent, first, end);
    for block in absent {
        let s = g.of_mut(block);
        s.absent.remove(block);
        if s.held.remove(block) {
            PUBLISHED.clear(block);
        }
    }
    let foreign: Vec<usize> = g.each().flat_map(|g| g.foreign.range(first..end).copied().collect::<Vec<_>>()).collect();
    for block in foreign {
        g.of_mut(block).foreign.remove(&block);
    }
    // (Memory that is still a view is not freed by that call, which fails:
    // it must not stay read-only.)
    open(&mut g, at, end * BLOCK);
}

/// The end of the allocation at `at`, if `inside` lies in it; else `at`.
fn allocation_end(at: usize, inside: usize) -> usize {
    use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
    let ask = |address: usize| {
        // SAFETY: plain data filled in by the query.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
        (n != 0 && info.AllocationBase as usize == at)
            .then(|| (info.BaseAddress as usize).saturating_add(info.RegionSize))
    };
    let mut end = at;
    let mut next = ask(inside.max(at));
    while let Some(to) = next {
        end = to;
        next = ask(to);
    }
    end
}

/// Tells what keeps track of what title memory shows; the guards, with no
/// block of the range known unmapped.
fn title_memory_changed(at: usize, len: usize) -> Locked {
    // A placed texture there arrives, goes or changes with no descriptor
    // written.
    crate::descriptor::host::remapped(at, len);
    // The views the runtime told us of there are no longer what it shows.
    crate::inplace::views_gone(at, len);
    // And nothing stays in place over it.
    crate::inplace::title_memory_freeing(at, len);
    let range = at / BLOCK..at.saturating_add(len).div_ceil(BLOCK);
    let mut g = Locked::range(range.start, range.end);
    // A refresh making blocks of it read-only outside the lock is done first
    // ([`port_guard`]): its protection must not land on what is mapped there
    // next, nor its notes outlive this.
    wait_claims(&mut g, range.start, range.end);
    // Nothing of the range is known any more: told as written at the next
    // asking anyway. (A bit left would keep a hole mapped there from being
    // known by its bits.)
    BESIDE.clear_all(range.start, range.end);
    let absent: Vec<usize> = g.collect(|g| &g.absent, range.start, range.end);
    for block in absent {
        let s = g.of_mut(block);
        s.absent.remove(block);
        if s.held.remove(block) {
            PUBLISHED.clear(block);
        }
    }
    for g in g.each() {
        let foreign: Vec<usize> = g.foreign.range(range.clone()).copied().collect();
        for block in foreign {
            g.foreign.remove(&block);
        }
    }
    let aliased: Vec<usize> = g.collect(|g| &g.aliased, range.start, range.end);
    for block in aliased {
        g.of_mut(block).unalias(block);
    }
    // What the title wrote again and again there was another page ([`hot`]).
    if hot().is_some() || cfg!(test) {
        for g in g.each() {
            g.opened.retain(|block, (_, hot)| hot.is_zero() || !range.contains(block));
        }
    }
    g
}

/// The runtime's way to make title memory it mapped only in its books
/// real (`xmem`, `VICTORY_LAZY_VIEWS=1`): `(address, bytes)` makes every
/// such view that overlaps the range a mapping of the host's, and says
/// whether there was one (and all of them could be made).
static LAZY_VIEWS: std::sync::OnceLock<fn(usize, usize) -> bool> = std::sync::OnceLock::new();

/// The runtime maps title memory lazily: views it tells of (as mapped, by
/// [`title_memory_remapped`] and `title_memory_view`) may be no mapping of
/// the host's until something touches them. `materialize` makes them one.
pub fn use_lazy_views(materialize: fn(usize, usize) -> bool) {
    let _ = LAZY_VIEWS.set(materialize);
}

/// Makes title memory `[at, at + len)` that the runtime mapped lazily a
/// mapping of the host's ([`use_lazy_views`]); whether any of it was lazy.
/// Called before every touch of title memory the fault handler below does
/// not see: reads and writes through the kernel, protection changes, and
/// questions to Windows about the pages. (A fault in title memory, the
/// title's or ours, comes to [`install`]'s handler, which asks first.)
#[track_caller]
pub(crate) fn materialize(at: usize, len: usize) -> bool {
    let asked = materialize_log::on().then(std::time::Instant::now);
    let made = match soft() {
        Some(soft) => (soft.materialize)(at, len.max(1)),
        None => LAZY_VIEWS.get().is_some_and(|f| f(at, len.max(1))),
    };
    if let Some(asked) = asked {
        materialize_log::count(std::panic::Location::caller(), made, len, asked.elapsed());
    }
    made
}

/// Who asks [`materialize`], how often, how often there was a view to make
/// real, how many bytes and how long it took (`VICTORY_MATERIALIZE_LOG=1`: a
/// line every 10 s, by caller, most made first; off by default).
mod materialize_log {
    use std::collections::HashMap;
    use std::panic::Location;
    use std::sync::{LazyLock, Mutex};
    use std::time::Duration;

    /// Calls, made real, bytes, nanoseconds.
    type Counts = [u64; 4];

    static BY: Mutex<Option<HashMap<&'static Location<'static>, Counts>>> = Mutex::new(None);

    pub(super) fn on() -> bool {
        static ON: LazyLock<bool> = LazyLock::new(|| {
            let on = std::env::var_os("VICTORY_MATERIALIZE_LOG").is_some_and(|v| v == "1");
            if on {
                let _ = std::thread::Builder::new().name("victory-materialize-log".into()).spawn(|| loop {
                    std::thread::sleep(Duration::from_secs(10));
                    let taken = BY.lock().unwrap_or_else(|e| e.into_inner()).take();
                    let mut all: Vec<_> = taken.into_iter().flatten().collect();
                    if all.is_empty() {
                        continue;
                    }
                    all.sort_by_key(|(_, c)| std::cmp::Reverse((c[1], c[3])));
                    let said: Vec<String> = all
                        .iter()
                        .map(|(at, c)| {
                            format!("{}:{} {} asked {} made {} KiB {} ms", at.file(), at.line(), c[0], c[1], c[2] >> 10, c[3] / 1_000_000)
                        })
                        .collect();
                    tracing::info!("materialize by caller, last 10 s (VICTORY_MATERIALIZE_LOG=1): {}", said.join(" | "));
                });
            }
            on
        });
        *ON
    }

    pub(super) fn count(at: &'static Location<'static>, made: bool, len: usize, took: Duration) {
        let mut by = BY.lock().unwrap_or_else(|e| e.into_inner());
        let c = by.get_or_insert_with(HashMap::new).entry(at).or_default();
        c[0] += 1;
        c[1] += made as u64;
        c[2] += len as u64;
        c[3] += took.as_nanos() as u64;
    }
}

/// What the runtime gives for the views it keeps in its books alone
/// (`xmem`, `VICTORY_SOFT_VIEWS`): title memory it tells of as mapped
/// ([`title_memory_remapped`], `title_memory_view`) where the host has a
/// placeholder and no view, until the title's CPU touches it.
///
/// With these the GPU side leaves such a view as it is where it can: it
/// reads its bytes from the pages ([`SoftViews::read`], `crate::host`'s
/// reads; a texture all or partly in such views is read through a copy),
/// takes it for committed (`crate::texture::committed`) and guards it in
/// the books ([`protect_here`], [`protect_alias`]: no protection change, no
/// question to the host). Whatever else touches one makes it a mapping of
/// the host's first: a fault, the title's or ours (the handler below), and
/// what that handler does not see ([`materialize`]: our writes through the
/// kernel, the kernel's writes the runtime announces).
pub struct SoftViews {
    /// `(address, bytes)`: makes every such view that overlaps the range a
    /// mapping of the host's; whether there was one and all could be made.
    pub materialize: fn(usize, usize) -> bool,
    /// The same for an access that faulted: `(address, the code's address)`.
    pub fault: fn(usize, usize) -> bool,
    /// `(address, to, bytes)`: if such a view holds `address`, copies its
    /// bytes from there on to `to`, to the view's end at most, and says
    /// `(true, bytes copied)`; else `(false, n)`: the next `n` bytes (up to
    /// `bytes`) are in no such view, and are read as other memory is.
    pub read: fn(usize, *mut u8, usize) -> (bool, usize),
    /// `(address, bytes)`: the parts of the range such views show, in
    /// order, those that touch as one: `(address, bytes)`.
    pub runs: fn(usize, usize) -> Vec<(usize, usize)>,
}

static SOFT_VIEWS: std::sync::OnceLock<SoftViews> = std::sync::OnceLock::new();

/// The runtime keeps views in its books alone ([`SoftViews`]).
pub fn use_soft_views(hooks: SoftViews) {
    let _ = SOFT_VIEWS.set(hooks);
}

pub(crate) fn soft() -> Option<&'static SoftViews> {
    SOFT_VIEWS.get()
}

/// The parts of `[at, at + len)` that views in the runtime's books alone
/// show ([`SoftViews::runs`]); none without such views.
pub(crate) fn soft_runs(at: usize, len: usize) -> Vec<(usize, usize)> {
    match soft() {
        Some(soft) if len != 0 => (soft.runs)(at, len),
        _ => Vec::new(),
    }
}

/// Whether a view in the runtime's books alone shows all of `block`.
fn soft_block(block: usize) -> bool {
    soft_runs(block * BLOCK, BLOCK) == [(block * BLOCK, BLOCK)]
}

/// Since the start: blocks of views in the runtime's books alone guarded
/// there ([`protect_here`]), and such blocks guarded there as another view
/// of a page that is guarded ([`protect_alias`]).
static SOFT_GUARDS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// [`SOFT_GUARDS`], for the runtime's line about its views.
pub fn soft_view_guards() -> [u64; 2] {
    [0, 1].map(|i| SOFT_GUARDS[i].load(std::sync::atomic::Ordering::Relaxed))
}

/// The runtime made a view it had in its books alone a mapping of the
/// host's, read-write, at `[at, at + len)` ([`SoftViews`]): from now on the
/// title writes through it without a fault. What was guarded of it in the
/// books is opened, and with it every other view of its pages
/// ([`open`]): all of them count as written at the next asking. Called when
/// the view is there (as [`title_memory_remapped`] is), with the runtime's
/// lock on its views held.
pub fn title_memory_made_real(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut g = Locked::range(at / BLOCK, at.saturating_add(len).div_ceil(BLOCK));
    open(&mut g, at, at.saturating_add(len));
}

/// Registers the handler that takes writes to guarded blocks, once, ahead
/// of the crash reporter's.
pub(crate) fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH,
        EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        let _fault = crate::timeline::span("a fault looked at");
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        const READ: usize = 0;
        const WRITE: usize = 1;
        // A fault of our own copies (`crate::safecopy`): whatever it is, if
        // it is not a block we guard, the copy fails and goes on from there.
        let ours = crate::safecopy::failing_exit(r.ExceptionAddress as usize);
        // SAFETY: as above.
        let context = unsafe { (*info).ContextRecord };
        let fail = move |exit: usize| {
            // SAFETY: the context the system passes, to go on from.
            unsafe { (*context).Rip = exit as u64 };
            EXCEPTION_CONTINUE_EXECUTION
        };
        // Memory the runtime mapped lazily: mapped now, and the access is
        // made again (any access, the title's or ours).
        if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            && r.NumberParameters >= 2
            && match soft() {
                // (Counted by whose code it was: the title's own touch of a
                // view is what the books cannot spare it.)
                Some(soft) => (soft.fault)(r.ExceptionInformation[1], r.ExceptionAddress as usize),
                None => materialize(r.ExceptionInformation[1], 1),
            }
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != WRITE
        {
            return match ours {
                Some(exit) => fail(exit),
                None if r.ExceptionCode == EXCEPTION_ACCESS_VIOLATION as NTSTATUS
                    && r.NumberParameters >= 2
                    && r.ExceptionInformation[0] == READ
                    && came_back(r.ExceptionInformation[1], false) =>
                {
                    EXCEPTION_CONTINUE_EXECUTION
                }
                None => EXCEPTION_CONTINUE_SEARCH,
            };
        }
        let at = r.ExceptionInformation[1];
        let block = at / BLOCK;
        if ours.is_none()
            && PROTECTED.any(block, block + 1)
            // SAFETY: the context the system passes, to go on from.
            && crate::titlewrite::store(unsafe { &mut *context }, at)
        {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if unlocked() && PROTECTED.any(block, block + 1) {
            if open_unlocked(block) {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            // Another thread is opening it so: writable in a few
            // microseconds, with no lock waited for.
            let began = std::time::Instant::now();
            while OPENING.any(block, block + 1) && began.elapsed().as_micros() < 100 {
                if writable(at) {
                    #[cfg(feature = "diagnostics")]
                    crate::faultbook::note(crate::faultbook::What::Open, block, began.elapsed().as_nanos() as usize, 0);
                    return EXCEPTION_CONTINUE_EXECUTION;
                }
                for _ in 0..64 {
                    std::hint::spin_loop();
                }
            }
            #[cfg(feature = "diagnostics")]
            FAULTS[5].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        // Another thread may have opened the block since this one faulted
        // (then nothing waits for the lock), and a copy may have guarded it
        // again since that (then it is ours again, not read-only for some
        // other reason).
        for _ in 0..3 {
            if !PROTECTED.any(block, block + 1) && writable(at) {
                #[cfg(feature = "diagnostics")]
                crate::faultbook::note(crate::faultbook::What::Open, block, 0, 0);
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            #[cfg(feature = "diagnostics")]
            let began = std::time::Instant::now();
            // (Let go again before the next look: the runtime wants the
            // guards to end a change.)
            // (Its shard alone: [`shard_count`].)
            let mut g = Locked::at(block);
            #[cfg(feature = "diagnostics")]
            let waited = began.elapsed();
            let opened = open(&mut g, at, at + 1);
            if opened != 0 {
                g.of_mut(block).opened(block);
                drop(g);
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GuardFaults, 1);
                    let ns = waited.as_nanos().min(u128::from(u32::MAX)) as usize;
                    let held = (began.elapsed() - waited).as_nanos() as u64;
                    FAULTS[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    FAULTS[1].fetch_add(ns as u64, std::sync::atomic::Ordering::Relaxed);
                    FAULTS[2].fetch_add(held, std::sync::atomic::Ordering::Relaxed);
                    crate::faultbook::note(crate::faultbook::What::Fault, block, opened << 32 | ns, held);
                    crate::faultbook::note(crate::faultbook::What::Site, r.ExceptionAddress as usize, block, 0);
                }
                return EXCEPTION_CONTINUE_EXECUTION;
            }
        }
        if writable(at) {
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        match ours {
            Some(exit) => fail(exit),
            None if came_back(at, true) => EXCEPTION_CONTINUE_EXECUTION,
            None => EXCEPTION_CONTINUE_SEARCH,
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches our guard state and protections.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// Whether `at` is committed read-write memory now.
fn writable(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_READWRITE, VirtualQuery,
    };
    // SAFETY: plain data filled in by the query.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: a valid out pointer of the right size.
    let n = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    n != 0 && info.State == MEM_COMMIT && info.Protect == PAGE_READWRITE
}

/// A runtime that keeps views in its books alone, for tests
/// ([`use_soft_views`]; one set of hooks for the whole test process).
#[cfg(test)]
pub(crate) mod test_books {
    /// What that runtime keeps in its books alone: address, bytes, and
    /// where their pages are (0: nowhere, never read); apart from each other.
    pub(crate) static IN_BOOKS: std::sync::Mutex<Vec<(usize, usize, usize)>> = std::sync::Mutex::new(Vec::new());

    /// Its hooks: the views are [`IN_BOOKS`], read from their pages; it
    /// makes none real itself.
    pub(crate) fn books() {
        super::use_soft_views(super::SoftViews {
            materialize: |_, _| false,
            fault: |_, _| false,
            read: |at, to, len| {
                let views = IN_BOOKS.lock().unwrap_or_else(|e| e.into_inner());
                let readable = |view: &&(usize, usize, usize)| view.2 != 0 && (view.0..view.0 + view.1).contains(&at);
                if let Some(&(base, bytes, pages)) = views.iter().find(readable) {
                    let n = (base + bytes - at).min(len);
                    // SAFETY: the test's pages hold the view's bytes, and
                    // its `to` as many as it asked for.
                    unsafe { std::ptr::copy_nonoverlapping((pages + (at - base)) as *const u8, to, n) };
                    return (true, n);
                }
                let next = views.iter().filter(|view| view.2 != 0).map(|view| view.0).filter(|&base| base > at).min();
                (false, next.map_or(len, |next| (next - at).min(len)))
            },
            runs: |at, len| {
                let views = IN_BOOKS.lock().unwrap_or_else(|e| e.into_inner());
                let mut runs: Vec<(usize, usize)> = views
                    .iter()
                    .map(|&(base, bytes, _)| (base.max(at), (base + bytes).min(at + len)))
                    .filter(|&(from, to)| from < to)
                    .map(|(from, to)| (from, to - from))
                    .collect();
                runs.sort_unstable();
                runs
            },
        });
    }
}

/// Views of one section put where the guards' notes of them are in
/// different shards ([`shard_count`]), for tests.
#[cfg(test)]
pub(crate) mod test_apart {
    use windows_sys::Win32::System::Memory::{
        MEM_PRESERVE_PLACEHOLDER, MEM_RELEASE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE, MEM_RESERVE_PLACEHOLDER, MapViewOfFile3,
        PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc2, VirtualFree,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    const REGION: usize = super::BLOCK << super::SHARD_SHIFT;

    /// `N` views of the first `bytes` of `section` (a multiple of two
    /// blocks), each across the border of two shards' regions, the first
    /// half of view `k` in region `r + k` and the second in `r + k + 1`: a
    /// range of one view lies in two shards, and the same page of two views
    /// in two others. Left mapped, in a placeholder of their own; told of as
    /// the runtime does.
    pub(crate) fn views_apart<const N: usize>(section: usize, bytes: usize) -> [usize; N] {
        assert!(bytes.is_multiple_of(2 * super::BLOCK) && bytes <= REGION);
        // (Not a whole number of regions: what is mapped next after it would
        // begin at a border, its blocks sharing counters, `put_count`, with
        // these views' blocks, which lie that far from a border too.)
        let size = (N + 2) * REGION + 4099 * super::BLOCK;
        // SAFETY (all): a placeholder of our own, split from its start
        // (where a split can be made) and views of the section put in its
        // pieces; nothing else uses it.
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                size,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let border = ((p + bytes) / REGION + 1) * REGION;
            let mut rest = p;
            std::array::from_fn(|k| {
                let at = border + k * REGION - bytes / 2;
                for (from, to) in [(rest, at), (at, at + bytes)] {
                    if from < to {
                        assert_ne!(VirtualFree(from as *mut _, to - from, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), 0);
                    }
                }
                rest = at + bytes;
                let view = MapViewOfFile3(
                    section as _,
                    GetCurrentProcess(),
                    at as *const _,
                    0,
                    bytes,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
                .Value as usize;
                assert_eq!(view, at);
                super::title_memory_remapped(at, bytes);
                crate::inplace::title_memory_view(at, bytes, section, 0);
                at
            })
        }
    }
}

#[cfg(test)]
mod parts_tests {
    use super::*;

    /// Pieces of one reservation join up to `RESERVATION_GAP` apart; a run
    /// never goes into another reservation, however near; where the
    /// reservation is not known, up to `AHEAD_GAP` apart, as before.
    #[test]
    fn ahead_runs_keep_to_one_reservation() {
        // Reservations of 1,024 pages each.
        let of = |page: usize| Some(page / 1024);
        let far = AHEAD_GAP + 10;
        assert!(far + 20 < RESERVATION_GAP && RESERVATION_GAP < 1024);
        // Near, in one reservation: one run.
        assert_eq!(ahead_runs(&[(0, 1), (2, 3), (5, 9)], of), vec![(0, 3)]);
        // Farther apart than before, in one reservation: still one run.
        assert_eq!(ahead_runs(&[(0, 1), (1 + far, 2 + far)], of), vec![(0, 2)]);
        // Too far even so.
        assert_eq!(ahead_runs(&[(0, 1), (2 + RESERVATION_GAP, 3 + RESERVATION_GAP)], of), vec![(0, 1), (1, 2)]);
        // Near, but across reservations: cut there.
        assert_eq!(ahead_runs(&[(1020, 1021), (1022, 1023), (1024, 1025), (1026, 1027)], of), vec![(0, 2), (2, 4)]);
        // Not known: as without the switch.
        let none = |_: usize| None;
        assert_eq!(ahead_runs(&[(0, 1), (2, 3)], none), vec![(0, 2)]);
        assert_eq!(ahead_runs(&[(0, 1), (1 + far, 2 + far)], none), vec![(0, 1), (1, 2)]);
        // One end known only: as without the switch.
        let first = |page: usize| (page == 0).then_some(0);
        assert_eq!(ahead_runs(&[(0, 1), (2, 3), (1 + far, 2 + far)], first), vec![(0, 2), (2, 3)]);
        // The most one asking holds.
        assert_eq!(ahead_runs(&[(0, 1), (2, AHEAD_MAX + 1)], |_| Some(0)), vec![(0, 1), (1, 2)]);
        assert_eq!(ahead_runs(&[], of), vec![]);
    }

    /// A page's reservation is the allocation it lies in.
    #[test]
    fn a_page_lies_in_its_reservation() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree};
        // SAFETY: plain allocations, given back below.
        let (a, b) = unsafe {
            (
                VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize,
                VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as usize,
            )
        };
        assert!(a != 0 && b != 0);
        let mut of = reservation_of();
        for (base, page) in [(a, 0), (a, 3), (b, 1), (a, 2), (b, 3)] {
            assert_eq!(of(base / PAGE + page), Some(base));
        }
        // SAFETY: the allocations made above.
        unsafe {
            VirtualFree(a as *mut _, 0, MEM_RELEASE);
            VirtualFree(b as *mut _, 0, MEM_RELEASE);
        }
    }

    #[test]
    fn the_parts_of_a_page_written_since_it_was_taken() {
        let mut j = Journal {
            written: Written::new(),
            parts: std::collections::HashMap::with_hasher(std::hash::BuildHasherDefault::new()),
            ahead: Vec::new(),
            ahead_asked: 0,
            kept: false,
            turn: 0,
        };
        assert_eq!(j.parts_since(7, 0), WHOLE);
        assert_eq!(j.note(7, WHOLE, 3), 0);
        // Parts 0 and 5 at 4, part 5 again at 6: at 2 the whole page is due.
        assert_eq!(j.note(7, 0b10_0001, 4), 3);
        assert_eq!(j.note(7, 0b10_0000, 6), 4);
        assert_eq!(j.parts_since(7, 2), WHOLE);
        assert_eq!(j.parts_since(7, 3), 0b10_0001);
        assert_eq!(j.parts_since(7, 4), 0b10_0000);
        assert_eq!(j.parts_since(7, 5), 0b10_0000);
        assert_eq!(j.parts_since(7, 6), 0);
        // Written whole: all of it, whoever took it before.
        assert_eq!(j.note(7, WHOLE, 8), 6);
        assert_eq!(j.parts_since(7, 7), WHOLE);
        // A page never written before: what was not named was never written.
        assert_eq!(j.note(9, 0b100, 9), 0);
        assert_eq!(j.parts_since(9, 5), 0b100);
    }
}

#[cfg(test)]
mod written_tests {
    use std::collections::BTreeMap;

    use super::{Written, covers};

    fn journal_written() -> Written {
        Written::new()
    }

    /// A number spread over the pages, deterministic: the same sequence every
    /// run, so a failure says where.
    fn spread(seed: &mut u64, n: usize) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed as usize) % n
    }

    /// The pieces of [`Written`] answer as the tree it replaced did, for
    /// every question asked of it: a page's asking, a range's pages, and
    /// whether every page of a range was taken after it was written. (The
    /// piece code itself, whichever way `VICTORY_JOURNAL_TREE` points.)
    #[test]
    fn the_pieces_hold_what_the_tree_held() {
        let mut written = journal_written();
        let mut model: BTreeMap<usize, u64> = BTreeMap::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        for turn in 1..4_000u64 {
            // (Pages over 40 pages' pieces, so the pieces are grown and hit
            // out of order.)
            let page = spread(&mut seed, 20_000);
            assert_eq!(written.pieces_note(page, turn), model.insert(page, turn).unwrap_or(0));
            assert_eq!(written.piece_get(page), turn);
            let first = spread(&mut seed, 20_000);
            // (Short ranges, as a refresh's, and now and then one across
            // several pieces, as a texture's.)
            let long = spread(&mut seed, 8) == 0;
            let last = first + 1 + spread(&mut seed, if long { 1_200 } else { 8 });
            let mut got = Vec::new();
            written.pieces_into(first, last, &mut got);
            let want: Vec<(usize, u64)> = model.range(first..last).map(|(&page, &write)| (page, write)).collect();
            assert_eq!(got, want);
            // What a copy that took these pages at these askings holds.
            let taken: Vec<u64> = (0..last - first).map(|_| spread(&mut seed, 4_000) as u64).collect();
            let ranged = if spread(&mut seed, 3) == 0 { spread(&mut seed, 4_000) as u64 } else { 0 };
            let all_taken = want.iter().all(|&(page, write)| write <= taken[page - first].max(ranged));
            assert_eq!(written.pieces_all_taken(first, last, &taken, ranged), all_taken, "{first}..{last}");
        }
    }

    /// [`covers`] says yes only for a range one asked-ahead range holds, and
    /// yes for every range that one of them does: the walk it replaced, in
    /// order.
    #[test]
    fn the_asked_ahead_ranges_are_looked_up_in_order() {
        let ahead = [(10, 20), (30, 40), (100, 110)];
        let mut seed = 0x1234_5678_9abc_def1u64;
        for _ in 0..10_000 {
            let first = spread(&mut seed, 120);
            let last = first + 1 + spread(&mut seed, 25);
            let want = ahead.iter().any(|&(a, b)| a <= first && last <= b);
            assert_eq!(covers(&ahead, first, last), want, "{first}..{last}");
        }
        assert!(covers(&ahead, 10, 20) && covers(&ahead, 12, 18));
        assert!(!covers(&ahead, 9, 20) && !covers(&ahead, 19, 21));
        // Out of order, and overlapping: it may say no where the walk says
        // yes, never yes where the walk says no.
        let messy = [(50, 60), (10, 20), (30, 55), (12, 18)];
        for first in 0..70 {
            for last in first + 1..70 {
                if covers(&messy, first, last) {
                    assert!(
                        messy.iter().any(|&(a, b)| a <= first && last <= b),
                        "{first}..{last} is not in any of them"
                    );
                }
            }
        }
    }

    /// Not run with the suite: `cargo test --release -p victory-gpu --lib --
    /// --ignored a_look_at_a_page_costs`. What an asking about one page costs,
    /// the tree the journal held against the pieces it holds now, at the size
    /// the journal is by the end of an hour (100,000 pages written: 7,000 a
    /// frame, and nothing prunes it).
    #[test]
    #[ignore]
    fn a_look_at_a_page_costs_less_in_pieces_than_in_a_tree() {
        use std::time::Instant;
        const PAGES: usize = 100_000;
        const LOOKS: usize = 100_000;
        let mut written = journal_written();
        let mut tree: BTreeMap<usize, u64> = BTreeMap::new();
        for page in 0..PAGES {
            written.pieces_note(page, page as u64 + 1);
            tree.insert(page, page as u64 + 1);
        }
        // Pages spread over the whole map, a page a look: as a refresh of
        // 1.6 KB of a copy asks.
        let looks: Vec<usize> = (0..LOOKS).map(|i| (i * 7_919) % PAGES).collect();
        let mut sink = 0u64;
        let mut pages = Vec::new();
        let began = Instant::now();
        for &page in &looks {
            sink += tree.range(page..page + 1).map(|(_, &write)| write).sum::<u64>();
        }
        let tree_ns = began.elapsed().as_nanos() as f64 / LOOKS as f64;
        let began = Instant::now();
        for &page in &looks {
            written.pieces_into(page, page + 1, &mut pages);
            sink += pages.iter().map(|&(_, write)| write).sum::<u64>();
        }
        let pieces_ns = began.elapsed().as_nanos() as f64 / LOOKS as f64;
        println!("a page's asking: {tree_ns:.0} ns in a tree of {PAGES}, {pieces_ns:.0} ns in its piece ({sink})");
        assert!(pieces_ns * 2.0 < tree_ns, "{tree_ns:.0} ns against {pieces_ns:.0} ns");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;

    /// `VICTORY_SUBMIT_REUSE=1`'s forms: the kernel's pages put behind those
    /// a buffer holds (joined only among themselves), [`writes_into`] and
    /// [`asked_into`] answering as [`writes`] and [`asked`], whatever their
    /// buffer held.
    /// An asking begun on the thread kept for it is made when it has been
    /// waited for, and a range it did not hold is asked for afterwards.
    /// (Other tests end the asking that stands at any time: what is looked at
    /// here is what the askings noted, which stays.) Upstream edbf86e8.
    #[test]
    fn an_asking_begun_first_is_made_and_more_is_asked_for() {
        let fresh = || {
            // SAFETY: a fresh write-watched allocation, freed at the end.
            let p = unsafe {
                VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
            } as usize;
            assert_ne!(p, 0);
            p
        };
        let (p, q) = (fresh(), fresh());
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_first(vec![(p, p + 4 * PAGE)]).wait();
        assert!(journal().written.get(p / PAGE + 1) != 0, "the first asking did not note the page written");
        // SAFETY: committed pages of ours.
        unsafe { ((q + 2 * PAGE) as *mut u8).write_volatile(1) };
        assert!(ask_more(&[(p, p + 4 * PAGE), (q, q + 4 * PAGE)]), "a range nobody held was not asked about");
        assert!(journal().written.get(q / PAGE + 2) != 0, "the asking for more did not note the page written");
        ask_once_end();
        // An empty asking is waited for like any other.
        ask_first(Vec::new()).wait();
        ask_once_end();
        // SAFETY: our allocations.
        unsafe {
            VirtualFree(p as *mut _, 0, MEM_RELEASE);
            VirtualFree(q as *mut _, 0, MEM_RELEASE);
        }
    }

    /// The ordering `VICTORY_ASK_FIRST` rests on: a page written after the
    /// asking begun first was made, and before the submission's refreshes,
    /// is not lost: the next asking tells it with a later number (as a write
    /// made while the refreshes run is told today, [`once`]).
    #[test]
    fn a_write_after_an_asking_begun_first_is_told_by_the_next() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) }
            as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        ask_first(vec![(start, end)]).wait();
        let (before, _) = writes(start, end, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe { ((p + 3 * PAGE) as *mut u8).write_volatile(1) };
        ask_once_end();
        let (_, written) = writes(start, end, false).expect("watched");
        let number = written.iter().find(|w| w.0 == p / PAGE + 3).map_or(0, |w| w.1);
        assert!(number > before, "the write after the asking was lost: {number} is not after {before}");
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn answers_into_kept_buffers_are_the_same() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe { VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE) } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        let first = p / PAGE;
        let _ = writes(start, end, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe {
            (p as *mut u8).write(1);
            ((p + 5 * KERNEL_PAGE) as *mut u8).write(1);
            ((p + 2 * PAGE + 8) as *mut u8).write(1);
        }
        {
            let _range = Asking::hold(first, first + 4);
            let mut pages = vec![(first, 0x8000u16)];
            assert!(kernel_written_onto(first, first + 4, &mut pages));
            assert_eq!(pages, [(first, 0x8000), (first, 0b10_0001), (first + 2, 1)]);
            // Nothing written since: nothing added.
            assert!(kernel_written_onto(first, first + 4, &mut pages));
            assert_eq!(pages.len(), 3);
            let mut plain = vec![0u8; 2 * PAGE];
            let at = (plain.as_mut_ptr() as usize).next_multiple_of(PAGE) / PAGE;
            assert!(!kernel_written_onto(at, at + 1, &mut pages));
            assert_eq!(pages.len(), 3);
        }
        // SAFETY: as above.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let mut out = vec![(1, 1); 5];
        let now = writes_into(start, end, false, &mut out).expect("watched");
        assert!(out.contains(&(first + 1, now)), "{out:?}");
        assert!(out.iter().all(|&(page, _)| (first..first + 4).contains(&page)), "{out:?}");
        let (_, collected) = writes(start, end, false).expect("watched");
        assert!(writes_into(start, end, false, &mut out).is_some());
        assert_eq!(out, collected);
        let mut plain = vec![0u8; PAGE];
        let mut out = vec![(1, 1)];
        assert!(writes_into(plain.as_mut_ptr() as usize, plain.as_ptr() as usize + PAGE, false, &mut out).is_none());
        // From the journal alone, inside an asking ahead.
        {
            let mut j = journal_mut();
            j.ahead.push((first, first + 4));
        }
        let asked_now = asked(start, end);
        let mut out = vec![(7, 7); 3];
        let kept = asked_into(start, end, &mut out);
        assert_eq!(asked_now.as_ref().map(|a| a.0), kept);
        assert_eq!(asked_now.map(|a| a.1), Some(out.clone()));
        {
            let mut j = journal_mut();
            if let Some(i) = j.ahead.iter().position(|&r| r == (first, first + 4)) {
                j.ahead.remove(i);
            }
        }
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    #[test]
    fn written_pages_are_reported_to_every_asker() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(
                std::ptr::null(),
                4 * PAGE,
                MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH,
                PAGE_READWRITE,
            )
        } as usize;
        assert_ne!(p, 0);
        let (start, end) = (p, p + 4 * PAGE);
        // The journal may hold pages of another test's memory that was here.
        let (none, before) = writes(start, end, false).expect("watched");
        assert!(before.iter().all(|&(_, w)| w < none), "{before:?}");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE + 8) as *mut u8).write(1) };
        let (now, after) = writes(start, end, false).expect("watched");
        let new = |w: Vec<(usize, u64)>| w.into_iter().filter(|w| w.1 > none).collect::<Vec<_>>();
        assert_eq!(new(after), [(p / PAGE + 1, now)]);
        // Another asker after the kernel's bit was cleared still sees it.
        let (later, again) = writes(p + PAGE, p + 2 * PAGE, false).expect("watched");
        assert!(later > now);
        assert_eq!(new(again), [(p / PAGE + 1, now)]);
        let mut plain = vec![0u8; PAGE];
        assert!(
            writes(
                plain.as_mut_ptr() as usize,
                plain.as_ptr() as usize + PAGE,
                true
            )
            .is_none()
        );
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// A kernel read into a guarded view block fails; opened first, it
    /// lands and the block counts as written.
    #[test]
    fn kernel_reads_into_guarded_blocks_after_opening() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK).Value as usize
        };
        assert_ne!(view, 0);
        assert!(guard(view, view + 2 * BLOCK).is_some()); // now read-only
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        // `ReadFile` inside: the kernel writes the view.
        let read = |file: &mut std::fs::File| {
            file.rewind().unwrap();
            // SAFETY: 13 bytes of our view, nothing else refers to them.
            let into = unsafe { std::slice::from_raw_parts_mut((view + 100) as *mut u8, 13) };
            file.read(into).is_ok_and(|n| n == 13)
        };
        assert!(
            !read(&mut file),
            "the kernel does not fault into our handler"
        );
        writing(view + 100, 13);
        assert!(read(&mut file));
        // SAFETY: the bytes just read.
        let landed = unsafe { std::slice::from_raw_parts((view + 100) as *const u8, 13) };
        assert_eq!(landed, b"from the disk");
        assert_eq!(
            guard(view, view + 2 * BLOCK),
            Some((view / PAGE..view / PAGE + 1).collect())
        );
        // Before the view goes, as the runtime does: the address may be
        // another test's the moment it is free.
        title_memory_unmapping(view, 2 * BLOCK);
        // SAFETY: our view.
        unsafe {
            UnmapViewOfFile(
                windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                },
            )
        };
    }

    /// A placeholder of `blocks` blocks, each its own.
    fn placeholder(blocks: usize) -> usize {
        use windows_sys::Win32::System::Memory::{
            MEM_PRESERVE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder, split.
        unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                blocks * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            for block in 0..blocks - 1 {
                assert_ne!(
                    VirtualFree((p + block * BLOCK) as *mut _, BLOCK, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                    0
                );
            }
            p
        }
    }

    /// Private memory of `protect` in place of the placeholder of one block.
    fn private_at(at: usize, protect: u32) {
        use windows_sys::Win32::System::Memory::{MEM_REPLACE_PLACEHOLDER, VirtualAlloc2};
        // SAFETY: our placeholder.
        let got = unsafe {
            VirtualAlloc2(
                windows_sys::Win32::System::Threading::GetCurrentProcess(),
                at as *const _,
                BLOCK,
                MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
                protect,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(got as usize, at);
    }

    fn protection(at: usize) -> u32 {
        use windows_sys::Win32::System::Memory::{MEMORY_BASIC_INFORMATION, VirtualQuery};
        // SAFETY: plain data the query fills in.
        unsafe {
            let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
            VirtualQuery(at as *const _, &mut info, size_of_val(&info));
            info.Protect
        }
    }

    /// A refresh between the opening of a kernel read's destination and the
    /// read itself leaves it open: the read lands, and is seen.
    #[test]
    fn a_refresh_leaves_open_what_the_kernel_is_writing() {
        use std::io::{Read, Seek, Write};
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of two blocks, mapped read-write.
        let view = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        let pages = |block: usize| at / PAGE + block..at / PAGE + block + 1;
        assert!(writes(at, at + 2 * BLOCK, true).is_some());
        assert!(published(at, at + 2 * BLOCK) || !light());
        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"from the disk").unwrap();
        file.rewind().unwrap();
        let writing = kernel_writing(at + 100, 13);
        // The refresh: the block being written is new to it every time, and
        // stays open; the other is as it was.
        for _ in 0..2 {
            assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
            let (now, found) = writes(at, at + BLOCK, true).expect("a view");
            assert!(found.contains(&(at / PAGE, now)));
            assert!(writable(at) && !writable(at + BLOCK));
            assert!(!published(at, at + BLOCK));
        }
        // SAFETY: 13 bytes of our view, nothing else refers to them.
        let into = unsafe { std::slice::from_raw_parts_mut((at + 100) as *mut u8, 13) };
        assert_eq!(file.read(into).expect("the kernel's write lands"), 13);
        assert_eq!(into, b"from the disk");
        drop(writing);
        // Seen by the next refresh, and guarded again.
        assert_eq!(guard(at, at + 2 * BLOCK), Some(pages(0).collect()));
        assert!(!writable(at));
        assert_eq!(guard(at, at + 2 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    /// A hole the kernel is to write is no known hole meanwhile, nor is one
    /// the runtime has begun to change; after that it is again.
    #[test]
    fn what_is_left_alone_is_no_known_hole() {
        let p = placeholder(3);
        let known = |block: usize| published(p + block * BLOCK, p + (block + 1) * BLOCK);
        let ask = || writes(p, p + 3 * BLOCK, true).expect("as a view");
        ask();
        let holes = known_holes();
        assert!((0..3).all(known) == holes);
        let writing = kernel_writing(p + BLOCK + 5, 100);
        for _ in 0..2 {
            assert!(known(0) == holes && !known(1) && known(2) == holes);
            let (now, written) = ask();
            assert!(written.contains(&(p / PAGE + 1, now)));
            assert!(written.iter().all(|w| w.0 == p / PAGE + 1 || w.1 < now));
        }
        assert!(!guards_at(p / BLOCK + 1).held.contains(p / BLOCK + 1));
        drop(writing);
        ask();
        assert!((0..3).all(known) == holes);
        {
            let _changing = title_memory_remapping();
            title_memory_unmapping(p, BLOCK);
            ask();
            assert!(!known(0) && !guards_at(p / BLOCK).held.contains(p / BLOCK));
        }
        ask();
        assert!((0..3).all(known) == holes);
        title_memory_freed(p, BLOCK);
        assert!(!known(0) && !guards_at(p / BLOCK).held.contains(p / BLOCK));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A refresh during a change of mapping guards nothing the runtime has
    /// begun to unmap: no note of it stays behind.
    #[test]
    fn nothing_is_guarded_between_our_forgetting_it_and_its_unmapping() {
        use windows_sys::Win32::System::Memory::{CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile};
        // SAFETY: a pagefile section of a block, mapped read-write.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, BLOCK)
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        assert!(writes(at, at + BLOCK, true).is_some());
        let changing = title_memory_remapping();
        title_memory_unmapping(at, BLOCK);
        assert!(writes(at, at + BLOCK, true).is_some());
        {
            let g = guards_at(at / BLOCK);
            assert!(!g.protected.contains(at / BLOCK) && !g.clean.contains(at / BLOCK));
        }
        assert!(!published(at, at + BLOCK));
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
        drop(changing);
        assert!(!guards_at(at / BLOCK).left_alone(at / BLOCK));
    }

    /// Memory at an address where blocks were guarded or absent is not
    /// taken for them: code stays code, private memory is not guarded.
    #[test]
    fn other_memory_at_a_guarded_address_keeps_its_protection() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER, MapViewOfFile3, PAGE_EXECUTE_READ,
            PAGE_EXECUTE_READWRITE, UnmapViewOfFile2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        let p = placeholder(3);
        // SAFETY: a section's block in place of the first placeholder.
        let view = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, BLOCK as u32, std::ptr::null());
            assert!(!section.is_null());
            MapViewOfFile3(
                section,
                GetCurrentProcess(),
                p as *const _,
                0,
                BLOCK,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            )
        };
        assert_eq!(view.Value as usize, p);
        // One block guarded, two absent.
        assert_eq!(guard(p, p + 3 * BLOCK).map(|w| w.len()), Some(3));
        // Not told of what comes: the view goes, code is there; and private
        // memory in the holes.
        // SAFETY: our view.
        assert_ne!(unsafe { UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER) }, 0);
        private_at(p, PAGE_EXECUTE_READ);
        private_at(p + BLOCK, PAGE_READWRITE);
        private_at(p + 2 * BLOCK, PAGE_EXECUTE_READWRITE);
        // (The runtime's allocations it tells of, or the holes stay known.)
        title_memory_allocated(p + BLOCK, 2 * BLOCK);
        let as_made = || {
            assert_eq!(protection(p), PAGE_EXECUTE_READ);
            assert_eq!(protection(p + BLOCK), PAGE_READWRITE);
            assert_eq!(protection(p + 2 * BLOCK), PAGE_EXECUTE_READWRITE);
        };
        let holes = [p / PAGE + 1, p / PAGE + 2];
        for _ in 0..2 {
            let written = guard(p, p + 3 * BLOCK).expect("as a view");
            assert!(holes.iter().all(|page| written.contains(page)), "copied every time");
            as_made();
            assert!(holes.iter().all(|&block| {
                let g = guards_at(block);
                !g.held.contains(block) && !g.absent.contains(block)
            }));
        }
        writing(p, BLOCK);
        as_made();
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our allocations.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// Memory the title frees leaves no note of its blocks, whether it names
    /// its length or the allocation.
    #[test]
    fn freed_memory_leaves_no_notes() {
        let p = placeholder(3);
        let noted = |block: usize| {
            let block = p / BLOCK + block;
            let g = guards_at(block);
            g.protected.contains(block) || g.clean.contains(block) || g.absent.contains(block)
        };
        assert!(guard(p, p + 3 * BLOCK).is_some());
        assert!(noted(0) && noted(1) && noted(2));
        // The middle allocation.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(0) && !noted(1) && noted(2));
        title_memory_freed(p, BLOCK);
        assert!(!noted(0) && noted(2));
        // Nothing noted there: nothing to do, and nothing beside it.
        title_memory_freed(p + BLOCK, 0);
        assert!(noted(2));
        title_memory_freed(p + 2 * BLOCK, 0);
        assert!(!noted(2));
        // SAFETY: our placeholders.
        unsafe {
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
        }
    }

    /// A write between another thread's asking about a range and the second
    /// part of a submission's one asking is later than what that thread
    /// copied.
    #[test]
    fn the_rest_of_the_one_asking_has_a_number_of_its_own() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        // One range: `ask_ahead` leaves it.
        let ranges = [(p, p + 4 * PAGE)];
        ask_ahead(&ranges);
        let (copied, _) = writes(p, p + 4 * PAGE, false).expect("watched");
        // SAFETY: committed pages of ours.
        unsafe { ((p + PAGE) as *mut u8).write_volatile(1) };
        ask_rest(&ranges);
        let last = journal().written.get(p / PAGE + 1);
        ask_once_end();
        assert!(last > copied, "{last:?} is not after {copied}");
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The runtime maps a view and then tells us; a copy's refresh on another
    /// thread can guard it in between. Told, it is the title's to write: a
    /// block left read-only and forgotten would be an access violation in
    /// title code.
    #[test]
    fn a_block_guarded_before_we_were_told_of_its_view_can_be_written() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile, UnmapViewOfFile,
        };
        // SAFETY: a pagefile section of two blocks, mapped read-write; the
        // view holds it.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * BLOCK);
            CloseHandle(section);
            view
        };
        let at = view.Value as usize;
        assert_ne!(at, 0);
        // The refresh, then the runtime's word.
        assert!(guard(at, at + 2 * BLOCK).is_some());
        assert!(!writable(at) && !writable(at + BLOCK));
        title_memory_remapped(at, 2 * BLOCK);
        assert!(writable(at) && writable(at + BLOCK));
        // SAFETY: inside the view; a fault would end the process.
        unsafe { ((at + 8) as *mut u8).write_volatile(1) };
        // Looked at again as new, and guarded again.
        assert_eq!(
            guard(at, at + 2 * BLOCK),
            Some((at / PAGE..at / PAGE + 2).collect())
        );
        assert!(!writable(at));
        title_memory_unmapping(at, 2 * BLOCK);
        // SAFETY: our view.
        unsafe { UnmapViewOfFile(view) };
    }

    #[test]
    fn writes_in_partly_committed_view_blocks_are_reported() {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
            SEC_RESERVE, UnmapViewOfFile,
        };

        const SIZE: usize = 3 * BLOCK;
        struct View(MEMORY_MAPPED_VIEW_ADDRESS);
        impl Drop for View {
            fn drop(&mut self) {
                title_memory_unmapping(self.0.Value as usize, SIZE);
                // SAFETY: our view is still mapped.
                unsafe { UnmapViewOfFile(self.0) };
            }
        }
        // SAFETY: a new reserved pagefile section. The view holds its own
        // reference after we close the handle, including on assertion failure.
        let view = unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE | SEC_RESERVE,
                0,
                SIZE as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE);
            CloseHandle(section);
            assert!(!view.Value.is_null());
            View(view)
        };
        let start = view.0.Value as usize;
        let commit = |at: usize, len| {
            // SAFETY: these pages belong to our reserved view.
            let committed = unsafe { VirtualAlloc(at as _, len, MEM_COMMIT, PAGE_READWRITE) };
            assert_eq!(committed as usize, at);
        };
        let early = start + BLOCK + 3 * KERNEL_PAGE;
        let late = start + 2 * BLOCK + 3 * KERNEL_PAGE;
        commit(start, BLOCK);
        commit(early, KERNEL_PAGE);
        let refresh = || guard(start, start + SIZE).unwrap();
        assert_eq!(refresh(), [start / PAGE, early / PAGE, late / PAGE]);
        // The last block is still entirely reserved.
        assert!(!refresh().contains(&(late / PAGE)));

        commit(late, KERNEL_PAGE); // Ordinary commit, without a runtime mapping notification.
        for at in [early, late] {
            assert!(writable(at));
            // SAFETY: each address is inside its committed read-write page.
            unsafe { (at as *mut u8).write_volatile(1) };
        }
        assert_eq!(refresh(), [early / PAGE, late / PAGE]);
    }

    /// A range of view memory whose first block is not mapped is a view
    /// all the same: its blocks are reported once, then the ones written
    /// or mapped since.
    #[test]
    fn a_range_that_begins_in_an_unmapped_block_is_guarded() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of three; the middle block is mapped first.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (3 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        // Nothing mapped at all: a view with every block absent.
        assert!(is_view(p, p + 3 * BLOCK));
        let middle = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        // The range begins in the placeholder, its middle block is a view.
        assert!(is_view(p, p + 3 * BLOCK));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()), "nothing written since");
        // SAFETY: inside the mapped middle block.
        unsafe { ((p + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        let first = map(0);
        title_memory_remapped(p, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(0).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        // Memory of ours that is no view stays none.
        let mut local = [0u8; 16];
        let at = local.as_mut_ptr() as usize;
        assert!(!is_view(at, at + local.len()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), middle, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// Blocks of a placeholder between views are reported once, then not
    /// again (they cannot be guarded) until the runtime maps them.
    #[test]
    fn unmapped_blocks_are_reported_once_until_mapped() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, MEM_PRESERVE_PLACEHOLDER, MEM_REPLACE_PLACEHOLDER,
            MEM_RESERVE_PLACEHOLDER, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile2,
            VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        // SAFETY: a fresh placeholder of three blocks and a pagefile
        // section of two; block 0 shows the section's first block, as the
        // runtime maps physical pages.
        let (p, section) = unsafe {
            let p = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                3 * BLOCK,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(p, 0);
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (2 * BLOCK) as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            (p, section)
        };
        let map = |block: usize| {
            // SAFETY: splits the placeholder at the block and maps the
            // section's block there.
            let view = unsafe {
                VirtualFree(
                    (p + block * BLOCK) as *mut _,
                    BLOCK,
                    MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER,
                );
                MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (p + block * BLOCK) as *const _,
                    (block * BLOCK) as u64,
                    BLOCK,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                )
            };
            assert_eq!(view.Value as usize, p + block * BLOCK);
            view
        };
        let first = map(0);
        let pages = |block: usize| (p + block * BLOCK) / PAGE..(p + (block + 1) * BLOCK) / PAGE;
        let all: Vec<usize> = (0..3).flat_map(pages).collect();
        assert_eq!(guard(p, p + 3 * BLOCK), Some(all));
        assert_eq!(
            guard(p, p + 3 * BLOCK),
            Some(Vec::new()),
            "nothing written since"
        );
        let second = map(1);
        title_memory_remapped(p + BLOCK, BLOCK);
        assert_eq!(guard(p, p + 3 * BLOCK), Some(pages(1).collect()));
        assert_eq!(guard(p, p + 3 * BLOCK), Some(Vec::new()));
        title_memory_unmapping(p, 3 * BLOCK);
        // SAFETY: our views and placeholder.
        unsafe {
            UnmapViewOfFile2(GetCurrentProcess(), first, MEM_PRESERVE_PLACEHOLDER);
            UnmapViewOfFile2(GetCurrentProcess(), second, MEM_PRESERVE_PLACEHOLDER);
            for block in 0..3 {
                VirtualFree((p + block * BLOCK) as *mut _, 0, MEM_RELEASE);
            }
            windows_sys::Win32::Foundation::CloseHandle(section);
        }
    }

    /// A pagefile section mapped twice: two views of the same physical
    /// pages, the second left for the test; the section handle, the two
    /// addresses.
    fn two_views(bytes: usize) -> (usize, usize, usize) {
        use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MapViewOfFile,
        };
        // SAFETY: a fresh pagefile section, mapped twice; the views keep
        // the section alive and the handle is closed by the caller.
        unsafe {
            let section = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                bytes as u32,
                std::ptr::null(),
            );
            assert!(!section.is_null());
            let one = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            let two = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, bytes).Value as usize;
            assert_ne!(one, 0);
            assert_ne!(two, 0);
            crate::inplace::title_memory_view(one, bytes, section as usize, 0);
            crate::inplace::title_memory_view(two, bytes, section as usize, 0);
            (section as usize, one, two)
        }
    }

    /// The section of [`two_views`] is closed and its views unmapped; the
    /// guard is told they are gone first.
    fn drop_views(section: usize, views: &[usize], bytes: usize) {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::Memory::{MEMORY_MAPPED_VIEW_ADDRESS, UnmapViewOfFile};
        for &view in views {
            title_memory_remapped(view, bytes);
            // SAFETY: a view of the section mapped by `two_views`.
            unsafe {
                UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS {
                    Value: view as *mut _,
                })
            };
        }
        // SAFETY: the section's last reference.
        unsafe { CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// The title wrote the pages of a guarded texture through another view
    /// of them: the fault at that view is the guard's to see, and the
    /// guarded view's next check reports the pages written.
    #[test]
    fn a_write_through_another_view_is_reported_at_the_guarded_one() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        // The first check takes it in (and every view of its pages).
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        // Writing through the other view faults into the handler, which
        // opens that view and the guarded one: the next check sees it.
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((other + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// A view of guarded pages is mapped anew: it is writable, so the
    /// guarded view checks its pages again (and guards the new view).
    #[test]
    fn a_view_mapped_beside_a_guarded_one_makes_it_check_again() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        title_memory_remapped(other, SIZE);
        crate::inplace::title_memory_view(other, SIZE, section, 0);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        drop_views(section, &[guarded, other], SIZE);
    }

    use super::test_books::{IN_BOOKS, books};

    /// A view the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`): a
    /// placeholder to the host. It is guarded in the books, on its own and
    /// as another view of a guarded page, so that both it and that view come
    /// clean; a write told of at it, or through the other view, is reported
    /// at both; and made a view of the host's, it and the other view count
    /// as written, and it is guarded as any view from then on.
    #[test]
    fn a_view_in_the_books_alone_is_guarded_there() {
        use windows_sys::Win32::System::Memory::{
            CreateFileMappingW, FILE_MAP_WRITE, MEM_REPLACE_PLACEHOLDER, MEM_RESERVE_PLACEHOLDER, MEMORY_MAPPED_VIEW_ADDRESS,
            MapViewOfFile, MapViewOfFile3, PAGE_NOACCESS, UnmapViewOfFile, VirtualAlloc2,
        };
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const SIZE: usize = 2 * BLOCK;
        books();
        // SAFETY: a fresh placeholder of two blocks, and a pagefile section
        // of two with one view of the host's.
        let (soft, section, real) = unsafe {
            let soft = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                SIZE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            assert_ne!(soft, 0);
            let section = CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, SIZE as u32, std::ptr::null());
            assert!(!section.is_null());
            let real = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, SIZE).Value as usize;
            assert_ne!(real, 0);
            (soft, section, real)
        };
        // As the runtime tells of them: the one in the books first known as
        // such, then told of as mapped.
        IN_BOOKS.lock().unwrap().push((soft, SIZE, 0));
        title_memory_remapped(soft, SIZE);
        crate::inplace::title_memory_view(soft, SIZE, section as usize, 0);
        title_memory_remapped(real, SIZE);
        crate::inplace::title_memory_view(real, SIZE, section as usize, 0);
        let blocks = |at: usize| vec![at / BLOCK, at / BLOCK + 1];
        let block = |at: usize, k: usize| vec![at / BLOCK + k];
        let none = Some(Vec::new());
        // Guarded in the books: told once, then clean, with the host never
        // asked to protect the placeholder (which it refuses).
        assert_eq!(guard(soft, soft + SIZE), Some(blocks(soft)));
        assert_eq!(guard(soft, soft + SIZE), none);
        assert!(
            Locked::range(soft / BLOCK, soft / BLOCK + 2).collect(|g| &g.absent, soft / BLOCK, soft / BLOCK + 2).is_empty(),
            "there, as far as the title goes"
        );
        // The view of the host's comes clean beside it.
        assert_eq!(guard(real, real + SIZE), Some(blocks(real)));
        assert_eq!(guard(real, real + SIZE), none);
        assert_eq!(guard(soft, soft + SIZE), none);
        assert!(!writable(real));
        // A write through the view of the host's: reported at both.
        // SAFETY: the view, read-write once the handler has opened it.
        unsafe { ((real + BLOCK + 8) as *mut u8).write_volatile(1) };
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 1)));
        assert_eq!(guard(real, real + SIZE), Some(block(real, 1)));
        assert_eq!(guard(soft, soft + SIZE), none);
        assert_eq!(guard(real, real + SIZE), none);
        // A write the runtime tells of at the view in its books (bytes
        // DirectStorage put into the pages): reported at both.
        writing(soft, BLOCK);
        assert_eq!(guard(real, real + SIZE), Some(block(real, 0)));
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 0)));
        assert_eq!(guard(real, real + SIZE), none);
        assert_eq!(guard(soft, soft + SIZE), none);
        // The title's CPU touched it: the runtime maps it, read-write, and
        // tells. Both views count as written, whatever was written.
        // SAFETY: the placeholder takes a view of the section.
        let view = unsafe {
            MapViewOfFile3(section, GetCurrentProcess(), soft as *const _, 0, SIZE, MEM_REPLACE_PLACEHOLDER, PAGE_READWRITE, std::ptr::null_mut(), 0)
        };
        assert_eq!(view.Value as usize, soft);
        IN_BOOKS.lock().unwrap().retain(|view| view.0 != soft);
        title_memory_made_real(soft, SIZE);
        assert!(writable(soft));
        assert_eq!(guard(real, real + SIZE), Some(blocks(real)));
        assert_eq!(guard(soft, soft + SIZE), Some(blocks(soft)));
        assert_eq!(guard(real, real + SIZE), none);
        // A view as any other now: read-only by our hand, and a write
        // through it faults and is reported at both.
        assert!(!writable(soft));
        // SAFETY: the view, read-write once the handler has opened it.
        unsafe { ((soft + 8) as *mut u8).write_volatile(2) };
        assert_eq!(guard(real, real + SIZE), Some(block(real, 0)));
        assert_eq!(guard(soft, soft + SIZE), Some(block(soft, 0)));
        // SAFETY: the bytes went into the section's page.
        assert_eq!(unsafe { ((real + 8) as *const u8).read_volatile() }, 2);
        for at in [soft, real] {
            title_memory_remapped(at, SIZE);
            // SAFETY: our views.
            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut _ }) };
        }
        // SAFETY: the section's last reference.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(section) };
    }

    /// A write of the runtime's own, told at one view of the pages
    /// (`writing`): the other views' next checks report the pages written.
    #[test]
    fn a_write_told_at_one_view_is_reported_at_the_others() {
        const SIZE: usize = 2 * BLOCK;
        let (section, guarded, other) = two_views(SIZE);
        let pages = |block: usize| (guarded + block * BLOCK) / PAGE;
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()), "nothing written yet");
        writing(other + BLOCK, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(1)]));
        assert_eq!(guard(guarded, guarded + SIZE), Some(Vec::new()));
        // Half a page and the next: both blocks, not just the first's.
        writing(other + BLOCK / 2, BLOCK);
        assert_eq!(guard(guarded, guarded + SIZE), Some(vec![pages(0), pages(1)]));
        drop_views(section, &[guarded, other], SIZE);
    }

    /// Both views of the pages are checked, each for a copy of its own
    /// (the title shows one physical page at several addresses, and each
    /// address has its host copy): a write through either is reported at
    /// both, whichever is checked first. Guarding the pages for the first
    /// view's check must not note the second view clean, or its copy would
    /// keep the bytes from before the write.
    #[test]
    fn a_write_is_reported_at_every_checked_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages = |view: usize, block: usize| (view + block * BLOCK) / PAGE;
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0), pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0), pages(two, 1)]), "the second view's first check");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written yet");
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written yet");
        // SAFETY: the second view, read-write once the handler has opened it.
        unsafe { ((two + BLOCK + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        // SAFETY: the first view, as above.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]), "written through this view, checked second");
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert_eq!(guard(two, two + SIZE), Some(Vec::new()));
        drop_views(section, &[one, two], SIZE);
    }

    /// Two views of the same pages, each across the border of two shards'
    /// regions, the same page of the two in different shards
    /// (`VICTORY_GUARD_SHARDS` of 3 or more; with fewer, as any two views):
    /// guarded, written through either view, by faults under the lock and by
    /// faults that take none, and by a write of ours across the border, each
    /// write is told at both views and nothing else is.
    #[test]
    fn views_in_other_shards_are_guarded_together() {
        for unlocked in [false, true] {
            UNLOCKED_IN_TEST.set(unlocked);
            views_in_other_shards();
        }
        UNLOCKED_IN_TEST.set(false);
    }

    fn views_in_other_shards() {
        use windows_sys::Win32::System::Memory::CreateFileMappingW;
        const SIZE: usize = 2 * BLOCK;
        // SAFETY: a fresh pagefile section; its views keep it alive.
        let section = unsafe {
            CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, SIZE as u32, std::ptr::null())
        } as usize;
        assert_ne!(section, 0);
        let [one, two] = super::test_apart::views_apart::<2>(section, SIZE);
        let block = |view: usize, k: usize| view / BLOCK + k;
        let pages = |view: usize, k: usize| (view + k * BLOCK) / PAGE;
        if shard_count() >= 3 {
            assert_ne!(shard_of(block(one, 0)), shard_of(block(one, 1)), "a range across two shards");
            assert_ne!(shard_of(block(one, 0)), shard_of(block(two, 0)), "a page's views in two shards");
            assert_ne!(shard_of(block(one, 1)), shard_of(block(two, 1)), "a page's views in two shards");
            assert!(shard_of(block(two, 1)) != shard_of(block(one, 0)) && shard_of(block(two, 1)) != shard_of(block(one, 1)));
        }
        let both = |view: usize| Some(vec![pages(view, 0), pages(view, 1)]);
        let clean = || {
            assert_eq!(guard(one, one + SIZE), Some(Vec::new()), "nothing written since");
            assert_eq!(guard(two, two + SIZE), Some(Vec::new()), "nothing written since");
            assert!([one, one + BLOCK, two, two + BLOCK].iter().all(|&at| !writable(at)), "every view read-only");
        };
        // A different byte at each write: a store of what is there already
        // may be left out (`crate::titlewrite`).
        let mut byte = 0u8;
        let mut write = |at: usize| {
            byte += 1;
            // SAFETY: a view, read-write once the handler has opened it.
            unsafe { (at as *mut u8).write_volatile(byte) };
        };
        // Taken, and known by the bits.
        for view in [one, two, one, two] {
            assert!(writes(view, view + SIZE, true).is_some());
        }
        assert!(published(one, one + SIZE) && published(two, two + SIZE));
        clean();
        // Through the second view's second block (the other view of its
        // page in another shard).
        write(two + BLOCK + 8);
        assert!(!published(one, one + SIZE) && !published(two, two + SIZE));
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 1)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 1)]), "written through this view, checked second");
        clean();
        // Through the second view's first block (the same so).
        write(two + 8);
        assert_eq!(guard(one, one + SIZE), Some(vec![pages(one, 0)]));
        assert_eq!(guard(two, two + SIZE), Some(vec![pages(two, 0)]));
        clean();
        // Through the first view, both blocks.
        write(one + 8);
        write(one + BLOCK + 8);
        assert_eq!(guard(two, two + SIZE), both(two));
        assert_eq!(guard(one, one + SIZE), both(one), "written through this view, checked second");
        clean();
        // A write of ours across the border of the first view's shards.
        writing(one + BLOCK - 8, 16);
        assert_eq!(guard(two, two + SIZE), both(two));
        assert_eq!(guard(one, one + SIZE), both(one));
        clean();
        // As `drop_views`, but the addresses stay reserved: a view another
        // test maps there would share counters (`put_count`) with blocks of
        // the views `views_apart` puts at the same distance from a border.
        for view in [one, two] {
            title_memory_remapped(view, SIZE);
            // SAFETY: a view of ours, in a placeholder of ours.
            unsafe {
                windows_sys::Win32::System::Memory::UnmapViewOfFile2(
                    windows_sys::Win32::System::Threading::GetCurrentProcess(),
                    windows_sys::Win32::System::Memory::MEMORY_MAPPED_VIEW_ADDRESS { Value: view as *mut _ },
                    windows_sys::Win32::System::Memory::MEM_PRESERVE_PLACEHOLDER,
                )
            };
        }
        // SAFETY: the section's last reference.
        unsafe { windows_sys::Win32::Foundation::CloseHandle(section as *mut std::ffi::c_void) };
    }

    /// A write opens the view it goes through and no other: the others stay
    /// read-only, are told as written, and take writes of their own.
    #[test]
    fn a_write_opens_the_view_it_goes_through() {
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(writable(two) && !writable(one));
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert!(writable(two) && writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        // Written at the view that was left as it was, after the other.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "not clean, though never opened");
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // Of a page that was told at one view, a kernel write to the other
        // finds it open.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert!(!writable(one));
        writing(one, 8);
        assert!(writable(one));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block the title has just written is not made read-only, and is told
    /// as written at each asking, at every view of it, until it has rested.
    #[test]
    fn a_block_just_written_rests() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        let rests = |rests: bool| REST_IN_TEST.set(std::time::Duration::from_secs(if rests { 3600 } else { 0 }));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        rests(true);
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()), "nothing written: as it was");
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
            assert!(writable(two), "no fault for the next write");
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK) && !published(one, one + BLOCK));
            unsafe { ((two + 8) as *mut u8).write(1) };
        }
        rests(false);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A block written again soon after it rested ([`hot`]) rests longer: no
    /// fault for its writes meanwhile, told as written at each asking, at
    /// every view, and guarded again when that is over.
    #[test]
    fn a_block_written_again_and_again_rests_longer() {
        const KEEP: std::time::Duration = std::time::Duration::from_millis(300);
        let (section, one, two) = two_views(BLOCK);
        let page = |view: usize| view / PAGE;
        HOT_IN_TEST.set(KEEP);
        for view in [one, two, one, two] {
            assert!(writes(view, view + BLOCK, true).is_some());
        }
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // (Not opened lately as far as the guards know: another test's
        // memory may have been at the address.)
        guards_at(two / BLOCK).opened.remove(&(two / BLOCK));
        // SAFETY (all): a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        // The first time: guarded again at the next asking (no rest here).
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert!(!writable(two));
        // Written again: it rests.
        unsafe { ((two + 8) as *mut u8).write(2) };
        for _ in 0..3 {
            assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
            assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]), "the other view is not clean while it rests");
            assert!(writable(two) && !writable(one), "no fault for the next write");
            unsafe { ((two + 8) as *mut u8).write(3) };
        }
        std::thread::sleep(KEEP + std::time::Duration::from_millis(50));
        HOT_IN_TEST.set(std::time::Duration::ZERO);
        assert_eq!(guard(two, two + BLOCK), Some(vec![page(two)]));
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What is put in beside a guard is told at every view, once, and the
    /// block stays read-only; until it has had its share.
    #[test]
    fn what_the_title_puts_in_beside_a_guard_is_told() {
        let (section, one, two) = two_views(BLOCK);
        crate::title_memory_section(section, BLOCK as u64, true);
        let page = |view: usize| view / PAGE;
        for view in [one, two] {
            assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
        }
        assert!(writes(one, one + BLOCK, true).is_some() && writes(two, two + BLOCK, true).is_some());
        put_count(one / BLOCK).store(0, std::sync::atomic::Ordering::Relaxed);
        let put = |byte: u8| loop {
            // SAFETY: a byte of the section's only page.
            let done = put_beside(one / BLOCK, 1, |delta| unsafe { ((one + 100).wrapping_add(delta) as *mut u8).write(byte) });
            // (Other tests hold changes of mapping.)
            if done != Beside::Cannot {
                return done;
            }
        };
        for round in 1..4 {
            assert_eq!(put(round), Beside::Done);
            // SAFETY: the view the title reads it by.
            assert_eq!(unsafe { ((two + 100) as *const u8).read_volatile() }, round);
            assert!(!writable(one) && !writable(two) && !published(one, one + BLOCK) && !published(two, two + BLOCK));
            for view in [two, one] {
                assert_eq!(guard(view, view + BLOCK), Some(vec![page(view)]));
                assert_eq!(guard(view, view + BLOCK), Some(Vec::new()));
            }
        }
        for _ in 0..crate::titlewrite::MOST {
            assert_eq!(put(9), Beside::Done);
        }
        assert_eq!(put(9), Beside::Full);
        // A refresh between gives it its share again.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(put(9), Beside::Done);
        // Opened by a fault, it is told by that.
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        // SAFETY: a view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(put_beside(one / BLOCK, 1, |_| panic!("it is not guarded")), Beside::Cannot);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page(one)]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
        crate::title_memory_section_gone(section);
    }

    /// Stores that fault, and copies, as the title makes them: what is there
    /// after, the block's guard and what the next asking says.
    #[test]
    fn stores_and_copies_of_the_title_leave_the_guard() {
        use std::sync::atomic::{AtomicU32, Ordering};
        unsafe extern "system-unwind" fn real(to: *mut u8, from: *const u8, n: usize) -> *mut u8 {
            // SAFETY: by the caller.
            unsafe { std::ptr::copy(from, to, n) };
            to
        }
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        crate::title_memory_section(section, SIZE as u64, true);
        let pages = |view: usize| vec![view / PAGE, view / PAGE + 1];
        assert_eq!(guard(one, one + SIZE), Some(pages(one)));
        assert_eq!(guard(two, two + SIZE), Some(pages(two)));
        let copy = crate::titlewrite::import("memcpy", real as *const () as usize);
        crate::titlewrite::ON_IN_TEST.set(true);
        let copy = if copy == real as *const () as usize {
            crate::titlewrite::copy_for_test(real as *const () as usize)
        } else {
            copy
        };
        // SAFETY: of that signature.
        let copy: unsafe extern "system-unwind" fn(*mut u8, *const u8, usize) -> *mut u8 = unsafe { std::mem::transmute(copy) };
        // No change of mapping meanwhile but the other tests' moments of it:
        // a store that meets one opens the block, as before.
        let mut kept = 0;
        let quiet = || {
            while title_memory_reading_now().is_none() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        };
        for round in 1..200u32 {
            quiet();
            // SAFETY (all): words of the view.
            unsafe { ((one + 64) as *mut u32).write_volatile(round) };
            let was = unsafe { AtomicU32::from_ptr((two + 64) as *mut u32) }.fetch_sub(1, Ordering::SeqCst);
            assert_eq!((was, unsafe { ((one + 64) as *const u32).read_volatile() }), (round, round - 1));
            let bytes = vec![round as u8; 3000 + round as usize];
            // Over the end of the first block.
            assert_eq!(unsafe { copy((one + BLOCK - 1000) as *mut u8, bytes.as_ptr(), bytes.len()) } as usize, one + BLOCK - 1000);
            let there = unsafe { std::slice::from_raw_parts((two + BLOCK - 1000) as *const u8, bytes.len()) };
            assert!(there == bytes && unsafe { ((two + BLOCK + 2000 + round as usize) as *const u8).read_volatile() } != round as u8);
            kept += usize::from(!writable(one) && !writable(two));
            for view in [one, two] {
                assert_eq!(guard(view, view + SIZE), Some(pages(view)), "round {round}");
                assert_eq!(guard(view, view + SIZE), Some(Vec::new()), "round {round}");
            }
        }
        assert!(kept > 10, "the guard stayed {kept} times: {:?}", crate::titlewrite::DONE);
        // What is there already is not written: nothing to tell.
        for k in 0..10 {
            // SAFETY (all): as above.
            unsafe { ((one + 64) as *mut u32).write_volatile(198) };
            let same = unsafe { std::slice::from_raw_parts((one + BLOCK - 900) as *const u8, 1500) }.to_vec();
            unsafe { copy((one + BLOCK - 900) as *mut u8, same.as_ptr(), same.len()) };
            assert!(!writable(one) && !writable(two), "{k}");
        }
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        // Many stores to a block: it is opened.
        quiet();
        for k in 0..20 {
            unsafe { ((one + 128 + k * 4) as *mut u32).write_volatile(7) };
        }
        assert!(writable(one));
        crate::titlewrite::ON_IN_TEST.set(false);
        drop_views(section, &[one, two], SIZE);
        crate::title_memory_section_gone(section);
    }

    /// Of a page taken before, what is taken again is the kernel's pages
    /// written since; where they are not known, all of it.
    #[test]
    fn what_is_taken_again_is_what_was_written() {
        // SAFETY: a fresh write-watched allocation, freed at the end.
        let p = unsafe {
            VirtualAlloc(std::ptr::null(), 4 * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert_ne!(p, 0);
        let write = |at: usize| {
            // SAFETY: committed pages of ours.
            unsafe { ((p + at) as *mut u8).write_volatile(1) }
        };
        let tracked = track(p, 4 * PAGE, false).expect("watched");
        // (Other tests' memory was here.)
        (0..4).for_each(|page| write(page * PAGE + 5));
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p, p + 4 * PAGE)], "never taken");
        assert!(tracked.take(p, p + 4 * PAGE).is_empty());
        write(PAGE + 5000);
        write(PAGE + 8192);
        write(PAGE + 65535);
        write(2 * PAGE);
        assert_eq!(
            tracked.take(p, p + 4 * PAGE),
            [(p + PAGE + 4096, p + PAGE + 3 * 4096), (p + 2 * PAGE - 4096, p + 2 * PAGE + 4096)]
        );
        write(2 * PAGE + 70);
        // Two askings' writes are in what is taken after both.
        assert!(writes(p, p + 4 * PAGE, false).is_some());
        write(2 * PAGE + 9000);
        assert_eq!(tracked.take(p, p + 4 * PAGE), [(p + 2 * PAGE, p + 2 * PAGE + 4096), (p + 2 * PAGE + 8192, p + 2 * PAGE + 12288)]);
        // SAFETY: our allocation.
        unsafe { VirtualFree(p as *mut _, 0, MEM_RELEASE) };
    }

    /// The frames pages were last landed in.
    #[test]
    fn landed_pages_are_known_by_their_frame() {
        static LANDED: Landed = Landed([const { std::sync::atomic::AtomicPtr::new(std::ptr::null_mut()) }; Landed::PIECES]);
        let landed = &LANDED;
        for page in [0, 5, Landed::PAGES - 1, Landed::PAGES, 7 * Landed::PAGES + 3] {
            assert!(!landed.since(page, 0, 100));
            landed.note(page, 100);
            assert!(landed.since(page, 100, 100) && landed.since(page, 0, 100) && landed.since(page, 90, 110));
            assert!(!landed.since(page, 101, 110));
            landed.note(page, 0x1_0000_0005);
            assert!(landed.since(page, 0x1_0000_0000, 0x1_0000_0007) && !landed.since(page, 0x1_0000_0006, 0x1_0000_0007));
            assert!(!landed.since(page + 1, 0, 0x1_0000_0007));
        }
        landed.note(usize::MAX / 4096, 1);
        assert!(!landed.since(usize::MAX / 4096, 0, 1));
    }

    /// The set of blocks against another of the same.
    #[test]
    fn blocks_are_a_set() {
        let (mut set, mut other) = (Blocks::new(), BTreeSet::new());
        let mut seed = 1u64;
        let mut next = |n: usize| {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        for round in 0..40_000 {
            // About the ends of pieces and words.
            let block = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
            if next(3) == 0 {
                assert_eq!(set.remove(block), other.remove(&block));
            } else {
                assert_eq!(set.insert(block), other.insert(block));
            }
            assert_eq!(set.contains(block), other.contains(&block));
            if round % 64 == 0 {
                let a = [0, 63, Blocks::IN_PIECE, 3 * Blocks::IN_PIECE - 70][next(4)] + next(140);
                let b = a + [next(10), next(300), 2 * Blocks::IN_PIECE + next(100)][next(3)];
                assert!(set.range(a..b).eq(other.range(a..b).copied()), "{a}..{b}");
                assert!(set.range(a..).eq(other.range(a..).copied()) && set.range(..).eq(other.iter().copied()));
                assert!(set.range(a..=b).eq(other.range(a..=b).copied()));
                assert_eq!(set.count(a, b), other.range(a..b).count(), "count {a}..{b}");
                assert_eq!(set.count(b, a), 0);
                assert_eq!(set.len(), other.len());
            }
        }
        assert_eq!(set.range(5..usize::MAX).next(), other.range(5..).next().copied());
    }

    /// What is known of a block by its bit is so at every view of its page:
    /// the write through one takes the bits of all.
    #[test]
    fn bits_go_at_every_view() {
        const SIZE: usize = 2 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let ask = |at: usize| writes(at, at + SIZE, true).expect("a view");
        for at in [one, two, one, two] {
            ask(at);
        }
        assert!(published(one, one + SIZE) && published(two, two + SIZE));
        let (before, _) = ask(two);
        // SAFETY: the first view, opened by the handler.
        unsafe { ((one + BLOCK + 8) as *mut u8).write(1) };
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK), "the other block is as it was");
        assert!(!published(one + BLOCK, one + SIZE) && !published(two + BLOCK, two + SIZE));
        let told = |at: usize| ask(at).1.iter().find(|w| w.0 == (at + BLOCK) / PAGE).map_or(0, |w| w.1);
        assert!(told(two) > before && told(one) > before);
        drop_views(section, &[one, two], SIZE);
    }

    /// With [`guard_once`], a submission guards its view ranges once: its later
    /// askings are answered from the journal, a write made meanwhile is told
    /// after the submission's asking ends, and one made before it is told by it.
    #[test]
    fn a_submission_guards_its_view_ranges_once() {
        const SIZE: usize = 2 * BLOCK;
        GUARD_ONCE_IN_TEST.set(true);
        let (section, one, _two) = two_views(SIZE);
        let ask = || writes(one, one + SIZE, true).expect("a view");
        let number = |pages: &[(usize, u64)], at: usize| pages.iter().find(|w| w.0 == at / PAGE).map_or(0, |w| w.1);
        ask();
        let (before, _) = ask();
        // SAFETY: our view, opened by the handler.
        unsafe { (one as *mut u8).write(1) };
        ask_once(&[(one, one + SIZE)]);
        assert!(asked(one, one + SIZE).is_some(), "the journal answers for the submission");
        let (_, pages) = ask();
        assert!(number(&pages, one) > before, "written before the submission: told by its asking");
        let second = number(&pages, one + BLOCK);
        // SAFETY: as above.
        unsafe { ((one + BLOCK + 8) as *mut u8).write(1) };
        let (_, during) = ask();
        assert_eq!(number(&during, one + BLOCK), second, "written while it is prepared: not told to it");
        ask_once_end();
        let (_, after) = ask();
        assert!(number(&after, one + BLOCK) > second, "told after it");
        GUARD_ONCE_IN_TEST.set(false);
        drop_views(section, &[one, _two], SIZE);
    }

    /// While the kernel writes through one view, the same page at another
    /// is told as written at every asking, and the first is not guarded.
    #[test]
    fn what_the_kernel_writes_through_is_not_guarded_for_another_view() {
        let (section, one, two) = two_views(BLOCK);
        let page = one / PAGE;
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        let writing = kernel_writing(two, 100);
        for _ in 0..3 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![page]), "the kernel may be writing it");
            assert!(writable(two));
        }
        assert!(!written_since_taken(one, 8), "by whom is not known");
        drop(writing);
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        assert!(!writable(two));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        // SAFETY: opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![page]));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What shaders wrote, put in past the guards and told at one view, is
    /// told at the others, whose copies have not got it; and so is what we
    /// wrote while a submission's one asking stands.
    #[test]
    fn what_is_put_in_beside_the_guards_is_told_at_every_view() {
        let (section, one, two) = two_views(BLOCK);
        writes(two, two + BLOCK, true).expect("a view");
        let (before, _) = writes(two, two + BLOCK, true).expect("a view");
        assert!(published(two, two + BLOCK));
        landed_beside(&[one / 4096 + 3], &[(one + 3 * 4096, 16)]);
        let (_, told) = writes(two, two + BLOCK, true).expect("a view");
        assert!(told.iter().any(|w| w.0 == two / PAGE && w.1 > before), "{told:?} after {before}");
        assert!(landed_lately(two + 3 * 4096, 16, 1) && !landed_lately(two + 4 * 4096, 16, 1));
        drop_views(section, &[one, two], BLOCK);
    }

    /// A view is cut in two by the runtime: until that is done, its pages
    /// count as written wherever else they are shown.
    #[test]
    fn a_view_being_split_leaves_its_pages_unguarded_elsewhere() {
        const SIZE: usize = 3 * BLOCK;
        let (section, one, two) = two_views(SIZE);
        let pages: Vec<usize> = (0..3).map(|k| one / PAGE + k).collect();
        assert_eq!(guard(one, one + SIZE), Some(pages.clone()));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        let changing = title_memory_remapping();
        title_memory_splitting(two, SIZE);
        title_memory_unmapping(two, SIZE);
        for _ in 0..2 {
            assert_eq!(guard(one, one + SIZE), Some(pages.clone()), "written through the part that stays");
        }
        // The first and last page stay mapped.
        for k in [0, 2] {
            title_memory_remapped(two + k * BLOCK, BLOCK);
            crate::inplace::title_memory_view(two + k * BLOCK, BLOCK, section, (k * BLOCK) as u64);
        }
        drop(changing);
        assert_eq!(guard(one, one + SIZE), Some(pages));
        assert_eq!(guard(one, one + SIZE), Some(Vec::new()));
        assert!(!writable(two) && writable(two + BLOCK) && !writable(two + 2 * BLOCK));
        drop_views(section, &[one, two], SIZE);
    }

    /// A page shown in more than `MANY_VIEWS` views is guarded at each by
    /// itself: the others stay writable, and nothing looks through them all.
    #[test]
    fn a_page_of_many_views_is_guarded_one_view_at_a_time() {
        let (section, one, two) = two_views(BLOCK);
        let filler = one + (1 << 45);
        for n in 0..MANY_VIEWS {
            crate::inplace::title_memory_view(filler + n * BLOCK, BLOCK, section, 0);
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        assert!(writable(two), "another view of it is left alone");
        // SAFETY: the guarded view, opened by the handler.
        unsafe { ((one + 8) as *mut u8).write(1) };
        assert_eq!(guard(one, one + BLOCK), Some(vec![one / PAGE]));
        title_memory_remapped(filler, MANY_VIEWS * BLOCK);
        drop_views(section, &[one, two], BLOCK);
    }

    /// A write or mapping that runs past the end of the address space (a
    /// title's `fread` with a huge count) covers up to the end; the sum used
    /// to overflow. Up there no test has guarded blocks.
    #[test]
    fn ranges_past_the_address_space_end_do_not_overflow() {
        let top = usize::MAX - 16;
        writing(top, PAGE);
        title_memory_remapped(top, usize::MAX);
    }

    /// The tests above whose writes fault, with faults that take no lock
    /// (`VICTORY_FAULT_UNLOCKED`): every asking says what it said. (Not
    /// `what_the_kernel_writes_through_is_not_guarded_for_another_view` nor
    /// `a_range_that_begins_in_an_unmapped_block_is_guarded`: run this late,
    /// while the tests of many askers change mappings, their first asking
    /// meets another test's change at an address used again now and then:
    /// 4 and 1 of 100 runs failed so, and with every fault under the lock
    /// 2 and 0.)
    #[test]
    fn faults_that_take_no_lock_tell_the_same() {
        UNLOCKED_IN_TEST.set(true);
        a_write_through_another_view_is_reported_at_the_guarded_one();
        a_write_is_reported_at_every_checked_view();
        a_write_opens_the_view_it_goes_through();
        a_block_just_written_rests();
        what_the_title_puts_in_beside_a_guard_is_told();
        stores_and_copies_of_the_title_leave_the_guard();
        bits_go_at_every_view();
        a_page_of_many_views_is_guarded_one_view_at_a_time();
        UNLOCKED_IN_TEST.set(false);
    }

    /// A fault that takes no lock opens the view it came through, and tells
    /// the page's other views as written: by their bits at once, and at
    /// every asking until the next holder of the guards' lock has settled
    /// it, which leaves no bit of it behind. Neither view is guarded again
    /// before that.
    #[test]
    fn a_fault_that_takes_no_lock_is_settled_by_the_next_holder() {
        let (section, one, two) = two_views(BLOCK);
        let block = |view: usize| view / BLOCK;
        for view in [one, two, one, two] {
            assert!(writes(view, view + BLOCK, true).is_some());
        }
        assert!(published(one, one + BLOCK) && published(two, two + BLOCK));
        UNLOCKED_IN_TEST.set(true);
        // SAFETY: a view, opened by the handler.
        unsafe { ((two + 8) as *mut u8).write(1) };
        UNLOCKED_IN_TEST.set(false);
        assert!(writable(two) && !writable(one));
        assert!(!published(one, one + BLOCK) && !published(two, two + BLOCK));
        {
            // Settled by whoever took the lock first: this, or another
            // test's thread.
            let g = Locked::blocks(&[block(one), block(two)]);
            assert!(!unsettled(block(one), block(one) + 1) && !unsettled(block(two), block(two) + 1));
            let (g1, g2) = (g.of(block(one)), g.of(block(two)));
            assert!(!g2.protected.contains(block(two)) && !g2.clean.contains(block(two)) && !g1.clean.contains(block(one)));
            assert!(g1.protected.contains(block(one)) && !PROTECTED.any(block(two), block(two) + 1));
        }
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// What the holders of the lock do with a block a fault is opening
    /// without it, before that is settled: it is told as written and left as
    /// it is, and another view of its page is not counted read-only for it,
    /// nor noted clean or published. Settled, all is as after a fault.
    #[test]
    fn an_unsettled_block_is_told_and_left_alone() {
        let (section, one, two) = two_views(BLOCK);
        let block = |view: usize| view / BLOCK;
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        // As the fault does it, up to where it changes the protection.
        assert!(!OPENING.swap_on(block(two)));
        for view in [one, two] {
            BESIDE.set(block(view));
            PUBLISHED.clear(block(view));
        }
        TOLD.set(block(one));
        for _ in 0..2 {
            assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
            assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
            assert!(writes(one, one + BLOCK, true).is_some() && !published(one, one + BLOCK));
            assert!(writes(two, two + BLOCK, true).is_some() && !published(two, two + BLOCK));
            assert!(!writable(two) && !writable(one), "nothing changed");
        }
        assert!(!protect_alias(&mut guards_at(block(two)), block(two)), "being opened: no guard for another view");
        // The rest of the fault: the view is writable, and the next holder of
        // the lock settles it.
        let mut old = 0;
        // SAFETY: a block we made read-only.
        unsafe { windows_sys::Win32::System::Memory::VirtualProtect(two as *const _, BLOCK, PAGE_READWRITE, &mut old) };
        to_settle(
            block(two),
            Settle::Opened(Opened { block: block(two), at: std::time::Instant::now(), others: vec![block(one)], hot: None }),
        );
        assert_eq!(guard(one, one + BLOCK), Some(vec![block(one)]));
        assert!(!unsettled(block(one), block(one) + 1) && !unsettled(block(two), block(two) + 1));
        assert_eq!(guard(two, two + BLOCK), Some(vec![block(two)]));
        assert!(!writable(two) && !writable(one));
        assert_eq!(guard(one, one + BLOCK), Some(Vec::new()));
        assert_eq!(guard(two, two + BLOCK), Some(Vec::new()));
        drop_views(section, &[one, two], BLOCK);
    }

    /// Threads write the same guarded blocks at once, through both views of
    /// their pages, most with faults that take no lock: one opens a block, the
    /// others go on behind it, and the asking at each view after the writes
    /// tells them.
    #[test]
    fn faults_at_once_on_one_block_all_go_on() {
        const THREADS: usize = 8;
        const ROUNDS: usize = 100;
        let (section, one, two) = two_views(2 * BLOCK);
        let barrier = std::sync::Barrier::new(THREADS + 1);
        let mut missed = None;
        std::thread::scope(|s| {
            for t in 0..THREADS {
                let barrier = &barrier;
                s.spawn(move || {
                    UNLOCKED_IN_TEST.set(t % 4 != 3);
                    for round in 0..ROUNDS {
                        barrier.wait();
                        let view = if (round + t) % 3 == 0 { two } else { one };
                        // SAFETY: a word of a view, this thread's own.
                        unsafe { ((view + round % 2 * BLOCK + t * 8) as *mut u64).write_volatile(round as u64) };
                        barrier.wait();
                    }
                });
            }
            let mut last = [[0u64; 2]; 2];
            for round in 0..ROUNDS {
                barrier.wait();
                barrier.wait();
                let k = round % 2;
                for (v, view) in [one, two].into_iter().enumerate() {
                    let (now, written) = writes(view, view + 2 * BLOCK, true).expect("a view");
                    let number = written.iter().find(|w| w.0 == view / PAGE + k).map_or(0, |w| w.1);
                    // (Not asserted here: the writers would wait at the
                    // barrier for good.)
                    if number <= last[v][k] && missed.is_none() {
                        missed = Some(format!("round {round}, view {v}: {number} is not after {}", last[v][k]));
                    }
                    last[v] = [now; 2];
                }
            }
        });
        assert_eq!(missed, None);
        drop_views(section, &[one, two], 2 * BLOCK);
    }
}

#[cfg(test)]
mod mapping_tests {
    use super::{title_memory_reading, title_memory_remapping};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    /// A change of mapping waits for a read in place that is under way, and
    /// a read in place waits for a change of mapping.
    #[test]
    fn reads_in_place_and_remappings_wait_for_each_other() {
        // A reader holds; the change does not begin until it lets go.
        let changed = Arc::new(AtomicBool::new(false));
        let reading = title_memory_reading();
        let (began, wait) = mpsc::channel();
        let change = {
            let changed = changed.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _changing = title_memory_remapping();
                changed.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!changed.load(Ordering::SeqCst), "the mapping changed under a read in place");
        drop(reading);
        change.join().unwrap();
        assert!(changed.load(Ordering::SeqCst));
        // A change holds; the read does not begin until it is done.
        let read = Arc::new(AtomicBool::new(false));
        let changing = title_memory_remapping();
        let (began, wait) = mpsc::channel();
        let reader = {
            let read = read.clone();
            std::thread::spawn(move || {
                began.send(()).unwrap();
                let _reading = title_memory_reading();
                read.store(true, Ordering::SeqCst);
            })
        };
        wait.recv().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        assert!(!read.load(Ordering::SeqCst), "a read in place began during a change of mapping");
        drop(changing);
        reader.join().unwrap();
        assert!(read.load(Ordering::SeqCst));
    }
}

#[cfg(test)]
mod many_askers_tests {
    use super::{PAGE, writes};
    use windows_sys::Win32::System::Memory::*;

    /// Threads that write pages and ask about overlapping ranges at the same
    /// time: whoever wrote a page before asking is told of that write (by
    /// its own asking or by one that took the kernel's answer before it).
    #[test]
    fn no_write_is_lost_between_askers() {
        const MEM_WRITE_WATCH: u32 = 0x20_0000;
        const PAGES: usize = 48;
        const THREADS: usize = 8;
        // SAFETY: a reservation of our own, freed at the end.
        let at = unsafe {
            VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE | MEM_COMMIT | MEM_WRITE_WATCH, PAGE_READWRITE)
        } as usize;
        assert!(at != 0 && at.is_multiple_of(PAGE));
        std::thread::scope(|s| {
            for t in 0..THREADS {
                s.spawn(move || {
                    let mut last = [0u64; PAGES];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..4000 {
                        let page = next(PAGES);
                        let from = page - next(page.min(12) + 1);
                        let to = page + 1 + next((PAGES - page).min(12));
                        // SAFETY: committed memory of ours; what the racing
                        // writers leave in it does not matter.
                        unsafe { ((at + page * PAGE + t * 8) as *mut u64).write_volatile(1) };
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, false).expect("write-watched");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(number > last[page], "page {page}: {number} is not after {}", last[page]);
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        // SAFETY: the reservation made above.
        unsafe { VirtualFree(at as *mut _, 0, MEM_RELEASE) };
    }

    /// The same of view memory, which is guarded: what its bits answer
    /// misses no write either, however often blocks are opened and guarded
    /// again between.
    #[test]
    fn no_write_to_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(0, 0, 0, false);
    }

    /// The same with blocks that rest after a write ([`super::rest`]).
    #[test]
    fn no_write_to_resting_views_is_lost_between_askers() {
        writes_to_views_are_not_lost::<1>(50, 0, 0, false);
        writes_to_views_are_not_lost::<3>(50, 0, 0, false);
    }

    /// The same of pages shown at three addresses, each of which has copies
    /// of its own: a write through any of them, or put past the guards, is
    /// told at all. A fourth view comes and goes meanwhile, and is written
    /// too. (The first assertion fails within a few rounds if a guard holds
    /// for one address only, `VICTORY_VIEW_GUARD=0`.)
    #[test]
    fn no_write_through_another_view_is_lost_between_askers() {
        writes_to_views_are_not_lost::<3>(0, 0, 0, false);
    }

    /// The same with write faults that take no lock (`VICTORY_FAULT_UNLOCKED`):
    /// on every thread, and on half of them while the others take it, of one
    /// view and of three, resting and not.
    #[test]
    fn no_write_is_lost_when_faults_take_no_lock() {
        const ALL: u32 = u32::MAX;
        const HALF: u32 = 0x5555_5555;
        writes_to_views_are_not_lost::<1>(0, ALL, 0, false);
        writes_to_views_are_not_lost::<3>(0, ALL, 0, false);
        writes_to_views_are_not_lost::<3>(0, HALF, 0, false);
        writes_to_views_are_not_lost::<1>(50, HALF, 0, false);
        writes_to_views_are_not_lost::<3>(50, ALL, 0, false);
    }

    /// The same with the port guard (`VICTORY_PORT_GUARD`, port of sixmoon
    /// c9aaf15): refreshes make blocks read-only with the guards' lock let go,
    /// beside write faults that take no lock and faults that take it, our own
    /// writes, and a view that comes and goes (changes of mapping); on every
    /// thread, and on half of them (the switch may change at a present in an
    /// A/B run). Within two minutes: a wait for a claim that never ends fails
    /// it.
    #[test]
    fn no_write_is_lost_when_refreshes_guard_outside_the_lock() {
        const ALL: u32 = u32::MAX;
        const HALF: u32 = 0x5555_5555;
        let count = |what: usize| super::PORT_GUARD_COUNTS[what].load(std::sync::atomic::Ordering::Relaxed);
        let before = [super::PG_BLOCKS, super::PG_ALIASES].map(count);
        within(120, || {
            writes_to_views_are_not_lost::<1>(0, 0, ALL, false);
            writes_to_views_are_not_lost::<3>(0, 0, ALL, false);
            writes_to_views_are_not_lost::<3>(0, ALL, ALL, false);
            writes_to_views_are_not_lost::<3>(0, HALF, HALF, false);
            writes_to_views_are_not_lost::<1>(50, ALL, HALF, false);
            writes_to_views_are_not_lost::<3>(50, HALF, ALL, false);
        });
        let after = [super::PG_BLOCKS, super::PG_ALIASES].map(count);
        assert!(after[0] > before[0], "no block was made read-only outside the lock");
        assert!(after[1] > before[1], "no other view was made read-only outside the lock");
        assert!(no_claim_left(), "a claim was left");
    }

    /// `f` on a thread of its own, which must be done within `secs`: else
    /// two threads wait for each other (a claim and a lock), and the test
    /// fails rather than hangs.
    fn within(secs: u64, f: impl FnOnce() + Send + 'static) {
        let (done, finished) = std::sync::mpsc::channel();
        let worker = std::thread::spawn(move || {
            f();
            let _ = done.send(());
        });
        match finished.recv_timeout(std::time::Duration::from_secs(secs)) {
            Ok(()) => worker.join().expect("the work"),
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                // It panicked: its panic is the test's.
                if let Err(e) = worker.join() {
                    std::panic::resume_unwind(e);
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("not done within {secs} s: a deadlock"),
        }
    }

    /// Whether no block is claimed ([`super::BUSY`]), within two seconds:
    /// the other tests of the crate run beside these, and a fault or refresh
    /// of theirs claims blocks for a moment; a claim left for good is still
    /// seen.
    fn no_claim_left() -> bool {
        let until = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while super::BUSY.any(0, 1 << 31) {
            if std::time::Instant::now() > until {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        true
    }

    /// Views of one section of `blocks` blocks, `n` of them, guarded once:
    /// the first view.
    fn views(blocks: usize, n: usize) -> usize {
        // SAFETY: views of a section of our own, which stay.
        unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (blocks * PAGE) as u32,
                std::ptr::null(),
            );
            crate::title_memory_section(section as usize, (blocks * PAGE) as u64, true);
            let mut first = 0;
            for _ in 0..n {
                let view = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, blocks * PAGE).Value as usize;
                assert!(view != 0 && view.is_multiple_of(PAGE));
                super::title_memory_remapped(view, blocks * PAGE);
                crate::title_memory_view(view, blocks * PAGE, section as usize, 0);
                if first == 0 {
                    first = view;
                }
            }
            first
        }
    }

    /// The asking number `written` gives `block`, 0 if none.
    fn number_of(written: &[(usize, u64)], block: usize) -> u64 {
        written.iter().find(|w| w.0 == block).map_or(0, |w| w.1)
    }

    /// A block whose claim another holds (a refresh changing it outside the
    /// lock, or a fault opening it) is neither made read-only nor noted clean
    /// by a refresh, with the port guard or without: it is told as written,
    /// and guarded at the first asking after its claim is let go. (sixmoon
    /// c9aaf15.)
    #[test]
    fn a_claimed_block_is_told_as_written_and_left_alone() {
        for port in [true, false] {
            super::PORT_GUARD_IN_TEST.set(port);
            let at = views(2, 2);
            let end = at + 2 * PAGE;
            let block = at / PAGE;
            let (first, _) = writes(at, end, true).expect("a view");
            assert!(!super::writable(at) && !super::writable(at + PAGE), "guarded");
            // SAFETY: the view; the write faults and opens the block.
            unsafe { (at as *mut u64).write_volatile(7) };
            assert!(super::writable(at));
            assert!(super::claim(block));
            let (_, written) = writes(at, end, true).expect("a view");
            assert!(number_of(&written, block) > first, "port {port}: the claimed block is told as written");
            assert!(super::writable(at), "port {port}: and left as it is");
            assert!(!super::guards_at(block).protected.contains(block), "port {port}: not noted guarded");
            assert!(!super::published(at, at + PAGE));
            super::BUSY.clear(block);
            let (third, written) = writes(at, end, true).expect("a view");
            assert!(number_of(&written, block) > first);
            assert!(!super::writable(at), "port {port}: guarded once the claim is let go");
            let (_, written) = writes(at, end, true).expect("a view");
            assert!(number_of(&written, block) <= third, "port {port}: clean now");
            assert!(super::published(at, end));
            assert!(!super::BUSY.any(block, block + 2));
            super::title_memory_unmapping(at, 2 * PAGE);
        }
        super::PORT_GUARD_IN_TEST.set(false);
    }

    /// What changes a guarded block's protection or forgets its notes waits
    /// for the block's claim, not for the guards' lock alone: our own write
    /// ([`super::writing`]), the kernel's ([`super::kernel_writing`]), the
    /// runtime's change of mapping ([`super::title_memory_remapped`],
    /// [`super::title_memory_unmapping`]), and a title's write that faults,
    /// the locked way and not. Each is done only after the claim is let go,
    /// and leaves the block writable. (sixmoon c9aaf15, and the kernel's.)
    #[test]
    fn openers_and_remaps_wait_for_a_claim() {
        use std::sync::atomic::{AtomicBool, Ordering};
        type Opener = fn(usize);
        let openers: [(&str, Opener); 6] = [
            ("writing", |at| super::writing(at, 8)),
            ("kernel writing", |at| drop(super::kernel_writing(at, 8))),
            ("remapped", |at| super::title_memory_remapped(at, PAGE)),
            ("unmapping", |at| {
                super::title_memory_unmapping(at, PAGE);
                // (Mapped again at once, as the runtime does in a change: a
                // new view is read-write.)
                super::title_memory_remapped(at, PAGE);
                let mut old = 0;
                // SAFETY: the view.
                unsafe { VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) };
            }),
            // SAFETY (both): the view; the write faults.
            ("fault", |at| unsafe { (at as *mut u64).write_volatile(1) }),
            ("fault without the lock", |at| {
                super::UNLOCKED_IN_TEST.set(true);
                unsafe { (at as *mut u64).write_volatile(2) };
                super::UNLOCKED_IN_TEST.set(false);
            }),
        ];
        for (what, opener) in openers {
            let at = views(2, 2);
            let block = at / PAGE;
            writes(at, at + 2 * PAGE, true).expect("a view");
            assert!(!super::writable(at), "{what}: guarded");
            assert!(super::claim(block));
            let released = AtomicBool::new(false);
            std::thread::scope(|s| {
                let released = &released;
                let opening = s.spawn(move || {
                    opener(at);
                    released.load(Ordering::SeqCst)
                });
                std::thread::sleep(std::time::Duration::from_millis(30));
                released.store(true, Ordering::SeqCst);
                super::BUSY.clear(block);
                assert!(opening.join().expect("the opener"), "{what}: done before the claim was let go");
            });
            assert!(super::writable(at), "{what}: open");
            assert!(!super::guards_at(block).protected.contains(block), "{what}: not noted guarded");
            super::title_memory_unmapping(at, 2 * PAGE);
        }
    }

    /// The ordering the port guard rests on, at its two moments
    /// ([`super::Planned::make`]): a write between the notes and the
    /// protection (the block still writable) is told by that asking, which
    /// the caller copies after; a write after the protection, while the
    /// refresh still holds its claim, faults, waits for the claim (no
    /// deadlock: the refresh lets it go without the lock), opens the block,
    /// and is told at the next asking. A write after the asking is never
    /// lost; and the block is guarded again by the asking after that.
    #[test]
    fn a_write_after_the_asking_is_never_lost() {
        use std::sync::atomic::{AtomicBool, Ordering};
        within(60, || {
            super::PORT_GUARD_IN_TEST.set(true);
            for views_of_page in [1, 2] {
                let at = views(2, views_of_page);
                let (end, block) = (at + 2 * PAGE, at / PAGE);
                let (asked, _) = writes(at, end, true).expect("a view");
                // SAFETY: the view; the write faults and opens the block.
                unsafe { (at as *mut u64).write_volatile(1) };
                let writer: std::rc::Rc<std::cell::RefCell<Option<std::thread::JoinHandle<()>>>> = Default::default();
                let done = std::sync::Arc::new(AtomicBool::new(false));
                let (w, d) = (writer.clone(), done.clone());
                let stages = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
                let seen = stages.clone();
                super::MAKE_HOOK.with(|h| {
                    *h.borrow_mut() = Some(Box::new(move |stage: super::MakeStage| {
                        seen.borrow_mut().push(stage);
                        match stage {
                            super::MakeStage::Before => {
                                // The notes are made, the lock let go, the
                                // block not read-only yet: no fault (this
                                // thread holds the claim, and must not
                                // fault into a wait for it).
                                assert!(super::writable(at), "protected before the notes' lock was let go");
                                assert!(super::BUSY.any(block, block + 1), "not claimed");
                                assert!(super::unsettled(block, block + 1), "relied on while claimed");
                                // SAFETY: the view, writable.
                                unsafe { (at as *mut u64).write_volatile(11) };
                                // Another guard of the block meanwhile (as a
                                // copy of another range would ask): its clean
                                // note, made ahead, is not believed.
                                assert_eq!(
                                    super::guard(at, at + PAGE),
                                    Some(vec![block]),
                                    "a block noted clean ahead of its protection was believed"
                                );
                                assert!(super::writable(at), "left as it is by the other guard");
                            }
                            super::MakeStage::After => {
                                assert!(!super::writable(at), "not made read-only");
                                // Another thread's write: it faults, and
                                // waits for the claim this one holds.
                                let flag = d.clone();
                                *w.borrow_mut() = Some(std::thread::spawn(move || {
                                    // SAFETY: the view; the write faults.
                                    unsafe { (at as *mut u64).write_volatile(22) };
                                    flag.store(true, Ordering::SeqCst);
                                }));
                                std::thread::sleep(std::time::Duration::from_millis(30));
                                assert!(!d.load(Ordering::SeqCst), "a write went past a block claimed and read-only");
                            }
                        }
                    }));
                });
                let (now, written) = writes(at, end, true).expect("a view");
                super::MAKE_HOOK.with(|h| *h.borrow_mut() = None);
                assert_eq!(*stages.borrow(), [super::MakeStage::Before, super::MakeStage::After], "{views_of_page} views");
                assert!(number_of(&written, block) > asked, "the write in the gap was not told");
                // The waiting write is done once the claim is let go.
                writer.borrow_mut().take().expect("the writer").join().expect("the writer");
                assert!(done.load(Ordering::SeqCst));
                // SAFETY: the view.
                assert_eq!(unsafe { (at as *const u64).read_volatile() }, 22);
                assert!(super::writable(at), "opened by the write");
                // A write after the asking is told by the next.
                let (next, written) = writes(at, end, true).expect("a view");
                assert!(number_of(&written, block) > now, "the write after the asking was lost");
                assert!(!super::writable(at), "guarded again");
                unsafe { (at as *mut u64).write_volatile(33) };
                let (_, written) = writes(at, end, true).expect("a view");
                assert!(number_of(&written, block) > next, "a write after the second asking was lost");
                assert!(!super::BUSY.any(block, block + 2), "a claim was left");
                super::title_memory_unmapping(at, 2 * PAGE);
            }
            super::PORT_GUARD_IN_TEST.set(false);
        });
    }

    /// A guard that goes the old way (the switch off on its thread, or
    /// changed at a present) does not count on another view a refresh has
    /// claimed: noted guarded ahead of its protection, it may still be
    /// writable, and the block would be noted clean (and known by its bits)
    /// while a write through that view is not seen. (Found by
    /// `no_write_is_lost_when_refreshes_guard_outside_the_lock`, threads half
    /// with the switch: 1 run in 150 lost a write.)
    #[test]
    fn an_old_guard_does_not_count_on_a_claimed_view() {
        super::PORT_GUARD_IN_TEST.set(false);
        let at = views(1, 2);
        let block = at / PAGE;
        let other = super::elsewhere(at, PAGE)[0].1[0];
        let view = other / PAGE;
        writes(at, at + PAGE, true).expect("a view");
        assert!(!super::writable(other), "the other view guarded with it");
        // SAFETY: the other view; the write faults and opens it.
        unsafe { (other as *mut u64).write_volatile(1) };
        assert!(super::writable(other));
        // A refresh's notes ahead of its protection, as `Planned` makes them.
        assert!(super::claim(view));
        super::PROTECTED.set(view);
        super::guards_at(view).protected.insert(view);
        let (_, written) = writes(at, at + PAGE, true).expect("a view");
        assert!(number_of(&written, block) > 0, "told as written");
        assert!(
            !super::published(at, at + PAGE),
            "counted on a view that is still writable: busy {} protected {} clean {} opening {} told {} aliased {} one {} written {:?}",
            super::BUSY.any(view, view + 1),
            super::guards_at(view).protected.contains(view),
            super::guards_at(block).clean.contains(block),
            super::OPENING.any(view, view + 1),
            super::TOLD.any(view, view + 1),
            super::guards_at(block).aliased.contains(block),
            super::open_one_view(),
            written
        );
        assert!(!super::guards_at(block).clean.contains(block), "noted clean");
        super::guards_at(view).protected.remove(view);
        super::PROTECTED.clear(view);
        super::BUSY.clear(view);
        super::title_memory_unmapping(at, PAGE);
        super::title_memory_unmapping(other, PAGE);
    }

    /// The hole `VICTORY_GUARD_OUTSIDE` has and the port guard closes: our
    /// own write that opens a block between a refresh's notes and its
    /// protection waits for the protection, then opens the block, which
    /// stays writable (a protection landing after the opener would leave it
    /// read-only and noted nowhere: the kernel's read into it would fail,
    /// the title's write would crash).
    #[test]
    fn an_opener_between_the_notes_and_the_protection_leaves_the_block_writable() {
        use std::sync::atomic::{AtomicBool, Ordering};
        within(60, || {
            super::PORT_GUARD_IN_TEST.set(true);
            for (what, kernel) in [("writing", false), ("kernel writing", true)] {
                let at = views(2, 1);
                let (end, block) = (at + 2 * PAGE, at / PAGE);
                writes(at, end, true).expect("a view");
                // SAFETY: the view; the write faults and opens the block.
                unsafe { (at as *mut u64).write_volatile(1) };
                let opener: std::rc::Rc<std::cell::RefCell<Option<std::thread::JoinHandle<bool>>>> = Default::default();
                let done = std::sync::Arc::new(AtomicBool::new(false));
                let (o, d) = (opener.clone(), done.clone());
                super::MAKE_HOOK.with(|h| {
                    *h.borrow_mut() = Some(Box::new(move |stage: super::MakeStage| {
                        if stage != super::MakeStage::Before {
                            return;
                        }
                        let flag = d.clone();
                        *o.borrow_mut() = Some(std::thread::spawn(move || {
                            let open = if kernel {
                                let _kernel = super::kernel_writing(at, 8);
                                super::writable(at)
                            } else {
                                super::writing(at, 8);
                                super::writable(at)
                            };
                            flag.store(true, Ordering::SeqCst);
                            open
                        }));
                        std::thread::sleep(std::time::Duration::from_millis(30));
                        assert!(!d.load(Ordering::SeqCst), "{what}: did not wait for the claim");
                    }));
                });
                writes(at, end, true).expect("a view");
                super::MAKE_HOOK.with(|h| *h.borrow_mut() = None);
                let open = opener.borrow_mut().take().expect("the opener").join().expect("the opener");
                assert!(open, "{what}: read-only right after it opened the block");
                assert!(super::writable(at), "{what}: the refresh's protection landed after the opener");
                assert!(!super::guards_at(block).protected.contains(block), "{what}: noted guarded");
                assert!(!super::BUSY.any(block, block + 2), "{what}: a claim was left");
                super::title_memory_unmapping(at, 2 * PAGE);
            }
            super::PORT_GUARD_IN_TEST.set(false);
        });
    }

    /// The bits and holes tests below with the port guard: holes in a range
    /// found outside the guards' lock, noted by the lock's next holder
    /// ([`super::apply_fixes`]). (sixmoon c9aaf15.)
    #[test]
    fn bits_and_holes_when_refreshes_guard_outside_the_lock() {
        super::PORT_GUARD_IN_TEST.set(true);
        let fixes = super::PORT_GUARD_COUNTS[super::PG_FIXES].load(std::sync::atomic::Ordering::Relaxed);
        bits_go_with_the_guard();
        holes_are_known_until_the_runtime_tells();
        assert!(
            super::PORT_GUARD_COUNTS[super::PG_FIXES].load(std::sync::atomic::Ordering::Relaxed) > fixes,
            "no hole was put right"
        );
        super::PORT_GUARD_IN_TEST.set(false);
        assert!(no_claim_left(), "a claim was left");
    }

    /// The same with each view across the border of two shards' regions,
    /// and the same page of two views in different shards
    /// (`VICTORY_GUARD_SHARDS`): the ranges asked about lie in one shard or
    /// two, and a write through one view is told at views in other shards.
    ///
    /// Not run with the others (`--ignored`; alone, 80 of 80 runs passed with
    /// 1 and 64 shards): beside them it fails now and then as
    /// `no_write_through_another_view_is_lost_between_askers` does (1 of 150
    /// runs of the suite before the shards), with one shard as with many,
    /// and the load it adds makes other tests of the suite fail that way
    /// more often (7 of 120 runs with it, 1 of 120 without).
    #[test]
    #[ignore]
    fn no_write_through_views_in_other_shards_is_lost_between_askers() {
        writes_to_views_are_not_lost::<3>(0, 0, 0, true);
        writes_to_views_are_not_lost::<3>(0, 0x5555_5555, 0, true);
        writes_to_views_are_not_lost::<3>(50, u32::MAX, 0, true);
    }

    /// `unlocked`: a bit for each writing thread whose faults take no lock;
    /// the one that maps a view and writes it has the top bit. `port`: the
    /// same for the threads whose refreshes guard outside the lock
    /// ([`super::port_guard`]). `apart`: the
    /// views as [`super::test_apart::views_apart`] puts them.
    fn writes_to_views_are_not_lost<const VIEWS: usize>(rest: u64, unlocked: u32, port: u32, apart: bool) {
        let rest = std::time::Duration::from_micros(rest);
        const PAGES: usize = 12;
        const THREADS: usize = 8;
        // SAFETY: views of a section of our own.
        let (section, all): (usize, [usize; VIEWS]) = unsafe {
            let section = CreateFileMappingW(
                -1isize as _,
                std::ptr::null(),
                PAGE_READWRITE,
                0,
                (PAGES * PAGE) as u32,
                std::ptr::null(),
            );
            crate::title_memory_section(section as usize, (PAGES * PAGE) as u64, true);
            let all = if apart {
                super::test_apart::views_apart::<VIEWS>(section as usize, PAGES * PAGE)
            } else {
                std::array::from_fn(|_| {
                    let at = MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, PAGES * PAGE).Value as usize;
                    assert!(at != 0 && at.is_multiple_of(PAGE));
                    super::title_memory_remapped(at, PAGES * PAGE);
                    crate::title_memory_view(at, PAGES * PAGE, section as usize, 0);
                    at
                })
            };
            (section as usize, all)
        };
        let by_bits = std::sync::atomic::AtomicUsize::new(0);
        let past = std::sync::atomic::AtomicUsize::new(0);
        let title_beside = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            if VIEWS > 1 {
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::UNLOCKED_IN_TEST.set(unlocked >> 31 != 0);
                    super::PORT_GUARD_IN_TEST.set(port >> 31 != 0);
                    let mut last = [0u64; VIEWS];
                    for round in 0..300usize {
                        let (page, asked) = (round * 5 % PAGES, round % VIEWS);
                        // SAFETY (all): a view of one page of the section,
                        // this thread's alone.
                        let one = unsafe {
                            MapViewOfFile(section as _, FILE_MAP_WRITE, 0, (page * PAGE) as u32, PAGE).Value as usize
                        };
                        assert_ne!(one, 0);
                        super::title_memory_remapped(one, PAGE);
                        crate::title_memory_view(one, PAGE, section, (page * PAGE) as u64);
                        unsafe { ((one + THREADS * 8) as *mut u64).write_volatile(round as u64) };
                        let (now, written) =
                            writes(all[asked] + page * PAGE, all[asked] + (page + 1) * PAGE, true).expect("a view");
                        let number = written.first().map_or(0, |w| w.1);
                        assert!(number > last[asked], "page {page}, through a new view: {number} is not after {}", last[asked]);
                        last[asked] = now.max(last[asked]);
                        {
                            let _changing = super::title_memory_remapping();
                            super::title_memory_unmapping(one, PAGE);
                            unsafe { UnmapViewOfFile(MEMORY_MAPPED_VIEW_ADDRESS { Value: one as *mut _ }) };
                        }
                        last = [last[asked]; VIEWS];
                    }
                });
            }
            for t in 0..THREADS {
                let (by_bits, past, title_beside) = (&by_bits, &past, &title_beside);
                s.spawn(move || {
                    super::REST_IN_TEST.set(rest);
                    super::UNLOCKED_IN_TEST.set(unlocked >> t & 1 != 0);
                    super::PORT_GUARD_IN_TEST.set(port >> t & 1 != 0);
                    let mut last = [[0u64; PAGES]; VIEWS];
                    let mut seed = t as u64 * 7919 + 1;
                    let mut next = |n: usize| {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        (seed >> 33) as usize % n
                    };
                    for _ in 0..500 {
                        let page = next(PAGES);
                        let from = page - next(page.min(3) + 1);
                        let to = page + 1 + next((PAGES - page).min(3));
                        // Written through one view, asked about at another.
                        let (through, asked) = (all[next(VIEWS)], next(VIEWS));
                        #[allow(unused_assignments)]
                        let mut how = 0;
                        let (at, last) = (all[asked], &mut last[asked]);
                        if next(4) != 0 {
                            // As in the test above, or after a word of ours,
                            // or past the guard.
                            let word = through + page * PAGE + t * 8;
                            // SAFETY (both): as above.
                            // (Waited for: other tests hold changes of mapping.)
                            // (Some as a copy of the title's, or a store of it, does.)
                            if next(3) == 0
                                && super::put_beside(word / PAGE, 1, |delta| unsafe {
                                    (word.wrapping_add(delta) as *mut u64).write_volatile(3);
                                }) == super::Beside::Done
                            {
                                title_beside.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                                let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                                assert!(number > last[page], "page {page}, beside: {number} is not after {}", last[page]);
                                for l in &mut last[from..to] {
                                    *l = now;
                                }
                                continue;
                            }
                            let reading = (next(3) == 0).then(super::title_memory_reading);
                            how = usize::from(reading.is_some());
                            let beside = reading.as_ref().and_then(|_| crate::inplace::beside(word, 8));
                            if let Some(to) = beside {
                                unsafe { (to as *mut u64).write_volatile(2) };
                                super::landed_beside(&[word / 4096], &[(word, 8)]);
                                past.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                assert_eq!(unsafe { (word as *const u64).read_volatile() }, 2, "put elsewhere");
                            } else {
                                how += 2;
                                if next(4) == 0 {
                                    super::writing(word, 8);
                                    how += 4;
                                }
                                unsafe { (word as *mut u64).write_volatile(1) };
                            }
                        } else {
                            // Nothing written: what is asked counts as before.
                            by_bits.fetch_add(
                                usize::from(super::published(at + from * PAGE, at + to * PAGE)),
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            let (now, _) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                            for l in &mut last[from..to] {
                                *l = now;
                            }
                            continue;
                        }
                        let (now, written) = writes(at + from * PAGE, at + to * PAGE, true).expect("a view");
                        let number = written.iter().find(|w| w.0 == at / PAGE + page).map_or(0, |w| w.1);
                        assert!(
                            number > last[page],
                            "{VIEWS} views, page {page}, through {:x} ({how}), asked at {:x}: {number} is not after {}",
                            through / PAGE + page,
                            at / PAGE + page,
                            last[page]
                        );
                        for l in &mut last[from..to] {
                            *l = now;
                        }
                    }
                });
            }
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        assert!(past.into_inner() > 0, "nothing was put past the guards");
        assert!(title_beside.into_inner() > 0, "nothing of the title's was put in beside the guards");
        // (The view stays: at its address other tests' memory would be told
        // of these writes.)
    }

    /// A range of a placeholder with views in it is known whole, its holes
    /// among it, until something is mapped into one, unmapped from it or
    /// allocated there. A hole that is no placeholder's is asked about.
    #[test]
    fn holes_are_known_until_the_runtime_tells() {
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 8;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section)
        };
        let map = |block: usize| unsafe {
            let to = at + block * PAGE;
            VirtualFree(to as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            let view = MapViewOfFile3(
                section,
                GetCurrentProcess(),
                to as *const _,
                (block * PAGE) as u64,
                PAGE,
                MEM_REPLACE_PLACEHOLDER,
                PAGE_READWRITE,
                std::ptr::null_mut(),
                0,
            );
            assert_eq!(view.Value as usize, to);
            super::title_memory_remapped(to, PAGE);
        };
        map(1);
        map(5);
        assert!(super::placeholder(at / PAGE) && super::placeholder(at / PAGE + 7) && !super::placeholder(at / PAGE + 5));
        let end = at + BLOCKS * PAGE;
        let ask = |since: u64| -> (u64, Vec<usize>) {
            let (now, written) = writes(at, end, true).expect("a view");
            (now, written.into_iter().filter(|w| w.1 > since).map(|w| w.0 - at / PAGE).collect())
        };
        let (first, all) = ask(0);
        assert_eq!(all, (0..BLOCKS).collect::<Vec<_>>());
        assert!(super::published(at, end), "with its holes");
        // Written; mapped into; unmapped.
        unsafe { ((at + 5 * PAGE) as *mut u8).write_volatile(1) };
        assert!(!super::published(at, end));
        let (second, all) = ask(first);
        assert_eq!(all, [5]);
        map(2);
        assert!(!super::published(at, end));
        let (third, all) = ask(second);
        assert_eq!(all, [2]);
        unsafe { ((at + 2 * PAGE) as *mut u8).write_volatile(1) };
        let (fourth, all) = ask(third);
        assert_eq!(all, [2]);
        super::title_memory_unmapping(at + 5 * PAGE, PAGE);
        unsafe {
            let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: (at + 5 * PAGE) as *mut _ };
            UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER);
        }
        let (fifth, all) = ask(fourth);
        assert_eq!(all, [5]);
        assert!(super::published(at, end));
        // Told of memory there, though there is none: asked about again.
        super::title_memory_allocated(at, PAGE);
        assert!(!super::published(at, end));
        let (_, all) = ask(fifth);
        assert_eq!(all, []);
        // A reservation of the ordinary kind is no placeholder.
        let plain = unsafe { VirtualAlloc(std::ptr::null(), PAGE, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert!(!super::placeholder(plain / PAGE));
        super::look_at_holes();
        assert!(!super::published(at, end), "block 0 stays asked about");
        assert!(super::published(at + PAGE, end), "the others are as they were");
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// Pages mapped into a placeholder, written and unmapped again, each by a
    /// thread of its own as the runtime does it, while others ask about all
    /// of it: what was written, and that a page came or went, is told to
    /// whoever asks after it, and blocks are known by their bits meanwhile.
    #[test]
    fn no_mapping_is_lost_between_askers() {
        mappings_are_not_lost(false);
    }

    /// The same with the port guard: refreshes guard outside the lock while
    /// the runtime maps and unmaps (the askers all, the mappers every other).
    #[test]
    fn no_mapping_is_lost_when_refreshes_guard_outside_the_lock() {
        within(120, || mappings_are_not_lost(true));
        assert!(no_claim_left(), "a claim was left");
    }

    fn mappings_are_not_lost(port: bool) {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use windows_sys::Win32::System::Threading::GetCurrentProcess;
        const BLOCKS: usize = 12;
        // SAFETY (all): a placeholder and a section of our own, which stay.
        let (at, section) = unsafe {
            let at = VirtualAlloc2(
                GetCurrentProcess(),
                std::ptr::null(),
                BLOCKS * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            ) as usize;
            for block in 0..BLOCKS - 1 {
                VirtualFree((at + block * PAGE) as *mut _, PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER);
            }
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (BLOCKS * PAGE) as u32, std::ptr::null());
            (at, section as usize)
        };
        let end = at + BLOCKS * PAGE;
        let (stop, by_bits) = (AtomicBool::new(false), AtomicUsize::new(0));
        let number = |written: &[(usize, u64)], block: usize| written.iter().find(|w| w.0 == at / PAGE + block).map_or(0, |w| w.1);
        std::thread::scope(|s| {
            let mappers: Vec<_> = (0..4usize)
                .map(|t| {
                    let number = &number;
                    s.spawn(move || {
                        super::PORT_GUARD_IN_TEST.set(port && t % 2 == 0);
                        for round in 0..120 {
                            let block = t * 3 + round % 3;
                            let to = at + block * PAGE;
                            let (before, _) = writes(at, end, true).expect("a view");
                            unsafe {
                                let view = MapViewOfFile3(
                                    section as _,
                                    GetCurrentProcess(),
                                    to as *const _,
                                    (block * PAGE) as u64,
                                    PAGE,
                                    MEM_REPLACE_PLACEHOLDER,
                                    PAGE_READWRITE,
                                    std::ptr::null_mut(),
                                    0,
                                );
                                assert_eq!(view.Value as usize, to);
                                super::title_memory_remapped(to, PAGE);
                                (to as *mut u8).write_volatile(round as u8);
                            }
                            let (mapped, written) = writes(at, end, true).expect("a view");
                            assert!(number(&written, block) > before, "mapped and written: not told");
                            unsafe { ((to + 9) as *mut u8).write_volatile(round as u8) };
                            let (again, written) = writes(to, to + PAGE, true).expect("a view");
                            assert!(number(&written, block) > mapped, "written again: not told");
                            super::title_memory_unmapping(to, PAGE);
                            unsafe {
                                let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: to as *mut _ };
                                assert_ne!(UnmapViewOfFile2(GetCurrentProcess(), view, MEM_PRESERVE_PLACEHOLDER), 0);
                            }
                            let _ = again;
                        }
                    })
                })
                .collect();
            for t in 0..3usize {
                let (stop, by_bits) = (&stop, &by_bits);
                s.spawn(move || {
                    super::PORT_GUARD_IN_TEST.set(port);
                    let mut k = t;
                    while !stop.load(Ordering::Relaxed) {
                        k = (k * 5 + 3) % 64;
                        let (from, to) = (at + k % 6 * PAGE, end - k / 8 % 5 * PAGE);
                        by_bits.fetch_add(usize::from(super::published(from, to)), Ordering::Relaxed);
                        assert!(writes(from, to, true).is_some());
                    }
                });
            }
            let failed = mappers.into_iter().map(|m| m.join()).filter(Result::is_err).count();
            stop.store(true, Ordering::Relaxed);
            assert_eq!(failed, 0);
        });
        assert!(by_bits.into_inner() > 0, "the bits answered none");
        // All unmapped: known whole, and nothing but holes.
        writes(at, end, true).expect("a view");
        assert!(super::published(at, end));
        super::title_memory_unmapping(at, BLOCKS * PAGE);
    }

    /// The two tests around, with write faults that take no lock.
    #[test]
    fn bits_and_holes_with_faults_that_take_no_lock() {
        super::UNLOCKED_IN_TEST.set(true);
        bits_go_with_the_guard();
        holes_are_known_until_the_runtime_tells();
        super::UNLOCKED_IN_TEST.set(false);
    }

    /// A block's bit goes with everything that makes it the title's to write,
    /// or forgets it.
    #[test]
    fn bits_go_with_the_guard() {
        // SAFETY: a view of a section of our own, which stays.
        let at = unsafe {
            let section =
                CreateFileMappingW(-1isize as _, std::ptr::null(), PAGE_READWRITE, 0, (2 * PAGE) as u32, std::ptr::null());
            MapViewOfFile(section, FILE_MAP_WRITE, 0, 0, 2 * PAGE).Value as usize
        };
        let end = at + 2 * PAGE;
        let takes: [&dyn Fn(); 4] = [
            &|| super::title_memory_remapped(at, PAGE),
            // SAFETY: the view.
            &|| unsafe { ((at + 8) as *mut u8).write_volatile(1) },
            &|| super::writing(at, 1),
            // (Told again, as of a view mapped there next: it is read-only.)
            &|| {
                super::title_memory_unmapping(at, PAGE);
                assert!(!super::published(at, end), "forgotten");
                super::title_memory_remapped(at, PAGE);
                let mut old = 0;
                // SAFETY: the view.
                unsafe { windows_sys::Win32::System::Memory::VirtualProtect(at as *const _, PAGE, PAGE_READWRITE, &mut old) };
            },
        ];
        for (i, take) in takes.iter().enumerate() {
            writes(at, end, true).expect("a view");
            assert!(super::published(at, end), "{i}");
            take();
            assert!(!super::published(at, end), "{i}");
            assert!(super::published(at + PAGE, end), "{i}: the other block");
        }
        super::title_memory_unmapping(at, 2 * PAGE);
    }

    /// A range's bits are all of its blocks', whatever lies beside them.
    #[test]
    fn bits_of_ranges() {
        static BITS: super::Bits = super::Bits::new();
        let blocks = [0usize, 1, 63, 64, 65, 127, 128, 200, 65535, 65536, 65537, 1 << 20, (1 << 31) - 1];
        for &b in &blocks {
            assert!(!BITS.all(b, b + 1));
            BITS.set(b);
            assert!(BITS.all(b, b + 1));
        }
        assert!(BITS.all(0, 2) && BITS.all(63, 66) && BITS.all(127, 129) && BITS.all(65535, 65538));
        assert!(!BITS.all(0, 3) && !BITS.all(62, 64) && !BITS.all(65534, 65536) && !BITS.all(5, 5));
        for b in 300..700 {
            BITS.set(b);
        }
        assert!(BITS.all(300, 700) && !BITS.all(299, 700) && !BITS.all(300, 701));
        BITS.clear(511);
        assert!(!BITS.all(300, 700) && BITS.all(300, 511) && BITS.all(512, 700));
        assert!(!BITS.all(1 << 40, (1 << 40) + 1), "outside the address space");
        // Cleared by ranges, whatever lies beside them; to the end of all.
        BITS.clear_all(310, 400);
        assert!(!BITS.any(310, 400) && BITS.all(300, 310) && BITS.all(400, 511) && BITS.all(512, 700));
        BITS.clear_all(65535, 65536);
        assert!(!BITS.any(65535, 65536) && BITS.all(65536, 65538));
        BITS.clear_all(0, usize::MAX);
        assert!(!BITS.any(0, 1 << 31));
        assert!(!BITS.swap_on(70) && BITS.swap_on(70) && BITS.all(70, 71));
    }
}


/// Since the last frame-rate line, in every build: nanoseconds in the
/// kernel's write-watch asking (`GetWriteWatch`, which resets what it
/// reports) and how many askings; nanoseconds in protection changes of
/// guarded blocks (`VirtualProtect`, from any thread, the fault handler's
/// included) and how many. Both change page tables, which every core running
/// the process has to hear of.
pub(crate) static KERNEL: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// `VirtualProtect`, timed into [`KERNEL`].
///
/// # Safety
/// As `VirtualProtect`.
unsafe fn timed_protect(
    at: *const std::ffi::c_void,
    len: usize,
    protection: windows_sys::Win32::System::Memory::PAGE_PROTECTION_FLAGS,
    old: *mut windows_sys::Win32::System::Memory::PAGE_PROTECTION_FLAGS,
) -> windows_sys::core::BOOL {
    let started = std::time::Instant::now();
    // SAFETY: the caller's.
    let done = unsafe { windows_sys::Win32::System::Memory::VirtualProtect(at, len, protection, old) };
    let ns = started.elapsed().as_nanos() as u64;
    KERNEL[2].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
    KERNEL[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if crate::classmeter::on() {
        crate::classmeter::protected(at as usize, ns);
    }
    done
}
