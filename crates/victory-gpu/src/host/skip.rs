//! Host lists that recorded no command, and the switch that keeps them off
//! the queue (`VICTORY_SKIP_EMPTY=1`, [`crate::switch::skip_empty`]).
//!
//! A GPU trace of the deck save (Series S profile) had 324 lists
//! a frame on our queue in 68 `ExecuteCommandLists` calls, 194 of them done in
//! under half a microsecond, each followed by a gap of some 4 us on the card.
//! A host list knows whether anything was recorded into it ([`Recording`]):
//! every use of its D3D12 list counts, but for its own close, reset and
//! submission and for the setting of state a list does not carry over to the
//! next (viewports, scissors, targets, topology, blend factor, stencil
//! reference, depth bounds: a direct list starts with the defaults, so on its
//! own that state does nothing). A barrier counts, whatever it moves.
//!
//! Why leaving such a list out changes nothing:
//!
//! - On the card a list with no command reads, writes and moves nothing. No
//!   resource is promoted to a state in it, so none decays at the end of the
//!   `ExecuteCommandLists` call because of it. The calls stay as they were:
//!   the lists left are cut at the same places (the parts of a submission,
//!   [`calls`]), and a call left with no list is not made (it promoted
//!   nothing either). Within one call the lists left run in the same order,
//!   so what one promotes is what the next finds, as before.
//! - Our own record of texture states is made at submission by the list's
//!   prelude (`HostList::prelude`), from the states the list named, whether
//!   or not it recorded a barrier: the prelude still runs, and the real
//!   states move to those the list ends with as before.
//! - What is done once a submission has run is keyed to the submission, not
//!   to its lists: the fence value signalled behind it, its flight in the
//!   line, its bottom-of-pipe writes, its landing, the reset and reuse of
//!   every host list it took (left out or not), the compare of copies in the
//!   card's memory behind it. A signal on a queue comes after everything
//!   given to the queue before it, so the writes are done no earlier.
//! - Queries and timestamps are recorded through the list, so a list that
//!   has one is not empty (the diagnostics' timing lists are never left out).

use super::*;
use std::sync::atomic::{AtomicBool, AtomicU64};

/// A host list's D3D12 list, which notes whether anything was recorded into
/// it since it was made or last reset: every use through it counts
/// ([`std::ops::Deref`]), but those of [`Recording::raw`] and
/// [`Recording::state`].
pub(crate) struct Recording {
    list: ID3D12GraphicsCommandList,
    used: AtomicBool,
}

impl Recording {
    pub(super) fn new(list: ID3D12GraphicsCommandList) -> Recording {
        Recording {
            list,
            used: AtomicBool::new(false),
        }
    }

    /// The list, for what records no command into it: its close, reset and
    /// submission.
    pub(crate) fn raw(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    /// The list, for setting state a direct list does not carry over to the
    /// next one (viewports, scissors, targets, topology, blend factor,
    /// stencil reference, depth bounds): that alone does nothing on the card.
    /// Never for anything that draws, dispatches, copies, clears, moves a
    /// resource or writes a query.
    pub(crate) fn state(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    /// Whether a command was recorded into it since it was made or reset.
    pub(crate) fn recorded(&self) -> bool {
        self.used.load(Ordering::Acquire)
    }

    /// The list was reset: it holds nothing.
    pub(super) fn reset(&self) {
        self.used.store(false, Ordering::Release);
    }
}

impl std::ops::Deref for Recording {
    type Target = ID3D12GraphicsCommandList;

    fn deref(&self) -> &ID3D12GraphicsCommandList {
        if !self.used.load(Ordering::Relaxed) {
            self.used.store(true, Ordering::Release);
        }
        &self.list
    }
}

/// Whether host lists that recorded nothing are left out
/// ([`crate::switch::skip_empty`]).
pub(super) fn on() -> bool {
    crate::switch::skip_empty()
}

/// Whether a host list goes to the queue: always, but with `skipping` one
/// that recorded nothing.
pub(super) fn sends(recorded: bool, skipping: bool) -> bool {
    recorded || !skipping
}

/// The `ExecuteCommandLists` calls for `n` lists that begin a new call at each
/// place of `cuts` (in order, as the parts of a submission give them): the
/// range of lists of each call, in order, leaving out calls with no list.
/// Every list is in one call, and calls begin where they did.
pub(super) fn calls(n: usize, cuts: &[usize]) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(cuts.len() + 1);
    let mut from = 0;
    for to in cuts.iter().copied().filter(|&c| c <= n).chain([n]) {
        if to > from {
            out.push((from, to));
        }
        from = from.max(to);
    }
    out
}

/// Since the last frame-rate line, by place.
static STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
/// Lists given to the queue (with the switch: those that would have been),
/// by kind: the host lists of a submission sent ahead (the title's), of one
/// waited for (ours, or the title's without `VICTORY_LATE_WAIT`), the list
/// of steps done on the card, preludes, compares of copies in the card's
/// memory, the updates of those copies.
pub(super) const TITLE: usize = 0;
pub(super) const WAITED: usize = 1;
pub(super) const OWN: usize = 2;
pub(super) const PRELUDE: usize = 3;
pub(super) const CHECK: usize = 4;
pub(super) const UPDATE: usize = 5;
/// Of those, the ones that recorded nothing (kinds [`TITLE`] to [`OWN`]: the
/// others record something whenever they are made).
const EMPTY: usize = 6;
/// Empty host lists of a submission: with bottom-of-pipe writes (a list of
/// waits and signals: the writes are done when it lands), without but with
/// title calls that recorded nothing, with neither; and those with a
/// prelude.
const EMPTY_WRITES: usize = 9;
const EMPTY_CALLS: usize = 10;
const EMPTY_BARE: usize = 11;
const EMPTY_PRELUDE: usize = 12;
/// Lists left out (with the switch).
const LEFT_OUT: usize = 13;
/// `ExecuteCommandLists` calls made, and calls not made (no list left).
const CALLS: usize = 14;
const CALLS_LEFT_OUT: usize = 15;

fn count(at: usize, n: u64) {
    STATS[at].fetch_add(n, Ordering::Relaxed);
}

/// One list of `kind` given to the queue.
pub(super) fn sent(kind: usize) {
    count(kind, 1);
}

/// Host list `list` of a submission, of `kind` ([`TITLE`], [`WAITED`] or
/// [`OWN`]), `with_prelude` or not: counted, and whether it goes to the
/// queue.
pub(super) fn host_list(list: &HostList, kind: usize, with_prelude: bool) -> bool {
    count(kind, 1);
    let recorded = list.list.recorded();
    if !recorded {
        count(EMPTY + kind, 1);
        if kind != OWN {
            if !list.deferred().writes.is_empty() {
                count(EMPTY_WRITES, 1);
            } else if list.title_calls() > 0 {
                count(EMPTY_CALLS, 1);
            } else {
                count(EMPTY_BARE, 1);
            }
            if with_prelude {
                count(EMPTY_PRELUDE, 1);
            }
        }
    }
    let goes = sends(recorded, on());
    if !goes {
        count(LEFT_OUT, 1);
    }
    goes
}

/// Sends `lists` to `queue` in the calls [`calls`] gives (cut at `cuts`).
///
/// # Safety
/// Closed lists, as `ExecuteCommandLists` takes them.
pub(super) unsafe fn execute(queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>], cuts: &[usize]) {
    let calls = calls(lists.len(), cuts);
    count(CALLS, calls.len() as u64);
    count(CALLS_LEFT_OUT, (cuts.len() + 1 - calls.len()) as u64);
    for (from, to) in calls {
        // SAFETY: as the caller promises.
        unsafe { queue.ExecuteCommandLists(&lists[from..to]) };
    }
}

/// One `ExecuteCommandLists` call made elsewhere (the update of copies in
/// the card's memory), or with `made` false, one not made.
pub(super) fn called(made: bool) {
    count(if made { CALLS } else { CALLS_LEFT_OUT }, 1);
}

/// For the frame-rate line: [`STATS`] per frame.
pub(super) fn line(frames: f64) {
    let n: [f64; 16] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if n[CALLS] + n[CALLS_LEFT_OUT] == 0.0 {
        return;
    }
    tracing::info!(
        "host lists to the queue per frame ({}): {:.1} ExecuteCommandLists calls ({:.1} not made, no list left); \
         {:.1} lists of submissions sent ahead ({:.1} recorded nothing), {:.1} of submissions waited for ({:.1} nothing), \
         {:.1} of steps done on the card ({:.1} nothing), {:.1} preludes, {:.1} compares, {:.1} updates of copies in the \
         card's memory; of the empty lists of submissions {:.1} only carried bottom-of-pipe writes, {:.1} had title calls \
         that recorded nothing, {:.1} neither, {:.1} had a prelude; {:.1} lists left out",
        if on() { "VICTORY_SKIP_EMPTY=1: those that recorded nothing are left out" } else { "VICTORY_SKIP_EMPTY=1 would leave out those that recorded nothing" },
        n[CALLS],
        n[CALLS_LEFT_OUT],
        n[TITLE],
        n[EMPTY + TITLE],
        n[WAITED],
        n[EMPTY + WAITED],
        n[OWN],
        n[EMPTY + OWN],
        n[PRELUDE],
        n[CHECK],
        n[UPDATE],
        n[EMPTY_WRITES],
        n[EMPTY_CALLS],
        n[EMPTY_BARE],
        n[EMPTY_PRELUDE],
        n[LEFT_OUT],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Without the switch every list goes; with it, only those that recorded
    /// something.
    #[test]
    fn only_lists_that_recorded_nothing_are_left_out() {
        assert!(sends(true, false));
        assert!(sends(false, false));
        assert!(sends(true, true));
        assert!(!sends(false, true));
    }

    /// Calls begin where the parts begin; a part with no list left makes no
    /// call; every list is sent once, in order.
    #[test]
    fn calls_begin_at_the_parts_and_none_is_empty() {
        assert_eq!(calls(5, &[]), vec![(0, 5)]);
        assert_eq!(calls(5, &[2, 4]), vec![(0, 2), (2, 4), (4, 5)]);
        // A part whose lists were all left out: its cut falls on the next.
        assert_eq!(calls(5, &[2, 2, 4]), vec![(0, 2), (2, 4), (4, 5)]);
        // The first part empty, the last part empty.
        assert_eq!(calls(3, &[0, 3]), vec![(0, 3)]);
        // Nothing left at all: no call (the signal behind still goes).
        assert_eq!(calls(0, &[0, 0]), Vec::<(usize, usize)>::new());
        // Every list in exactly one call, in order.
        for (n, cuts) in [(7, vec![1, 1, 3, 6, 7]), (4, vec![0, 2, 2, 2])] {
            let all: Vec<usize> = calls(n, &cuts).into_iter().flat_map(|(a, b)| a..b).collect();
            assert_eq!(all, (0..n).collect::<Vec<_>>());
        }
    }

    /// A host list counts what is recorded into it, not its close, reset or
    /// the setting of state it does not carry over; a reset forgets.
    #[test]
    fn a_host_list_knows_whether_it_recorded_anything() {
        let Some(host) = host() else {
            return;
        };
        let list = host.new_list().unwrap();
        assert!(!list.list.recorded());
        // State a direct list does not carry over: nothing on its own.
        let viewport = D3D12_VIEWPORT {
            Width: 64.0,
            Height: 64.0,
            MaxDepth: 1.0,
            ..Default::default()
        };
        crate::draw::viewports(&list, &[viewport]);
        crate::draw::scissors(&list, &[RECT { left: 0, top: 0, right: 64, bottom: 64 }]);
        crate::draw::blend_factor(&list, Some(&[1.0; 4]));
        crate::draw::stencil_ref(&list, 1);
        assert!(!list.list.recorded());
        list.close();
        assert!(!list.list.recorded());
        host.execute(&[&list]);
        list.reset();
        assert!(!list.list.recorded());
        // A barrier is something.
        // SAFETY: an open list; a global UAV barrier names no resource.
        unsafe {
            list.list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            }]);
        }
        assert!(list.list.recorded());
        list.close();
        assert!(list.list.recorded());
        host.execute(&[&list]);
        list.reset();
        assert!(!list.list.recorded());
    }

    /// A submission waited for whose list recorded nothing: the fence value
    /// behind it is signalled and reached as before, with the switch or
    /// without, and the list is reset and records again.
    #[test]
    fn an_empty_list_waited_for_still_signals_its_fence() {
        let Some(host) = host() else {
            return;
        };
        let list = host.new_list().unwrap();
        list.close();
        let left_out = STATS[LEFT_OUT].load(Ordering::Relaxed);
        host.execute(&[&list]);
        let signalled = *host.submitted.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: a plain query.
        let reached = unsafe { host.fence.GetCompletedValue() };
        assert!(reached >= signalled, "{reached} < {signalled}");
        if on() {
            assert!(STATS[LEFT_OUT].load(Ordering::Relaxed) > left_out);
        }
        list.reset();
        assert!(!list.list.recorded());
        list.close();
        host.execute(&[&list]);
    }

    /// Submissions sent ahead whose lists recorded nothing but carry
    /// bottom-of-pipe writes (as the title's lists of waits and signals do):
    /// each is a flight of its own, they land in order with every write
    /// done (so the fence behind each was reached) and the lists are given
    /// back, with the switch as without. Only with submissions sent ahead
    /// (`VICTORY_RELAY=2` or `VICTORY_LATE_WAIT` set; the crate's tests run
    /// without them unless asked).
    #[test]
    fn empty_lists_sent_ahead_land_their_writes_in_order() {
        const N: usize = 24;
        static LAST: AtomicU64 = AtomicU64::new(0);
        static EACH: [AtomicU64; N + 1] = [const { AtomicU64::new(0) }; N + 1];
        let Some(host) = host() else {
            return;
        };
        if !late() {
            return;
        }
        let flights = LATE_STATS[0].load(Ordering::Relaxed);
        let left_out = STATS[LEFT_OUT].load(Ordering::Relaxed);
        for i in 1..=N {
            let list = host.new_list().unwrap();
            list.defer_write(EACH[i].as_ptr().cast(), crate::queue::Written::Value(i as u64), 8);
            list.defer_write(LAST.as_ptr().cast(), crate::queue::Written::Value(i as u64), 8);
            list.close();
            assert!(!list.list.recorded());
            host.execute_late(vec![crate::list::Detached::of(list)], vec![0]);
            let last = LAST.load(Ordering::Acquire) as usize;
            assert!(last <= i);
            assert!((1..=last).all(|j| EACH[j].load(Ordering::Acquire) == j as u64));
        }
        settle_now(WHY_SYNC);
        assert_eq!(LAST.load(Ordering::Acquire), N as u64);
        assert!((1..=N).all(|j| EACH[j].load(Ordering::Acquire) == j as u64));
        // Every one a flight, as before.
        assert!(LATE_STATS[0].load(Ordering::Relaxed) >= flights + N as u64);
        if on() {
            assert!(STATS[LEFT_OUT].load(Ordering::Relaxed) >= left_out + N as u64);
        }
        // Given back: what has landed is reset (a list closed and never
        // given to the queue resets as one that ran) and kept for reuse.
        land();
    }
}
