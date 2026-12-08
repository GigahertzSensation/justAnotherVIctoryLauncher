//! A submission sent ahead is prepared while the one before it is still being
//! sent (`VICTORY_PREP_AHEAD=1`; off by default).
//!
//! The submitting thread is the frame-rate limit: 5 to 8 ms a frame of spin
//! added inside [`Host::submit`] took the Series S profile from 39 to 32 fps.
//! Of its 25 to 37 ms a frame in submissions, the sending half (copies in the
//! card's memory 4 to 5.7 ms, the lists sent 1 to 1.3 ms, the flight noted and
//! landed lists given back about 0.5 ms, the heaps' records 0.4 ms) needs
//! nothing of the next preparing. With the switch the preparing of a
//! submission ends at its snapshots ([`Host::submit_in`]) and a thread of its
//! own does the rest ([`Host::send_back`]), one submission at a time, while
//! the submitting thread prepares the next.
//!
//! What keeps the picture as it was (its gates):
//!
//! - G1, flights: until it is in the line the submission being sent is in
//!   [`Line::sending`], and what looks at the flights looks there too: what
//!   they may write ([`air_of`], for [`late_blocked`], the copies at their
//!   place and `card_steps::cut_for`), whether anything flies
//!   ([`flying`]: no sweep beside it), its bottom-of-pipe writes
//!   ([`late_met_known`]). Steps done on the card are not planned beside it,
//!   and one with such steps is waited for.
//! - G2, waits: every wait for landings ([`relay_wait`], and so every settle)
//!   waits for the sending first, except the sender's own.
//! - G3, the title's bytes under flights' writes: the snapshots are taken by
//!   the preparing, as before; nothing of them is left to the sender.
//! - G4, copies in the card's memory: the next preparing refreshes nothing
//!   until the sender has taken what changed (`card_dirty` takes every
//!   range) and put the copies at their place in the references.
//! - G5, what is global: what shaders may write is declared while preparing,
//!   under that submission's number; the [`Batch`] stays with the preparing
//!   thread, its copies at their place go with the submission.
//! - G6, the lock: the submission lock is the preparing's. The fence value is
//!   given under it when the preparing hands the submission over; the sender
//!   signals that value and never takes the lock, so whoever holds it may
//!   wait for the sender. Every submission that does not go ahead (one that
//!   is waited for, a list of ours, one refused below) waits for the
//!   sending first, so its lists go to the queue behind.
//!
//! `VICTORY_PREP_AHEAD=2` ([`pipe`]) opens G1 and G4, which made the two
//! stages nearly serial (the preparing waited 6.3 ms a frame at
//! G1, as nearly every submission has steps done on the card):
//!
//! - G1: the submission being sent carries what its flight will write
//!   ([`Sending::writers`]: its declared ranges, texture read-backs, the
//!   copies of its list of ours, its bottom-of-pipe writes) and the copies
//!   its list of ours does on the card ([`Sending::copied`]). The planning
//!   of steps done on the card (`Host::card_steps`) and what it looks at
//!   (`card_steps::copies`, `holder`'s writers) see it as if its flight were
//!   in the line, so the next submission's steps are planned beside the
//!   sending, not after it. That is the order of the queue too: the next
//!   submission is handed over only once this one is in the line, so its
//!   list of ours runs behind these lists. A submission whose steps cannot
//!   all be done on the card waits for landings as before, and so for the
//!   sending first (G2).
//! - G4: what changes on a copy in the card's memory is tagged with the
//!   submission being prepared (`crate::shadow::Dirty`), and the sender
//!   takes only the runs of its own submission and earlier ones
//!   (`card_dirty(.., Some(number))`). The next preparing refreshes beside
//!   the sender's copies in the card's memory; its runs stay for its own
//!   sending, behind this one's lists, as without the switch. What is still
//!   waited for: a sending with copies at their place (its references take
//!   their bytes after the copies in the card's memory: the next preparing's
//!   merge of title bytes under flights' writes must come after that).
//!
//! The signals and the line keep their order: the flight joins the line after
//! its lists and its signal are on the queue, and a fence signal given
//! meanwhile goes behind it ([`late_signal`]).
//!
//! Refused as a whole with `VICTORY_PICKED_WRITES`, `VICTORY_ASYNC_QUEUE`,
//! `VICTORY_UPCOPY_CHECK`, `VICTORY_UAV_CENSUS`, kept snapshots or without the
//! relay's second stage; a submission is prepared after the sending (and sent
//! as before) when it asks memory sizes, its bottom-of-pipe writes are told at
//! once (`VICTORY_LATE_WAIT_WRITES=0`) or it has a step of ours.

use super::*;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Condvar};

/// Whether submissions sent ahead are prepared while the one before is sent
/// (`VICTORY_PREP_AHEAD=1`, off by default), and the sender thread runs.
/// `VICTORY_PREP_AHEAD=2` is that and [`pipe`].
pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !crate::switch::on("VICTORY_PREP_AHEAD") {
            return false;
        }
        let refused = if !relay_exact() {
            Some("without the relay's second stage (VICTORY_RELAY=2, kept snapshots off)")
        } else if crate::picked::on() {
            Some("with VICTORY_PICKED_WRITES")
        } else if two_queues::on() {
            Some("with VICTORY_ASYNC_QUEUE")
        } else if upcheck::on() {
            Some("with VICTORY_UPCOPY_CHECK")
        } else if crate::barriers::census_on() {
            Some("with VICTORY_UAV_CENSUS")
        } else {
            None
        };
        if let Some(why) = refused {
            tracing::warn!("VICTORY_PREP_AHEAD=1 is refused {why}: submissions are prepared and sent one after the other");
            return false;
        }
        let serve = || {
            use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_ABOVE_NORMAL};
            // SAFETY: this thread's own priority.
            unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_ABOVE_NORMAL) };
            crate::cores::keep_on_fast_cores("victory-sender");
            SENDER.set(true);
            let ended = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                loop {
                    let back = SLOT.take();
                    let Some(host) = host() else {
                        continue;
                    };
                    host.send_back(back);
                }
            }));
            if ended.is_err() {
                // The submission being sent would never join the line, and
                // everything that waits for it would stand for good.
                fail(format_args!("the thread that sends submissions prepared ahead panicked (VICTORY_PREP_AHEAD=1)"));
            }
        };
        match std::thread::Builder::new().name("victory-sender".into()).spawn(serve) {
            Ok(_) => {
                if wants_pipe() {
                    // Before any submission: every run of a copy's changes
                    // from here on has its preparer's number.
                    crate::shadow::tag_dirty();
                    tracing::info!(
                        "submissions sent ahead are prepared while the one before is sent by a thread of its own, their steps \
                         planned on the card and their copies refreshed beside that sending (VICTORY_PREP_AHEAD=2)"
                    );
                } else {
                    tracing::info!(
                        "submissions sent ahead are prepared while the one before is sent by a thread of its own (VICTORY_PREP_AHEAD=1)"
                    );
                }
                true
            }
            Err(e) => {
                tracing::warn!(error = %e, "no thread to send submissions prepared ahead: they are prepared and sent one after the other");
                false
            }
        }
    })
}

/// `VICTORY_PREP_AHEAD=2` asked for.
fn wants_pipe() -> bool {
    std::env::var_os("VICTORY_PREP_AHEAD").is_some_and(|v| v == "2")
}

/// Whether the two stages are a pipeline (`VICTORY_PREP_AHEAD=2`; off by
/// default): with [`on`], the preparing of a submission does not wait for
/// the one being sent before its steps done on the card are planned (gate
/// G1) nor before its refreshes (gate G4, but for copies at their place).
/// See the module's words.
pub(super) fn pipe() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| on() && wants_pipe())
}

thread_local! {
    /// This is the sender thread.
    static SENDER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// This thread prepares a submission that goes ahead ([`Host::send_ahead`]).
    static PREPARING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether this is the sender thread, which never waits for its own sending.
pub(super) fn on_sender() -> bool {
    SENDER.get()
}

/// Where a wait for the sending on this thread is counted: the preparing's
/// gate G2, or another thread's wait.
pub(super) fn waiter() -> usize {
    if PREPARING.get() { WAIT_LANDINGS } else { WAIT_OTHERS }
}

/// [`PREPARING`] while it lives.
struct Preparing;

impl Preparing {
    fn begin() -> Preparing {
        PREPARING.set(true);
        Preparing
    }
}

impl Drop for Preparing {
    fn drop(&mut self) {
        PREPARING.set(false);
    }
}

/// Since the last frame-rate line ([`frame_line`]), by place: submissions handed to
/// the sender; of those, the ones whose preparing began while the one before
/// was still being sent; microseconds the preparing waited at gate G1 (steps
/// done on the card), G2 (ahead of a wait for landings), G4 (copies in the
/// card's memory) and for the slot; microseconds submissions that do not go
/// ahead waited for the sending; microseconds other threads' waits for
/// landings waited for it; microseconds of the sender's work; and the
/// submissions that did not go ahead, by why.
pub(super) static STATS: [AtomicU64; 20] = [const { AtomicU64::new(0) }; 20];
pub(super) const SENT: usize = 0;
pub(super) const OVERLAPPED: usize = 1;
pub(super) const WAIT_FLIGHTS: usize = 2;
pub(super) const WAIT_LANDINGS: usize = 3;
pub(super) const WAIT_CARD: usize = 4;
pub(super) const WAIT_SLOT: usize = 5;
pub(super) const WAIT_DRAIN: usize = 6;
pub(super) const WAIT_OTHERS: usize = 7;
pub(super) const SENDER_US: usize = 8;
/// Waited for (not sent ahead).
pub(super) const SERIAL_WAITED: usize = 9;
/// A list of ours sent as a flight (the present's copy, the checks).
pub(super) const SERIAL_OWN: usize = 10;
/// It asks memory sizes, which are read once it has landed.
pub(super) const SERIAL_SIZES: usize = 11;
/// Its bottom-of-pipe writes are told at once (`VICTORY_LATE_WAIT_WRITES=0`).
pub(super) const SERIAL_WRITES: usize = 12;
/// It has a step of ours, which may write title memory anywhere.
pub(super) const SERIAL_RUN: usize = 13;
/// With [`pipe`]: submissions whose steps done on the card were planned
/// while the one before was being sent; of those, the ones with such steps.
pub(super) const PLANNED_BESIDE: usize = 14;
pub(super) const STEPS_BESIDE: usize = 15;
/// With [`pipe`]: submissions that came to their refreshes while the one
/// before had not taken its copies in the card's memory (they went on).
pub(super) const REFRESHED_BESIDE: usize = 16;
/// With [`pipe`]: microseconds G4 waited for a sending with copies at their
/// place, and how many times.
pub(super) const WAIT_PLACED: usize = 17;
pub(super) const WAITS_PLACED: usize = 18;
/// Microseconds submissions that are waited for (not sent late) waited for
/// the sending; the rest of [`WAIT_DRAIN`] is of those sent late.
pub(super) const WAIT_DRAIN_SYNC: usize = 19;

/// Since the last frame-rate line, by why the wait for landings came (the
/// `WHY_` places of `relay_wait`): how often the preparing waited for the
/// sending ahead of one (gate G2), and the microseconds.
static G2_BY_WHY: [[AtomicU64; 2]; 11] = [const { [const { AtomicU64::new(0) }; 2] }; 11];

/// A wait for the sending ahead of a wait for landings for `why`, of
/// `took`, counted by why if it was the preparing's (gate G2).
pub(super) fn g2_waited(at: usize, why: usize, took: std::time::Duration) {
    if at == WAIT_LANDINGS && !took.is_zero() {
        let by = &G2_BY_WHY[why.min(10)];
        by[0].fetch_add(1, Ordering::Relaxed);
        by[1].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
    }
}

/// The names of the `WHY_` places of the host, for the frame-rate line.
fn why_name(why: usize) -> &'static str {
    match why {
        WHY_SYNC => "everything",
        WHY_CARD_DONE => "the card done",
        WHY_VALUE => "a memory value",
        WHY_STALE => "title memory changed under shader writes",
        WHY_READ => "title memory read",
        WHY_RUN => "a step of ours",
        WHY_MOST => "lists in the air",
        WHY_WRITES => "bottom-of-pipe writes",
        WHY_FENCE => "a fence wait",
        _ => "other",
    }
}

fn count(at: usize, n: u64) {
    STATS[at].fetch_add(n, Ordering::Relaxed);
}

/// Why a submission sent ahead does not go ahead, if so (one of the
/// `SERIAL_` places): it `sizes` (asks memory sizes), is `told` (has
/// bottom-of-pipe writes) while `writes_fly` is off, or `runs_ours` (has a
/// step of ours). In the order [`Host::send_late`] looks after sending.
pub(super) fn serial_why(sizes: bool, told: bool, writes_fly: bool, runs_ours: bool) -> Option<usize> {
    if told && !writes_fly {
        Some(SERIAL_WRITES)
    } else if sizes {
        Some(SERIAL_SIZES)
    } else if runs_ours {
        Some(SERIAL_RUN)
    } else {
        None
    }
}

/// A submission that does not go ahead: counted, with switch on.
pub(super) fn serial(at: usize) {
    if on() {
        count(at, 1);
    }
}

/// The submission the sender thread has and that is not in the line yet
/// ([`Line::sending`]): what the others look at of it as if it were.
pub(super) struct Sending {
    /// The title memory its shaders and texture read-backs may write, in
    /// order and joined.
    pub(super) written: Vec<(usize, usize)>,
    /// `written`, with big card copies' parts only where written lately
    /// (`lazy::narrow`; empty when that is off): what steps wait for.
    pub(super) narrow: Vec<(usize, usize)>,
    /// Its bottom-of-pipe writes.
    pub(super) writes: Vec<(usize, crate::queue::Written, usize)>,
    /// Its host lists.
    pub(super) lists: usize,
    /// Something of it is done on the card ([`card_steps`]).
    pub(super) own: bool,
    /// Its copies in the card's memory have taken what changed, and its
    /// copies at their place are in the references (gate G4).
    pub(super) card_done: bool,
    /// It has copies at their place (with [`pipe`] G4 waits only for those).
    pub(super) placed: bool,
    /// The copies those are in (their `Arc`'s address), in order: with
    /// [`g4_selective`] G4 waits only for a submission that refreshes one.
    pub(super) placed_in: Vec<usize>,
    /// With [`pipe`] (else empty): what its flight will write, as
    /// `card_steps::writers` finds it in the line, and of that the copies its
    /// list of ours does on the card (`card_steps::copies`): gate G1 plans
    /// the next submission's steps against them.
    pub(super) writers: Vec<card_steps::Writer>,
    pub(super) copied: Vec<card_steps::Writer>,
    /// Fence signals given meanwhile: they go behind it.
    pub(super) after: Vec<Late>,
}

/// Whether a submission is being sent.
pub(super) fn sending() -> bool {
    line().sending.is_some()
}

/// Waits until the submission being sent, if any, is past what `ready` asks
/// of it or in the line; the wait is counted at `at` (one of the `WAIT_`
/// places). Not on the sender thread. Returns how long it waited.
pub(super) fn wait_sending(at: usize, ready: impl Fn(&Sending) -> bool) -> std::time::Duration {
    let mut line = line();
    if past(&line, &ready) {
        return std::time::Duration::ZERO;
    }
    let began = std::time::Instant::now();
    let was_working = working(false);
    let _waiting = crate::timeline::span("waiting for the submission being sent");
    while !past(&line, &ready) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    working(was_working);
    let took = began.elapsed();
    count(at, took.as_micros() as u64);
    took
}

/// Gate G4 of a submission prepared ahead, before its refreshes: the one
/// being sent has taken what changed of the copies in the card's memory and
/// put its copies at their place in the references. With `pipe`
/// ([`pipe`]) only the second is waited for, and only if it has such
/// copies: what changes from here on is tagged as this submission's, and
/// the sender takes none of it. Returns how long it waited.
///
/// `refreshed`: the copies the submission refreshes (their `Arc`'s address,
/// in order), if known: with [`g4_selective`] a sending whose copies at their
/// place are all in others is not waited for.
pub(super) fn gate_g4(pipe: bool, refreshed: Option<&[usize]>) -> std::time::Duration {
    if !pipe {
        return wait_sending(WAIT_CARD, |s| s.card_done);
    }
    let refreshed = refreshed.filter(|_| g4_selective());
    let open = |s: &Sending| g4_open(s) || refreshed.is_some_and(|r| !s.placed_in.iter().any(|c| r.binary_search(c).is_ok()));
    // (Counted: the refreshes go on beside that sending's copies in the
    // card's memory.)
    if line().sending.as_ref().is_some_and(|s| !s.card_done && open(s)) {
        count(REFRESHED_BESIDE, 1);
    }
    let took = wait_sending(WAIT_PLACED, open);
    if !took.is_zero() {
        count(WAITS_PLACED, 1);
    }
    took
}

/// `VICTORY_G4_SELECTIVE=1`: with [`pipe`], G4 waits for a sending's copies
/// at their place only if the submission refreshes one of the copies they
/// are in. (The refresh and `Shadow::placed_copy` write the same references;
/// other copies' refreshes do not meet them. World profile: G4
/// held the submitting thread 2.4 ms a frame.) On by default;
/// VICTORY_G4_SELECTIVE=0 waits for every placed copy as before.
pub(super) fn g4_selective() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_G4_SELECTIVE").is_none_or(|v| v != "0"))
}

/// G4 with [`pipe`]: the copies in the card's memory are done, or there are
/// no copies at their place to wait for.
fn g4_open(s: &Sending) -> bool {
    s.card_done || !s.placed
}

/// Whether nothing is being sent, or what is is past what `ready` asks.
fn past(line: &Line, ready: impl Fn(&Sending) -> bool) -> bool {
    line.sending.as_ref().is_none_or(ready)
}

/// What the sender thread does of a submission ([`Host::send_back`]), from
/// its preparing ([`Host::submit_in`]).
pub(super) struct Back {
    /// Its number among the submissions started.
    pub(super) number: u64,
    /// The value signalled on the host's fence behind it.
    pub(super) fence: u64,
    /// The host lists, taken from the title's, and the order they run in.
    pub(super) lists: Vec<crate::list::Detached>,
    pub(super) order: Vec<usize>,
    /// What goes to the queue: preludes and lists.
    pub(super) commands: Vec<Option<ID3D12CommandList>>,
    /// Where each list's commands start in `commands`.
    pub(super) firsts: Vec<usize>,
    /// The lists at which another part begins ([`joins`]).
    pub(super) parts: Vec<usize>,
    /// What its shaders may write.
    pub(super) declared: Vec<Declared>,
    /// With `VICTORY_CMP_BOUNDS`: the copies declared other than through a
    /// bounded entry (`touched::unbounded`).
    pub(super) unbounded: Vec<usize>,
    /// What its copies at their place put into title memory ([`place`]).
    pub(super) placed: Vec<(Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// Its round of the heaps' records.
    pub(super) heaps: crate::descriptor::SyncedHeaps,
    /// What was taken off it to be done on the card.
    pub(super) own: Option<card_steps::Taken>,
    pub(super) texture_back_ranges: Vec<(usize, usize)>,
    pub(super) writes: Vec<(usize, crate::queue::Written, usize)>,
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records into;
// one thread has them at a time, handed over through the slot.
unsafe impl Send for Back {}

impl Back {
    /// The title memory it may write, as the line keeps it.
    fn written(&self) -> Vec<(usize, usize)> {
        let mut written = Vec::new();
        join_ranges(
            &mut written,
            self.declared
                .iter()
                .flat_map(|(_, ranges)| ranges.iter().copied())
                .chain(self.texture_back_ranges.iter().copied()),
        );
        written
    }

    /// [`Back::written`] as `Line::blocking` has it with `lazy::narrow`.
    fn narrow(&self) -> Vec<(usize, usize)> {
        let mut narrow = Vec::new();
        join_ranges(&mut narrow, narrowed_of(&self.declared, &self.texture_back_ranges));
        narrow
    }
}

/// One thing handed from one thread to another: at most one waits to be
/// taken.
pub(super) struct OneSlot<T> {
    slot: Mutex<Option<T>>,
    moved: Condvar,
}

impl<T> OneSlot<T> {
    pub(super) const fn new() -> OneSlot<T> {
        OneSlot {
            slot: Mutex::new(None),
            moved: Condvar::new(),
        }
    }

    /// Puts `item` in, once the one before has been taken.
    pub(super) fn put(&self, item: T) {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        while slot.is_some() {
            slot = self.moved.wait(slot).unwrap_or_else(|e| e.into_inner());
        }
        *slot = Some(item);
        drop(slot);
        self.moved.notify_all();
    }

    /// Takes what was put in, waiting for it.
    pub(super) fn take(&self) -> T {
        let mut slot = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(item) = slot.take() {
                drop(slot);
                self.moved.notify_all();
                return item;
            }
            slot = self.moved.wait(slot).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// What the preparing hands the sender thread.
static SLOT: OneSlot<Back> = OneSlot::new();

/// Tests: microseconds the sender holds each submission before its copies
/// in the card's memory, so that the next one is prepared beside it.
#[cfg(test)]
pub(super) static HOLD_US: AtomicU64 = AtomicU64::new(0);

impl Host {
    /// [`Host::send_late`] of a submission that goes ahead: prepared here,
    /// beside the sending of the one before up to the gates, and handed to
    /// the sender thread, which sends it and notes its flight.
    pub(super) fn send_ahead(&self, lists: Vec<crate::list::Detached>, order: Vec<usize>, parts: &[usize]) {
        let _preparing = Preparing::begin();
        let prepared = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit_in(&runs, parts, true, true)
        };
        let Some((mut submitted, Submitted::Ahead(mut back))) = prepared else {
            // (Not reached: a submission prepared ahead always comes back so.)
            crate::list::recycle(lists, &order);
            return;
        };
        back.lists = lists;
        back.order = order;
        // (With [`pipe`]: what its flight will write, for the next one's plan;
        // found while the one before may still be being sent.)
        let (writers, copied) = if pipe() { card_steps::of_sending(&back) } else { (Vec::new(), Vec::new()) };
        // One slot deep: the one before is in the line.
        wait_sending(WAIT_SLOT, |_| false);
        // Given under the submission lock, in order; signalled by the sender
        // before the flight joins the line.
        *submitted += 1;
        back.fence = *submitted;
        line().sending = Some(Sending {
            written: back.written(),
            narrow: back.narrow(),
            writes: back.writes.clone(),
            lists: back.order.len(),
            own: back.own.is_some(),
            card_done: false,
            placed: !back.placed.is_empty(),
            placed_in: {
                let mut copies: Vec<usize> = back.placed.iter().map(|(shadow, ..)| Arc::as_ptr(shadow) as usize).collect();
                copies.sort_unstable();
                copies.dedup();
                copies
            },
            writers,
            copied,
            after: Vec::new(),
        });
        count(SENT, 1);
        SLOT.put(back);
        // As [`Host::send_late`] after its flight is noted: at the most lists
        // in the air, until there are fewer (the wait is for the sending
        // first, [`relay_wait`]).
        let most = {
            let line = line();
            line.lists + line.sending.as_ref().map_or(0, |s| s.lists) >= late_most()
        };
        if most {
            relay_wait(WHY_MOST, |line| line.lists < late_most());
        }
        drop(submitted);
        // The landed lists are reset here, outside the submission lock, as
        // [`Host::send_late`] does: the sender never meets what a reset may
        // take.
        let landing = std::time::Instant::now();
        if land_aside() {
            line().poke = true;
            LINE_MOVED.notify_all();
        } else {
            let _landing = crate::timeline::span("landed lists reset and given back");
            land();
        }
        AFTER_SEND.fetch_add(landing.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }

    /// The sending half of [`Host::submit`] for a submission that went ahead,
    /// on the sender thread, and the noting of its flight from
    /// [`Host::send_late`]: the copies in the card's memory, the copies at
    /// their place in the references, the heaps' records, the slots that
    /// waited for a texture, the lists and the signal to the queue, and the
    /// flight in the line with the signals given meanwhile behind it. All of
    /// it ran under the submission lock before, so none of it takes that
    /// lock.
    fn send_back(&self, mut back: Back) {
        let began = std::time::Instant::now();
        #[cfg(test)]
        match HOLD_US.load(Ordering::Relaxed) {
            0 => {}
            us => std::thread::sleep(std::time::Duration::from_micros(us)),
        }
        let split = Split::begin();
        let mut stage = crate::timeline::span("sender: copies in the card's memory");
        // As [`Host::settle`] does with the relay.
        if self.card_results_low() {
            relay_wait(WHY_MOST, |line| line.line.is_empty() && !line.settling);
        }
        // (With [`pipe`] only what changed up to this submission's preparing:
        // the next one's runs are its own.)
        let card = self.card_before(
            &back.declared,
            &crate::picked::Ranges::default(),
            true,
            &back.unbounded,
            pipe().then_some(back.number),
        );
        for (shadow, at, bytes) in back.placed.drain(..) {
            shadow.placed_copy(at, &bytes);
        }
        // Gate G4: the next preparing may refresh from here on.
        if let Some(sending) = &mut line().sending {
            sending.card_done = true;
        }
        LINE_LANDED.notify_all();
        let mut lists = std::mem::take(&mut back.commands);
        let firsts = std::mem::take(&mut back.firsts);
        #[cfg(feature = "diagnostics")]
        let mut firsts = firsts;
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            skip::sent(skip::CHECK);
            lists.push(Some(check));
        }
        split.part(4);
        stage.next("sender: waiting for the heaps' records");
        let heaps_began = std::time::Instant::now();
        drop(back.heaps);
        if crate::heap_marks::on() {
            crate::heap_marks::heaps_waited(heaps_began.elapsed().as_nanos() as u64);
        }
        // The slots that waited for a texture's host copy, before the lists
        // that may read them run.
        crate::descriptor::make_waiting();
        split.part(15);
        stage.next("sender: sending");
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            lists.insert(0, Some(ahead));
            lists.push(Some(behind));
            firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        #[cfg(feature = "diagnostics")]
        if let Some([front, behind]) = self.span_lists() {
            lists.insert(0, Some(front));
            lists.push(Some(behind));
            firsts.iter_mut().for_each(|first| *first += 1);
        }
        let cuts: Vec<usize> = back.parts.iter().filter_map(|&n| firsts.get(n).copied()).collect();
        // SAFETY: closed lists; the fence is ours, and its value was given
        // to this submission under the submission lock. (A part whose lists
        // were all left out makes no call; the signal goes all the same.)
        let signalled = unsafe {
            skip::execute(&self.queue, &lists, &cuts);
            self.queue.Signal(&self.fence, back.fence)
        };
        awake::sent(&self.device);
        #[cfg(feature = "diagnostics")]
        crate::timeline::sent(sending, back.fence, stamp, two_queues::title_kind() == Some(two_queues::COMPUTE));
        self.card_sent();
        stage.next("sender: noting what is in the air");
        if let Err(e) = signalled {
            fail(format_args!("a submission sent ahead could not be followed by a signal ({e})"));
        }
        split.part(5);
        let after = std::time::Instant::now();
        {
            let mut line = line();
            line.joined(&back.declared, &back.texture_back_ranges);
            let Line { line: items, lists: flying, target, sending, .. } = &mut *line;
            *flying += back.order.len();
            *target = back.fence;
            items.push(Late::Run(Flight {
                number: back.number,
                fence: back.fence,
                lists: back.lists,
                order: back.order,
                card,
                back: back.declared,
                own: back.own,
                texture_back_ranges: back.texture_back_ranges,
            }));
            items.extend(back.writes.into_iter().map(|(at, what, bytes)| Late::Write(at, what, bytes)));
            if let Some(sending) = sending.take() {
                items.extend(sending.after);
            }
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        LINE_LANDED.notify_all();
        LINE_MOVED.notify_one();
        AFTER_SEND.fetch_add(after.elapsed().as_nanos() as u64, Ordering::Relaxed);
        count(SENDER_US, began.elapsed().as_micros() as u64);
    }
}

/// For the frame-rate line, with the switch on: [`STATS`] per frame.
pub(super) fn frame_line(frames: f64) {
    if !on() {
        return;
    }
    let n: [f64; 20] = std::array::from_fn(|i| STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let ms = |i: usize| n[i] / 1e3;
    tracing::info!(
        "submissions prepared ahead per frame (VICTORY_PREP_AHEAD=1): {:.1} sent by the sender thread ({:.1} ms of its work), \
         {:.1} of them prepared while the one before was still being sent; the preparing waited {:.2} ms for steps done on the \
         card (G1), {:.2} ms ahead of waits for landings (G2), {:.2} ms for the copies in the card's memory (G4), {:.2} ms for \
         the slot; not ahead, after {:.2} ms waiting for the sending: {:.1} waited for, {:.1} lists of ours, {:.1} asking memory \
         sizes, {:.1} with bottom-of-pipe writes told at once, {:.1} with a step of ours; other threads waited {:.2} ms for the \
         sending",
        n[SENT],
        ms(SENDER_US),
        n[OVERLAPPED],
        ms(WAIT_FLIGHTS),
        ms(WAIT_LANDINGS),
        ms(WAIT_CARD),
        ms(WAIT_SLOT),
        ms(WAIT_DRAIN),
        n[SERIAL_WAITED],
        n[SERIAL_OWN],
        n[SERIAL_SIZES],
        n[SERIAL_WRITES],
        n[SERIAL_RUN],
        ms(WAIT_OTHERS),
    );
    // The waits left, by gate and reason (G2 by what the wait for landings
    // was for), most first.
    let mut g2: Vec<(f64, f64, &str)> = (0..G2_BY_WHY.len())
        .map(|w| {
            let [count, us] = [0, 1].map(|i| G2_BY_WHY[w][i].swap(0, Ordering::Relaxed) as f64 / frames);
            (us / 1e3, count, why_name(w))
        })
        .filter(|g| g.1 > 0.0)
        .collect();
    g2.sort_by(|a, b| b.0.total_cmp(&a.0));
    let g2: Vec<String> = g2.iter().map(|(ms, count, why)| format!("{why} {ms:.2} ms in {count:.1}")).collect();
    tracing::info!(
        "prepared ahead, the gates' waits per frame{}: G1 (steps on the card) {:.2} ms; G2 (ahead of waits for landings) {:.2} ms [{}]; \
         G4 copies in the card's memory {:.2} ms, copies at their place {:.2} ms in {:.2}; the slot {:.2} ms; not ahead: waited-for \
         {:.2} ms, sent late {:.2} ms; steps planned beside a sending {:.1} ({:.1} with steps); refreshed beside its copies in the \
         card's memory {:.1}",
        if pipe() { " (VICTORY_PREP_AHEAD=2)" } else { "" },
        ms(WAIT_FLIGHTS),
        ms(WAIT_LANDINGS),
        if g2.is_empty() { "none".to_string() } else { g2.join(", ") },
        ms(WAIT_CARD),
        ms(WAIT_PLACED),
        n[WAITS_PLACED],
        ms(WAIT_SLOT),
        ms(WAIT_DRAIN_SYNC),
        ms(WAIT_DRAIN) - ms(WAIT_DRAIN_SYNC),
        n[PLANNED_BESIDE],
        n[STEPS_BESIDE],
        n[REFRESHED_BESIDE],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Things put in come out in order, one at a time, and a second put
    /// waits until the first has been taken.
    #[test]
    fn the_slot_hands_over_one_thing_at_a_time_in_order() {
        static SLOT: OneSlot<u32> = OneSlot::new();
        static TAKEN: AtomicU64 = AtomicU64::new(0);
        let putter = std::thread::spawn(|| {
            for i in 0..200 {
                SLOT.put(i);
                // Taken before this put came back, but for the last one:
                // never more than one waits.
                assert!(u64::from(i) <= TAKEN.load(Ordering::Acquire) + 1);
            }
        });
        for i in 0..200 {
            assert_eq!(SLOT.take(), i);
            TAKEN.fetch_add(1, Ordering::Release);
        }
        putter.join().unwrap();
        assert!(SLOT.slot.lock().unwrap().is_none());
    }

    /// The reasons a submission does not go ahead, in the order the sending
    /// looks at them.
    #[test]
    fn a_submission_goes_ahead_unless_something_after_it_waits() {
        assert_eq!(serial_why(false, false, true, false), None);
        // Writes told while they fly are not a reason.
        assert_eq!(serial_why(false, true, true, false), None);
        assert_eq!(serial_why(false, true, false, false), Some(SERIAL_WRITES));
        assert_eq!(serial_why(true, true, false, true), Some(SERIAL_WRITES));
        assert_eq!(serial_why(true, false, true, true), Some(SERIAL_SIZES));
        assert_eq!(serial_why(false, false, true, true), Some(SERIAL_RUN));
    }

    fn empty_line() -> Line {
        Line {
            line: Vec::new(),
            written: Vec::new(),
            narrow: Vec::new(),
            lists: 0,
            target: 0,
            settling: false,
            poke: false,
            landed: Vec::new(),
            in_hand: Vec::new(),
            landing: Vec::new(),
            sending: None,
        }
    }

    fn being_sent(written: Vec<(usize, usize)>) -> Sending {
        Sending {
            written,
            narrow: Vec::new(),
            writes: Vec::new(),
            lists: 3,
            own: false,
            card_done: false,
            placed: false,
            placed_in: Vec::new(),
            writers: Vec::new(),
            copied: Vec::new(),
            after: Vec::new(),
        }
    }

    /// What the submission being sent may write counts as the flights'
    /// (gate G1): joined with theirs, in order; nothing being sent leaves
    /// theirs as they are.
    #[test]
    fn what_is_being_sent_is_in_the_air() {
        let mut line = empty_line();
        line.written = vec![(0x100, 0x200), (0x800, 0x900)];
        assert_eq!(air_of(&line), line.written);
        assert!(!in_air(&line));
        line.sending = Some(being_sent(vec![(0x180, 0x300), (0x1000, 0x1100)]));
        assert_eq!(air_of(&line), vec![(0x100, 0x300), (0x800, 0x900), (0x1000, 0x1100)]);
        // Nothing in the line, something being sent: it flies.
        assert!(in_air(&line));
        assert!(touches(&air_of(&line), 0x1050, 0x1060));
    }

    /// The gates' bookkeeping: the slot's wait is for nothing being sent,
    /// G4's for the copies in the card's memory done or nothing being sent,
    /// G1's for nothing done on the card.
    #[test]
    fn the_gates_open_as_the_sending_goes_on() {
        let mut line = empty_line();
        assert!(past(&line, |_| false));
        line.sending = Some(being_sent(Vec::new()));
        assert!(!past(&line, |_| false));
        assert!(!past(&line, |s| s.card_done));
        assert!(past(&line, |s| !s.own));
        if let Some(s) = &mut line.sending {
            s.card_done = true;
            s.own = true;
        }
        assert!(past(&line, |s| s.card_done));
        assert!(!past(&line, |s| !s.own));
        assert!(!past(&line, |_| false));
        line.sending = None;
        assert!(past(&line, |s| s.card_done));
    }

    /// `VICTORY_PREP_AHEAD=2`'s G4: open beside a sending's copies in the
    /// card's memory, unless it has copies at their place, then until those
    /// are in the references.
    #[test]
    fn the_pipelines_g4_waits_only_for_copies_at_their_place() {
        let mut line = empty_line();
        assert!(past(&line, g4_open));
        line.sending = Some(being_sent(Vec::new()));
        assert!(past(&line, g4_open));
        if let Some(s) = &mut line.sending {
            s.placed = true;
        }
        assert!(!past(&line, g4_open));
        if let Some(s) = &mut line.sending {
            s.card_done = true;
        }
        assert!(past(&line, g4_open));
    }

    /// On the host, with `VICTORY_PREP_AHEAD=1 VICTORY_RELAY=2` set (else
    /// nothing is looked at): submissions sent ahead one after the other
    /// land in the order they were sent, each one's bottom-of-pipe writes
    /// after those before it, and a wait for everything waits for the one
    /// being sent too.
    #[test]
    fn submissions_prepared_ahead_land_in_order() {
        const N: usize = 48;
        static LAST: AtomicU64 = AtomicU64::new(0);
        static EACH: [AtomicU64; N + 1] = [const { AtomicU64::new(0) }; N + 1];
        let Some(host) = host() else {
            return;
        };
        if !on() {
            return;
        }
        let sent = STATS[SENT].load(Ordering::Relaxed);
        for i in 1..=N {
            let list = host.new_list().unwrap();
            list.defer_write(EACH[i].as_ptr().cast(), crate::queue::Written::Value(i as u64), 8);
            list.defer_write(LAST.as_ptr().cast(), crate::queue::Written::Value(i as u64), 8);
            list.close();
            host.execute_late(vec![crate::list::Detached::of(list)], vec![0]);
            // What has landed landed in order.
            let last = LAST.load(Ordering::Acquire) as usize;
            assert!(last <= i);
            assert!((1..=last).all(|j| EACH[j].load(Ordering::Acquire) == j as u64));
        }
        settle_now(WHY_SYNC);
        assert_eq!(LAST.load(Ordering::Acquire), N as u64);
        assert!((1..=N).all(|j| EACH[j].load(Ordering::Acquire) == j as u64));
        assert!(!sending());
        assert!(line().line.is_empty());
        assert!(STATS[SENT].load(Ordering::Relaxed) >= sent + N as u64);
    }

    /// A signal given while a submission is being sent goes behind it, not
    /// ahead of it into the line.
    #[test]
    fn a_signal_given_meanwhile_goes_behind_the_sending() {
        let mut line = empty_line();
        line.sending = Some(being_sent(Vec::new()));
        assert!(signal_into(&mut line, 0x40, 7));
        assert!(line.line.is_empty());
        assert!(matches!(line.sending.as_ref().unwrap().after[..], [Late::Signal(0x40, 7)]));
        // Nothing in the air: the caller sets it now.
        let mut line = empty_line();
        assert!(!signal_into(&mut line, 0x40, 8));
        assert!(line.line.is_empty());
    }
}
