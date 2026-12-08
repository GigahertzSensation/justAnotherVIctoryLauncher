//! Where the time of the title's `CopyPageMappings` goes
//! (`crate::queue::copy_page_mappings`, mapping through `victory-hle`'s
//! `xmem::map_aliases`): one call took 2.4 s of a frame in an area load,
//! on the CPU.
//!
//! The time of a call is split in parts ([`part`]): our books of where the
//! title sees its pages ([`Part::Books`]), telling the GPU side's watchers of
//! the change ([`Part::Telling`]; the books of the GPU side's views inside it
//! count as books), the host's calls ([`Part::Host`]) and the waits for the
//! books' write locks ([`Part::Lock`]: the write-fault, landing and
//! DirectStorage threads read the books; a wait for them is not the books'
//! own cost). With the timeline (`VICTORY_TIMELINE`) each part is a span of
//! the call's thread; with `VICTORY_COPYMAP_LOG=1` (off by default) each call
//! is counted, and one over [`SLOW_MS`] is logged with its ranges, pages, the
//! longest list of addresses of one page a take-out met in each of the books,
//! the entries looked at for take-outs, the time of each part (its own: a
//! part inside another is not counted in that one) and of the rest (the lock
//! of `xmem`'s views kept in the books alone, the wait for the change of
//! mapping, `lift_thread`, the loops).
//!
//! Only the calling thread is looked at: with views of the host's and
//! `VICTORY_MAP_THREADS` above 1 (`xmem`'s `change`, `pool::all`) part of
//! the host's calls run on the mapping threads, not counted, and the
//! caller's wait for them is in the rest. (The run measured, with
//! `VICTORY_SOFT_VIEWS=copies`, maps on the caller alone.)
//!
//! Off (neither on): a part is a load of a flag or two, with no clock read
//! and nothing counted.
//!
//! The title's `XMemMapPhysicalPages` (`victory-hle`'s `xmem::map_pages`)
//! is looked at the same way, by the timeline alone ([`map_pages_call`]):
//! its parts are spans named `XMemMapPhysicalPages: ...`. Steps ([`step`])
//! are spans and nothing else, in either call: the waits for the change of
//! mapping and for the views, the unmapping and the mapping again, and ray
//! tracing's books of what the title frees (`crate::hwrt`) with the waits for
//! their locks. A step is never counted: in a counted call its time stays
//! in the part it is in. Each lock is taken before the work after it begins
//! (its wait is a step of its own). In a build without `diagnostics` a step
//! is nothing.

use std::cell::Cell;
use std::time::Instant;

/// A call slower than this is logged (milliseconds).
pub const SLOW_MS: f64 = 20.0;

/// Whether calls are counted and slow ones logged (`VICTORY_COPYMAP_LOG=1`;
/// off by default), read once.
pub fn log_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_COPYMAP_LOG").is_ok_and(|v| v == "1"))
}

fn timeline_on() -> bool {
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::timeline::on()
    }
    #[cfg(not(all(windows, feature = "diagnostics")))]
    {
        false
    }
}

/// A part of a call's time.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Part {
    /// Our books of where the title sees its pages: `xmem`'s `Shown`, the
    /// GPU side's views (`crate::inplace`).
    Books = 0,
    /// The `title_memory_*` calls: the watchers, texture readback, ports,
    /// ray tracing.
    Telling = 1,
    /// The host's calls: splitting and joining placeholders, mapping and
    /// unmapping views, `VirtualQuery`.
    Host = 2,
    /// Waits for the books' write locks (`xmem`'s `SHOWN`, the GPU side's
    /// `VIEWS`).
    Lock = 3,
}

/// The rest of a call (none of the parts).
const OTHER: usize = 4;

/// The parts' names, by the call they are in ([`Of`]).
const NAMES: [[&str; 4]; 2] = [
    [
        "copy mappings: books",
        "copy mappings: telling the GPU side",
        "copy mappings: host calls",
        "copy mappings: lock",
    ],
    [
        "XMemMapPhysicalPages: books",
        "XMemMapPhysicalPages: telling the GPU side",
        "XMemMapPhysicalPages: host calls",
        "XMemMapPhysicalPages: books lock",
    ],
];

/// The title's call looked at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Of {
    CopyPageMappings = 0,
    MapPages = 1,
}

/// A step of a call: a span of the timeline and nothing else ([`step`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Step {
    /// The wait for the change of mapping (`crate::title_memory_remapping`:
    /// every read of title memory in place ends first).
    MappingLock = 0,
    /// The wait for `xmem`'s views (`PHYSICAL`).
    PhysicalLock = 1,
    /// Unmapping what was there.
    Unmapping = 2,
    /// Mapping the new runs (views, commits, books).
    Mapping = 3,
    /// Ray tracing's books of what was there (`crate::hwrt`): structures and
    /// index buffers kept for the addresses freed.
    Freed = 4,
    /// The waits for those books' locks.
    FreedLock = 5,
}

const STEPS: [[&str; 6]; 2] = [
    [
        "copy mappings: MAPPING lock",
        "copy mappings: PHYSICAL lock",
        "copy mappings: unmapping",
        "copy mappings: mapping",
        "copy mappings: ray tracing's books",
        "copy mappings: ray tracing's locks",
    ],
    [
        "XMemMapPhysicalPages: MAPPING lock",
        "XMemMapPhysicalPages: PHYSICAL lock",
        "XMemMapPhysicalPages: unmapping",
        "XMemMapPhysicalPages: mapping",
        "XMemMapPhysicalPages: ray tracing's books",
        "XMemMapPhysicalPages: ray tracing's locks",
    ],
];

/// What this thread's call under way has counted.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Counts {
    /// Ranges by kind (0 a run of pool pages, 1 one page repeated, 2 unmapped).
    pub ranges: [u32; 3],
    pub pages: u64,
    /// The longest list of addresses of one page a take-out met: in `xmem`'s
    /// books, in the GPU side's views.
    pub longest: [usize; 2],
    /// Entries looked at by take-outs, both books.
    pub scanned: u64,
    /// Each part's own time, and the rest's.
    pub nanos: [u64; 5],
}

thread_local! {
    /// The call of the title's under way on this thread: [`NONE`], looked at
    /// by the timeline alone ([`SPANS`]), or counted too ([`COUNTED`]).
    static CALL: Cell<u8> = const { Cell::new(NONE) };
    /// Which call it is ([`Of`]).
    static OF: Cell<u8> = const { Cell::new(Of::CopyPageMappings as u8) };
    /// The part the thread is in ([`OTHER`]: none) and since when (counted).
    static IN: Cell<(usize, Option<Instant>)> = const { Cell::new((OTHER, None)) };
    static COUNTS: Cell<Counts> = Cell::new(Counts::default());
}

const NONE: u8 = 0;
const SPANS: u8 = 1;
const COUNTED: u8 = 2;

/// Whether anything may be looked at: a flag or two (a call of the title's
/// on this thread is asked only then).
#[inline]
fn maybe() -> bool {
    log_on() || timeline_on() || cfg!(test)
}

/// Adds the time since the current part began to it; now the time.
fn charge(now: Instant) {
    IN.with(|cell| {
        let (part, since) = cell.get();
        if let Some(since) = since {
            COUNTS.with(|c| {
                let mut counts = c.get();
                counts.nanos[part] += now.saturating_duration_since(since).as_nanos() as u64;
                c.set(counts);
            });
        }
        cell.set((part, Some(now)));
    });
}

/// While it lives, the thread is in a part (see [`part`]).
pub struct In {
    _span: Option<crate::timeline::Span>,
    /// The part it was in before; `None`: nothing is looked at.
    before: Option<usize>,
    counted: bool,
}

/// The thread is in `part` until what comes back is dropped (in a call of
/// the title's that is looked at; else nothing).
#[inline]
pub fn part(part: Part) -> In {
    let call = if maybe() { CALL.with(Cell::get) } else { NONE };
    if call == NONE {
        return In { _span: None, before: None, counted: false };
    }
    let counted = call == COUNTED;
    let before = IN.with(|cell| cell.get().0);
    if counted {
        charge(Instant::now());
    }
    IN.with(|cell| cell.set((part as usize, cell.get().1)));
    In { _span: Some(crate::timeline::span(part_name(part))), before: Some(before), counted }
}

/// The name of `part` in the call under way on this thread.
fn part_name(part: Part) -> &'static str {
    NAMES[usize::from(OF.with(Cell::get))][part as usize]
}

/// A span of `step` while the timeline records, in a call of the title's
/// that is looked at; else (and always in a build without `diagnostics`)
/// nothing. Never counted.
#[inline]
pub fn step(step: Step) -> Option<crate::timeline::Span> {
    if !cfg!(all(windows, feature = "diagnostics")) || !timeline_on() {
        return None;
    }
    step_name(step).map(crate::timeline::span)
}

/// The name of `step` in the call under way on this thread, if any.
fn step_name(step: Step) -> Option<&'static str> {
    (CALL.with(Cell::get) != NONE).then(|| STEPS[usize::from(OF.with(Cell::get))][step as usize])
}

impl Drop for In {
    fn drop(&mut self) {
        if let Some(before) = self.before {
            if self.counted {
                charge(Instant::now());
            }
            IN.with(|cell| cell.set((before, cell.get().1)));
        }
    }
}

/// A take-out from a list of `len` addresses of one page that looked at
/// `scanned` entries: in `xmem`'s books (`shown`), else in the GPU side's.
#[inline]
pub fn took_out(shown: bool, len: usize, scanned: usize) {
    if !maybe() || CALL.with(Cell::get) != COUNTED {
        return;
    }
    COUNTS.with(|c| {
        let mut counts = c.get();
        let longest = &mut counts.longest[usize::from(!shown)];
        *longest = (*longest).max(len);
        counts.scanned += scanned as u64;
        c.set(counts);
    });
}

/// A call of the title's under way on this thread (see [`call`],
/// [`map_pages_call`]).
pub struct Call {
    /// When it began (counted).
    began: Option<Instant>,
    /// Whether it is looked at (and must be let go of).
    watched: bool,
}

/// The title's `CopyPageMappings` begins on this thread: its parts are
/// looked at until what comes back is dropped.
pub(crate) fn call() -> Call {
    call_as(log_on(), timeline_on())
}

/// The title's `XMemMapPhysicalPages` begins on this thread: while the
/// timeline records, its parts and steps are spans until what comes back is
/// dropped. Never counted; nothing inside a call looked at already. In a
/// build without `diagnostics`, nothing.
pub fn map_pages_call() -> Call {
    let spans = cfg!(all(windows, feature = "diagnostics")) && timeline_on();
    map_pages_as(spans)
}

fn map_pages_as(spans: bool) -> Call {
    if !spans || CALL.with(Cell::get) != NONE {
        return Call { began: None, watched: false };
    }
    call_of(Of::MapPages, false, true)
}

/// [`call`], counted (`log`) and with spans (`spans`) or not.
fn call_as(log: bool, spans: bool) -> Call {
    call_of(Of::CopyPageMappings, log, spans)
}

/// A call `of`, counted (`log`) and with spans (`spans`) or not.
fn call_of(of: Of, log: bool, spans: bool) -> Call {
    if !log && !spans {
        return Call { began: None, watched: false };
    }
    OF.with(|c| c.set(of as u8));
    CALL.with(|c| c.set(if log { COUNTED } else { SPANS }));
    COUNTS.with(|c| c.set(Counts::default()));
    let began = log.then(Instant::now);
    IN.with(|cell| cell.set((OTHER, began)));
    Call { began, watched: true }
}

impl Call {
    /// A range of `kind` of `pages` pages.
    #[inline]
    pub(crate) fn range(&mut self, kind: u32, pages: u32) {
        if self.began.is_none() {
            return;
        }
        COUNTS.with(|c| {
            let mut counts = c.get();
            if let Some(n) = counts.ranges.get_mut(kind as usize) {
                *n += 1;
                counts.pages += u64::from(pages);
            }
            c.set(counts);
        });
    }

    /// The call is over: its time and counts (counted).
    fn over(&mut self) -> Option<(f64, Counts)> {
        if !std::mem::take(&mut self.watched) {
            return None;
        }
        CALL.with(|c| c.set(NONE));
        let began = self.began?;
        let now = Instant::now();
        charge(now);
        IN.with(|cell| cell.set((OTHER, None)));
        Some((now.saturating_duration_since(began).as_secs_f64() * 1e3, COUNTS.with(Cell::get)))
    }
}

impl Drop for Call {
    fn drop(&mut self) {
        if let Some((ms, counts)) = self.over()
            && ms > SLOW_MS
        {
            tracing::info!("{}", line(ms, &counts));
        }
    }
}

/// The log line of a call of `ms` milliseconds.
pub fn line(ms: f64, c: &Counts) -> String {
    let part = |p: Part| c.nanos[p as usize] as f64 / 1e6;
    format!(
        "CopyPageMappings (VICTORY_COPYMAP_LOG=1): {ms:.1} ms, ranges {}/{}/{}, pages {}, longest list {} (shown) / {} (views), \
         entries scanned {}; books {:.1} ms, telling the GPU side {:.1} ms, host calls {:.1} ms; lock waits {:.1} ms, rest {:.1} ms",
        c.ranges[0],
        c.ranges[1],
        c.ranges[2],
        c.pages,
        c.longest[0],
        c.longest[1],
        c.scanned,
        part(Part::Books),
        part(Part::Telling),
        part(Part::Host),
        part(Part::Lock),
        c.nanos[OTHER] as f64 / 1e6,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_line_says_what_was_counted() {
        let counts = Counts {
            ranges: [2, 9, 1],
            pages: 4000,
            longest: [31_000, 30_500],
            scanned: 1_200_000,
            nanos: [300_000_000, 50_000_000, 2_000_000, 4_000_000, 201_040_000],
        };
        assert_eq!(
            line(557.04, &counts),
            "CopyPageMappings (VICTORY_COPYMAP_LOG=1): 557.0 ms, ranges 2/9/1, pages 4000, longest list 31000 (shown) / 30500 (views), \
             entries scanned 1200000; books 300.0 ms, telling the GPU side 50.0 ms, host calls 2.0 ms; lock waits 4.0 ms, rest 201.0 ms"
        );
    }

    /// Outside a call a part counts nothing.
    #[test]
    fn outside_a_call_nothing_is_counted() {
        COUNTS.with(|c| c.set(Counts::default()));
        {
            let _p = part(Part::Books);
            took_out(true, 100, 100);
        }
        assert_eq!(COUNTS.with(Cell::get), Counts::default());
        // A call looked at by the timeline alone counts nothing either.
        let mut call = call_as(false, true);
        call.range(1, 50);
        {
            let _p = part(Part::Books);
            took_out(true, 100, 100);
        }
        assert_eq!(call.over(), None);
        assert_eq!(COUNTS.with(Cell::get), Counts::default());
    }

    /// A step has the name of the call it is in, and none outside one; a
    /// call of `XMemMapPhysicalPages` is never counted, and not looked at
    /// inside a call looked at already.
    #[test]
    fn steps_and_parts_are_named_by_their_call() {
        assert_eq!(step_name(Step::Freed), None);
        let mut copies = call_as(false, true);
        assert_eq!(step_name(Step::Freed), Some("copy mappings: ray tracing's books"));
        assert_eq!(part_name(Part::Lock), "copy mappings: lock");
        // Inside a copy of mappings, a mapping call is not looked at apart.
        let mut inside = map_pages_as(true);
        assert_eq!(step_name(Step::Unmapping), Some("copy mappings: unmapping"));
        assert_eq!(inside.over(), None);
        assert_eq!(step_name(Step::FreedLock), Some("copy mappings: ray tracing's locks"));
        assert_eq!(copies.over(), None);
        assert_eq!(step_name(Step::Freed), None);

        // Not recording: nothing.
        let mut off = map_pages_as(false);
        assert_eq!(step_name(Step::MappingLock), None);
        assert_eq!(off.over(), None);

        COUNTS.with(|c| c.set(Counts::default()));
        let mut call = map_pages_as(true);
        for (step, name) in [
            (Step::MappingLock, "XMemMapPhysicalPages: MAPPING lock"),
            (Step::PhysicalLock, "XMemMapPhysicalPages: PHYSICAL lock"),
            (Step::Unmapping, "XMemMapPhysicalPages: unmapping"),
            (Step::Mapping, "XMemMapPhysicalPages: mapping"),
            (Step::Freed, "XMemMapPhysicalPages: ray tracing's books"),
            (Step::FreedLock, "XMemMapPhysicalPages: ray tracing's locks"),
        ] {
            assert_eq!(step_name(step), Some(name));
        }
        assert_eq!(part_name(Part::Telling), "XMemMapPhysicalPages: telling the GPU side");
        assert_eq!(part_name(Part::Lock), "XMemMapPhysicalPages: books lock");
        {
            let _books = part(Part::Books);
            took_out(true, 100, 100);
        }
        call.range(0, 10);
        // Spans alone: nothing counted, nothing to log.
        assert_eq!(call.over(), None);
        assert_eq!(COUNTS.with(Cell::get), Counts::default());
        assert_eq!(step_name(Step::Freed), None);
        // A copy of mappings after it has its own names again.
        let mut copies = call_as(false, true);
        assert_eq!(part_name(Part::Books), "copy mappings: books");
        assert_eq!(copies.over(), None);
    }

    /// Counted: ranges, pages, the longest lists, entries looked at, and each
    /// part's own time (books inside telling count as books alone).
    #[test]
    fn a_counted_call_splits_its_time() {
        let wait = |ms: u64| std::thread::sleep(std::time::Duration::from_millis(ms));
        let mut call = call_as(true, false);
        call.range(0, 3);
        call.range(1, 40);
        call.range(1, 2);
        call.range(2, 5);
        call.range(3, 7);
        {
            let _telling = part(Part::Telling);
            wait(30);
            {
                let _books = part(Part::Books);
                took_out(false, 500, 500);
                wait(60);
            }
            wait(30);
        }
        {
            let _books = part(Part::Books);
            took_out(true, 900, 900);
            took_out(true, 20, 1);
        }
        {
            let _host = part(Part::Host);
            wait(20);
        }
        {
            let _lock = part(Part::Lock);
            wait(10);
        }
        let (ms, counts) = call.over().expect("counted");
        assert_eq!(counts.ranges, [1, 2, 1]);
        assert_eq!(counts.pages, 50);
        assert_eq!(counts.longest, [900, 500]);
        assert_eq!(counts.scanned, 1401);
        let part_ms = |p: usize| counts.nanos[p] as f64 / 1e6;
        // (Lower bounds: a busy machine oversleeps, never undersleeps.)
        assert!(part_ms(Part::Books as usize) >= 60.0, "{counts:?}");
        assert!(part_ms(Part::Telling as usize) >= 60.0, "{counts:?}");
        assert!(part_ms(Part::Host as usize) >= 20.0, "{counts:?}");
        assert!(part_ms(Part::Lock as usize) >= 10.0, "{counts:?}");
        let sum: u64 = counts.nanos.iter().sum();
        // Each moment in one part alone: the books inside telling are not
        // counted twice.
        assert!((sum as f64 / 1e6 - ms).abs() < 1.0, "the parts and the rest make the call: {counts:?}, {ms}");
        // Over: nothing more is counted.
        took_out(true, 5000, 5000);
        assert_eq!(COUNTS.with(Cell::get).longest, [900, 500]);
    }
}
