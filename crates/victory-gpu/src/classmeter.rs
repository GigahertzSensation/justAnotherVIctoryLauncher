//! What keeping title memory and the card's copies alike costs, per frame,
//! by the class of the title memory involved (`VICTORY_CLASS_METER=1`; off
//! by default: a measurement, nothing changes).
//!
//! The costs: protection changes of guarded blocks (`VirtualProtect`, on
//! every thread that makes them: the guarding threads and the title's
//! threads whose writes fault and open a block) and the guards' protecting
//! and covering of a range (`crate::watch`'s `guard`, from its run of the
//! written blocks to the deferred protections made); the kernel's write
//! watch (`GetWriteWatch`: askings, time, 4 KiB pages reported); the checks
//! that a refresh would copy nothing (`Shadow::nothing_new`); the copies of
//! written bytes into the copies' CPU sides (`Shadow::update_free`: written
//! pages, and unwatched ranges whole); and the refreshes of textures'
//! staging (`Texture::refresh_now`, inclusive of its own askings and hashes).
//!
//! The classes, from what the layer knows of an address (nothing else of
//! the console's protection reaches it):
//! - `graphics`: below 4 GiB, the title's 32-bit graphics heap, the only
//!   title memory there (`crate::port`'s `LOW`);
//! - `wc`: in a region the title asked for write-combined (the console's
//!   0x400 protection bit, `shadow::title_memory_write_combined`);
//! - `views`: shown by views of physical pages the runtime mapped
//!   (`crate::inplace::title_memory_view`), streamed memory included;
//! - `other`: the rest, the coherent/cached CPU heaps among it (the layer
//!   is never told a cached heap from any other non-write-combined memory).
//!
//! An address whose books were being changed at the moment of the look
//! (their lock held for writing) counts as `other` and is counted apart.

use std::cell::Cell;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};
use std::time::Instant;

/// The classes' names, in their order.
const NAMES: [&str; CLASSES] = ["graphics", "wc", "views", "other"];
const CLASSES: usize = 4;
const GRAPHICS: usize = 0;
const WC: usize = 1;
const VIEWS: usize = 2;
const OTHER: usize = 3;

/// What each class's counters are.
const PROTECT_NS: usize = 0;
const PROTECTS: usize = 1;
const COVER_NS: usize = 2;
const COVERS: usize = 3;
const WATCH_NS: usize = 4;
const WATCHES: usize = 5;
const WATCH_PAGES: usize = 6;
const CHECK_NS: usize = 7;
const CHECKS: usize = 8;
const COPY_NS: usize = 9;
const COPIES: usize = 10;
const COPY_BYTES: usize = 11;
const TEX_NS: usize = 12;
const TEXES: usize = 13;
const TEX_BYTES: usize = 14;
const COSTS: usize = 15;

/// Since the last frame-rate line, by class.
static COUNTS: [[AtomicU64; COSTS]; CLASSES] = [const { [const { AtomicU64::new(0) }; COSTS] }; CLASSES];

/// The threads the timed work ran on (all but `VirtualProtect`'s):
/// `victory-submit`, the `victory-wide-*` helpers, other threads of ours
/// (`victory-*`), the title's and the runtime's.
const ROLES: [&str; 4] = ["victory-submit", "victory-wide helpers", "other victory threads", "title/runtime threads"];

/// Since the last frame-rate line, nanoseconds by thread role ([`ROLES`]).
static BY_ROLE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Since the last frame-rate line: looks whose books were busy.
static BUSY: AtomicU64 = AtomicU64::new(0);

/// 0 not read yet, 1 off, 2 on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether the meter is on (`VICTORY_CLASS_METER=1`): one relaxed load once
/// read.
#[inline]
pub(crate) fn on() -> bool {
    match STATE.load(Relaxed) {
        0 => read_switch(),
        s => s == 2,
    }
}

#[cold]
fn read_switch() -> bool {
    let on = std::env::var_os("VICTORY_CLASS_METER").is_some_and(|v| v == "1");
    STATE.store(if on { 2 } else { 1 }, Relaxed);
    if on {
        tracing::info!(
            "VICTORY_CLASS_METER=1: costs of keeping title memory alike with the card, by class (graphics, wc, views, other), on the frame-rate line"
        );
    }
    on
}

/// The class of the title memory at `at`. Never waits for a lock.
fn class_of(at: usize) -> usize {
    if (at as u64) < 1 << 32 {
        return GRAPHICS;
    }
    match crate::shadow::write_combined_at(at as u64) {
        Some(true) => return WC,
        Some(false) => {}
        None => {
            BUSY.fetch_add(1, Relaxed);
            return OTHER;
        }
    }
    match crate::inplace::viewed_at(at) {
        Some(true) => VIEWS,
        Some(false) => OTHER,
        None => {
            BUSY.fetch_add(1, Relaxed);
            OTHER
        }
    }
}

/// This thread's role ([`ROLES`]), found once.
fn role() -> usize {
    thread_local! {
        static ROLE: Cell<u8> = const { Cell::new(u8::MAX) };
    }
    ROLE.with(|r| {
        if r.get() == u8::MAX {
            let role = match std::thread::current().name() {
                Some("victory-submit") => 0,
                Some(n) if n.starts_with("victory-wide") => 1,
                Some(n) if n.starts_with("victory") => 2,
                _ => 3,
            };
            r.set(role);
        }
        r.get() as usize
    })
}

fn add(class: usize, what: usize, n: u64) {
    if n != 0 {
        COUNTS[class][what].fetch_add(n, Relaxed);
    }
}

/// One timed piece of work of the thread: its nanoseconds into `ns`, one
/// into `count`, `bytes` into `bytes_at`.
fn timed(at: usize, ns_at: usize, count: usize, bytes_at: Option<(usize, u64)>, since: Instant) {
    let ns = since.elapsed().as_nanos() as u64;
    let class = class_of(at);
    add(class, ns_at, ns);
    add(class, count, 1);
    if let Some((i, bytes)) = bytes_at {
        add(class, i, bytes);
    }
    BY_ROLE[role()].fetch_add(ns, Relaxed);
}

/// A `VirtualProtect` of guarded blocks at `at` took `ns` (any thread, a
/// fault handler's included: no thread role is looked up).
pub(crate) fn protected(at: usize, ns: u64) {
    let class = class_of(at);
    add(class, PROTECT_NS, ns);
    add(class, PROTECTS, 1);
}

/// The guards protected and covered the written blocks of a range at
/// `at`, from `since`.
pub(crate) fn covered(at: usize, since: Instant) {
    timed(at, COVER_NS, COVERS, None, since);
}

/// The kernel was asked about the writes of a range at `at` from `since`
/// and reported `pages` pages of 4 KiB.
pub(crate) fn watched(at: usize, since: Instant, pages: u64) {
    timed(at, WATCH_NS, WATCHES, Some((WATCH_PAGES, pages)), since);
}

/// A refresh was checked for nothing new at `at`, from `since`.
pub(crate) fn checked(at: usize, since: Instant) {
    timed(at, CHECK_NS, CHECKS, None, since);
}

/// Written bytes were copied into a copy's CPU side at `at`, `bytes` of
/// them, from `since` (no copy counted for none).
pub(crate) fn copied(at: usize, since: Instant, bytes: u64) {
    if bytes == 0 {
        let ns = since.elapsed().as_nanos() as u64;
        add(class_of(at), COPY_NS, ns);
        BY_ROLE[role()].fetch_add(ns, Relaxed);
        return;
    }
    timed(at, COPY_NS, COPIES, Some((COPY_BYTES, bytes)), since);
}

/// A texture's staging was refreshed from title memory at `at`, `bytes`
/// read, from `since`.
pub(crate) fn texture(at: usize, since: Instant, bytes: u64) {
    timed(at, TEX_NS, TEXES, Some((TEX_BYTES, bytes)), since);
}

/// The class meter's line, after the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let c: [[f64; COSTS]; CLASSES] =
        std::array::from_fn(|k| std::array::from_fn(|i| COUNTS[k][i].swap(0, Relaxed) as f64 / frames));
    let roles: [f64; 4] = std::array::from_fn(|i| BY_ROLE[i].swap(0, Relaxed) as f64 / 1e6 / frames);
    let busy = BUSY.swap(0, Relaxed) as f64 / frames;
    let parts: Vec<String> = (0..CLASSES)
        .map(|k| {
            let c = &c[k];
            format!(
                "{} guards {:.2} ms/{:.0} calls, covering {:.2} ms/{:.0}, watch {:.2} ms/{:.0} calls/{:.0} pages, checks {:.2} ms/{:.0}, copies {:.2} ms/{:.0}/{:.0} KB, textures {:.2} ms/{:.0}/{:.0} KB",
                NAMES[k],
                c[PROTECT_NS] / 1e6,
                c[PROTECTS],
                c[COVER_NS] / 1e6,
                c[COVERS],
                c[WATCH_NS] / 1e6,
                c[WATCHES],
                c[WATCH_PAGES],
                c[CHECK_NS] / 1e6,
                c[CHECKS],
                c[COPY_NS] / 1e6,
                c[COPIES],
                c[COPY_BYTES] / 1024.0,
                c[TEX_NS] / 1e6,
                c[TEXES],
                c[TEX_BYTES] / 1024.0,
            )
        })
        .collect();
    let threads: Vec<String> = ROLES.iter().zip(roles).map(|(name, ms)| format!("{name} {ms:.2} ms")).collect();
    tracing::info!(
        "class meter per frame: {}; timed work (all but guards' VirtualProtect, which is every thread's) by thread: {}; {busy:.1} looks counted as other with the books busy",
        parts.join("; "),
        threads.join(", "),
    );
}
