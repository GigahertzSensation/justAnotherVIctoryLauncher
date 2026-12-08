//! `VICTORY_CMP_BOUNDS=1`: the compare after a submission hashes only the
//! pieces shaders marked (off by default).
//!
//! The constants heap (copy #1, 174 MiB) is declared written through a
//! table UAV by programs that really store into it (`buffer_atomic_add`,
//! `buffer_store_dword`), so it was hashed whole about 13 times a frame
//! (2.0-2.4 GB, 99-100% unchanged). With the switch, a buffer store or
//! atomic of a translated program through a table entry it names exactly
//! (`victory_shader::stored::touchable`) sets, before it writes, a bit per
//! 64 KiB piece of the copy its bytes lie in (`SLOT_TOUCHED`, a buffer of
//! ours in the card's memory). The compare then hashes a piece only if its
//! bit is set; a piece whose bit is clear writes what a compare that found
//! it unchanged writes: the stored hash, folded, without the flag, and
//! (mode 2) the same hash stored again. After the compares, the bits of the
//! copies compared are cleared, in our own list.
//!
//! Exactness. A piece's result differs from the full compare's only if its
//! bytes differ from what its stored hash was made of while no bit says so.
//! That cannot happen when:
//! - every write of the submission to the copy is declared through a
//!   bounded table entry (any other declaration of the copy in the
//!   submission, a root view, title memory by address, a copy, a view
//!   picked by index, an entry a store reaches some other way, has the copy
//!   compared whole: [`HostList`]'s `unbounded`, [`Host::card_before`]);
//! - every store through such an entry marks ([`victory_shader::stored`]:
//!   only entries all of whose stores are plain buffer stores or atomics
//!   from that entry's descriptor; a store whose bytes the translation
//!   cannot say marks the copy's "whole" dword);
//! - the stored hashes are those of the bytes at the submission's start
//!   ([`Region::in_step`]: after a whole rehash, or a compare that stored
//!   the hashes of every piece; lost with a compare that does not store
//!   (mode 1), a declared range left uncompared, or a copy `lazy` holds
//!   pieces of). Only compares that store their hashes (mode 2, the relay's
//!   flights) are bounded.
//!
//! What no declaration says (a GPU write nobody declared) is outside the
//! model either way: the full compare saw it only when another declaration
//! of the same copy happened to cover it. `VICTORY_CMP_BOUNDS=2` checks
//! that in a run: every compare hashes in full as without the switch, and
//! counts the pieces it found changed while their bit was clear ("missed",
//! which must stay 0).
//!
//! The translated programs change (the marks), so their cache entries are
//! told apart by the switch (`shader_cache.rs`); the pipeline library keeps
//! pipelines by name, so a run with the switch wants a `VICTORY_CACHE_DIR`
//! of its own.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use windows::Win32::Graphics::Direct3D12::*;

use super::HostList;
use crate::shadow::Shadow;

/// Dwords at the start of the buffer: the compare's counters (pieces it
/// left as they were, pieces it hashed, and with `2` pieces changed while
/// unmarked and pieces checked so).
const COUNTERS: u32 = 64;
/// How far past its first dword a mark may land: a store's byte is 32 bits,
/// a dword holds the bits of 32 pieces of 64 KiB.
const REACH: u32 = 1 << (32 - 16 - 5);
/// The first bit's dword of the sink: what views that are not bounded mark
/// lands there and is never looked at.
const SINK: u32 = COUNTERS + 1;
/// Where copies' regions begin.
const REGIONS: u32 = SINK + REACH;
/// Dwords for copies' regions: bits for 8M pieces, 512 GiB of copies.
const ROOM: u32 = 1 << 18;
/// `VICTORY_CMP_BOUNDS_SITES=1`: where the sites' counters begin (four
/// dwords a site), past every mark: first those of programs the host gave
/// no place (never read), then the programs' ([`register_sites`]).
const SITES: u32 = REGIONS + ROOM + REACH;
/// The sites' sink, in dwords.
const SITE_SINK: u32 = 4 * victory_shader::emit::TOUCH_SITES_MOST;
/// Dwords for the programs' sites: 64K sites.
const SITE_ROOM: u32 = 1 << 18;
/// The buffer, in dwords: no mark lands past it (root views have no size).
const DWORDS: u32 = SITES + SITE_SINK + SITE_ROOM;

/// `VICTORY_CMP_BOUNDS`: 0 off, 1 on, 2 on and checked.
fn level() -> u32 {
    static LEVEL: OnceLock<u32> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let level = match std::env::var("VICTORY_CMP_BOUNDS").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            _ => 0,
        };
        if level != 0 {
            tracing::info!(
                level,
                "VICTORY_CMP_BOUNDS: stores mark the 64 KiB pieces they write; the compare hashes only those{}",
                if level == 2 { " (checked: every piece is hashed, unmarked changes counted)" } else { "" }
            );
        }
        level
    })
}

/// Whether the switch is on (either level); the shaders mark either way.
pub(crate) fn on() -> bool {
    level() != 0
}

/// With `2`: compares hash in full and count what the bits missed.
pub(crate) fn checked() -> bool {
    level() == 2
}

/// `VICTORY_CMP_BOUNDS_SITES=1` with the switch: the marking stores count
/// per site (`victory_shader::emit::cmp_bounds_sites`), and the line names
/// the sites that set the most bits.
pub(crate) fn sites_on() -> bool {
    on() && victory_shader::emit::cmp_bounds_sites()
}

/// Dwords of counters copied out: the compare's, then with the sites the
/// sites' (from [`SITES`] on).
fn counter_dwords() -> u32 {
    if sites_on() { COUNTERS + SITE_SINK + SITE_ROOM } else { COUNTERS }
}

thread_local! {
    /// While a bounded declaration is made ([`declaring_bounded`]).
    static BOUNDED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `f` (a declaration through `Shadow::gpu_writes`) as a bounded one: its
/// copy is not marked unbounded for the list.
pub(crate) fn declaring_bounded<R>(f: impl FnOnce() -> R) -> R {
    BOUNDED.set(true);
    let r = f();
    BOUNDED.set(false);
    r
}

/// Whether the declaration being made is bounded.
pub(crate) fn bounded_now() -> bool {
    BOUNDED.get()
}

/// Our buffers: the bits (the card's memory), and where the compare's
/// counters are copied for us to read (PC memory, mapped).
struct Buffers {
    bits: ID3D12Resource,
    bits_gpu: u64,
    // (Kept: the mapping lives as long as it.)
    _counters: ID3D12Resource,
    counters_gpu: u64,
    counters_at: usize,
}

// SAFETY: D3D12 objects (free-threaded) and a persistent mapping.
unsafe impl Send for Buffers {}
// SAFETY: as above; the mapping is only read.
unsafe impl Sync for Buffers {}

fn buffers() -> Option<&'static Buffers> {
    static MADE: OnceLock<Option<Buffers>> = OnceLock::new();
    MADE.get_or_init(|| {
        let host = super::host()?;
        // Zeroed (a committed buffer).
        let bits = host.uav_buffer(u64::from(DWORDS) * 4)?;
        super::name(&bits, || "card compare: pieces shaders marked".into());
        let (counters, at) = host.shared_buffer(u64::from(counter_dwords()) * 4)?;
        super::name(&counters, || "card compare: counters of the marked pieces".into());
        // SAFETY: a fresh mapping of that many bytes.
        unsafe { std::ptr::write_bytes(at, 0, counter_dwords() as usize * 4) };
        // SAFETY: live buffers.
        let (bits_gpu, counters_gpu) = unsafe { (bits.GetGPUVirtualAddress(), counters.GetGPUVirtualAddress()) };
        Some(Buffers { bits, bits_gpu, _counters: counters, counters_gpu, counters_at: at as usize })
    })
    .as_ref()
}

/// The bits' buffer for the root UAV `SLOT_TOUCHED`, and for the compare.
pub(crate) fn bits() -> Option<(&'static ID3D12Resource, u64)> {
    buffers().map(|b| (&b.bits, b.bits_gpu))
}

/// Where the compare's counters are copied to.
pub(crate) fn counters_gpu() -> Option<u64> {
    buffers().map(|b| b.counters_gpu)
}

/// The dwords of a copy: its "whole" dword, then a bit per piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    /// The first bit's dword.
    pub(crate) base: u32,
    /// Dwords of bits.
    pub(crate) dwords: u32,
    /// The stored hashes are those of the copy's bytes (see the module).
    pub(crate) in_step: bool,
}

struct Regions {
    next: u32,
    by_copy: HashMap<usize, (Weak<Shadow>, u64, Region)>,
}

static REGIONS_OF: Mutex<Option<Regions>> = Mutex::new(None);

/// Dwords of bits for a copy of `len` bytes from `start` on.
fn dwords_for(start: u64, len: u64) -> u32 {
    let pieces = ((start % 65536) + len).div_ceil(65536);
    u32::try_from(pieces.div_ceil(32)).unwrap_or(u32::MAX)
}

/// The region of `shadow`, made if it has none (`None` when the room is
/// taken).
fn region_of(shadow: &Arc<Shadow>, make: bool) -> Option<Region> {
    let mut all = REGIONS_OF.lock().unwrap_or_else(|e| e.into_inner());
    let all = all.get_or_insert_with(|| Regions { next: REGIONS, by_copy: HashMap::new() });
    let key = Arc::as_ptr(shadow) as usize;
    let (start, len) = shadow.span();
    let dwords = dwords_for(start, len);
    if let Some((weak, made_len, region)) = all.by_copy.get_mut(&key) {
        // (An address compare alone: a copy gone leaves its address to the
        // next one.)
        if weak.strong_count() > 0 && weak.ptr_eq(&Arc::downgrade(shadow)) && *made_len == len {
            return Some(*region);
        }
        if !make {
            return None;
        }
        // Another copy at the address of one that is gone: the same dwords
        // if they are enough, their bits as they are (a bit set says hash,
        // never the other way), the hashes not in step.
        if dwords <= region.dwords {
            *weak = Arc::downgrade(shadow);
            *made_len = len;
            region.in_step = false;
            return Some(*region);
        }
        all.by_copy.remove(&key);
    }
    if !make {
        return None;
    }
    let end = all.next.checked_add(dwords + 1)?;
    if end > REGIONS + ROOM {
        static SAID: OnceLock<()> = OnceLock::new();
        SAID.get_or_init(|| tracing::warn!("VICTORY_CMP_BOUNDS: no room for more copies' pieces; the rest are compared whole"));
        return None;
    }
    let region = Region { base: all.next + 1, dwords, in_step: false };
    all.next = end;
    all.by_copy.insert(key, (Arc::downgrade(shadow), len, region));
    Some(region)
}

/// For a bounded view of `len` bytes of `shadow` at title address
/// `address`: the dword of its copy's "whole" dword (the bits follow it)
/// and the bytes from the 64 KiB the copy begins in to the view (the
/// shader's two words). `None` if
/// it cannot be bounded: the copy is not in the card's memory, the view
/// is not inside it, or there is no room.
pub(crate) fn words_for(shadow: &Arc<Shadow>, address: u64, len: u64) -> Option<(u32, u32)> {
    if !on() || !shadow.carded() {
        return None;
    }
    buffers()?;
    let (start, size) = shadow.span();
    let from = start & !0xFFFF;
    let skew = address.checked_sub(from)?;
    if address < start || address - start + len > size || skew + len > u64::from(u32::MAX) {
        return None;
    }
    let region = region_of(shadow, true)?;
    Some((region.base - 1, skew as u32))
}

/// The words of a view that is not bounded: the sink.
pub(crate) fn sink() -> (u32, u32) {
    (SINK - 1, 0)
}

/// `shadow`'s region, if it has one.
pub(crate) fn region(shadow: &Arc<Shadow>) -> Option<Region> {
    region_of(shadow, false)
}

/// Whether the stored hashes of `shadow` are those of its bytes.
pub(crate) fn set_in_step(shadow: &Arc<Shadow>, in_step: bool) {
    let mut all = REGIONS_OF.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(all) = all.as_mut()
        && let Some((weak, _, region)) = all.by_copy.get_mut(&(Arc::as_ptr(shadow) as usize))
        && weak.ptr_eq(&Arc::downgrade(shadow))
    {
        region.in_step = in_step;
    }
}

/// The copies the lists of a submission declared written other than through
/// a bounded entry (by `Arc` address).
pub(crate) fn unbounded(runs: &[&HostList]) -> Vec<usize> {
    if !on() {
        return Vec::new();
    }
    let mut all: Vec<usize> = Vec::new();
    for list in runs {
        all.extend(list.deferred().unbounded.iter().copied());
    }
    all.sort_unstable();
    all.dedup();
    all
}

/// The programs' sites ([`register_sites`]): the next free dword from
/// [`SITES`] + [`SITE_SINK`], and per program its first dword, hash and
/// sites (code offset, instruction).
struct Sites {
    next: u32,
    programs: Vec<(u32, String, Vec<(usize, &'static str)>)>,
}

static SITES_OF: Mutex<Sites> = Mutex::new(Sites { next: 0, programs: Vec::new() });

/// The dword of the first counter of the sites of the program `hash`
/// (`victory_shader::stored::touch_sites`), for `USER_TOUCHED + 2`; the
/// sink when the switch is off, it has none, or there is no room.
pub(crate) fn register_sites(hash: &str, mut sites: Vec<(usize, &'static str)>) -> u32 {
    if !sites_on() || sites.is_empty() {
        return SITES;
    }
    sites.truncate(victory_shader::emit::TOUCH_SITES_MOST as usize);
    let mut all = SITES_OF.lock().unwrap_or_else(|e| e.into_inner());
    let dwords = 4 * sites.len() as u32;
    if all.next + dwords > SITE_ROOM {
        return SITES;
    }
    let first = SITES + SITE_SINK + all.next;
    all.next += dwords;
    all.programs.push((first, hash.to_owned(), sites));
    first
}

/// Where programs the host gave no place count (`USER_TOUCHED + 2`).
pub(crate) fn site_sink() -> u32 {
    SITES
}

/// Counters since the last line: views bound bounded, declarations made
/// bounded and not, copies compared bounded and whole, ranges; ranges
/// compared whole by why ([`WHY_FIRST`] on); lists that cleared bits.
pub(crate) static COUNTS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];
pub(crate) const BOUND_VIEWS: usize = 0;
pub(crate) const DECLARED_BOUNDED: usize = 1;
pub(crate) const DECLARED_NOT: usize = 2;
pub(crate) const RANGES_BOUNDED: usize = 3;
pub(crate) const RANGES_WHOLE: usize = 4;
pub(crate) const BYTES_BOUNDED: usize = 5;
/// Why a compared range was compared whole: its compare does not store
/// (mode 1: not a flight, or a picked view's range), ...
pub(crate) const WHY_MODE: usize = 6;
/// ... `lazy` holds the range or pieces of the copy, ...
pub(crate) const WHY_LAZY: usize = 7;
/// ... the copy has no region (no bounded view of it was bound, or no
/// room), ...
pub(crate) const WHY_NO_REGION: usize = 8;
/// ... the submission declared it written other than bounded, ...
pub(crate) const WHY_UNBOUNDED: usize = 9;
/// ... a view picked by index wrote it, ...
pub(crate) const WHY_PICKED: usize = 10;
/// ... or its stored hashes are not in step ([`Region::in_step`]).
pub(crate) const WHY_NOT_IN_STEP: usize = 11;
pub(crate) const CLEARS: usize = 12;
const WHY_NAMES: [&str; 6] = ["mode 1", "lazy", "no region", "unbounded", "picked", "not in step"];

/// The line: per frame, what was bounded, and the compare's counters
/// (pieces left as they were, hashed; with `2`, missed of checked).
pub(crate) fn line(frames: f64) -> Option<String> {
    if !on() {
        return None;
    }
    static LAST: Mutex<[u64; 8]> = Mutex::new([0; 8]);
    let now: [u64; 8] = match buffers() {
        // SAFETY: inside the mapping; the card writes it, a torn value is
        // only a count.
        Some(b) => std::array::from_fn(|i| unsafe { u64::from((b.counters_at as *const u32).add(i).read_volatile()) }),
        None => [0; 8],
    };
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let d: [u64; 8] = std::array::from_fn(|i| now[i].wrapping_sub(last[i]) & 0xFFFF_FFFF);
    *last = now;
    let f = frames.max(1.0);
    let c: [u64; 13] = std::array::from_fn(|i| COUNTS[i].swap(0, Ordering::Relaxed));
    let why: Vec<String> = WHY_NAMES
        .iter()
        .enumerate()
        .filter(|&(i, _)| c[WHY_MODE + i] != 0)
        .map(|(i, name)| format!("{name} {:.1}", c[WHY_MODE + i] as f64 / f))
        .collect();
    let mut line = format!(
        "CMP_BOUNDS per frame: bounded views bound {:.1}, declarations bounded {:.1} / not {:.1}, lists {:.1}, ranges bounded {:.1} ({:.1} MB) / whole {:.1} ({}); pieces left {:.0} ({:.1} MB not hashed), hashed {:.0}",
        c[BOUND_VIEWS] as f64 / f,
        c[DECLARED_BOUNDED] as f64 / f,
        c[DECLARED_NOT] as f64 / f,
        c[CLEARS] as f64 / f,
        c[RANGES_BOUNDED] as f64 / f,
        c[BYTES_BOUNDED] as f64 / f / 1e6,
        c[RANGES_WHOLE] as f64 / f,
        if why.is_empty() { "-".to_owned() } else { why.join(", ") },
        d[0] as f64 / f,
        d[0] as f64 * 65536.0 / f / 1e6,
        d[1] as f64 / f,
    );
    line.push_str(&format!(
        " (for the \"whole\" dword {:.0}, for bits {:.0}); at the clears: bits set {:.0}, \"whole\" dwords set {:.1}",
        d[4] as f64 / f,
        d[5] as f64 / f,
        d[6] as f64 / f,
        d[7] as f64 / f,
    ));
    if checked() {
        line.push_str(&format!(", checked: missed {} of {} unmarked pieces", d[2], d[3]));
    }
    if sites_on() {
        line.push_str(&sites_line(f));
    }
    Some(line)
}

/// With the sites: per frame, the writes of marking stores, those that
/// changed what they wrote over, and bits set, in all and for the sites
/// that set the most bits (program hash, code offset, instruction).
fn sites_line(f: f64) -> String {
    static LAST: Mutex<Vec<u32>> = Mutex::new(Vec::new());
    let Some(b) = buffers() else {
        return String::new();
    };
    let all = SITES_OF.lock().unwrap_or_else(|e| e.into_inner());
    let n = (SITE_SINK + all.next) as usize;
    // SAFETY: inside the mapping (`counter_dwords`); a torn value is only a count.
    let now: Vec<u32> =
        (0..n).map(|i| unsafe { (b.counters_at as *const u32).add(COUNTERS as usize + i).read_volatile() }).collect();
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    last.resize(n, 0);
    let d: Vec<u64> = now.iter().zip(last.iter()).map(|(a, b)| u64::from(a.wrapping_sub(*b))).collect();
    *last = now;
    let mut top: Vec<(u64, u64, u64, &str, usize, &str)> = Vec::new();
    let mut total = [0u64; 3];
    for (first, hash, sites) in &all.programs {
        for (k, &(offset, name)) in sites.iter().enumerate() {
            let at = (first - SITES) as usize + 4 * k;
            let (w, ch, bits) = (d[at], d[at + 1], d[at + 2]);
            total[0] += w;
            total[1] += ch;
            total[2] += bits;
            if w != 0 {
                top.push((bits, w, ch, hash.as_str(), offset, name));
            }
        }
    }
    top.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
    let pct = |ch: u64, w: u64| if w == 0 { 0.0 } else { 100.0 * ch as f64 / w as f64 };
    let mut s = format!(
        "\nCMP_BOUNDS sites per frame: writes {:.0}, changed {:.0} ({:.1}%), bits set {:.0}; most bits:",
        total[0] as f64 / f,
        total[1] as f64 / f,
        pct(total[1], total[0]),
        total[2] as f64 / f
    );
    for (bits, w, ch, hash, offset, name) in top.iter().take(16) {
        s.push_str(&format!(
            " {hash}@{offset:#x} {name} writes {:.0} changed {:.1}% bits {:.1};",
            *w as f64 / f,
            pct(*ch, *w),
            *bits as f64 / f
        ));
    }
    s
}

/// [`super::CARD_COMPARE`] with the bits: 8 constants (the 6, then the
/// byte of the copy's "whole" dword and the bounds: 0 none, 1 hash only
/// marked pieces, 2 hash all and count), `u2` the bits, `u3` where the
/// counters go. `compare` 3 clears `pieces` dwords from that byte on and
/// copies the counters out.
pub(crate) fn compare_source() -> String {
    let source = super::CARD_COMPARE;
    let mut s = source.replace(
        "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)",
        "RootConstants(num32BitConstants=8, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2), UAV(u3)",
    );
    s = s.replace(
        "\n};\nByteAddressBuffer now",
        "\n    uint marks;    // the byte of the copy's \"whole\" dword; its bits follow
    uint bounds;   // 0: every piece; 1: only the marked; 2: every piece, unmarked changes counted
};
RWByteAddressBuffer touched : register(u2);
RWByteAddressBuffer counters : register(u3);
ByteAddressBuffer now",
    );
    s = s.replace(
        "    uint piece = first + id.x;\n",
        "    if (compare == 4u) {
        uint i = id.x * 64u + thread;
        if (i < pieces) counters.Store(out_at + i * 4u, touched.Load(marks + i * 4u));
        return;
    }
    if (compare == 3u) {
        uint i = id.x * 64u + thread;
        if (i < pieces) {
            // What the clear finds: bits set, and \"whole\" dwords set (counters 6, 7).
            uint was = touched.Load(marks + i * 4u);
            if (was != 0u) touched.InterlockedAdd(i == 0u ? 28u : 24u, i == 0u ? 1u : countbits(was));
            touched.Store(marks + i * 4u, 0u);
        }
        if (id.x == 0u && thread < 8u) counters.Store(thread * 4u, touched.Load(thread * 4u));
        return;
    }
    uint piece = first + id.x;
    bool unmarked = false;
    uint whole = 0u;
    if (bounds != 0u) {
        whole = touched.Load(marks);
        uint bit = (touched.Load(marks + 4u + (piece >> 5u) * 4u) >> (piece & 31u)) & 1u;
        unmarked = whole == 0u && bit == 0u;
    }
    bool skip = unmarked && bounds == 1u;
",
    );
    s = s.replace("    uint at = lo + thread * 16u;\n", "    uint at = skip ? hi : lo + thread * 16u;\n");
    s = s.replace(
        "    if (compare != 0u) {\n",
        "    // Unmarked: what a compare that found the piece unchanged writes.
    if (skip) h = hashes.Load4(piece * 16u);
    if (bounds != 0u) touched.InterlockedAdd(skip ? 0u : 4u, 1u);
    // Why a marked piece is hashed: its copy's \"whole\" dword (counter 4) or its bit (5).
    if (bounds != 0u && !unmarked) touched.InterlockedAdd(whole != 0u ? 16u : 20u, 1u);
    if (bounds == 2u && unmarked) {
        touched.InterlockedAdd(12u, 1u);
        if (any(h != hashes.Load4(piece * 16u))) touched.InterlockedAdd(8u, 1u);
    }
    if (compare != 0u) {\n",
    );
    debug_assert!(s.matches("touched").count() >= 8, "the compare's source changed under the bounds");
    s
}

/// `VICTORY_CMP_COMPACT=1` (with the bounds, not checked): bounded ranges
/// are compared by [`compact_source`], a piece per thread (off by default).
pub(crate) fn compact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on() && !checked() && std::env::var_os("VICTORY_CMP_COMPACT").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_CMP_COMPACT: bounded compares look at 64 pieces a group, and hash the marked ones together");
        }
        on
    })
}

/// The bounded compare (`bounds` 1) with a piece per thread: a group of 64
/// looks at 64 pieces' bits, writes for each unmarked one what
/// [`compare_source`] writes for it (its stored hash, folded, no flag; the
/// same hash stored again needs no store), and then hashes the marked ones
/// one after the other, all 64 threads on each, with the very code of
/// [`super::CARD_COMPARE`] (taken from it here): the same hashes, flags and
/// stores. The same root signature and constants as [`compare_source`];
/// `ceil(pieces / 64)` groups ([`compact_pass`]).
///
/// Where the bounded compare starts a group of 64 threads per piece, ~2,800
/// for the heap in every list though only some 17 of its pieces are marked,
/// this starts one per 64 pieces.
pub(crate) fn compact_source() -> String {
    let bounded = compare_source();
    let full = super::CARD_COMPARE;
    let cut = |s: &str, from: &str, to: &str| -> String {
        let a = s.find(from).unwrap_or_else(|| panic!("the compare's source has no {from:?}"));
        let b = a + s[a..].find(to).unwrap_or_else(|| panic!("the compare's source has no {to:?}"));
        s[a..b].to_owned()
    };
    // Declarations (the bounded compare's constants and buffers).
    let head = cut(&bounded, "#define RS", "[RootSignature(RS)]");
    // A piece's hash, by all 64 threads: from its byte range to `parts`.
    let hash = cut(full, "    uint lo = piece * 65536u;", "    parts[thread] = h;\n");
    // Thread 0: the 64 parts folded, and what the compare writes.
    let tail_from = full.find("    h = parts[0];").expect("the compare's fold");
    let tail_to = full.rfind('}').expect("the compare's end");
    let tail = full[tail_from..tail_to].to_owned();
    assert_eq!(tail.matches("out_at + id.x * 4u").count(), 1, "the compare's result is written once");
    let tail = tail.replace("out_at + id.x * 4u", "out_at + slot * 4u");
    format!(
        "{head}groupshared uint marked[64];
groupshared uint counts[2];   // marked, left
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {{
    if (thread == 0u) {{ counts[0] = 0u; counts[1] = 0u; }}
    GroupMemoryBarrierWithGroupSync();
    uint whole = touched.Load(marks);
    {{
        uint slot = id.x * 64u + thread;
        if (slot < pieces) {{
            uint piece = first + slot;
            uint bit = (touched.Load(marks + 4u + (piece >> 5u) * 4u) >> (piece & 31u)) & 1u;
            if (whole == 0u && bit == 0u) {{
                // What a compare that found the piece unchanged writes.
                uint4 h = hashes.Load4(piece * 16u);
                if (compare != 0u) {{
                    uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
                    differs.Store(out_at + slot * 4u, folded << 1u);
                }}
                InterlockedAdd(counts[1], 1u);
            }} else {{
                uint k;
                InterlockedAdd(counts[0], 1u, k);
                marked[k] = slot;
            }}
        }}
    }}
    GroupMemoryBarrierWithGroupSync();
    uint n = counts[0];
    [loop]
    for (uint m = 0u; m < n; ++m) {{
        uint slot = marked[m];
        uint piece = first + slot;
{hash}        parts[thread] = h;
        GroupMemoryBarrierWithGroupSync();
        if (thread == 0u) {{
{tail}        }}
        GroupMemoryBarrierWithGroupSync();
    }}
    if (thread == 0u) {{
        if (counts[1] != 0u) touched.InterlockedAdd(0u, counts[1]);
        // Hashed, and why: the copy's \"whole\" dword (counter 4) or bits (5).
        if (n != 0u) {{
            touched.InterlockedAdd(4u, n);
            touched.InterlockedAdd(whole != 0u ? 16u : 20u, n);
        }}
    }}
}}
"
    )
}

/// One pass of [`compact_source`]: as [`pass`] (bounds 1), a group per 64
/// pieces.
///
/// # Safety
/// As [`pass`], with the compact compare's pipeline set.
pub(crate) unsafe fn compact_pass(list: &ID3D12GraphicsCommandList, span: &crate::shadow::CardSpan, size: u32, at: u32, mode: u32, marks: u32) {
    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0;
    while done < span.pieces {
        let n = (span.pieces - done).min(MOST);
        let constants = [span.first + done, span.skew, size, n, (at + done) * 4, mode, marks, 1];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
            list.Dispatch(n.div_ceil(64), 1, 1);
        }
        done += n;
    }
}

/// One pass of the bounded compare ([`compare_source`]): as
/// `super::card_pass`, with the copy's region (`marks`: the byte of its
/// "whole" dword) and the bounds.
///
/// # Safety
/// The list is open with the bounded compare's root signature, pipeline and
/// buffers set, and the pieces lie in the buffer.
pub(crate) unsafe fn pass(
    list: &ID3D12GraphicsCommandList,
    span: &crate::shadow::CardSpan,
    size: u32,
    at: u32,
    mode: u32,
    marks: u32,
    bounds: u32,
) {
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0;
    while done < span.pieces {
        let n = (span.pieces - done).min(MOST);
        let constants = [span.first + done, span.skew, size, n, (at + done) * 4, mode, marks, bounds];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
    }
}

/// After the compares: the bits of `regions` cleared, and the counters
/// copied out.
///
/// # Safety
/// As [`pass`].
pub(crate) unsafe fn clear(list: &ID3D12GraphicsCommandList, regions: &[Region]) {
    // (A region of none: the counters alone.)
    let mut all: Vec<(u32, u32)> = regions.iter().map(|r| (r.base - 1, r.dwords + 1)).collect();
    if all.is_empty() {
        all.push((SINK, 0));
    }
    COUNTS[CLEARS].fetch_add(1, Ordering::Relaxed);
    for (from, dwords) in all {
        let groups = dwords.div_ceil(64).max(1);
        let constants = [0u32, 0, 0, dwords, 0, 3, from * 4, 0];
        // SAFETY: the caller's.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
            list.Dispatch(groups, 1, 1);
        }
    }
    if sites_on() {
        // The sites' counters copied out as they are (the line takes
        // differences; they only grow).
        let dwords = SITE_SINK + SITES_OF.lock().unwrap_or_else(|e| e.into_inner()).next;
        let constants = [0u32, 0, 0, dwords, COUNTERS * 4, 4, SITES * 4, 0];
        // SAFETY: the caller's; the counters' buffer holds `counter_dwords`.
        unsafe {
            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
            list.Dispatch(dwords.div_ceil(64), 1, 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn regions_hold_every_mark_a_byte_can_make() {
        // A store's byte is 32 bits: its mark lands at most REACH dwords past
        // the "whole" one, inside the buffer from any region and the sink,
        // and from dword 0 (user data the host did not fill) short of every
        // region.
        assert_eq!((u64::from(u32::MAX) >> 16) >> 5, u64::from(REACH - 1));
        assert!(SINK + REACH <= REGIONS);
        assert!(1 + REACH <= REGIONS);
        assert_eq!(sink().0, SINK - 1);
        assert!(REGIONS + ROOM + REACH <= SITES);
        // A site's counters, from the sink or a program's place, lie inside.
        assert!(SITES + SITE_SINK + SITE_ROOM <= DWORDS);
        assert!(site_sink() + 4 * victory_shader::emit::TOUCH_SITES_MOST <= SITES + SITE_SINK);
        // (The sink's "whole" dword, before its bits, is past the four counters.)
        assert!(SINK - 1 >= 4);
        // The heap: 182,452,224 bytes at 0x2d0c0000: 2,784 pieces, 87 dwords;
        // a byte later, 2,785 pieces and 88 dwords.
        assert_eq!(dwords_for(0x2d0c_0000, 182_452_224), 87);
        assert_eq!(dwords_for(0x2d0c_0001, 182_452_224), 88);
        assert_eq!(dwords_for(0x2d0c_fff0, 32), 1);
        assert_eq!(dwords_for(0x2d0c_fff0, 17), 1);
    }

    #[test]
    fn the_bounded_compare_is_the_compare_with_a_few_lines_more() {
        let s = compare_source();
        for needle in [
            "num32BitConstants=8",
            "RWByteAddressBuffer touched : register(u2)",
            "uint marks;",
            "if (compare == 3u)",
            "if (compare == 4u)",
            "if (bounds != 0u) touched.InterlockedAdd(skip ? 0u : 4u, 1u);",
            "uint at = skip ? hi : lo + thread * 16u;",
            "if (skip) h = hashes.Load4(piece * 16u);",
        ] {
            assert!(s.contains(needle), "{needle}");
        }
    }
}
