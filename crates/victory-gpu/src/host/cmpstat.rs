//! What our compare lists read, per frame (its counters), and `VICTORY_CMP_LESS=1`.
//!
//! The compare after a submission's lists ([`super::CARD_COMPARE`]) hashes
//! every 64 KiB piece of every range the submission's shaders may write,
//! in copies in the card's memory. The shader runs at the card's memory
//! speed (`card_compare_list_shapes` in indirect.rs: ~735 GB/s for a frame's
//! ~570 MB, the same in one dispatch per list as in 18; 16 or 32 loads in
//! flight a thread instead of 8 change nothing), so what it costs is the
//! bytes it reads. These counters say where those bytes come from: by why
//! the range is compared, by the copy's memory class and size, the copies
//! that take most, how many pieces a list meets twice, and how many of the
//! pieces compared turn out unchanged. The line goes out with every
//! frame-rate line when `VICTORY_CARD_METER=1` or `VICTORY_CMP_STATS=1`.
//!
//! `VICTORY_CMP_LESS=1` (off by default): a piece met a second time in the
//! same compare list (two declared ranges of a copy that share a 64 KiB
//! piece without overlapping) is hashed once; its other dwords in the
//! results get the first's dword before anything reads them. Same bytes,
//! same stored hash: in mode 1 the second pass gives the same dword; in
//! mode 2 (flights) it gives the first's flag or none (it may run after
//! the first stored), and the fetch takes the union of a plan's flags by
//! piece (`flagged_pieces`), which is the first's. Only between ranges
//! declared written (not looked at, not `lazy`'s), which take the same mode.

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use super::{CardPlan, CardRange};

/// Whether pieces met twice in a compare list are hashed once
/// (`VICTORY_CMP_LESS=1`).
pub(super) fn less() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_CMP_LESS").is_some_and(|v| v == "1");
        if on {
            tracing::info!("a piece met twice in a compare list is hashed once (VICTORY_CMP_LESS)");
        }
        on
    })
}

/// Whether the line is written (`VICTORY_CARD_METER=1` or
/// `VICTORY_CMP_STATS=1`).
fn shown() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::cardmeter::on() || std::env::var_os("VICTORY_CMP_STATS").is_some_and(|v| v == "1"))
}

/// Why a range is compared.
const WHY: [&str; 5] = ["part of a copy", "to the copy's end (root UAVs)", "whole copy", "looked at", "lazy"];
/// The copy's memory class (`Shadow::memory_class`).
const CLASS: [&str; 5] = ["watched", "not watched", "view window", "mapped", "write-combined"];
/// The copy's size.
const SIZE: [&str; 4] = ["<1 MB", "1-16 MB", "16-128 MB", ">=128 MB"];

fn why(r: &CardRange) -> usize {
    if r.picked {
        return 3;
    }
    if r.lazy {
        return 4;
    }
    let (start, len) = r.shadow.span();
    let (start, end) = (start as usize, (start + len) as usize);
    match (r.declared.0 <= start, r.declared.1 >= end) {
        (true, true) => 2,
        (false, true) => 1,
        _ => 0,
    }
}

fn size_class(len: u64) -> usize {
    match len >> 20 {
        0 => 0,
        1..16 => 1,
        16..128 => 2,
        _ => 3,
    }
}

/// Bytes the compare hashes of pieces `[i0, i1)` of a range.
fn bytes_of(r: &CardRange, i0: u32, i1: u32) -> u64 {
    if i0 >= i1 {
        return 0;
    }
    let piece = |i: u32| {
        let (a, b) = r.shadow.card_hashed(r.span.first + i);
        b.saturating_sub(a) as u64
    };
    if i1 - i0 == 1 {
        piece(i0)
    } else {
        piece(i0) + piece(i1 - 1) + u64::from(i1 - i0 - 2) * 65536
    }
}

#[derive(Default)]
struct Copy {
    start: u64,
    len: u64,
    class: usize,
    bytes: u64,
    pieces: u64,
    unchanged: u64,
    looked_at: u64,
    why: [u64; 5],
}

#[derive(Default)]
struct Frame {
    lists: u64,
    passes: u64,
    pieces: u64,
    bytes: u64,
    copies_in_lists: u64,
    met_pieces: u64,
    met_bytes: u64,
    why: [u64; 5],
    class: [u64; 5],
    size: [u64; 4],
    /// Results read: pieces compared, found unchanged.
    read: [u64; 2],
    copies: HashMap<u64, Copy>,
}

static FRAME: Mutex<Option<Frame>> = Mutex::new(None);

/// Declared by the title's views, whatever is compared after: root UAVs
/// (to the copy's end), table UAVs: bytes, ranges.
static DECLARED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Table UAVs left undeclared because the shader's stores cannot reach
/// them (`VICTORY_CMP_STORED`): bytes, views.
static NOT_STORED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A UAV of `len` bytes of `shadow` not declared written: the stage's
/// stores cannot reach it.
pub(crate) fn not_stored(_shadow: &std::sync::Arc<crate::shadow::Shadow>, len: u64) {
    NOT_STORED[0].fetch_add(len, Ordering::Relaxed);
    NOT_STORED[1].fetch_add(1, Ordering::Relaxed);
}

/// Views at least this big read as UAVs are counted by shader
/// ([`big_view`]).
pub(crate) const BIG_VIEW: u64 = 16 << 20;

/// Of UAVs of [`BIG_VIEW`] or more read by a table: per (copy, view
/// address, shader), how often, whether the shader can store at all, and
/// how often the view was declared written.
static BIG: Mutex<Option<HashMap<(u64, u64, String), ([u64; 3], String)>>> = Mutex::new(None);

/// A table UAV of `len` bytes at `address` of `shadow` was read by the
/// stage of shader `hash`; `stores`: the shader can store to buffers;
/// `declared`: the view is declared written.
pub(crate) fn big_view(
    shadow: &std::sync::Arc<crate::shadow::Shadow>,
    address: u64,
    _len: u64,
    hash: Option<&str>,
    stores: bool,
    declared: bool,
    reach: impl FnOnce() -> String,
) {
    if !shown() {
        return;
    }
    let mut big = BIG.lock().unwrap_or_else(|e| e.into_inner());
    let entry = big
        .get_or_insert_with(HashMap::new)
        .entry((shadow.id(), address, hash.unwrap_or("?").to_owned()))
        .or_insert_with(|| ([0; 3], reach()));
    entry.0[0] += 1;
    entry.0[1] += u64::from(stores);
    entry.0[2] += u64::from(declared);
}

/// A root UAV (`root`) or a UAV in a table declared `bytes` written.
pub(crate) fn declared(root: bool, bytes: u64) {
    let i = if root { 0 } else { 2 };
    DECLARED[i].fetch_add(bytes, Ordering::Relaxed);
    DECLARED[i + 1].fetch_add(1, Ordering::Relaxed);
}

/// A compare list was recorded: of `range`, pieces `[i0, i1)` were
/// dispatched (`runs` per range, in the plan's order of compared ranges),
/// and `met` pieces were left out as met already in the list.
pub(super) fn recorded(ranges: &[&CardRange], runs: &[Vec<(u32, u32)>], passes: u64, met: &[(usize, u32)]) {
    let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    let frame = frame.get_or_insert_with(Frame::default);
    frame.lists += 1;
    frame.passes += passes;
    let mut copies: Vec<u64> = Vec::new();
    for (r, runs) in ranges.iter().zip(runs) {
        let id = r.shadow.id();
        if !copies.contains(&id) {
            copies.push(id);
        }
        let (bytes, pieces) = runs
            .iter()
            .fold((0, 0), |(b, p), &(i0, i1)| (b + bytes_of(r, i0, i1), p + u64::from(i1.saturating_sub(i0))));
        let (start, len) = r.shadow.span();
        let class = r.shadow.memory_class().min(4);
        let why = why(r);
        frame.pieces += pieces;
        frame.bytes += bytes;
        frame.why[why] += bytes;
        frame.class[class] += bytes;
        frame.size[size_class(len)] += bytes;
        let copy = frame.copies.entry(id).or_insert_with(|| Copy { start, len, class, ..Default::default() });
        copy.bytes += bytes;
        copy.pieces += pieces;
        copy.why[why] += bytes;
    }
    frame.copies_in_lists += copies.len() as u64;
    for &(i, p) in met {
        frame.met_pieces += 1;
        frame.met_bytes += bytes_of(ranges[i], p, p + 1);
    }
}

/// The results of `plan`'s compare are read: of its compared ranges
/// (not those only looked at), the pieces hashed and those found
/// unchanged. Pieces given another's dword (`VICTORY_CMP_LESS`) count
/// under that one.
pub(super) fn results(plan: &CardPlan, differs: &[u32]) {
    let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
    let frame = frame.get_or_insert_with(Frame::default);
    for r in plan.ranges.iter().filter(|r| r.compared && !r.picked) {
        let (mut read, mut unchanged) = (0u64, 0u64);
        for p in 0..r.span.pieces {
            let at = r.at + p;
            if plan.aliases.binary_search_by_key(&at, |a| a.0).is_ok() {
                continue;
            }
            let Some(&d) = differs.get(at as usize) else {
                continue;
            };
            read += 1;
            if !super::torn::flagged(d) {
                unchanged += 1;
            }
        }
        frame.read[0] += read;
        frame.read[1] += unchanged;
        if let Some(copy) = frame.copies.get_mut(&r.shadow.id()) {
            copy.looked_at += read;
            copy.unchanged += unchanged;
        }
    }
}

/// With the frame-rate line: the counters per frame since the last one.
pub(super) fn line(frames: f64) {
    let taken = FRAME.lock().unwrap_or_else(|e| e.into_inner()).take();
    let declared: [u64; 4] = std::array::from_fn(|i| DECLARED[i].swap(0, Ordering::Relaxed));
    let not_stored: [u64; 2] = std::array::from_fn(|i| NOT_STORED[i].swap(0, Ordering::Relaxed));
    let big = BIG.lock().unwrap_or_else(|e| e.into_inner()).take();
    let Some(f) = taken else {
        return;
    };
    if !shown() || frames <= 0.0 {
        return;
    }
    big_line(big, frames);
    let mb = |b: u64| b as f64 / 1e6 / frames;
    let n = |c: u64| c as f64 / frames;
    let join = |names: &[&str], values: &[u64]| {
        names.iter().zip(values).map(|(name, &v)| format!("{name} {:.1}", mb(v))).collect::<Vec<_>>().join(", ")
    };
    let unchanged = if f.read[0] > 0 { 100.0 * f.read[1] as f64 / f.read[0] as f64 } else { 0.0 };
    tracing::info!(
        "our compares per frame (VICTORY_CMP_LESS={}): {:.1} lists, {:.0} passes, {:.0} pieces, {:.1} MB read \
         ({:.1} copies a list); met twice in a list: {:.0} pieces {:.1} MB ({}); results read: {:.0} pieces, {unchanged:.1} % \
         unchanged; MB by why: {}; MB by memory: {}; MB by copy size: {}; declared written: root UAVs {:.1} MB in {:.0}, \
         table UAVs {:.1} MB in {:.0}; not declared, no store reaches them (VICTORY_CMP_STORED={}): {:.1} MB in {:.0}          (storing programs whose reach is known so far: {}, not known: {})",
        u8::from(less()),
        n(f.lists),
        n(f.passes),
        n(f.pieces),
        mb(f.bytes),
        if f.lists > 0 { f.copies_in_lists as f64 / f.lists as f64 } else { 0.0 },
        n(f.met_pieces),
        mb(f.met_bytes),
        if less() { "left out" } else { "hashed again" },
        n(f.read[0]),
        join(&WHY, &f.why),
        join(&CLASS, &f.class),
        join(&SIZE, &f.size),
        mb(declared[0]),
        n(declared[1]),
        mb(declared[2]),
        n(declared[3]),
        u8::from(crate::draw::stored_views()),
        mb(not_stored[0]),
        n(not_stored[1]),
        crate::pipeline::STORED_KNOWN[1].load(Ordering::Relaxed),
        crate::pipeline::STORED_KNOWN[0].load(Ordering::Relaxed),
    );
    let mut copies: Vec<(&u64, &Copy)> = f.copies.iter().collect();
    copies.sort_unstable_by(|a, b| b.1.bytes.cmp(&a.1.bytes));
    let top: Vec<String> = copies
        .iter()
        .take(6)
        .map(|(id, c)| {
            let most = (0..5).max_by_key(|&i| c.why[i]).unwrap_or(0);
            format!(
                "#{id} {:#x} {:.1} MB {}: {:.1} MB in {:.0} pieces, {:.0} % unchanged, mostly {}",
                c.start,
                c.len as f64 / 1e6,
                CLASS[c.class],
                mb(c.bytes),
                n(c.pieces),
                if c.looked_at > 0 { 100.0 * c.unchanged as f64 / c.looked_at as f64 } else { 0.0 },
                WHY[most]
            )
        })
        .collect();
    tracing::info!("copies our compares read most per frame ({} copies): {}", copies.len(), top.join("; "));
}

/// The big table UAVs read, per frame, by view and shader (top 12).
fn big_line(big: Option<HashMap<(u64, u64, String), ([u64; 3], String)>>, frames: f64) {
    let Some(big) = big else {
        return;
    };
    let mut rows: Vec<_> = big.into_iter().collect();
    rows.sort_unstable_by(|a, b| b.1.0[0].cmp(&a.1.0[0]));
    let shown: Vec<String> = rows
        .iter()
        .take(12)
        .map(|((copy, address, hash), ([n, stores, declared], reach))| {
            format!(
                "#{copy} at {address:#x} by {hash}: {:.1} reads, {:.1} by a storing shader, {:.1} declared written ({reach})",
                *n as f64 / frames,
                *stores as f64 / frames,
                *declared as f64 / frames
            )
        })
        .collect();
    tracing::info!(
        "big table UAVs (16 MB and more) read per frame, by copy, view and shader ({} kinds): {}",
        rows.len(),
        shown.join("; ")
    );
}

/// Of the compared ranges of a plan, in order: the runs of pieces to
/// dispatch, and the pieces met already in the list as (range index,
/// piece, the dword it takes). With `less` off every range is one run.
pub(super) fn plan_runs(ranges: &[&CardRange], less: bool) -> (Vec<Vec<(u32, u32)>>, Vec<(usize, u32, u32)>) {
    let keys: Vec<Key> = ranges
        .iter()
        .map(|r| Key {
            alone: !less || r.picked || r.lazy,
            copy: std::sync::Arc::as_ptr(&r.shadow) as usize,
            first: r.span.first,
            pieces: r.span.pieces,
            at: r.at,
        })
        .collect();
    split(&keys)
}

/// A compared range as [`split`] takes it.
struct Key {
    /// Hashed whole, and not met by others.
    alone: bool,
    copy: usize,
    first: u32,
    pieces: u32,
    /// Its first piece's dword in the results.
    at: u32,
}

fn split(ranges: &[Key]) -> (Vec<Vec<(u32, u32)>>, Vec<(usize, u32, u32)>) {
    let mut runs = Vec::with_capacity(ranges.len());
    let mut met = Vec::new();
    let mut first: HashMap<(usize, u32), u32> = HashMap::new();
    for (i, r) in ranges.iter().enumerate() {
        if r.alone {
            runs.push(vec![(0, r.pieces)]);
            continue;
        }
        let mut own: Vec<(u32, u32)> = Vec::new();
        for p in 0..r.pieces {
            match first.entry((r.copy, r.first + p)) {
                std::collections::hash_map::Entry::Occupied(e) => met.push((i, p, *e.get())),
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(r.at + p);
                    match own.last_mut() {
                        Some(last) if last.1 == p => last.1 = p + 1,
                        _ => own.push((p, p + 1)),
                    }
                }
            }
        }
        runs.push(own);
    }
    (runs, met)
}

#[cfg(test)]
mod tests {
    use super::{Key, split};

    /// Each piece of a copy is hashed once in a list; a piece met again
    /// takes the dword of its first hash; ranges hashed alone are whole and
    /// met by nobody.
    #[test]
    fn pieces_met_twice_are_hashed_once() {
        let key = |alone, copy, first, pieces, at| Key { alone, copy, first, pieces, at };
        let ranges = [
            key(false, 1, 10, 3, 0),  // pieces 10, 11, 12: dwords 0..3
            key(false, 1, 12, 3, 3),  // 12 met (dword 2), 13, 14: dwords 4, 5
            key(false, 2, 12, 1, 6),  // another copy: its own
            key(true, 1, 11, 2, 7),   // alone: whole, not met
            key(false, 1, 9, 7, 9),   // 9, then 10..14 met, then 15
            key(false, 1, 14, 1, 16), // all met
        ];
        let (runs, met) = split(&ranges);
        assert_eq!(runs, vec![vec![(0, 3)], vec![(1, 3)], vec![(0, 1)], vec![(0, 2)], vec![(0, 1), (6, 7)], vec![]]);
        assert_eq!(met, vec![(1, 0, 2), (4, 1, 0), (4, 2, 1), (4, 3, 2), (4, 4, 4), (4, 5, 5), (5, 0, 5)]);
        // Every piece of every range is hashed or met, once.
        for (i, r) in ranges.iter().enumerate() {
            let hashed: u32 = runs[i].iter().map(|(a, b)| b - a).sum();
            let met = met.iter().filter(|m| m.0 == i).count() as u32;
            assert_eq!(hashed + met, r.pieces, "range {i}");
        }
    }

    #[test]
    fn size_classes() {
        assert_eq!(super::size_class(0), 0);
        assert_eq!(super::size_class((1 << 20) - 1), 0);
        assert_eq!(super::size_class(1 << 20), 1);
        assert_eq!(super::size_class(16 << 20), 2);
        assert_eq!(super::size_class(174 << 20), 3);
    }
}
