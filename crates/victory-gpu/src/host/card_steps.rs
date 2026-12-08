//! Steps of a submission that read title memory flights in the air may
//! still write, done on the card in the flights' order instead of on the
//! CPU after a wait for them (`VICTORY_CARD_STEPS`, see [`stage`]).

use std::sync::Arc;

use super::*;
use crate::shadow::Shadow;

/// The stage (`VICTORY_CARD_STEPS`; off by default): `1` constant buffers
/// of descriptor tables (`Step::Fill` with a slot of its own), `2` the
/// title's buffer copies (`Step::Copy`) too, with the steps of the same
/// submission that depend on them. Only with the relay's second stage
/// (`relay_exact`).
///
/// Why: eleven dispatches a frame (the skinning passes, in two early
/// submissions) write through a view of the title's whole 174 MB heap, at
/// places they read out of job records in buffers: no bound of what they
/// write is known before they ran (frame capture replay2: 17af15c4015cb4b6,
/// 55679a0547649d0b, 89d08e561897d4e5, fdd56d97a806bcca and three more,
/// all through one view at offset 5920 of the title's bindless table). The
/// title's ring of constants lies in the same heap. One constant buffer of
/// 480 bytes and one copy of 20 KiB a frame, at a new place of the ring
/// each time, waited for these passes to land: 25-30 ms of a 105 ms frame,
/// the submitting thread standing (run record-1; with `VICTORY_FILL_TITLE=1`
/// in run relaycopy-1 the copy alone took over the wait).
///
/// What is done: a list of ours goes to the card in front of the
/// submission's lists, in the same call. It copies the bytes read from the
/// host copy that the flights write into a buffer of ours, and from there
/// to the destination's host copy (a copy), or the fill's descriptor slot
/// is pointed at that buffer (a fill; the slot is the fill's alone, the
/// root signatures say such descriptors are volatile, and the list that
/// names it has not gone to the card).
///
/// Why that is the value the CPU would have read after the wait. After the
/// wait title memory holds, for every byte read, what the title wrote, or
/// what the last of the flights that wrote it wrote (the landings put it
/// there, in order). The host copy on the card holds the same when our list
/// runs: every flight that may write one of these bytes writes this same
/// host copy ([`holder`]: a write through another host copy, a read-back
/// or a value written behind a flight there, and the old wait is taken),
/// they are all ahead of our list on the queue, and the title's own bytes
/// are brought up to date by a refresh step of our list, which is prepared
/// like any other list's (also under flights' declared writes:
/// `stale_under_flights`, which settles if it cannot). Nothing of this
/// submission writes these bytes earlier than our list: the steps are done
/// in front of all its lists in either case, and among themselves in the
/// order they stand in wherever one depends on another: [`plan`] takes
/// every copy and fill of the submission that writes what a taken one
/// reads or writes, or reads what a taken one writes. Every draw that
/// reads a buffer view of the heap relies on the same refresh and the same
/// order; what is new is only that a constant buffer and a copy do too.
/// Where a page is not mapped the host copy may hold other bytes than the
/// CPU's copy would have left: refused.
///
/// For a copy's destination our list declares a shader write, exactly the
/// bytes copied, after a refresh of them: from there on it is what any
/// shader's write is. The relay compares, and puts what changed into title
/// memory before the title is told anything of this flight (its
/// bottom-of-pipe writes and fences come after, in order); CPU steps of
/// later submissions that read it find it declared and wait, or are done
/// here. Refused: a step of the submission that cannot be taken (a texture,
/// vertices expanded, a fill of memory of another kind) reads the
/// destination behind the copy, or a refresh brings another host copy of it
/// up to date ([`plan`], [`elsewhere`]). While such a copy is in the air a
/// submission that refreshes another host copy of its destination, or
/// reads it in a step that is not checked otherwise, waits for it
/// ([`copied_read`]); with the copy done on the CPU it was there at once.
///
/// What stage 2 does not see: code of ours that reads title memory away
/// from a submission's steps (the pass over textures picked by index, while
/// a list is recorded). With the CPU's copy such a read of the destination
/// found the bytes at once; now it finds them when the flight has landed.
/// The landing tells the guards (`crate::watch::landing`), so a texture
/// made from older bytes is made again. This is why stage 2 is its own.
pub(super) fn stage() -> u32 {
    static STAGE: OnceLock<u32> = OnceLock::new();
    *STAGE.get_or_init(|| match std::env::var("VICTORY_CARD_STEPS").ok().as_deref() {
        Some("1") => 1,
        Some("2") => 2,
        _ => 0,
    })
}

/// Whether a copy at its place in a list ([`place`]) is only in the way of
/// what is done on the card in front of the lists if that stands behind it in
/// them (`VICTORY_PLACED_ORDER=1`; off: wherever it stands), and a
/// submission where it does is cut behind the copy's list ([`cut_for`]). Off:
/// the case did not come up once in runs submit-1 to submit-3, so it has only
/// its tests behind it.
///
/// The fills of constant buffers read the title's ring (7,500 a frame in the
/// opening), and one copy of a few hundred bytes a frame writes into it at its
/// place in a list. The whole submission was refused for it, and stood 40 to
/// 60 ms until the flights had landed (run n19).
fn placed_order() -> bool {
    #[cfg(feature = "diagnostics")]
    if let Some(on) = crate::ab::pick("VICTORY_PLACED_ORDER") {
        return on;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_PLACED_ORDER"))
}

/// Whether a fill that reads only bytes a copy at its place earlier in the
/// submission writes ([`place`]) reads that copy's source instead
/// (`VICTORY_FORWARD_PLACED=1`; off by default: an experiment).
///
/// Why: in the opening (run diag-s) the title copies a few
/// kilobytes of constants inside a list, at their place, and a fill of 240
/// bytes behind it, in the same list, reads them. [`plan`] refused the whole
/// submission for it ([`BEHIND_PLACED`]: the fill is done in front of all the
/// lists, before the copy has run), and the submitting thread waited for
/// every flight: most of what it waited for in a frame. A cut
/// ([`cut_for`]) cannot help, as both are in one list.
///
/// After that copy, the bytes it wrote are those of its source. So the fill
/// is given the source's bytes, read in front of the lists like any other
/// fill's, as long as nothing between the copy and the fill writes the
/// source or the destination ([`forward_through_placed`]); what is read of
/// the source ahead of the copy is then what the copy itself reads, which
/// the check of the copy's own way ([`plan`]) still holds to.
fn forward_placed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FORWARD_PLACED").is_some_and(|v| v == "1"))
}

/// Fills of `does` that read only bytes a copy at its place ahead of them
/// writes are made to read the bytes that copy reads ([`forward_placed`]).
/// Only while nothing between the two writes the copy's source or its
/// destination, and nothing between runs code of ours; a copy onto itself,
/// or whose source and destination meet, is left as it is. How many.
fn forward_through_placed(does: &mut [Does]) -> usize {
    let mut forwarded = 0;
    for p in 0..does.len() {
        let Does::Placed { dst, src, len } = does[p] else {
            continue;
        };
        let (to, from) = ((dst, dst + len), (src, src + len));
        if len == 0 || meet(to, from) {
            continue;
        }
        for i in p + 1..does.len() {
            match does[i] {
                Does::Fill { src: at, len: n, asked, to: slot } if n > 0 && at >= dst && at + n <= dst + len => {
                    does[i] = Does::Fill {
                        src: src + (at - dst),
                        len: n,
                        asked,
                        to: slot,
                    };
                    forwarded += 1;
                }
                Does::Run => break,
                Does::Copy { dst: d, len: n, .. } | Does::Placed { dst: d, len: n, .. }
                    if meet((d, d + n), to) || meet((d, d + n), from) =>
                {
                    break;
                }
                _ => {}
            }
        }
    }
    forwarded
}

/// Why [`plan`] refuses for [`place`].
const BEHIND_PLACED: &str = "a copy at its place in a list writes what it reads, or reads or writes what it writes";

/// The bytes of our buffer between reading and writing: what one submission
/// may do this way (each place read once, however many fills take it).
const BETWEEN: u64 = 4 << 20;

/// The most steps of a submission done this way.
const MOST: usize = 12288;

/// [`MOST`] and [`BETWEEN`] with `VICTORY_CARD_STEPS_MORE=1`
/// ([`crate::switch::card_steps_more`]): a fill of 480 bytes for each of
/// 65,536 steps, each place apart.
const MORE_MOST: usize = 65536;
const MORE_BETWEEN: u64 = 32 << 20;

/// The most steps of a submission done this way, and the most bytes of our
/// buffer between they may read into (`more`: `VICTORY_CARD_STEPS_MORE=1`).
/// Neither changes what is done for a submission under them: they bound our
/// work and memory, and over them the submission waits for its flights.
fn caps(more: bool) -> (usize, u64) {
    if more { (MORE_MOST, MORE_BETWEEN) } else { (MOST, BETWEEN) }
}

/// The bytes of a buffer between made for a submission that reads `need`
/// bytes into it: [`BETWEEN`] as always, or the power of two above.
fn room_for(need: u64) -> u64 {
    need.max(BETWEEN).next_power_of_two()
}

/// Of pooled buffers between of `rooms` bytes, the one a submission that
/// reads `need` bytes into it takes: the smallest with room enough, the last
/// of equals (as the pool's `pop` did, all of [`BETWEEN`] bytes).
fn pick(rooms: impl IntoIterator<Item = u64>, need: u64) -> Option<usize> {
    let mut best: Option<(usize, u64)> = None;
    for (i, room) in rooms.into_iter().enumerate() {
        if room >= need && best.is_none_or(|(_, b)| room <= b) {
            best = Some((i, room));
        }
    }
    best.map(|(i, _)| i)
}

/// How a fill's bytes get where its list reads them, if the card brings
/// them.
#[derive(Clone)]
pub(super) enum FillTo {
    /// A descriptor slot that shows the fill's memory, and nothing else does
    /// (title heap, slot): it is made to show our buffer instead.
    Slot(usize, u32),
    /// A buffer the card can write, filled from its beginning.
    Buffer(ID3D12Resource),
}

/// Title memory something in the air writes: the host copy it goes through
/// (`None`: none, the bytes reach title memory when the flight lands), from,
/// to, and whether it is the destination of a copy done here.
pub(super) struct Writer {
    shadow: Option<Arc<Shadow>>,
    from: usize,
    to: usize,
    copy: bool,
}

impl Writer {
    /// The same writer again.
    pub(super) fn again(&self) -> Writer {
        Writer {
            shadow: self.shadow.clone(),
            ..*self
        }
    }
}

/// What a flight writes: what its shaders may write (`back`), its lists'
/// texture read-backs, the copies its list of ours did on the card, and its
/// bottom-of-pipe writes.
fn flight_writers(
    back: &[Declared],
    lists: &[crate::list::Detached],
    order: &[usize],
    own: Option<&Taken>,
    writes: impl Iterator<Item = (usize, usize)>,
    out: &mut Vec<Writer>,
) {
    for (shadow, ranges) in back {
        out.extend(ranges.iter().map(|&(from, to)| Writer {
            shadow: Some(shadow.clone()),
            from,
            to,
            copy: false,
        }));
    }
    for &i in order {
        for &(_, at, [row, rows, pitch]) in &lists[i].host().deferred().backs {
            out.push(Writer {
                shadow: None,
                from: at,
                to: at + rows.saturating_sub(1) * pitch + row,
                copy: false,
            });
        }
    }
    out.extend(own.into_iter().flat_map(Taken::copied));
    out.extend(writes.map(|(at, bytes)| Writer {
        shadow: None,
        from: at,
        to: at + bytes,
        copy: false,
    }));
}

/// What `items` of the line write.
pub(super) fn writers(items: &[Late]) -> Vec<Writer> {
    let mut out = Vec::new();
    for item in items {
        match item {
            Late::Run(flight) => {
                flight_writers(&flight.back, &flight.lists, &flight.order, flight.own.as_ref(), std::iter::empty::<(usize, usize)>(), &mut out);
            }
            Late::Write(at, _, bytes) => out.push(Writer {
                shadow: None,
                from: *at,
                to: *at + *bytes,
                copy: false,
            }),
            Late::Signal(..) => {}
        }
    }
    out
}

/// With `VICTORY_PREP_AHEAD=2`: of a submission handed to the sender thread,
/// what it writes as [`writers`] will find it once its flight is in the line
/// (its bottom-of-pipe writes behind it), and of that the destinations of
/// the copies its list of ours does on the card ([`copies`]). The next
/// submission's steps are planned against them while it is being sent
/// (`prep::Sending`): its lists go to the queue behind these.
pub(super) fn of_sending(back: &prep::Back) -> (Vec<Writer>, Vec<Writer>) {
    let mut out = Vec::new();
    flight_writers(
        &back.declared,
        &back.lists,
        &back.order,
        back.own.as_ref(),
        back.writes.iter().map(|&(at, _, bytes)| (at, bytes)),
        &mut out,
    );
    let copied = back.own.iter().flat_map(Taken::copied).collect();
    (out, copied)
}

/// What the line writes, with what the submission being sent writes
/// (`VICTORY_PREP_AHEAD=2`) and what the flights being landed write.
fn line_writers(line: &Line) -> Vec<Writer> {
    let mut all = writers(&line.line);
    all.extend(line.sending.iter().flat_map(|s| s.writers.iter().map(Writer::again)));
    all.extend(line.landing.iter().map(Writer::again));
    all
}

/// The destinations of copies done here that have not landed (with
/// `VICTORY_PREP_AHEAD=2` also of the submission being sent).
pub(super) fn copies(line: &Line) -> Vec<Writer> {
    if stage() < 2 {
        return Vec::new();
    }
    let flying = line.line.iter().filter_map(|l| match l {
        Late::Run(flight) => flight.own.as_ref(),
        _ => None,
    });
    let sending = line.sending.iter().flat_map(|s| s.copied.iter().map(Writer::again));
    let landing = line.landing.iter().filter(|w| w.copy).map(Writer::again);
    flying.flat_map(Taken::copied).chain(sending).chain(landing).collect()
}

/// Whether `runs` refresh another host copy of a destination in `copies`,
/// or read it in a step that flights are not waited for otherwise
/// (`Step::Host`): that reads title memory, where the copy is not yet.
pub(super) fn copied_read(copies: &[Writer], runs: &[&HostList]) -> bool {
    if copies.is_empty() {
        return false;
    }
    runs.iter().any(|list| {
        list.deferred().copies.iter().any(|step| match step {
            Step::Refresh(shadow, at, len) => copies
                .iter()
                .any(|w| w.from < *at + *len && *at < w.to && w.shadow.as_ref().is_none_or(|s| !Arc::ptr_eq(s, shadow))),
            Step::Host(_, (from, to)) => copies.iter().any(|w| w.from < *to && *from < w.to),
            Step::Plane((at, len), _) => copies.iter().any(|w| w.from < at.saturating_add(*len) && *at < w.to),
            _ => false,
        })
    })
}

/// What a step of a submission does to title memory, as the plan sees it.
/// `asked`: flights in the air stop it from being done on the CPU now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Does {
    Copy { dst: usize, src: usize, len: usize, asked: bool },
    /// `to`: its memory can be given the bytes on the card.
    Fill { src: usize, len: usize, asked: bool, to: bool },
    /// Another read on the CPU (a texture, vertices expanded).
    Read { from: usize, to: usize, asked: bool },
    /// A refresh of a host copy (named by its address).
    Refresh { shadow: usize, from: usize, to: usize },
    /// A copy that its list does on the card ([`place`]).
    Placed { dst: usize, src: usize, len: usize },
    /// Anything, anywhere.
    Run,
}

fn meet(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// The bytes `d` reads and writes as a copy or a fill (empty ranges for
/// what it does not).
fn reads_writes(d: &Does) -> Option<((usize, usize), (usize, usize))> {
    match *d {
        Does::Copy { dst, src, len, .. } => Some(((src, src + len), (dst, dst + len))),
        Does::Fill { src, len, .. } => Some(((src, src + len), (0, 0))),
        _ => None,
    }
}

fn touched(ranges: &[(usize, usize)], r: (usize, usize)) -> bool {
    touches(ranges, r.0, r.1)
}

/// The steps of `does` (by place) to be done on the card, in order, each
/// with its level; or why not. All that are asked for, and every copy and
/// fill that is in the way of one that is done there: it writes what that
/// one reads or writes, or reads what it writes, whichever comes first. So
/// what is left on the CPU writes none of their bytes, and reads of them
/// only what a taken copy has not been told to write yet: bytes a step
/// ahead of it reads, in title memory as it is.
///
/// `behind`: for [`BEHIND_PLACED`], the copy at its place and the first step
/// behind it that is in its way.
///
/// Steps of a level are done together, every read before every write; a
/// step that writes what an earlier one reads or writes, or reads what it
/// writes, is of a higher level. Our list does them level by level.
fn plan(does: &[Does], stage: u32, by_order: bool, behind: &mut Option<(usize, usize)>) -> Result<Vec<(usize, u32)>, &'static str> {
    plan_with(does, stage, by_order, behind, crate::switch::submit_reuse(), caps(crate::switch::card_steps_more()).0)
}

/// [`plan`]; `reuse` (`VICTORY_SUBMIT_REUSE=1`): with its buffers made once,
/// the same answer. `most`: the most steps taken ([`caps`]).
fn plan_with(
    does: &[Does],
    stage: u32,
    by_order: bool,
    behind: &mut Option<(usize, usize)>,
    reuse: bool,
    most: usize,
) -> Result<Vec<(usize, u32)>, &'static str> {
    let takes = |d: &Does| match *d {
        Does::Copy { .. } if stage < 2 => Err("a buffer copy (VICTORY_CARD_STEPS=2 does it on the card)"),
        Does::Fill { to: false, .. } => Err("a fill of memory the card cannot be given the bytes of"),
        _ => Ok(()),
    };
    let mut taken = vec![false; does.len()];
    let (mut read, mut written) = (Vec::new(), Vec::new());
    let mut more = Vec::new();
    for (i, d) in does.iter().enumerate() {
        match *d {
            Does::Run => return Err("a step of ours runs"),
            Does::Read { asked: true, .. } => return Err("a texture reads it"),
            Does::Copy { asked: true, .. } | Does::Fill { asked: true, .. } => more.push(i),
            _ => {}
        }
    }
    // (`reuse`: the round's buffers made once, emptied for each round, not
    // made anew.)
    let (mut round, mut reads_kept, mut writes_kept) = (Vec::new(), Vec::new(), Vec::new());
    while !more.is_empty() {
        // (Joined once for the round: one by one the 2,800 fills of a frame
        // sorted the ranges each time, 16 ms of the submitting thread.)
        if reuse {
            std::mem::swap(&mut more, &mut round);
            more.clear();
            reads_kept.clear();
            writes_kept.clear();
            for &i in &round {
                takes(&does[i])?;
                taken[i] = true;
                if let Some((r, w)) = reads_writes(&does[i]) {
                    if w.0 < w.1 && meet(r, w) {
                        return Err("a copy onto itself");
                    }
                    reads_kept.push(r);
                    writes_kept.push(w);
                }
            }
            join_ranges(&mut read, reads_kept.drain(..));
            if writes_kept.iter().any(|w| w.0 < w.1) {
                join_ranges(&mut written, writes_kept.drain(..));
            }
            if taken.iter().filter(|t| **t).count() > most {
                return Err("too many steps depend on it");
            }
            for (i, d) in does.iter().enumerate() {
                if taken[i] || matches!(d, Does::Fill { to: false, .. }) {
                    continue;
                }
                if let Some((r, w)) = reads_writes(d)
                    && (touched(&written, r) || touched(&written, w) || touched(&read, w))
                {
                    more.push(i);
                }
            }
            continue;
        }
        let (mut reads, mut writes) = (Vec::new(), Vec::new());
        for i in std::mem::take(&mut more) {
            takes(&does[i])?;
            taken[i] = true;
            if let Some((r, w)) = reads_writes(&does[i]) {
                if w.0 < w.1 && meet(r, w) {
                    return Err("a copy onto itself");
                }
                reads.push(r);
                writes.push(w);
            }
        }
        join_ranges(&mut read, reads);
        if writes.iter().any(|w| w.0 < w.1) {
            join_ranges(&mut written, writes);
        }
        if taken.iter().filter(|t| **t).count() > most {
            return Err("too many steps depend on it");
        }
        for (i, d) in does.iter().enumerate() {
            // A fill that cannot be taken is looked at below.
            if taken[i] || matches!(d, Does::Fill { to: false, .. }) {
                continue;
            }
            if let Some((r, w)) = reads_writes(d)
                && (touched(&written, r) || touched(&written, w) || touched(&read, w))
            {
                more.push(i);
            }
        }
    }
    // A copy at its place in a list comes after what is done in front of all
    // of them: as it should after the steps ahead of it, but not after those
    // behind it that read or write its bytes.
    for (p, d) in does.iter().enumerate() {
        if let Does::Placed { dst, src, len } = *d
            && (touched(&read, (dst, dst + len)) || touched(&written, (dst, dst + len)) || touched(&written, (src, src + len)))
        {
            let (to, from) = ((dst, dst + len), (src, src + len));
            let in_the_way = |i: usize| {
                reads_writes(&does[i]).is_some_and(|(r, w)| meet(r, to) || w.0 < w.1 && (meet(w, to) || meet(w, from)))
            };
            let found = (p + 1..does.len()).find(|&i| taken[i] && in_the_way(i));
            *behind = found.map(|i| (p, i));
            if !by_order || found.is_some() {
                return Err(BEHIND_PLACED);
            }
        }
    }
    let order: Vec<usize> = (0..does.len()).filter(|&i| taken[i]).collect();
    // What stays on the CPU and reads what an earlier taken copy writes
    // would read it too early.
    let mut behind: Vec<(usize, usize)> = Vec::new();
    for (i, d) in does.iter().enumerate() {
        if taken[i] {
            if let Some((_, w)) = reads_writes(d)
                && w.0 < w.1
            {
                join_ranges(&mut behind, [w]);
            }
            continue;
        }
        match *d {
            Does::Read { from, to, .. } if touched(&behind, (from, to)) => {
                return Err("a texture or expanded vertices read what it writes");
            }
            Does::Fill { src, len, .. } if touched(&behind, (src, src + len)) => {
                return Err("a fill of memory the card cannot be given the bytes of reads what it writes");
            }
            _ => {}
        }
    }
    let mut out: Vec<(usize, u32)> = Vec::with_capacity(order.len());
    // The copies among them, which alone put others behind them or have to
    // stand behind others.
    let mut copies: Vec<usize> = Vec::new();
    for &i in &order {
        let Some((r, w)) = reads_writes(&does[i]) else {
            continue;
        };
        let writes = w.0 < w.1;
        let mut level = 0;
        // Behind what writes what this reads or writes, and, if this
        // writes, behind what reads it. (`VICTORY_SUBMIT_REUSE=1`: the same
        // places in the same order, without a boxed iterator for each step.)
        let ahead: Ahead = if reuse {
            if writes { Ahead::All(0..out.len()) } else { Ahead::Copies(copies.iter().copied()) }
        } else {
            Ahead::Boxed(if writes { Box::new(0..out.len()) } else { Box::new(copies.iter().copied()) })
        };
        for k in ahead {
            let (j, at): (usize, u32) = out[k];
            let Some((jr, jw)) = reads_writes(&does[j]) else {
                continue;
            };
            if at >= level && (meet(jw, r) || meet(jw, w) || meet(jr, w)) {
                level = at + 1;
            }
        }
        if writes {
            copies.push(out.len());
        }
        out.push((i, level));
    }
    Ok(out)
}

/// The places of [`plan`]'s `out` a step is looked at behind: all of them,
/// or the copies among them.
enum Ahead<'a> {
    All(std::ops::Range<usize>),
    Copies(std::iter::Copied<std::slice::Iter<'a, usize>>),
    Boxed(Box<dyn Iterator<Item = usize> + 'a>),
}

impl Iterator for Ahead<'_> {
    type Item = usize;
    fn next(&mut self) -> Option<usize> {
        match self {
            Ahead::All(r) => r.next(),
            Ahead::Copies(c) => c.next(),
            Ahead::Boxed(b) => b.next(),
        }
    }
}

/// Whether a refresh of `does` brings a host copy other than `shadow` up to
/// date in `[from, to)`.
fn elsewhere(does: &[Does], shadow: usize, from: usize, to: usize) -> bool {
    does.iter().any(|d| match *d {
        Does::Refresh { shadow: s, from: a, to: b } => s != shadow && meet((a, b), (from, to)),
        _ => false,
    })
}

/// The host copy that holds `[from, to)` on the card once what `writers`
/// write is there: the one they all write it through, or without any the
/// one shaders would be given.
fn holder(writers: &[Writer], from: usize, to: usize) -> Result<Arc<Shadow>, &'static str> {
    let mut found: Option<&Arc<Shadow>> = None;
    for w in writers.iter().filter(|w| meet((w.from, w.to), (from, to))) {
        match (&w.shadow, found) {
            (None, _) => return Err("a read-back or a value behind a flight is written there"),
            (Some(s), Some(f)) if !Arc::ptr_eq(s, f) => return Err("flights write it through two host copies"),
            (Some(s), _) => found = Some(s),
        }
    }
    let shadow = match found {
        Some(s) => s.clone(),
        None => crate::shadow::find(from as u64, (to - from) as u64).ok_or("no host copy of it")?,
    };
    let (start, len) = shadow.span();
    if shadow.in_place() || (from as u64) < start || to as u64 > start + len {
        return Err("no host copy holds all of it");
    }
    Ok(shadow)
}

/// What the steps of `runs` do, and which step each is (its list by address,
/// its place in it). `written`: what flights may write.
fn does_of(written: &[(usize, usize)], runs: &[&HostList]) -> (Vec<Does>, Vec<(usize, usize)>) {
    // Sized as the last one was: they grew step by step (world profile
    //, 1.4 % of the submitting thread).
    static LAST: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let hint = LAST.load(std::sync::atomic::Ordering::Relaxed);
    let mut does = Vec::with_capacity(hint);
    // Which step each is. One list's lock at a time: a submission may
    // name a list twice.
    let mut steps = Vec::with_capacity(hint);
    for list in runs {
        for (i, step) in list.deferred().copies.iter().enumerate() {
            does.push(match step {
                &Step::Copy(dst, src, len) => Does::Copy {
                    dst,
                    src,
                    len,
                    asked: copy_blocked(written, dst, src, len).is_some(),
                },
                Step::Fill(_, src, len, to) => Does::Fill {
                    src: *src,
                    len: *len,
                    asked: read_blocked(written, *src, *len),
                    to: to.is_some(),
                },
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    Does::Read {
                        from: at,
                        to: at + len,
                        asked: touches(written, at, at + len),
                    }
                }
                &Step::Plane((at, len), _) => Does::Read {
                    from: at,
                    to: at.saturating_add(len),
                    asked: touches(written, at, at.saturating_add(len)),
                },
                &Step::Host(_, (from, to)) if from < to => Does::Read { from, to, asked: false },
                Step::Refresh(shadow, at, len) => Does::Refresh {
                    shadow: Arc::as_ptr(shadow) as usize,
                    from: *at,
                    to: *at + *len,
                },
                Step::Run(_) => Does::Run,
                Step::Placed(p) => Does::Placed { dst: p.dst, src: p.src, len: p.len },
                Step::GpuWrite(..) | Step::Host(..) => continue,
            });
            steps.push((std::ptr::from_ref::<HostList>(list) as usize, i));
        }
    }
    LAST.store(does.len(), std::sync::atomic::Ordering::Relaxed);
    (does, steps)
}

/// Who found a [`Found`]: [`cut_for`], or [`Host::card_steps`].
const FROM_CUT: u8 = 0;
const FROM_CARD_STEPS: u8 = 1;

/// With `VICTORY_LANE_CUTS=1`: what keeps a submission's lists from being
/// prepared now ([`blocked_by`]), and what of their steps is done on the
/// card ([`does_of`], [`plan`]), found once for the submission: by
/// [`cut_for`] for [`Host::card_steps`], which comes next on the same
/// thread with the same lists, and by that for [`late_blocked`], which
/// comes after it. Each was found again, the steps of every list gone over
/// three times.
///
/// The answers are those of the same lists (their steps do not change once
/// they are submitted) against the same `written` (compared whole), and of
/// nothing else: the switches they read are read once, and with
/// `VICTORY_FILL_TITLE=1`, whose fills look at the write watch and the
/// time, nothing is kept ([`keeps_found`]). Whoever looks takes it, so an
/// answer is never seen by a later submission (whose lists may be the
/// same ones again, recorded anew).
pub(super) struct Found {
    by: u8,
    runs: Vec<usize>,
    written: Vec<(usize, usize)>,
    blocked: Option<usize>,
    planned: Option<Planned>,
}

/// [`cut_for`]'s [`does_of`] (after [`forward_through_placed`]) and
/// [`plan`] by the order, as `Host::take_steps` finds them.
struct Planned {
    does: Vec<Does>,
    steps: Vec<(usize, usize)>,
    forwarded: usize,
    chosen: Result<Vec<(usize, u32)>, &'static str>,
}

thread_local! {
    static FOUND: std::cell::RefCell<Option<Found>> = const { std::cell::RefCell::new(None) };
}

/// Whether a [`Found`] is kept: `VICTORY_LANE_CUTS=1`, and not
/// `VICTORY_FILL_TITLE=1`.
fn keeps_found() -> bool {
    crate::switch::lane_cuts() && !fill_title()
}

fn list_keys(runs: &[&HostList]) -> Vec<usize> {
    runs.iter().map(|l| std::ptr::from_ref::<HostList>(l) as usize).collect()
}

impl Found {
    fn keep(by: u8, runs: &[&HostList], written: Vec<(usize, usize)>, blocked: Option<usize>, planned: Option<Planned>) {
        let found = Found {
            by,
            runs: list_keys(runs),
            written,
            blocked,
            planned,
        };
        FOUND.with_borrow_mut(|f| *f = Some(found));
    }

    /// Taken, if `by` found it.
    fn take(by: u8) -> Option<Found> {
        FOUND.with_borrow_mut(|f| f.take_if(|f| f.by == by))
    }

    fn of(&self, runs: &[&HostList], written: &[(usize, usize)]) -> bool {
        self.written == written
            && self.runs.len() == runs.len()
            && self.runs.iter().zip(runs).all(|(&k, l)| k == std::ptr::from_ref::<HostList>(l) as usize)
    }

    /// What [`blocked_by`] says of `runs` against `written`, if this is of
    /// them.
    pub(super) fn blocked_for(&self, runs: &[&HostList], written: &[(usize, usize)]) -> Option<Option<usize>> {
        self.of(runs, written).then_some(self.blocked)
    }
}

/// What [`Host::card_steps`] found of the lists it was given, taken (none
/// without `VICTORY_LANE_CUTS=1`).
pub(super) fn found_by_card_steps() -> Option<Found> {
    if !keeps_found() {
        return None;
    }
    Found::take(FROM_CARD_STEPS)
}

/// With flights in the air: before which of `runs` the submission is cut so
/// that what reads or writes the bytes of a copy at its place in an earlier
/// list ([`BEHIND_PLACED`]) is done on the card in front of a submission of
/// its own, behind that copy.
pub(super) fn cut_for(runs: &[&HostList]) -> Option<usize> {
    let keep = keeps_found();
    if keep {
        FOUND.with_borrow_mut(|f| *f = None);
    }
    if stage() == 0 || !relay_exact() || !placed_order() || runs.len() < 2 {
        return None;
    }
    // (Most submissions have none.)
    let first = runs.iter().position(|l| l.deferred().copies.iter().any(|s| matches!(s, Step::Placed(_))))?;
    if first + 1 == runs.len() {
        return None;
    }
    // (With what the submission being sent may write: `prep`.)
    let written = air_of(&line());
    let blocked = blocked_by(&written, runs, false);
    if blocked.is_none() {
        if keep {
            Found::keep(FROM_CUT, runs, written, None, None);
        }
        return None;
    }
    let (mut does, steps) = does_of(&written, runs);
    let forwarded = if forward_placed() { forward_through_placed(&mut does) } else { 0 };
    let mut behind = None;
    let chosen = plan(&does, stage(), true, &mut behind);
    let cut = if chosen == Err(BEHIND_PLACED) {
        behind.and_then(|(placed, reader)| {
            let place = |i: usize| runs.iter().position(|l| std::ptr::from_ref::<HostList>(l) as usize == steps[i].0);
            let cut = place(placed)? + 1;
            (place(reader)? >= cut).then_some(cut)
        })
    } else {
        None
    };
    // Not cut: the same lists go on to `Host::card_steps`, which asks `plan`
    // as here (by the order: `placed_order` is on, or this was not reached;
    // `behind` changes nothing of the answer).
    if keep && cut.is_none() {
        Found::keep(FROM_CUT, runs, written, blocked, Some(Planned { does, steps, forwarded, chosen }));
    }
    cut
}

/// Whether every page of `[from, to)` can be read (through the kernel:
/// asking Windows walks the page tables, milliseconds in the title's heap).
/// `known`: pages that could be, of the same submission: its fills' places
/// lie eight to a page, and each was read whole to find out.
fn mapped(from: usize, to: usize, known: &mut HashMap<usize, ()>) -> bool {
    const PAGE: usize = 4096;
    (from / PAGE..to.div_ceil(PAGE)).all(|page| {
        known.contains_key(&page) || {
            let there = read_into((page * PAGE).max(from) as *const u8, &mut [0]);
            if there {
                known.insert(page, ());
            }
            there
        }
    })
}

/// A table by addresses and numbers of ours.
type HashMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<AddressHash>>;

/// Where the bytes of the fill that is `step` (its list by address, its place
/// in it) go.
fn fill_to(runs: &[&HostList], step: (usize, usize)) -> Option<FillTo> {
    let list = runs.iter().find(|l| std::ptr::from_ref::<HostList>(l) as usize == step.0)?;
    match list.deferred().copies.get(step.1)? {
        Step::Fill(_, _, _, to) => to.clone(),
        _ => None,
    }
}

/// A step done on the card.
struct Op {
    from: (Arc<Shadow>, usize),
    len: usize,
    /// Its place in the buffer between.
    at: u64,
    level: u32,
    to: To,
}

enum To {
    /// A host copy, and the title address.
    Copy(Arc<Shadow>, usize),
    /// A descriptor slot (title heap, slot).
    Slot(usize, u32),
    /// A buffer's beginning.
    Buffer(ID3D12Resource),
}

/// Records a level of what [`stage`] describes into `list` (open): `reads`
/// are copied into `between` (source, offset in it, offset in `between`,
/// bytes), then `writes` out of it (destination, offset in it, offset in
/// `between`, bytes). `between` is left readable as constants (and must be
/// so, unless this is the `first` level), the others in the common state,
/// as the submission's lists expect them.
fn record(
    first: bool,
    list: &ID3D12GraphicsCommandList,
    between: &ID3D12Resource,
    reads: &[(&ID3D12Resource, u64, u64, u64)],
    writes: &[(&ID3D12Resource, u64, u64, u64)],
) {
    let common = D3D12_RESOURCE_STATE_COMMON;
    let (source, dest) = (D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
    // (`VICTORY_SUBMIT_REUSE=1`: room for all of them up front.)
    let reuse = crate::switch::submit_reuse();
    let mut sources: Vec<&ID3D12Resource> = if reuse { Vec::with_capacity(reads.len()) } else { Vec::new() };
    let mut dests: Vec<&ID3D12Resource> = if reuse { Vec::with_capacity(writes.len()) } else { Vec::new() };
    for (all, list) in [(reads, &mut sources), (writes, &mut dests)] {
        for &(buffer, ..) in all {
            if !list.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                list.push(buffer);
            }
        }
    }
    let both = |b: &ID3D12Resource| dests.iter().any(|d| d.as_raw() == b.as_raw());
    let constants = source | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    let mut barriers = if reuse {
        let mut barriers = Vec::with_capacity(1 + sources.len());
        barriers.push(transition(between, dest, constants));
        barriers
    } else {
        vec![transition(between, dest, constants)]
    };
    barriers.extend(sources.iter().map(|b| transition(b, source, if both(b) { dest } else { common })));
    let done: Vec<D3D12_RESOURCE_BARRIER> = dests.iter().map(|b| transition(b, dest, common)).collect();
    // SAFETY: an open list; live buffers, and the callers' ranges lie in
    // them. The buffers start in the common state (the list is the first of
    // its call) and are promoted by their first use.
    unsafe {
        if first {
            // What earlier lists' shaders wrote, first.
            crate::barriers::count(crate::barriers::Origin::CardSteps, false, false);
            list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                        pResource: std::mem::ManuallyDrop::new(None),
                    }),
                },
            }]);
        } else {
            list.ResourceBarrier(&[transition(between, constants, dest)]);
        }
        for &(buffer, offset, at, len) in reads {
            list.CopyBufferRegion(between, at, buffer, offset, len);
        }
        list.ResourceBarrier(&barriers);
        for &(buffer, offset, at, len) in writes {
            list.CopyBufferRegion(buffer, offset, between, at, len);
        }
        if !done.is_empty() {
            list.ResourceBarrier(&done);
        }
    }
}

/// The list in front of a submission's, and its buffer of `room` bytes
/// ([`BETWEEN`], or more with `VICTORY_CARD_STEPS_MORE=1`: [`room_for`]).
struct Own {
    list: HostList,
    between: ID3D12Resource,
    room: u64,
}

// SAFETY: D3D12 objects are free-threaded, and the list is touched by one
// thread at a time (the submitting one until it is sent, then the one that
// lands it, then nobody until it is taken out of `POOL`).
unsafe impl Send for Own {}

/// Those that have landed: closed, their steps dropped.
static POOL: Mutex<Vec<Own>> = Mutex::new(Vec::new());

/// Since the last frame-rate line: fills and copies done on the card, their
/// bytes, and submissions that waited instead, refused by a check.
static DONE: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line: the submissions of `DONE[3]` by the check
/// that refused them (about one a frame: a lock is cheap enough).
static REFUSED: Mutex<Vec<(&'static str, u64)>> = Mutex::new(Vec::new());

/// A submission was refused, `why`.
fn count_refused(why: &'static str) {
    DONE[3].fetch_add(1, Ordering::Relaxed);
    let mut all = REFUSED.lock().unwrap_or_else(|e| e.into_inner());
    match all.iter_mut().find(|(w, _)| *w == why) {
        Some((_, n)) => *n += 1,
        None => all.push((why, 1)),
    }
}

/// The checks that refused most since the last line, per frame, most first
/// (at most three), taken.
fn refused_most(frames: f64) -> String {
    let mut all = std::mem::take(&mut *REFUSED.lock().unwrap_or_else(|e| e.into_inner()));
    all.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
    all.iter().take(3).map(|(why, n)| format!("{why} {:.2}", *n as f64 / frames)).collect::<Vec<_>>().join(", ")
}

/// Since the last frame-rate line: fills made to read a copy's source
/// ([`forward_through_placed`]).
static FORWARDED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What [`Host::card_steps`] took off a submission: the list that does it,
/// for the submission to run first, and the steps the CPU leaves out (their
/// list by address, their place in it).
pub(super) struct Taken {
    own: Own,
    steps: std::collections::HashSet<(usize, usize), std::hash::BuildHasherDefault<AddressHash>>,
    copied: Vec<(Arc<Shadow>, usize, usize)>,
}

impl Taken {
    pub(super) fn list(&self) -> &HostList {
        &self.own.list
    }

    /// Whether step `i` of `list` is done by this.
    pub(super) fn takes(&self, list: &HostList, i: usize) -> bool {
        self.steps.contains(&(std::ptr::from_ref(list) as usize, i))
    }

    fn copied(&self) -> impl Iterator<Item = Writer> {
        self.copied.iter().map(|(shadow, from, to)| Writer {
            shadow: Some(shadow.clone()),
            from: *from,
            to: *to,
            copy: true,
        })
    }

    /// The submission has run and landed: the list and its buffer are free.
    pub(super) fn landed(self) {
        // The host copies its steps held go; its commands stay until the
        // next use resets it.
        drop(std::mem::take(&mut *self.own.list.deferred()));
        POOL.lock().unwrap_or_else(|e| e.into_inner()).push(self.own);
    }
}

impl Host {
    /// With flights in the air: if what keeps `runs` from being prepared
    /// now is reads of title memory that can all be done on the card
    /// ([`stage`]), the list that does them. `None` if nothing is in the
    /// way or the old wait is due. Under the submission lock.
    pub(super) fn card_steps(&self, runs: &[&HostList]) -> Option<Taken> {
        // What `cut_for` found just before, of the same lists ([`Found`]).
        let keep = keeps_found();
        let found = if keep { FOUND.with_borrow_mut(Option::take) } else { None };
        if stage() == 0 || !relay_exact() {
            return None;
        }
        // (With `VICTORY_PREP_AHEAD=2` also what the submission being sent
        // may write and copies: its lists go to the queue ahead of these.
        // Nothing is being sent here otherwise: `air_of` is `blocking`.)
        let (written, copies) = {
            let line = line();
            if line.blocking().is_empty() && line.sending.is_none() {
                return None;
            }
            let written = air_of(&line);
            if written.is_empty() {
                return None;
            }
            (written, copies(&line))
        };
        let (blocked, planned) = match found.filter(|f| f.by == FROM_CUT && f.of(runs, &written)) {
            Some(f) => (f.blocked, f.planned),
            None => (blocked_by(&written, runs, false), None),
        };
        if keep {
            Found::keep(FROM_CARD_STEPS, runs, written.clone(), blocked, None);
        }
        blocked?;
        let taken = if copied_read(&copies, runs) {
            Err("a copy done on the card is read through another host copy")
        } else {
            self.take_steps(&written, runs, planned)
        };
        match taken {
            Ok(taken) => taken,
            Err(why) => {
                count_refused(why);
                #[cfg(feature = "diagnostics")]
                refused(why);
                let _ = why;
                None
            }
        }
    }

    /// `planned`: what [`cut_for`] found of the same lists against the same
    /// `written` ([`Found`]).
    fn take_steps(&self, written: &[(usize, usize)], runs: &[&HostList], planned: Option<Planned>) -> Result<Option<Taken>, &'static str> {
        let mut spent = crate::timeline::span("steps on the card: chosen");
        // (`cut_for` asked by the order; with `VICTORY_AB` the switch may
        // have turned since.)
        let (does, steps, chosen) = match planned.filter(|_| placed_order()) {
            Some(p) => {
                FORWARDED.fetch_add(p.forwarded as u64, Ordering::Relaxed);
                (p.does, p.steps, p.chosen)
            }
            None => {
                let (mut does, steps) = does_of(written, runs);
                if forward_placed() {
                    let n = forward_through_placed(&mut does);
                    FORWARDED.fetch_add(n as u64, Ordering::Relaxed);
                }
                let chosen = plan(&does, stage(), placed_order(), &mut None);
                (does, steps, chosen)
            }
        };
        let chosen = chosen?;
        if chosen.is_empty() {
            return Ok(None);
        }
        spent.next("steps on the card: what holds their bytes");
        // (`VICTORY_CARD_STEPS_MORE=1`: room for more; our buffer between is
        // made as large as `end` comes to.)
        let most_bytes = caps(crate::switch::card_steps_more()).1;
        let mut writers = line_writers(&line());
        let mut ops: Vec<Op> = Vec::with_capacity(chosen.len());
        // (`VICTORY_SUBMIT_REUSE=1`: the tables below sized for the steps up
        // front, not grown from nothing; none is gone over in its order.)
        let sized = if crate::switch::submit_reuse() { chosen.len() } else { 0 };
        // The places read (host copy, address, bytes, level): where in the
        // buffer between their bytes are.
        let mut places: HashMap<(usize, usize, usize, u32), u64> = HashMap::with_capacity_and_hasher(sized, Default::default());
        // Some 2,800 fills a frame, of a few hundred places: what holds each
        // is looked for once, as long as no copy is added to the writers.
        let mut held: HashMap<(usize, usize), Arc<Shadow>> = HashMap::with_capacity_and_hasher(sized, Default::default());
        let mut room = HashMap::with_capacity_and_hasher(sized, Default::default());
        let mut end = 0u64;
        for &(i, level) in &chosen {
            let Some(((src, _), (dst, _))) = reads_writes(&does[i]) else {
                continue;
            };
            let (Does::Copy { len, .. } | Does::Fill { len, .. }) = does[i] else {
                continue;
            };
            if len == 0 {
                return Err("nothing to read");
            }
            let from = match held.get(&(src, len)) {
                Some(from) => from.clone(),
                None => {
                    let from = holder(&writers, src, src + len)?;
                    held.insert((src, len), from.clone());
                    from
                }
            };
            let place = (Arc::as_ptr(&from) as usize, src, len, level);
            let at = match places.get(&place) {
                Some(&at) => at,
                None => {
                    if end + len as u64 > most_bytes {
                        return Err("too much at once");
                    }
                    if !mapped(src, src + len, &mut room) {
                        return Err("not all of what it reads is mapped");
                    }
                    let at = end;
                    end = (end + len as u64).next_multiple_of(256);
                    places.insert(place, at);
                    at
                }
            };
            let to = match does[i] {
                Does::Copy { .. } => {
                    let to = holder(&writers, dst, dst + len)?;
                    if elsewhere(&does, Arc::as_ptr(&to) as usize, dst, dst + len) {
                        return Err("another host copy of what it writes is read");
                    }
                    if !mapped(dst, dst + len, &mut room) {
                        return Err("not all of what it writes is mapped");
                    }
                    // What the steps behind it read of it is in that host
                    // copy, or nowhere.
                    writers.push(Writer {
                        shadow: Some(to.clone()),
                        from: dst,
                        to: dst + len,
                        copy: true,
                    });
                    if crate::switch::lane_cuts() {
                        // What holds a place the new writer does not meet is
                        // what it was: `holder` looks only at writers that
                        // meet the place.
                        held.retain(|&(s, n), _| !meet((s, s + n), (dst, dst + len)));
                    } else {
                        held.clear();
                    }
                    To::Copy(to, dst)
                }
                _ => match fill_to(runs, steps[i]) {
                    Some(FillTo::Slot(heap, index)) => To::Slot(heap, index),
                    Some(FillTo::Buffer(buffer)) => To::Buffer(buffer),
                    None => continue,
                },
            };
            ops.push(Op {
                from: (from, src),
                len,
                at,
                level,
                to,
            });
        }
        spent.next("steps on the card: the list");
        let Some(own) = self.own_list(end) else {
            return Err("no host list or buffer for it");
        };
        own.list.meter_as(crate::cardmeter::Role::Steps);
        // First every refresh, then the writes: the bytes compared with are
        // the title's. (One step for each host copy, over all that is read of
        // it: a flush brings a copy up to date from the first range asked for
        // to the last, whatever the steps.)
        let mut spans: ByCopy<(Arc<Shadow>, usize, usize)> = ByCopy::default();
        for op in &ops {
            let to = match &op.to {
                To::Copy(to, dst) => Some((to, *dst)),
                _ => None,
            };
            for (shadow, at) in std::iter::once((&op.from.0, op.from.1)).chain(to) {
                let span = spans.entry(Arc::as_ptr(shadow) as usize).or_insert_with(|| (shadow.clone(), at, at + op.len));
                (span.1, span.2) = (span.1.min(at), span.2.max(at + op.len));
            }
        }
        for (shadow, from, to) in spans.into_values() {
            shadow.refresh(&own.list, from as u64, (to - from) as u64);
        }
        let mut copied = Vec::new();
        for op in &ops {
            if let To::Copy(to, dst) = &op.to {
                to.gpu_writes(&own.list, *dst as u64, op.len as u64);
                copied.push((to.clone(), *dst, *dst + op.len));
            }
        }
        #[cfg(feature = "diagnostics")]
        own.list.note_op(|| format!("{} copies of title memory done on the card, {end} bytes (VICTORY_CARD_STEPS)", ops.len()));
        let levels = ops.iter().map(|op| op.level).max().unwrap_or(0);
        // (`VICTORY_SUBMIT_REUSE=1`: one pair of buffers for every level.)
        let reuse = crate::switch::submit_reuse();
        let (mut reads_kept, mut writes_kept) = (Vec::new(), Vec::new());
        for level in 0..=levels {
            if reuse {
                reads_kept.clear();
                writes_kept.clear();
                for op in ops.iter().filter(|op| op.level == level) {
                    let len = op.len as u64;
                    let read = (&op.from.0.buffer, op.from.0.offset(op.from.1 as u64), op.at, len);
                    if places.remove(&(Arc::as_ptr(&op.from.0) as usize, op.from.1, op.len, level)).is_some() {
                        reads_kept.push(read);
                    }
                    match &op.to {
                        To::Copy(to, dst) => writes_kept.push((&to.buffer, to.offset(*dst as u64), op.at, len)),
                        To::Buffer(buffer) => writes_kept.push((buffer, 0, op.at, len)),
                        To::Slot(..) => {}
                    }
                }
                record(level == 0, &own.list.list, &own.between, &reads_kept, &writes_kept);
                continue;
            }
            let mut reads = Vec::new();
            let mut writes = Vec::new();
            for op in ops.iter().filter(|op| op.level == level) {
                let len = op.len as u64;
                let read = (&op.from.0.buffer, op.from.0.offset(op.from.1 as u64), op.at, len);
                // (Each place once.)
                if places.remove(&(Arc::as_ptr(&op.from.0) as usize, op.from.1, op.len, level)).is_some() {
                    reads.push(read);
                }
                match &op.to {
                    To::Copy(to, dst) => writes.push((&to.buffer, to.offset(*dst as u64), op.at, len)),
                    To::Buffer(buffer) => writes.push((buffer, 0, op.at, len)),
                    To::Slot(..) => {}
                }
            }
            record(level == 0, &own.list.list, &own.between, &reads, &writes);
        }
        own.list.close();
        // SAFETY: a live buffer.
        let gpu = unsafe { own.between.GetGPUVirtualAddress() };
        spent.next("steps on the card: the slots");
        // (11,000 slots a frame in a street, two descriptors each: on
        // several threads, a slot always on the same one, in the steps'
        // order.)
        let parts = if ops.len() < 256 { 1 } else { 8 };
        crate::land::each_under(parts, &|part| {
            for op in &ops {
                if let To::Slot(heap, index) = &op.to
                    && *index as usize / 4 % parts == part
                {
                    // (A heap that is gone: nothing can read the slot.)
                    crate::descriptor::constant_slot(*heap, *index, &own.between, gpu + op.at, op.len as u32);
                }
            }
        });
        let copies = ops.iter().filter(|op| matches!(op.to, To::Copy(..))).count();
        DONE[0].fetch_add((ops.len() - copies) as u64, Ordering::Relaxed);
        DONE[1].fetch_add(copies as u64, Ordering::Relaxed);
        DONE[2].fetch_add(ops.iter().map(|op| op.len as u64).sum(), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        noted(&ops);
        spent.end();
        Ok(Some(Taken {
            own,
            steps: chosen.iter().map(|&(i, _)| steps[i]).collect(),
            copied,
        }))
    }

    /// A list of ours open for recording, and its buffer, of `need` bytes at
    /// least: the pooled one [`pick`] names, or one made of [`room_for`]
    /// bytes. (All of [`BETWEEN`] bytes unless `VICTORY_CARD_STEPS_MORE=1`
    /// asked for more: then the last pooled one, as before.)
    fn own_list(&self, need: u64) -> Option<Own> {
        let pooled = {
            let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
            pick(pool.iter().map(|own| own.room), need).map(|i| pool.swap_remove(i))
        };
        if let Some(own) = pooled {
            own.list.reset();
            return Some(own);
        }
        let room = room_for(need);
        let between = self.uav_buffer(room)?;
        name(&between, || "copies of title memory on the card".into());
        let list = self.new_list().ok()?;
        Some(Own { list, between, room })
    }
}

/// Diagnostics: the copies and fills done on the card since the last
/// frame-rate line, by bytes, host copy read and host copy written (start
/// and length; zeros for a fill): how many, and the last title addresses.
#[cfg(feature = "diagnostics")]
type Noted = std::collections::HashMap<(usize, (u64, u64), (u64, u64)), (u64, usize, usize)>;
#[cfg(feature = "diagnostics")]
static NOTED: Mutex<Option<Noted>> = Mutex::new(None);

#[cfg(feature = "diagnostics")]
fn noted(ops: &[Op]) {
    let mut noted = NOTED.lock().unwrap_or_else(|e| e.into_inner());
    let noted = noted.get_or_insert_with(Default::default);
    for op in ops {
        let (to, dst) = match &op.to {
            To::Copy(to, dst) => (to.span(), *dst),
            To::Slot(..) | To::Buffer(_) => ((0, 0), 0),
        };
        let e = noted.entry((op.len, op.from.0.span(), to)).or_default();
        *e = (e.0 + 1, op.from.1, dst);
    }
}

/// For the frame-rate line.
pub(super) fn log(frames: f64) {
    if stage() == 0 {
        return;
    }
    let d: Vec<f64> = DONE.iter().map(|d| d.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "steps done on the card instead of waiting for flights, per frame (VICTORY_CARD_STEPS={}): {:.2} fills, {:.2} buffer \
         copies, {:.1} KB; {:.2} submissions refused and waited ({}); {:.2} fills read a copy's source (VICTORY_FORWARD_PLACED={});          VICTORY_CARD_STEPS_MORE={}",
        stage(),
        d[0],
        d[1],
        d[2] / 1024.0,
        d[3],
        refused_most(frames),
        FORWARDED.swap(0, Ordering::Relaxed) as f64 / frames,
        u8::from(forward_placed()),
        u8::from(crate::switch::card_steps_more()),
    );
    #[cfg(feature = "diagnostics")]
    {
        let noted = NOTED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut noted: Vec<_> = noted.into_iter().collect();
        noted.sort_unstable_by_key(|(_, e)| std::cmp::Reverse(e.0));
        for ((len, from, to), (n, src, dst)) in noted.into_iter().take(5) {
            let n = n as f64 / frames;
            if to.1 == 0 {
                tracing::info!("done on the card, per frame: {n:.2} fills of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x})", from.0, from.1);
            } else {
                tracing::info!(
                    "done on the card, per frame: {n:.2} copies of {len:#x} bytes from the host copy of {:#x}+{:#x} (last {src:#x}) \
                     to that of {:#x}+{:#x} (last {dst:#x})",
                    from.0,
                    from.1,
                    to.0,
                    to.1
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn copy(dst: usize, src: usize, len: usize, asked: bool) -> Does {
        Does::Copy { dst, src, len, asked }
    }

    fn fill(src: usize, len: usize, asked: bool) -> Does {
        Does::Fill { src, len, asked, to: true }
    }

    fn stuck(src: usize, len: usize) -> Does {
        Does::Fill { src, len, asked: false, to: false }
    }

    /// What is done on the card, as (place, level), in stage 2.
    fn planned(does: &[Does]) -> Vec<(usize, u32)> {
        plan(does, 2, true, &mut None).unwrap()
    }

    /// Only what is asked for is taken, all of it, and a step that stands
    /// in none of their ways stays where it is.
    #[test]
    fn steps_apart_from_one_another_are_taken() {
        let does = [
            copy(1000, 5000, 100, false),
            fill(2000, 64, true),
            Does::Refresh { shadow: 1, from: 0, to: 9000 },
            copy(3000, 6000, 100, true),
            fill(1000, 64, false),
            Does::Read { from: 3100, to: 4000, asked: false },
            stuck(3100, 5),
        ];
        assert_eq!(planned(&does), [(1, 0), (3, 0)]);
        // Two fills of the same bytes.
        assert_eq!(plan(&[fill(0, 64, true), fill(32, 64, true)], 1, true, &mut None), Ok(vec![(0, 0), (1, 0)]));
        assert_eq!(plan(&[fill(0, 64, false)], 1, true, &mut None), Ok(vec![]));
        // Ends that touch are apart.
        let does = [
            copy(1000, 5000, 100, true),
            copy(900, 9000, 100, false),
            copy(1100, 9000, 5, false),
            copy(4900, 9000, 100, false),
        ];
        assert_eq!(planned(&does), [(0, 0)]);
    }

    /// What depends on a taken step, or it on it, is taken too, on the level
    /// the order of the steps asks for.
    #[test]
    fn steps_that_depend_on_one_another_are_taken_in_order() {
        let taken = copy(1000, 5000, 100, true);
        // Reads what it writes, behind and ahead of it.
        assert_eq!(planned(&[taken, fill(1099, 64, false)]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[fill(1099, 64, false), taken]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(7000, 1050, 10, false)]), [(0, 0), (1, 1)]);
        // Writes what it reads, and what it writes.
        assert_eq!(planned(&[copy(5099, 9000, 1, false), taken]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(5099, 9000, 1, false)]), [(0, 0), (1, 1)]);
        assert_eq!(planned(&[taken, copy(999, 9000, 2, false)]), [(0, 0), (1, 1)]);
        // The same list twice.
        assert_eq!(planned(&[taken, taken]), [(0, 0), (1, 1)]);
        // A chain, with steps apart from it in between, and two fills of one
        // copy on one level.
        let does = [
            copy(8000, 7000, 50, false),
            taken,
            copy(2000, 1010, 20, false),
            fill(90_000, 10, false),
            fill(2000, 20, false),
            fill(2010, 20, true),
            copy(1000, 2005, 5, false),
            fill(1000, 100, false),
        ];
        assert_eq!(planned(&does), [(1, 0), (2, 1), (4, 2), (5, 2), (6, 2), (7, 3)]);
        // A fill is in nobody's way.
        assert_eq!(planned(&[taken, fill(5000, 100, false)]), [(0, 0)]);
        // A copy ahead that a taken one only shares its source with.
        assert_eq!(planned(&[copy(7000, 5000, 10, false), taken]), [(1, 0)]);
    }

    /// A copy at its place in a list is in the way of what reads or writes its
    /// bytes behind it, not of what did ahead of it.
    #[test]
    fn copies_at_their_place_stand_in_the_way_of_what_is_behind_them() {
        let placed = Does::Placed { dst: 2000, src: 3000, len: 64 };
        let behind = |does: &[Does]| {
            let mut found = None;
            let refused = plan(does, 2, true, &mut found);
            assert!(refused.is_ok() || found.is_some() && refused == Err(BEHIND_PLACED));
            assert_eq!(plan(does, 2, false, &mut None).is_err(), does.len() > 1 && !matches!(does, [_, Does::Fill { src: 5000, .. }]));
            found
        };
        assert_eq!(behind(&[fill(2032, 64, true), placed]), None);
        assert_eq!(behind(&[placed, fill(2032, 64, true)]), Some((0, 1)));
        assert_eq!(behind(&[placed, fill(5000, 64, true)]), None);
        assert_eq!(behind(&[fill(2000, 8, true), placed, fill(2000, 8, true)]), Some((1, 2)));
        // One that writes what it copies from, and one that writes over it.
        assert_eq!(behind(&[copy(3000, 5000, 8, true), placed]), None);
        assert_eq!(behind(&[placed, copy(3000, 5000, 8, true)]), Some((0, 1)));
        assert_eq!(behind(&[copy(2060, 5000, 8, true), placed]), None);
        assert_eq!(behind(&[placed, copy(2060, 5000, 8, true)]), Some((0, 1)));
    }

    /// A fill behind a copy at its place that reads only what the copy wrote
    /// reads the copy's source, and the submission is no longer refused; not
    /// when something between writes the source or the destination, or the
    /// fill reads past what the copy wrote.
    #[test]
    fn fills_behind_a_placed_copy_read_its_source() {
        let placed = Does::Placed { dst: 2000, src: 3000, len: 64 };
        let mut does = [placed, fill(2032, 16, true)];
        assert_eq!(forward_through_placed(&mut does), 1);
        assert_eq!(does[1], fill(3032, 16, true));
        assert_eq!(plan(&does, 2, false, &mut None), Ok(vec![(1, 0)]));
        // Past the end of what it wrote: as before.
        let mut does = [placed, fill(2032, 64, true)];
        assert_eq!(forward_through_placed(&mut does), 0);
        assert_eq!(plan(&does, 2, false, &mut None), Err(BEHIND_PLACED));
        // A copy between that writes the source, or the destination.
        for between in [copy(3010, 9000, 4, false), copy(2040, 9000, 4, false), Does::Run] {
            let mut does = [placed, between, fill(2032, 16, true)];
            assert_eq!(forward_through_placed(&mut does), 0);
        }
        // One that writes elsewhere does not stop it; a fill ahead of the
        // copy is left as it is.
        let mut does = [fill(2000, 8, true), placed, copy(7000, 9000, 4, false), fill(2000, 8, true)];
        assert_eq!(forward_through_placed(&mut does), 1);
        assert_eq!(does[0], fill(2000, 8, true));
        assert_eq!(does[3], fill(3000, 8, true));
        // A copy whose source and destination meet is left alone.
        let mut does = [Does::Placed { dst: 2000, src: 2010, len: 64 }, fill(2000, 8, true)];
        assert_eq!(forward_through_placed(&mut does), 0);
        // The copy's source is still the copy's: something behind the fill
        // that writes it stays in the copy's way.
        let mut does = [placed, fill(2000, 8, true), copy(3000, 9000, 4, true)];
        assert_eq!(forward_through_placed(&mut does), 1);
        assert_eq!(plan(&does, 2, false, &mut None), Err(BEHIND_PLACED));
    }

    /// Whatever the steps, done level by level (in a level every read
    /// before every write) they read and leave what they read and leave one
    /// after the other, the CPU's steps ahead of all of them.
    #[test]
    fn levels_do_what_the_order_does() {
        let mut seed = 12345u32;
        let mut random = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) % n
        };
        let (mut done, mut refused) = (0, 0);
        for _ in 0..4000 {
            let does: Vec<Does> = (0..2 + random(9))
                .map(|_| {
                    let (at, other, len) = (random(60) as usize, random(60) as usize, 1 + random(8) as usize);
                    let asked = random(4) == 0;
                    match random(8) {
                        0..4 => copy(at, other, len, asked),
                        4..6 => fill(at, len, asked),
                        6 => stuck(at, len),
                        _ => Does::Read { from: at, to: at + len, asked: false },
                    }
                })
                .collect();
            let Ok(chosen) = plan(&does, 2, true, &mut None) else {
                refused += 1;
                continue;
            };
            done += 1;
            let start: Vec<u32> = (0..80).collect();
            // One after the other: what each reads, and what is left.
            let mut memory = start.clone();
            let mut wanted = Vec::new();
            for d in &does {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                wanted.push(memory[from..to].to_vec());
                if let Does::Copy { dst, src, len, .. } = *d {
                    memory.copy_within(src..src + len, dst);
                }
            }
            // The CPU's, then the card's.
            let mut cpu = start.clone();
            let taken = |i: usize| chosen.iter().any(|c| c.0 == i);
            for (i, d) in does.iter().enumerate().filter(|&(i, _)| !taken(i)) {
                let (from, to) = match *d {
                    Does::Read { from, to, .. } => (from, to),
                    _ => reads_writes(d).unwrap().0,
                };
                assert_eq!(cpu[from..to], wanted[i][..], "step {i} of {does:?}");
                if let Does::Copy { dst, src, len, .. } = *d {
                    cpu.copy_within(src..src + len, dst);
                }
            }
            let mut card = cpu.clone();
            for level in 0..=chosen.iter().map(|c| c.1).max().unwrap_or(0) {
                let of: Vec<usize> = chosen.iter().filter(|c| c.1 == level).map(|c| c.0).collect();
                let before = card.clone();
                for i in of {
                    let ((from, to), (dst, _)) = reads_writes(&does[i]).unwrap();
                    assert_eq!(before[from..to], wanted[i][..], "step {i} of {does:?}: {chosen:?}");
                    if matches!(does[i], Does::Copy { .. }) {
                        card[dst..dst + to - from].copy_from_slice(&before[from..to]);
                    }
                }
            }
            assert_eq!(card, memory, "{does:?}: {chosen:?}");
        }
        assert!(done > 500 && refused > 100, "{done} {refused}");
    }

    /// `VICTORY_SUBMIT_REUSE=1`'s plan (its buffers made once, no boxed
    /// iterator per step) answers as the plan without it, refusals, levels,
    /// order and the step behind a placed copy alike.
    #[test]
    fn the_plan_with_kept_buffers_is_the_same() {
        let mut seed = 777u32;
        let mut random = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) % n
        };
        let (mut planned_some, mut refused) = (0, 0);
        for _ in 0..6000 {
            let does: Vec<Does> = (0..1 + random(14))
                .map(|_| {
                    let (at, other, len) = (random(80) as usize, random(80) as usize, random(9) as usize);
                    let asked = random(3) == 0;
                    match random(10) {
                        0..4 => copy(at, other, len, asked),
                        4..6 => fill(at, len, asked),
                        6 => stuck(at, len),
                        7 => Does::Read { from: at, to: at + len, asked: random(6) == 0 },
                        8 => Does::Placed { dst: at, src: other, len },
                        _ => Does::Refresh { shadow: other, from: at, to: at + len },
                    }
                })
                .collect();
            for stage in [1, 2] {
                for by_order in [false, true] {
                    let (mut behind_old, mut behind_new) = (None, None);
                    let old = plan_with(&does, stage, by_order, &mut behind_old, false, MOST);
                    let new = plan_with(&does, stage, by_order, &mut behind_new, true, MOST);
                    assert_eq!(old, new, "{does:?} stage {stage} by order {by_order}");
                    assert_eq!(behind_old, behind_new, "{does:?} stage {stage} by order {by_order}");
                    match old {
                        Ok(c) if !c.is_empty() => planned_some += 1,
                        Err(_) => refused += 1,
                        _ => {}
                    }
                }
            }
        }
        assert!(planned_some > 1000 && refused > 1000, "{planned_some} {refused}");
    }

    const TOO_MANY: &str = "too many steps depend on it";

    /// `n` fills of 480 bytes, each at a place of its own in a heap a
    /// flight declares written as a whole (all asked).
    fn ring(n: usize) -> Vec<Does> {
        (0..n).map(|i| fill(0x1000_0000 + i * 0x200, 0x1e0, true)).collect()
    }

    /// `VICTORY_CARD_STEPS_MORE=1`: a submission with more fills under
    /// flights' writes than [`MOST`] is done on the card, every one of them
    /// on the first level; up to [`MOST`] the answer is the old one, and
    /// over [`MORE_MOST`] it is refused all the same.
    #[test]
    fn more_room_takes_what_the_old_cap_refused() {
        for reuse in [false, true] {
            let at_most = ring(MOST);
            let all: Vec<(usize, u32)> = (0..MOST).map(|i| (i, 0)).collect();
            assert_eq!(plan_with(&at_most, 2, true, &mut None, reuse, MOST).as_deref(), Ok(&all[..]));
            assert_eq!(plan_with(&at_most, 2, true, &mut None, reuse, MORE_MOST).as_deref(), Ok(&all[..]));
            // One more: refused under the old cap, taken whole under the new.
            let over = ring(MOST + 1);
            assert_eq!(plan_with(&over, 2, true, &mut None, reuse, MOST), Err(TOO_MANY));
            let all: Vec<(usize, u32)> = (0..=MOST).map(|i| (i, 0)).collect();
            assert_eq!(plan_with(&over, 2, true, &mut None, reuse, MORE_MOST).as_deref(), Ok(&all[..]));
            // At the new cap, and one over it.
            assert!(plan_with(&ring(MORE_MOST), 2, true, &mut None, reuse, MORE_MOST).is_ok());
            assert_eq!(plan_with(&ring(MORE_MOST + 1), 2, true, &mut None, reuse, MORE_MOST), Err(TOO_MANY));
        }
    }

    /// With room for more, a fill that no flight writes (not asked) and that
    /// no taken copy writes stays on the CPU, done now; one that reads what
    /// a taken copy writes is taken and stands behind it, and one ahead of
    /// the copy that reads what it writes stands ahead of it; ends that
    /// only touch are apart; a fill that cannot be given its bytes and reads
    /// what the copy writes refuses the lot. As under the old cap.
    #[test]
    fn more_room_keeps_what_stands_in_the_way() {
        let n = MOST + 100;
        let mut does = ring(n);
        // Not asked, apart from all: stays on the CPU.
        does.push(fill(0x5000_0000, 0x1e0, false));
        // Ahead of the copy, reads what it writes: taken, level 0.
        does.push(fill(0x6000_0000, 0x10, false));
        // The copy, asked: it writes 0x6000_0000..+0x100, behind that read.
        does.push(copy(0x6000_0000, 0x7000_0000, 0x100, true));
        // Behind it: reads its last byte (taken, behind it); begins where it
        // ends (apart, not taken); reads its first bytes, asked (behind it).
        does.push(fill(0x6000_00ff, 0x10, false));
        does.push(fill(0x6000_0100, 0x10, false));
        does.push(fill(0x6000_0000, 0x1e0, true));
        let mut stuck_behind = does.clone();
        stuck_behind.push(stuck(0x6000_0080, 4));
        for reuse in [false, true] {
            assert_eq!(plan_with(&does, 2, true, &mut None, reuse, MOST), Err(TOO_MANY));
            let chosen = plan_with(&does, 2, true, &mut None, reuse, MORE_MOST).unwrap();
            let mut want: Vec<(usize, u32)> = (0..n).map(|i| (i, 0)).collect();
            want.extend([(n + 1, 0), (n + 2, 1), (n + 3, 2), (n + 5, 2)]);
            assert_eq!(chosen, want);
            assert!(plan_with(&stuck_behind, 2, true, &mut None, reuse, MORE_MOST).is_err());
            // Without the ring the same steps are planned the same way under
            // either cap (their places shifted by the ring's length).
            let small = &does[n..];
            let old = plan_with(small, 2, true, &mut None, reuse, MOST).unwrap();
            assert_eq!(plan_with(small, 2, true, &mut None, reuse, MORE_MOST).as_ref(), Ok(&old));
            let shifted: Vec<(usize, u32)> = old.iter().map(|&(i, l)| (i + n, l)).collect();
            assert_eq!(chosen[n..], shifted[..]);
        }
    }

    /// Whatever the steps, a cap changes only whether the plan is refused
    /// for their number: under it the plan is that of no cap at all.
    #[test]
    fn the_cap_changes_nothing_but_the_refusal() {
        let mut seed = 4242u32;
        let mut random = move |n: u32| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            (seed >> 16) % n
        };
        let (mut over, mut under) = (0, 0);
        for _ in 0..16 {
            let len = MOST - 1000 + random(3000) as usize;
            let does: Vec<Does> = (0..len)
                .map(|_| {
                    let (at, other) = (random(1 << 15) as usize * 16, random(1 << 15) as usize * 16);
                    match random(1000) {
                        0..2 => copy(at, other, 1 + random(64) as usize, random(2) == 0),
                        2..4 => stuck(at, 1 + random(32) as usize),
                        4..6 => Does::Refresh { shadow: random(4) as usize, from: at, to: at + 64 },
                        r => fill(at, 1 + random(480) as usize, r % 10 != 0),
                    }
                })
                .collect();
            for reuse in [false, true] {
                let free = plan_with(&does, 2, true, &mut None, reuse, usize::MAX);
                for most in [MOST, MORE_MOST] {
                    let capped = plan_with(&does, 2, true, &mut None, reuse, most);
                    match (&free, &capped) {
                        (Ok(f), Err(why)) => {
                            assert!(*why == TOO_MANY && f.len() > most, "{} {most} {why}", f.len());
                            over += 1;
                        }
                        // Refused for another reason found later.
                        (Err(_), Err(TOO_MANY)) => {}
                        _ => {
                            assert_eq!(free, capped);
                            under += 1;
                        }
                    }
                }
            }
        }
        assert!(over > 0 && under > 0, "{over} {under}");
    }

    /// The caps without the switch are the old ones; with it, more. A
    /// buffer between is made of [`BETWEEN`] bytes, as always, unless a
    /// submission needs more.
    #[test]
    fn the_caps_and_the_room_made() {
        assert_eq!(caps(false), (MOST, BETWEEN));
        assert_eq!(caps(true), (MORE_MOST, MORE_BETWEEN));
        assert_eq!(room_for(0), BETWEEN);
        assert_eq!(room_for(1), BETWEEN);
        assert_eq!(room_for(BETWEEN), BETWEEN);
        assert_eq!(room_for(BETWEEN + 1), 2 * BETWEEN);
        assert_eq!(room_for(20 << 20), 32 << 20);
        assert_eq!(room_for(MORE_BETWEEN), MORE_BETWEEN);
    }

    /// The pool gives the smallest buffer with room enough, the last of
    /// equals: with all of [`BETWEEN`] bytes, the last, as its `pop` did.
    #[test]
    fn the_pool_gives_the_smallest_with_room() {
        assert_eq!(pick([], 1), None);
        assert_eq!(pick([BETWEEN; 5], 0), Some(4));
        assert_eq!(pick([BETWEEN; 5], BETWEEN), Some(4));
        assert_eq!(pick([BETWEEN; 5], BETWEEN + 1), None);
        let rooms = [BETWEEN, 4 * BETWEEN, 2 * BETWEEN, BETWEEN, 2 * BETWEEN];
        assert_eq!(pick(rooms, 100), Some(3));
        assert_eq!(pick(rooms, BETWEEN + 1), Some(4));
        assert_eq!(pick(rooms, 2 * BETWEEN + 1), Some(1));
        assert_eq!(pick(rooms, 4 * BETWEEN + 1), None);
    }

    /// Refusals are counted by their check, for the frame-rate line.
    #[test]
    fn refusals_are_counted_by_why() {
        const MINE: &str = "a check of this test";
        let before = DONE[3].load(Ordering::Relaxed);
        for _ in 0..1000 {
            count_refused(MINE);
        }
        assert!(DONE[3].load(Ordering::Relaxed) >= before + 1000);
        let line = refused_most(10.0);
        assert!(line.contains(&format!("{MINE} 100.00")), "{line}");
        assert!(!refused_most(1.0).contains(MINE));
    }

    /// A list of ours with room for more than [`BETWEEN`] bytes, given back
    /// and taken again by one that needs as much.
    #[test]
    fn a_list_with_more_room() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let own = host.own_list(BETWEEN + 1).unwrap();
        assert!(own.room > BETWEEN);
        // SAFETY: a live buffer.
        assert!(unsafe { own.between.GetDesc() }.Width >= own.room);
        own.list.close();
        POOL.lock().unwrap().push(own);
        let own = host.own_list(BETWEEN + 1).unwrap();
        assert!(own.room > BETWEEN);
        own.list.close();
        POOL.lock().unwrap().push(own);
    }

    /// What cannot be done on the card refuses the lot, where it stands in
    /// the way.
    #[test]
    fn steps_in_the_way_are_refused() {
        let taken = copy(1000, 5000, 100, true);
        assert!(plan(&[taken, Does::Run], 2, true, &mut None).is_err());
        // A texture that itself waits for flights; a fill that cannot be
        // taken but waits.
        assert!(plan(&[taken, Does::Read { from: 1, to: 2, asked: true }], 2, true, &mut None).is_err());
        assert!(plan(&[Does::Fill { src: 1, len: 1, asked: true, to: false }], 2, true, &mut None).is_err());
        // Reads on the CPU of what it writes: behind it, not ahead of it.
        for read in [Does::Read { from: 900, to: 1001, asked: false }, stuck(1050, 3)] {
            assert!(plan(&[taken, read], 2, true, &mut None).is_err(), "{read:?} behind");
            assert_eq!(planned(&[read, taken]), [(1, 0)], "{read:?} ahead");
        }
        // Also of what is taken along.
        assert!(plan(&[taken, copy(3000, 1000, 10, false), stuck(3005, 1)], 2, true, &mut None).is_err());
        // Into itself, and copies without stage 2.
        assert!(plan(&[copy(1000, 1050, 100, true)], 2, true, &mut None).is_err());
        assert!(plan(&[taken], 1, true, &mut None).is_err());
        assert!(plan(&[fill(1000, 4, true), copy(1000, 5000, 100, false)], 1, true, &mut None).is_err());
    }

    #[test]
    fn a_refresh_of_another_host_copy_is_seen() {
        let does = [Does::Refresh { shadow: 7, from: 100, to: 200 }];
        assert!(!elsewhere(&does, 7, 100, 200));
        assert!(elsewhere(&does, 8, 199, 300));
        assert!(!elsewhere(&does, 8, 200, 300));
    }

    /// A value written behind a flight, or a read-back, is in no host copy
    /// before it lands.
    #[test]
    fn what_no_host_copy_holds_is_refused() {
        let writers = [Writer { shadow: None, from: 100, to: 108, copy: false }];
        assert!(holder(&writers, 104, 120).is_err());
    }

    /// `VICTORY_PREP_AHEAD=2`: what the submission being sent writes is
    /// seen by the plan as a flight's (gate G1): a read-back of it there is
    /// in no host copy yet; its copies on the card are copies not landed.
    #[test]
    fn what_is_being_sent_is_seen_by_the_plan() {
        let sending = |writers: Vec<Writer>, copied: Vec<Writer>| prep::Sending {
            written: vec![(100, 108)],
            narrow: Vec::new(),
            writes: Vec::new(),
            lists: 1,
            own: !copied.is_empty(),
            card_done: false,
            placed: false,
            placed_in: Vec::new(),
            writers,
            copied,
            after: Vec::new(),
        };
        let mut line = Line {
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
        };
        assert!(line_writers(&line).is_empty());
        line.sending = Some(sending(vec![Writer { shadow: None, from: 100, to: 108, copy: false }], Vec::new()));
        let writers = line_writers(&line);
        assert_eq!(writers.iter().map(|w| (w.from, w.to)).collect::<Vec<_>>(), [(100, 108)]);
        assert!(holder(&writers, 104, 120).is_err_and(|e| e == "a read-back or a value behind a flight is written there"));
        // Its copies on the card, as `copies` finds them (stage 2 only).
        line.sending = Some(sending(Vec::new(), vec![Writer { shadow: None, from: 200, to: 300, copy: true }]));
        if stage() == 2 {
            assert_eq!(copies(&line).iter().map(|w| (w.from, w.to, w.copy)).collect::<Vec<_>>(), [(200, 300, true)]);
        } else {
            assert!(copies(&line).is_empty());
        }
    }

    /// Reads are all before writes, between two buffers and within one, and
    /// the buffers are usable in the lists that follow in the same call.
    #[test]
    fn the_card_copies_what_is_recorded() {
        let Some(host) = host() else {
            return; // no host GPU
        };
        let (a, a_data) = host.shared_buffer(1 << 16).unwrap();
        let (b, b_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: mappings of 64 KiB.
        let (a_bytes, b_bytes) =
            unsafe { (std::slice::from_raw_parts_mut(a_data, 1 << 16), std::slice::from_raw_parts_mut(b_data, 1 << 16)) };
        for (i, (x, y)) in a_bytes.iter_mut().zip(b_bytes.iter_mut()).enumerate() {
            (*x, *y) = (i as u8 ^ (i >> 8) as u8, 0xee);
        }
        let was = a_bytes.to_vec();
        let own = host.own_list(BETWEEN).unwrap();
        // Within `a` (there and back), from `a` to `b`, and a read alone.
        record(
            true,
            &own.list.list,
            &own.between,
            &[(&a, 33, 0, 100), (&a, 2000, 256, 100), (&a, 5001, 512, 7), (&a, 9, 1024, 4)],
            &[(&a, 2000, 0, 100), (&a, 33, 256, 100), (&b, 77, 512, 7)],
        );
        // A level behind it, of what it wrote.
        record(false, &own.list.list, &own.between, &[(&b, 77, 2048, 7)], &[(&b, 1077, 2048, 7)]);
        own.list.close();
        // A list behind it that uses the buffers in other ways.
        let next = host.new_list().unwrap();
        let (out, out_data) = host.shared_buffer(1 << 16).unwrap();
        // SAFETY: an open list; live buffers.
        unsafe {
            next.list.CopyBufferRegion(&out, 0, &own.between, 1024, 4);
            next.list.CopyBufferRegion(&b, 4096, &a, 33, 100);
        }
        next.close();
        host.execute(&[&own.list, &next]);
        // With the debug layer (`VICTORY_D3D12_DEBUG=1`, diagnostics).
        assert_eq!(host.log_messages(), None);
        assert_eq!(a_bytes[2000..2100], was[33..133]);
        assert_eq!(a_bytes[33..133], was[2000..2100]);
        assert_eq!(b_bytes[77..84], was[5001..5008]);
        assert_eq!(b_bytes[1077..1084], was[5001..5008]);
        assert_eq!(b_bytes[4096..4196], was[2000..2100]);
        // SAFETY: a mapping of 64 KiB.
        assert_eq!(unsafe { std::slice::from_raw_parts(out_data, 4) }, &was[9..13]);
        assert!(b_bytes[..77].iter().all(|&x| x == 0xee));
        a_bytes[2000..2100].copy_from_slice(&was[2000..2100]);
        a_bytes[33..133].copy_from_slice(&was[33..133]);
        assert_eq!(a_bytes, &was[..]);
        // As the landing does: its next use records anew.
        POOL.lock().unwrap().push(own);
        let own = host.own_list(BETWEEN).unwrap();
        own.list.close();
    }

    /// The whole way, in a process of its own with the relay on:
    /// `VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 cargo test -p victory-gpu --lib
    /// card_steps -- --ignored --test-threads=1`. A flight's list writes
    /// part of what the next submission's copy reads, the title wrote the
    /// rest; the copy is done on the card behind the flight, and a second
    /// one reads what the first wrote. Title memory ends as on the CPU.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 and a process of its own"]
    fn a_copy_behind_a_flight_reads_what_the_flight_wrote() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const LEN: usize = 4 << 20;
        // Without it (`TEST_UNWATCHED=1`) the title's bytes cannot be put in
        // under a flight's writes: the flights that declared them are waited
        // for.
        let write_watch = if std::env::var_os("TEST_UNWATCHED").is_some() { 0 } else { 0x20_0000 };
        let Some(host) = host() else {
            return;
        };
        assert!(relay_exact() && stage() == 2, "set VICTORY_RELAY=2 VICTORY_CARD_STEPS=2");
        // Two title buffers: in the first a copy within it, from it into the
        // second, and back.
        let (title, start) = {
            // SAFETY: memory of our own, never freed.
            let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | write_watch, PAGE_READWRITE) }.cast::<u8>();
            assert!(!base.is_null());
            // SAFETY: `LEN` bytes just committed.
            (unsafe { std::slice::from_raw_parts_mut(base, LEN) }, base as usize)
        };
        const HALF: usize = LEN / 2;
        crate::shadow::register(0x1111, start as u64, HALF as u64);
        crate::shadow::register(0x2222, (start + HALF) as u64, HALF as u64);
        let first = crate::shadow::find(start as u64, 64).unwrap();
        let (slow_from, slow_to) = (host.uav_buffer(64 << 20).unwrap(), host.uav_buffer(64 << 20).unwrap());
        let before = DONE[1].load(Ordering::Relaxed);
        let mut lists = Vec::new();
        for round in 0..8usize {
            // The title writes; then a "shader" of a flight writes 300 bytes
            // of what the copy reads, behind some work.
            let seed = |i: usize| (i * 7 + round * 13 + i / 251) as u8;
            for (i, b) in title[4000..6000].iter_mut().enumerate() {
                *b = seed(i);
            }
            let (upload, data) = host.upload_buffer(4096).unwrap();
            for i in 0..300 {
                // SAFETY: inside the mapping.
                unsafe { data.add(i).write(0x80 | (round * 31 + i) as u8) };
            }
            let a = host.new_list().unwrap();
            first.refresh(&a, start as u64, HALF as u64);
            first.gpu_writes(&a, start as u64, HALF as u64);
            // SAFETY: an open list; live buffers.
            unsafe {
                for _ in 0..24 {
                    a.list.CopyBufferRegion(&slow_to, 0, &slow_from, 0, 64 << 20);
                }
                a.list.CopyBufferRegion(&first.buffer, 4500, &upload, 0, 300);
                a.list
                    .ResourceBarrier(&[transition(&first.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            }
            a.close();
            host.execute_own(&a);
            // With the flight in the air, beside what it writes.
            for (i, b) in title[5300..5400].iter_mut().enumerate() {
                *b = seed(1300 + i) ^ 0x5c;
            }
            // Thousands of runs of bytes of its own.
            for b in title[1_700_000..1_708_000].iter_mut().step_by(2) {
                *b = 1 + round as u8;
            }
            // Into the second buffer, and within the first.
            let b = host.new_list().unwrap();
            b.defer_copy((start + HALF + 100) as *mut u8, (start + 4001) as *const u8, 1500);
            b.defer_copy((start + 900_001) as *mut u8, (start + 4400) as *const u8, 777);
            b.defer_copy((start + HALF + 10_000) as *mut u8, (start + 1_700_000) as *const u8, 8000);
            // What depends on them: a copy of the first copy, upload memory
            // filled from that, and the first one's bytes copied over.
            b.defer_copy((start + 1_500_000) as *mut u8, (start + HALF + 600) as *const u8, 700);
            let (staging, staged) = b.upload(host, 4096).unwrap();
            b.defer_fill_buffer(&staging, staged, (start + 1_500_100) as *const u8, 500);
            b.defer_copy((start + HALF + 300) as *mut u8, (start + 8000) as *const u8, 64);
            b.close();
            host.execute_own(&b);
            // What the first wrote, read by the next submission.
            let c = host.new_list().unwrap();
            c.defer_copy((start + 1_200_000) as *mut u8, (start + HALF + 100) as *const u8, 1500);
            c.close();
            let number = host.execute_own(&c);
            settle_now(WHY_SYNC);
            assert!(FINISHED.load(Ordering::Acquire) >= number);
            let wanted: Vec<u8> = (0..2000)
                .map(|i| match i {
                    500..800 => 0x80 | (round * 31 + i - 500) as u8,
                    1300..1400 => seed(i) ^ 0x5c,
                    _ => seed(i),
                })
                .collect();
            assert!(title[4000..6000] == wanted[..], "what the flight wrote, round {round}");
            // (The copy over the first one's bytes came last.)
            let mut over = wanted[1..1501].to_vec();
            over[200..264].fill(0);
            assert!(title[HALF + 100..HALF + 1600] == over[..], "the copy to the other buffer, round {round}");
            assert!(title[1_500_000..1_500_700] == wanted[501..1201], "the copy behind a copy, round {round}");
            // SAFETY: the mapping, which the flight wrote and has landed.
            let staged = unsafe { std::slice::from_raw_parts(staged, 500) };
            assert!(staged == &wanted[601..1101], "the fill behind it, round {round}");
            assert!(title[900_001..900_778] == wanted[400..1177], "the copy within the buffer, round {round}");
            assert!(title[1_200_000..1_201_500] == over[..], "the copy of the copy, round {round}");
            assert!(title[HALF..HALF + 100].iter().all(|&x| x == 0));
            assert!(title[HALF + 1600..HALF + 10_000].iter().all(|&x| x == 0));
            assert!(title[HALF + 18_000..].iter().all(|&x| x == 0));
            let runs = &title[HALF + 10_000..HALF + 18_000];
            assert!(runs.chunks(2).all(|b| b == [1 + round as u8, 0]), "the runs, round {round}");
            a.keep(&upload);
            lists.extend([a, b, c]);
        }
        assert_eq!(host.log_messages(), None);
        let done = DONE[1].load(Ordering::Relaxed) - before;
        eprintln!("{done} of 48 copies were done on the card, {} submissions waited", DONE[3].load(Ordering::Relaxed));
        eprintln!("settles for title memory under shader writes: {}", LATE_STATS[WHY_STALE].load(Ordering::Relaxed));
        assert!(done >= 20, "only {done} copies were done on the card");
    }

    /// `VICTORY_PREP_AHEAD=2` the whole way, in a process of its own:
    /// `VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 VICTORY_PREP_AHEAD=2
    /// VICTORY_CARD_BUFFERS_MIN_KB=64 cargo test -p victory-gpu --lib
    /// prepared_beside -- --ignored --test-threads=1`. A flight writes part
    /// of what a submission sent ahead copies on the card (its copy from the
    /// first buffer into the second); the sender holds that one, and the
    /// next submission, which copies what it copied, is prepared beside it:
    /// its steps are planned against what the one being sent writes (gate
    /// G1), and its refreshes are made beside that one's copies in the
    /// card's memory, which take only their own submission's changes (G4).
    /// Title memory ends as on the CPU.
    #[test]
    #[ignore = "wants VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 VICTORY_PREP_AHEAD=2 VICTORY_CARD_BUFFERS_MIN_KB=64, a process of its own"]
    fn a_copy_prepared_beside_the_sending_reads_what_it_copies() {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        const LEN: usize = 4 << 20;
        const HALF: usize = LEN / 2;
        let Some(host) = host() else {
            return;
        };
        assert!(relay_exact() && stage() == 2 && prep::pipe(), "set VICTORY_RELAY=2 VICTORY_CARD_STEPS=2 VICTORY_PREP_AHEAD=2");
        let (title, start) = {
            // SAFETY: memory of our own, never freed.
            let base = unsafe { VirtualAlloc(std::ptr::null(), LEN, MEM_RESERVE | MEM_COMMIT | 0x20_0000, PAGE_READWRITE) }.cast::<u8>();
            assert!(!base.is_null());
            // SAFETY: `LEN` bytes just committed.
            (unsafe { std::slice::from_raw_parts_mut(base, LEN) }, base as usize)
        };
        crate::shadow::register(0x3333, start as u64, HALF as u64);
        crate::shadow::register(0x4444, (start + HALF) as u64, HALF as u64);
        let first = crate::shadow::find(start as u64, 64).unwrap();
        let second = crate::shadow::find((start + HALF) as u64, 64).unwrap();
        assert!(first.carded() && second.carded(), "set VICTORY_CARD_BUFFERS_MIN_KB=64");
        let (slow_from, slow_to) = (host.uav_buffer(64 << 20).unwrap(), host.uav_buffer(64 << 20).unwrap());
        let beside = prep::STATS[prep::STEPS_BESIDE].load(Ordering::Relaxed);
        prep::HOLD_US.store(30_000, Ordering::Relaxed);
        let mut kept = Vec::new();
        for round in 0..6usize {
            let seed = |i: usize| (i * 11 + round * 17 + i / 239) as u8;
            for (i, b) in title[4000..6000].iter_mut().enumerate() {
                *b = seed(i);
            }
            let (upload, data) = host.upload_buffer(4096).unwrap();
            for i in 0..300 {
                // SAFETY: inside the mapping.
                unsafe { data.add(i).write(0x40 | (round * 29 + i) as u8) };
            }
            let a = host.new_list().unwrap();
            first.refresh(&a, start as u64, HALF as u64);
            first.gpu_writes(&a, start as u64, HALF as u64);
            // SAFETY: an open list; live buffers.
            unsafe {
                for _ in 0..24 {
                    a.list.CopyBufferRegion(&slow_to, 0, &slow_from, 0, 64 << 20);
                }
                a.list.CopyBufferRegion(&first.buffer, 4500, &upload, 0, 300);
                a.list
                    .ResourceBarrier(&[transition(&first.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            }
            a.close();
            host.execute_own(&a);
            // Sent ahead, and held by the sender.
            let b = host.new_list().unwrap();
            b.defer_copy((start + HALF + 100) as *mut u8, (start + 4001) as *const u8, 1500);
            b.close();
            host.execute_late(vec![crate::list::Detached::of(b)], vec![0]);
            // Title bytes the next one's shader reads: refreshed while the
            // one held has not taken its changes, which are not these.
            for (i, b) in title[HALF + 200_000..HALF + 204_096].iter_mut().enumerate() {
                *b = (i * 3 + round * 5) as u8 | 1;
            }
            // Prepared beside it: it reads what it copies, and a "shader"
            // copies those title bytes into the first buffer.
            let c = host.new_list().unwrap();
            c.defer_copy((start + 1_200_000) as *mut u8, (start + HALF + 100) as *const u8, 1500);
            second.refresh(&c, (start + HALF + 200_000) as u64, 4096);
            first.gpu_writes(&c, (start + 1_600_000) as u64, 4096);
            // SAFETY: an open list; live buffers.
            unsafe {
                c.list.CopyBufferRegion(&first.buffer, 1_600_000, &second.buffer, 200_000, 4096);
                c.list
                    .ResourceBarrier(&[transition(&first.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
            }
            c.close();
            host.execute_late(vec![crate::list::Detached::of(c)], vec![0]);
            settle_now(WHY_SYNC);
            let wanted: Vec<u8> = (0..2000)
                .map(|i| match i {
                    500..800 => 0x40 | (round * 29 + i - 500) as u8,
                    _ => seed(i),
                })
                .collect();
            assert!(title[4000..6000] == wanted[..], "what the flight wrote, round {round}");
            assert!(title[HALF + 100..HALF + 1600] == wanted[1..1501], "the copy sent ahead, round {round}");
            assert!(title[1_200_000..1_201_500] == wanted[1..1501], "the copy prepared beside it, round {round}");
            assert!(title[1_600_000..1_604_096] == title[HALF + 200_000..HALF + 204_096], "its refresh, round {round}");
            a.keep(&upload);
            kept.push(a);
        }
        prep::HOLD_US.store(0, Ordering::Relaxed);
        assert_eq!(host.log_messages(), None);
        let beside = prep::STATS[prep::STEPS_BESIDE].load(Ordering::Relaxed) - beside;
        eprintln!("{beside} of 6 submissions had steps on the card planned beside a sending");
        assert!(beside >= 3, "only {beside} submissions were planned beside a sending");
    }
}
