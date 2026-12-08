//! What goes up to copies in the card's memory goes up as it was when its
//! submission was prepared (`VICTORY_SEND_OWN`, on by default; `0`: as
//! before).
//!
//! The sends were copies out of the copies' CPU sides, which the card makes
//! when it comes to the submission. By then later submissions are prepared
//! (two frames of them with `VICTORY_RELAY`), and their refreshes have
//! written the same CPU sides: the earlier submission's shaders then read a
//! later one's bytes. For what the title's CPU writes that is as on the
//! console (it does not write what the card still reads). But the title's
//! own buffer copies are commands in its lists, and those are done by us
//! when a submission is prepared: "a value to a buffer, a draw that reads
//! it" in one submission and the same with another value in the next is
//! ordinary, and both draws read the second value.
//!
//! So each submission's bytes are taken out of the CPU sides into memory of
//! the submission's own when they are taken from the dirty lists, and the
//! card copies them from there. Runs of a few words, which a refresh that
//! sends only what changed makes many of, go as pairs of offset and value,
//! stored by one dispatch per copy; the others as a copy each.

use std::collections::HashMap;

use super::*;
use crate::shadow::Shadow;

pub(super) fn own() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_OWN").is_none_or(|v| v != "0"))
}

/// Runs up to this many bytes go as pairs.
const SHORT: usize = 256;

/// Whether a run of `len` bytes at offset `at` of a copy goes as pairs.
fn short(at: usize, len: usize) -> bool {
    len <= SHORT && at % 4 == 0 && len % 4 == 0
}

/// Whether a run of `len` bytes at offset `at` of a copy in the card's memory
/// is no copy command of its own, but pairs of one dispatch.
pub(crate) fn goes_as_words(at: usize, len: usize) -> bool {
    own() && short(at, len)
}

/// Whether the title's bytes that go in under flights' writes
/// (`Shadow::merge_under_writes`) go in by whole words
/// (`VICTORY_UNDER_WORDS=0`: by the bytes that changed, as before).
///
/// By bytes nearly every run (a float's three low bytes) was a copy command
/// of its own, and a submission with more than 4,096 of them stood until the
/// flights had landed: 4 to 14 ms of a steady frame (session play-1125-0203:
/// "more changed runs than a submission sends up"), for some 20 KB. Whole
/// words are pairs of one dispatch, and are not counted.
///
/// A word is taken to be the title's or the shaders', not shared: where the
/// title changed a byte of a word of which a flight's shader writes another
/// byte, that byte is as it was before the flight. The landing rests on the
/// same ([`crate::shadow::exact_back`]).
pub(crate) fn words_under() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| own() && std::env::var_os("VICTORY_UNDER_WORDS").is_none_or(|v| v != "0"))
}

const SCATTER: &str = r#"
#define RS "RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)"
cbuffer Part : register(b0) { uint at; uint count; };
ByteAddressBuffer pairs : register(t0);
RWByteAddressBuffer card : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= count) return;
    uint2 p = pairs.Load2(at + id.x * 8u);
    card.Store(p.x, p.y);
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pass(host: &Host) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| {
        let code = compile(SCATTER, windows::core::s!("main"), windows::core::s!("cs_5_1")).ok()?;
        // SAFETY: the code lives through the calls; the root signature is
        // inside it.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code).ok()?;
            let pso: ID3D12PipelineState = host
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
                .ok()?;
            name(&pso, || "victory: changed words sent to the card".into());
            Some(Pass { root, pso })
        }
    })
    .as_ref()
}

/// Memory a submission's sends come from, mapped.
pub(super) struct Memory {
    buffer: ID3D12Resource,
    data: usize,
    size: u64,
    /// With [`staged`]: as much of the card's memory, made when first used.
    card: Option<ID3D12Resource>,
}

// SAFETY: a D3D12 object (free-threaded) and its mapping, with one owner.
unsafe impl Send for Memory {}

/// What submissions that have run gave back.
static SPARE: Mutex<Vec<Memory>> = Mutex::new(Vec::new());

/// At most this much is kept (of the card's memory, with [`on_card`]; with
/// [`staged`] each piece has as much on the card as well).
fn kept() -> u64 {
    if on_card() || staged() { 256 << 20 } else { 768 << 20 }
}

/// `VICTORY_SEND_STAGE=1` (off by default): a submission's sends go first,
/// in one copy, from the PC memory they are taken to into memory of the card
/// of their own, on a copy queue of ours, as soon as they are taken; the
/// list that brings the copies up to date waits for that copy (on the card,
/// a queue's wait for a fence), then copies and scatters from the card's
/// memory.
///
/// Why: those copies cross the bus at the bus's rate on the drawing queue,
/// where nothing overlaps them (28.6 MB a frame, ~1.1 ms in the lists that
/// bring the copies up to date, run 1205-010543; the same copies from the
/// card's memory took 0.4 ms of 5.4, `on_card`). On the copy queue they
/// cross beside the title's lists of earlier submissions, which the drawing
/// queue is still busy with when a submission is prepared; the drawing
/// queue then copies within the card's memory.
///
/// Exact: the same bytes from the same place go to the same copies in the
/// same order on the drawing queue; only where they are read from moves.
/// The card's memory of a piece is written by the copy queue only after the
/// piece came back ([`give_back`]: its submission has run, so the drawing
/// queue read it), and read by the drawing queue only after the wait.
pub(crate) fn staged() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = own() && !on_card() && std::env::var_os("VICTORY_SEND_STAGE").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_SEND_STAGE: submissions' sends cross the bus on a copy queue of ours, ahead of their lists");
        }
        on
    })
}

/// The copy queue of [`staged`], its fence and its lists (each with the
/// fence value its last run signals).
struct Stage {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    state: Mutex<(u64, Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList, u64)>)>,
}

// SAFETY: D3D12 objects are free-threaded; the lists are used under the lock.
unsafe impl Send for Stage {}
// SAFETY: as above.
unsafe impl Sync for Stage {}

fn stage(host: &Host) -> Option<&'static Stage> {
    static MADE: OnceLock<Option<Stage>> = OnceLock::new();
    MADE.get_or_init(|| {
        // SAFETY: plain object creation.
        unsafe {
            let queue: ID3D12CommandQueue = host
                .device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() })
                .ok()?;
            name(&queue, || "victory: sends crossing the bus".into());
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            Some(Stage { queue, fence, state: Mutex::new((0, Vec::new())) })
        }
    })
    .as_ref()
}

/// Since the last frame-rate line: sends staged, their bytes, and those
/// that could not be (no memory, no list).
pub(super) static STAGED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether the memory lies in the card's memory, written by the CPU through
/// the bus (`VICTORY_SEND_BAR=1`): the copies on the card's drawing queue, which
/// nothing overlaps, then cross no bus. In a captured frame they took 5.4 ms of
/// the card's 30 (342 copies), and take 0.4 this way; but filling it takes the
/// submitting thread 8-9 ms a frame instead of 3 (73-93 MB, run card-3 against
/// card-1), so it is a loss while the card waits for that thread: off by
/// default.
fn on_card() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SEND_BAR").is_some_and(|v| v == "1"))
}

fn memory(host: &Host, size: u64) -> Option<Memory> {
    {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        let fit = spare.iter().enumerate().filter(|(_, m)| m.size >= size).min_by_key(|(_, m)| m.size).map(|(i, _)| i);
        if let Some(i) = fit {
            return Some(spare.swap_remove(i));
        }
    }
    // By doubles, so that the next of about this size finds it: what
    // submissions send differs from frame to frame.
    let size = size.max(8 << 20).next_power_of_two();
    let mapped = if on_card() { host.mapped_card_buffer(size, false) } else { None };
    let (buffer, data) = match mapped {
        Some(made) => made,
        None => host.upload_buffer(size)?,
    };
    name(&buffer, || "bytes a submission sends up".into());
    Some(Memory {
        buffer,
        data: data as usize,
        size,
        card: None,
    })
}

/// The submission has run.
pub(super) fn give_back(memory: Memory) {
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    spare.push(memory);
    spare.sort_by_key(|m| std::cmp::Reverse(m.size));
    while spare.iter().map(|m| m.size).sum::<u64>() > kept() {
        spare.remove(0);
    }
}

/// Since the last frame-rate line: bytes copied, runs copied, words stored,
/// microseconds of taking them out of the CPU sides.
pub(super) static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last line: bytes sent and runs, by copy (start, length).
static BY_COPY: Mutex<Option<HashMap<(u64, u64), (u64, u64)>>> = Mutex::new(None);
/// Since the last line: submissions that sent.
static LISTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The line on where the sends come from: per frame, per list, the copies
/// that send the most (start, size, MB, runs), by size of copy; and with
/// [`staged`], what was staged.
pub(super) fn line(frames: f64) -> Option<String> {
    let by = BY_COPY.lock().unwrap_or_else(|e| e.into_inner()).take()?;
    let lists = LISTS.swap(0, Ordering::Relaxed) as f64;
    let f = frames.max(1.0);
    let all: u64 = by.values().map(|v| v.0).sum();
    let mut classes = [0u64; 4];
    for (&(_, len), &(bytes, _)) in &by {
        classes[match len {
            l if l < 1 << 20 => 0,
            l if l < 16 << 20 => 1,
            l if l < 128 << 20 => 2,
            _ => 3,
        }] += bytes;
    }
    let mut top: Vec<(&(u64, u64), &(u64, u64))> = by.iter().collect();
    top.sort_unstable_by(|a, b| b.1.0.cmp(&a.1.0));
    let mut s = format!(
        "sends per frame by where they come from: {:.1} MB from {} copies, {:.1} lists, {:.2} MB a list; by copy size <1 MB {:.1}, 1-16 MB {:.1}, 16-128 MB {:.1}, >=128 MB {:.1}; most:",
        all as f64 / f / 1e6,
        by.len(),
        lists / f,
        if lists > 0.0 { all as f64 / lists / 1e6 } else { 0.0 },
        classes[0] as f64 / f / 1e6,
        classes[1] as f64 / f / 1e6,
        classes[2] as f64 / f / 1e6,
        classes[3] as f64 / f / 1e6,
    );
    for ((start, len), (bytes, runs)) in top.iter().take(8) {
        s.push_str(&format!(" {start:#x} ({:.1} MB) {:.2} MB in {:.0} runs;", *len as f64 / 1e6, *bytes as f64 / f / 1e6, *runs as f64 / f));
    }
    if staged() {
        let t: Vec<f64> = STAGED.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / f).collect();
        s.push_str(&format!(" | staged on the copy queue (VICTORY_SEND_STAGE): {:.1} sends, {:.1} MB, {:.1} not", t[0], t[1] / 1e6, t[2]));
    }
    Some(s)
}

/// One copy's sends: ranges copied (offset in the copy, in the memory,
/// bytes), and its pairs (where in the memory, how many).
struct Copy {
    runs: Vec<(usize, u64, usize)>,
    pairs: (u64, u32),
}

/// Where a submission's bytes are taken to.
pub(super) struct Own {
    memory: Memory,
    copies: Vec<Copy>,
    /// Bytes of the memory taken.
    used: u64,
    /// With [`staged`]: the copy to the card's memory was sent; the fence
    /// value its end signals.
    staged: Option<u64>,
    /// With [`stall::on`]: when the stage list went to the copy queue, and
    /// whether the stage made a new card twin.
    log: Option<(std::time::Instant, bool)>,
}

/// Runs whose pairs are one piece of work.
const RUNS_AT_A_TIME: usize = 4096;

/// Takes what `dirty` sends up out of the CPU sides.
pub(super) fn take(host: &Host, dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)]) -> Option<Own> {
    let began = std::time::Instant::now();
    pass(host)?;
    // Runs of whole words of the copy: only those are pairs. (A byte beside
    // them in a word may be the card's.)
    let short = |&(a, b): &(usize, usize)| short(a, b - a);
    let mut at = 0u64;
    let mut copies = Vec::with_capacity(dirty.len());
    // (`VICTORY_SUBMIT_REUSE=1`: each buffer below made at its size, not
    // grown from nothing.)
    let reuse = crate::switch::submit_reuse();
    for (_, ranges) in dirty {
        let mut runs = if reuse { Vec::with_capacity(ranges.iter().filter(|r| !short(r)).count()) } else { Vec::new() };
        for &(a, b) in ranges.iter().filter(|r| !short(r)) {
            runs.push((a, at, b - a));
            at += ((b - a) as u64).next_multiple_of(16);
        }
        let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
        copies.push(Copy { runs, pairs: (at, words as u32) });
        at += (words as u64 * 8).next_multiple_of(16);
    }
    if at == 0 {
        return None;
    }
    let memory = memory(host, at)?;
    let (moves_n, work_n) = if reuse {
        (copies.iter().map(|c| c.runs.len()).sum(), dirty.iter().map(|(_, r)| r.len().div_ceil(RUNS_AT_A_TIME)).sum())
    } else {
        (0, 0)
    };
    let mut moves: Vec<(usize, usize, usize)> = Vec::with_capacity(moves_n);
    let mut work: Vec<(usize, &[(usize, usize)], usize)> = Vec::with_capacity(work_n);
    for ((shadow, ranges), copy) in dirty.iter().zip(&copies) {
        let from = shadow.card_data() as usize;
        moves.extend(copy.runs.iter().map(|&(a, to, n)| (from + a, memory.data + to as usize, n)));
        // (80,000 runs of some words a frame: in pieces of work.)
        let mut to = memory.data + copy.pairs.0 as usize;
        for ranges in ranges.chunks(RUNS_AT_A_TIME) {
            let words: usize = ranges.iter().filter(|r| short(r)).map(|r| (r.1 - r.0) / 4).sum();
            if words > 0 {
                work.push((from, ranges, to));
                to += words * 8;
            }
        }
    }
    let one = |i: usize| {
        let (from, ranges, to) = work[i];
        let mut to = to as *mut [u32; 2];
        for &(a, b) in ranges.iter().filter(|r| short(r)) {
            for offset in (a..b).step_by(4) {
                // SAFETY: inside the copy's mapping (its CPU side, which
                // the thread that asked, and waits, alone writes in these
                // ranges) and inside the memory, which has room for every
                // pair, a piece of work's behind the last one's.
                unsafe {
                    let word = ((from + offset) as *const u32).read_unaligned();
                    to.write([offset as u32, word]);
                    to = to.add(1);
                }
            }
        }
    };
    crate::land::each_under(work.len(), &one);
    {
        // Where the bytes come from: by copy (its start and length).
        let mut by = BY_COPY.lock().unwrap_or_else(|e| e.into_inner());
        let by = by.get_or_insert_with(HashMap::new);
        for ((shadow, ranges), copy) in dirty.iter().zip(&copies) {
            let moved: u64 = copy.runs.iter().map(|r| r.2 as u64).sum::<u64>() + u64::from(copy.pairs.1) * 4;
            if moved > 0 {
                let e = by.entry(shadow.span()).or_default();
                e.0 += moved;
                e.1 += ranges.len() as u64;
            }
        }
        LISTS.fetch_add(1, Ordering::Relaxed);
    }
    STATS[0].fetch_add(moves.iter().map(|m| m.2 as u64).sum(), Ordering::Relaxed);
    STATS[1].fetch_add(moves.len() as u64, Ordering::Relaxed);
    STATS[2].fetch_add(copies.iter().map(|c| u64::from(c.pairs.1)).sum(), Ordering::Relaxed);
    crate::shadow::copy_all(moves);
    STATS[3].fetch_add(began.elapsed().as_micros() as u64, Ordering::Relaxed);
    Some(Own { memory, copies, used: at, staged: None, log: None })
}

fn common_after() -> bool {
    crate::host::send_common()
}

impl Own {
    /// With [`staged`]: the bytes taken go to the card's memory on the copy
    /// queue now. The list of [`Own::record`] must then be sent behind
    /// [`Own::wait`].
    pub(super) fn stage(&mut self, host: &Host) {
        if !staged() {
            return;
        }
        let Some(stage) = stage(host) else {
            STAGED[2].fetch_add(1, Ordering::Relaxed);
            return;
        };
        let new_twin = self.memory.card.is_none();
        if new_twin {
            self.memory.card = host.uav_buffer(self.memory.size);
            if let Some(card) = &self.memory.card {
                name(card, || "bytes a submission sends up, on the card".into());
            }
        }
        let Some(card) = &self.memory.card else {
            STAGED[2].fetch_add(1, Ordering::Relaxed);
            return;
        };
        let mut state = stage.state.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the fence is live.
        let done = unsafe { stage.fence.GetCompletedValue() };
        let i = match state.1.iter().position(|l| l.2 <= done) {
            Some(i) => i,
            None => {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<_> {
                        crate::made::note(crate::made::Kind::Allocator, "host/send:Own::stage", 0);
                        let allocator: ID3D12CommandAllocator = host.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                        crate::made::note(crate::made::Kind::List, "host/send:Own::stage", 0);
                        let list: ID3D12GraphicsCommandList =
                            host.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                        list.Close()?;
                        Ok((allocator, list, 0))
                    })()
                };
                match made {
                    Ok(made) => {
                        state.1.push(made);
                        state.1.len() - 1
                    }
                    Err(_) => {
                        STAGED[2].fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                }
            }
        };
        let value = state.0 + 1;
        let (allocator, list, _) = &state.1[i];
        // SAFETY: the list's last run finished (its fence value is done);
        // live buffers, the bytes inside both.
        let sent = unsafe {
            (|| -> windows::core::Result<()> {
                allocator.Reset()?;
                list.Reset(allocator, None)?;
                list.CopyBufferRegion(card, 0, &self.memory.buffer, 0, self.used);
                list.Close()?;
                stage.queue.ExecuteCommandLists(&[Some(list.cast()?)]);
                stage.queue.Signal(&stage.fence, value)
            })()
        };
        if sent.is_err() {
            STAGED[2].fetch_add(1, Ordering::Relaxed);
            return;
        }
        state.0 = value;
        state.1[i].2 = value;
        self.staged = Some(value);
        if super::stall::on() {
            self.log = Some((std::time::Instant::now(), new_twin));
        }
        STAGED[0].fetch_add(1, Ordering::Relaxed);
        STAGED[1].fetch_add(self.used, Ordering::Relaxed);
    }

    /// With the bytes staged: `queue` waits, on the card, for their copy to
    /// the card's memory. Called before the list of [`Own::record`] goes to
    /// `queue`.
    ///
    /// With [`stall::on`], says whether the copy was already done; feed it to
    /// [`Own::submitted`] once the list is sent.
    pub(super) fn wait(&self, host: &Host, queue: &ID3D12CommandQueue) -> Option<bool> {
        let (Some(value), Some(stage)) = (self.staged, stage(host)) else {
            return None;
        };
        // SAFETY: live objects.
        let done = (self.log.is_some()).then(|| unsafe { stage.fence.GetCompletedValue() } >= value);
        // SAFETY: live objects.
        let _ = unsafe { queue.Wait(&stage.fence, value) };
        done
    }

    /// The list that [`Own::wait`] preceded went to its queue.
    pub(super) fn submitted(&self, done: bool) {
        if let Some((at, new_twin)) = self.log {
            super::stall::note(done, at.elapsed().as_micros() as u64, new_twin);
        }
    }

    /// Where the sends are read from: the card's memory once staged.
    fn source(&self) -> &ID3D12Resource {
        match (&self.staged, &self.memory.card) {
            (Some(_), Some(card)) => card,
            _ => &self.memory.buffer,
        }
    }

    /// Records the sends into `list`; the copies that `looked` says are in
    /// `COPY_DEST`, the others in the common state. Those with a "before" are
    /// left readable by compute shaders.
    ///
    /// # Safety
    /// An open list of ours, whose compute state is set anew behind this.
    pub(super) unsafe fn record(
        &self,
        host: &Host,
        list: &ID3D12GraphicsCommandList,
        dirty: &[(std::sync::Arc<Shadow>, Vec<(usize, usize)>)],
        looked: impl Fn(&Shadow) -> bool,
    ) {
        let read = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        // (`VICTORY_SUBMIT_REUSE=1`: room for a barrier per copy up front.)
        let room = if crate::switch::submit_reuse() { dirty.len().min(self.copies.len()) } else { 0 };
        let (mut first, mut last) = (Vec::with_capacity(room), Vec::with_capacity(room));
        for ((shadow, _), copy) in dirty.iter().zip(&self.copies) {
            for &(a, from, n) in &copy.runs {
                // SAFETY: the caller's; live buffers, ranges inside them.
                unsafe { list.CopyBufferRegion(&shadow.buffer, a as u64, self.source(), from, n as u64) };
            }
            let mut state = (looked(shadow) || !copy.runs.is_empty()).then_some(dest);
            if copy.pairs.1 > 0 {
                if let Some(was) = state {
                    first.push(transition(&shadow.buffer, was, write));
                }
                state = Some(write);
            }
            let hashed = shadow.card_sides().is_some_and(|(_, before, _)| before.is_some());
            if let Some(was) = state
                && hashed
                && (!copy.runs.is_empty() || copy.pairs.1 > 0)
            {
                last.push(transition(&shadow.buffer, was, read));
            } else if let Some(was) = state
                && !hashed
                && common_after()
            {
                // Back to the common state by a barrier, not by decay: decay
                // comes only when the whole ExecuteCommandLists ends, and the
                // title's lists in the same call read the copy as a root
                // view while it was still a copy destination (150,000 debug
                // layer errors a run), with nothing ordering them after the
                // copy.
                last.push(transition(&shadow.buffer, was, D3D12_RESOURCE_STATE_COMMON));
            }
        }
        // SAFETY: the caller's; live objects.
        unsafe {
            if !first.is_empty() {
                list.ResourceBarrier(&first);
            }
            if let Some(pass) = pass(host)
                && self.copies.iter().any(|c| c.pairs.1 > 0)
            {
                list.SetComputeRootSignature(&pass.root);
                list.SetPipelineState(&pass.pso);
                list.SetComputeRootShaderResourceView(1, self.source().GetGPUVirtualAddress());
                for ((shadow, _), copy) in dirty.iter().zip(&self.copies).filter(|(_, c)| c.pairs.1 > 0) {
                    list.SetComputeRootUnorderedAccessView(2, shadow.buffer.GetGPUVirtualAddress());
                    const MOST: u32 = 64 * D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
                    let (at, words) = copy.pairs;
                    let mut done = 0;
                    while done < words {
                        let n = (words - done).min(MOST);
                        let constants = [at as u32 + done * 8, n];
                        list.SetComputeRoot32BitConstants(0, 2, constants.as_ptr().cast(), 0);
                        list.Dispatch(n.div_ceil(64), 1, 1);
                        done += n;
                    }
                }
            }
            if !last.is_empty() {
                list.ResourceBarrier(&last);
            }
        }
    }

    /// The memory, to be kept until the submission has run.
    pub(super) fn memory(self) -> Memory {
        self.memory
    }
}
