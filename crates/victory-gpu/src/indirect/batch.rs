//! Clamps of many executions in one pass: the arguments of every indirect
//! execution between two points where they may change are bounded together,
//! at the first of them.
//!
//! The executions that come after it are not known yet when the pass is
//! recorded, so it reads what to clamp from a table of jobs in upload
//! memory, which the CPU goes on filling while the list is recorded: the
//! pass is as wide as the table and its threads past the count do nothing.
//! An execution that asks for a record already in the table (the title's
//! tile classes) reads the same clamped one.
//!
//! What the records charge the list's budget is as for records clamped
//! alone, times the executions that read them.
//!
//! A record may carry root constants (`VICTORY_MERGE_BINDINGS=1`,
//! [`super::carried`]): the CPU writes them into the table's upload memory
//! once the execution's binding is known, and the pass puts them in front of
//! the clamped record, where a signature with a constants argument reads
//! them. Such a record is a job of its own, never shared.

use windows::Win32::Graphics::Direct3D12::*;

use super::{Clamp, uav_barrier};
use crate::host::transition;

/// The jobs of one pass.
pub(crate) const JOBS: u32 = 256;
/// The bytes of its table in upload memory: the count, then the jobs.
pub(crate) const TABLE: u64 = 16 + 16 * JOBS as u64;
/// The bytes of a clamped record's place in the scratch buffer.
pub(crate) const SLOT: u32 = 32;
/// The source buffers a pass can read.
pub(crate) const SOURCES: usize = 4;
/// The most executions charged by one job: the most a record costs (2^26)
/// as often still fits 32 bits.
pub(crate) const TIMES: u32 = 31;
/// The bytes of a batch's places in the scratch buffer with
/// `VICTORY_MERGE_BINDINGS=1` (else `JOBS * SLOT`): 256 jobs of about 12
/// dwords of constants (64 KiB at first: 17 times the upload memory of a
/// batch, for batches most of which carry far less). A table that carries
/// keeps its last `4 * JOBS` bytes for the counts of its runs.
pub(crate) const REGION_CARRIED: u32 = 16 << 10;
/// The dwords of root constants a table with carried records holds, after
/// its jobs; then one count dword per job ([`Table::count`]). As many as
/// the region could hold: constants and records share it.
pub(crate) const CARRIED: u32 = REGION_CARRIED / 4;
/// The bytes of a table that may hold carried records.
pub(crate) const TABLE_CARRIED: u64 = TABLE + 4 * CARRIED as u64 + 4 * JOBS as u64;

pub(crate) const SOURCE: &str = r#"
#define RS "SRV(t0), SRV(t1), SRV(t2), SRV(t3), SRV(t4), UAV(u0), UAV(u1)"
ByteAddressBuffer src0 : register(t0);
ByteAddressBuffer src1 : register(t1);
ByteAddressBuffer src2 : register(t2);
ByteAddressBuffer src3 : register(t3);
// The count; where on the card the counts of runs of carried records go
// (0: none) and where in this table they are; 4 bytes of nothing; then per
// job: source (bits 0-1), kind
// (4-7), words (8-11) and the executions that read it (16-31); the
// record's offset in the source; its place in the scratch buffer; the root
// constants it carries (their count in bits 0-7, the dword they start at in
// this table from bit 8 on), put in front of the place.
ByteAddressBuffer jobs : register(t4);
RWByteAddressBuffer dst_args : register(u0);
RWByteAddressBuffer budget : register(u1);
static const uint BUDGET = 1u << 27;
static const uint GROUPS = 1u << 20;
groupshared uint costs[64];
groupshared uint fits[64];
groupshared uint largest_asked;
groupshared uint all_asked;
uint load(uint source, uint at) {
    if (source == 0) return src0.Load(at);
    if (source == 1) return src1.Load(at);
    if (source == 2) return src2.Load(at);
    return src3.Load(at);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint gi : SV_GroupIndex) {
    uint count = jobs.Load(0);
    // The counts of runs of carried records, which the CPU wrote into this
    // table, put on the card for the executions that read them: read there,
    // not across the bus, by each of them.
    uint counts_to = jobs.Load(4);
    if (counts_to != 0 && id.x < 256) {
        dst_args.Store(counts_to + id.x * 4, jobs.Load(jobs.Load(8) + id.x * 4));
    }
    bool active = id.x < count;
    uint4 job = uint4(0, 0, 0, 0);
    uint record[5] = {0, 0, 0, 0, 0};
    uint cost = 0;
    uint asked = 0;
    uint kind = 0;
    uint words = 0;
    if (gi == 0) {
        largest_asked = 0;
        all_asked = 0;
    }
    // As the clamp of one execution (`super::SOURCE`) bounds them.
    if (active) {
        job = jobs.Load4(16 + id.x * 16);
        kind = (job.x >> 4) & 15;
        words = min((job.x >> 8) & 15, 5);
        for (uint w = 0; w < words; w++) {
            record[w] = load(job.x & 3, job.y + w * 4);
        }
        if (kind <= 1) {
            if (record[0] >= 1u << 23) {
                record[0] = 0;
                record[1] = 0;
            }
            record[1] = min(record[1], (1u << 26) / max(record[0], 1u));
            cost = record[0] * record[1];
        } else if (kind == 2) {
            uint3 g = uint3(record[0], record[1], record[2]);
            g = min(g, uint3(g.x <= WIDEST ? WIDEST : 65535u, 65535u, 65535u));
            if ((g.y != 0 && g.x > GROUPS / g.y) || (g.z != 0 && g.x * g.y > GROUPS / g.z)) {
                g = uint3(0, 0, 0);
            }
            cost = g.x * g.y * g.z * 64u;
            record[0] = g.x;
            record[1] = g.y;
            record[2] = g.z;
        } else {
            if (record[0] > 65535u) {
                record[0] = 0;
                record[1] = 0;
                record[2] = 0;
            }
            asked = record[0];
            record[1] = min(record[1], 1u);
            record[2] = min(record[2], 1u);
            cost = record[0] * record[1] * record[2] * 128u;
        }
        cost *= job.x >> 16;
    }
    costs[gi] = cost;
    GroupMemoryBarrierWithGroupSync();
    if (active && kind > 2) {
        uint was;
        InterlockedMax(largest_asked, asked, was);
        InterlockedAdd(all_asked, min(asked, 1u << 24), was);
    }
    uint first = id.x - gi;
    uint n = count > first ? min(64u, count - first) : 0u;
    if (gi == 0 && n > 0) {
        uint before;
        budget.InterlockedOr(0, 0, before);
        [allow_uav_condition]
        while (before < BUDGET) {
            uint next = before;
            for (uint j = 0; j < n; j++) {
                uint c = costs[j];
                if (c > 0 && next < BUDGET) {
                    next = (BUDGET - next < c) ? (REST ? BUDGET : next) : (next + c);
                }
            }
            if (next == before) break;
            uint prev;
            budget.InterlockedCompareExchange(0, before, next, prev);
            if (prev == before) break;
            before = prev;
        }
        uint at = before;
        uint refused = 0;
        uint biggest = 0;
        for (uint k = 0; k < n; k++) {
            uint c = costs[k];
            uint fit = 1;
            if (c > 0) {
                fit = (at < BUDGET && BUDGET - at >= c) ? 1u : 0u;
                at = (at >= BUDGET || BUDGET - at < c) ? (REST ? BUDGET : at) : (at + c);
                refused += 1 - fit;
                biggest = max(biggest, c);
            }
            fits[k] = fit;
        }
        // Diagnostics: the records that run empty for want of budget, and
        // the largest cost there was (small ones are not told).
        uint told;
        if (refused > 0) {
            budget.InterlockedAdd(12, refused, told);
        }
        if (biggest >= (1u << 22)) {
            budget.InterlockedMax(16, biggest, told);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (gi == 0 && n > 0 && all_asked > 0) {
        uint was;
        budget.InterlockedMax(4, largest_asked, was);
        budget.InterlockedAdd(8, all_asked, was);
    }
    if (!active) {
        return;
    }
    if (fits[gi] == 0) {
        record[0] = 0;
        record[1] = 0;
        if (kind > 1) {
            record[2] = 0;
        }
    }
    for (uint s = 0; s < words; s++) {
        dst_args.Store(job.z + s * 4, record[s]);
    }
    uint carried = job.w & 255;
    for (uint c = 0; c < carried; c++) {
        dst_args.Store(job.z - (carried - c) * 4, jobs.Load(((job.w >> 8) + c) * 4));
    }
}
"#;

/// The words of a record of `kind` (PC argument numbering).
pub(crate) fn words(kind: u32) -> Option<u32> {
    super::min_stride(kind).map(|bytes| bytes / 4)
}

/// A job's first word.
pub(crate) fn job(source: u32, kind: u32, times: u32) -> u32 {
    source | (kind << 4) | (words(kind).unwrap_or(0) << 8) | (times << 16)
}

/// The bytes of one batch's places in the scratch buffer.
pub(crate) fn region() -> u32 {
    if super::merge::record_bindings() { REGION_CARRIED } else { JOBS * SLOT }
}

/// The jobs of a pass as the CPU fills them ([`SOURCE`]), and where it
/// keeps which record is where.
#[derive(Default)]
pub(crate) struct Table {
    /// The table in upload memory ([`TABLE`] bytes, [`TABLE_CARRIED`] if it
    /// may carry).
    at: usize,
    /// The place of the first clamped record in the scratch buffer.
    base: u32,
    /// The bytes of places used from `base` on, and the most there are.
    used: u32,
    region: u32,
    /// Whether records may carry root constants, the dwords of constants
    /// written, and the count dwords taken.
    carrying: bool,
    carried: u32,
    counts: u32,
    /// Per job: its place, and the dwords of constants it carries.
    places: Vec<(u32, u32)>,
    /// The host copies it can read, by number ([`crate::shadow::Shadow::id`];
    /// 0: none).
    sources: [u64; SOURCES],
    /// How many executions each job is charged for so far.
    times: Vec<u32>,
    /// The job of a record (source, offset, kind).
    known: std::collections::HashMap<(u32, u32, u32), u32>,
}

impl Table {
    /// A table at `at`, with no job yet.
    ///
    /// # Safety
    /// `at` is [`TABLE`] bytes of mapped upload memory, 4-byte aligned, that
    /// live until the list that reads them is recorded and is not run
    /// before.
    pub(crate) unsafe fn new(at: *mut u8, base: u32, sources: [u64; SOURCES]) -> Table {
        // SAFETY: the caller's. (No counts to copy: [`Table::carrying`].)
        unsafe {
            for w in 0..3 {
                at.cast::<u32>().add(w).write_volatile(0);
            }
        }
        Table { at: at as usize, base, sources, region: JOBS * SLOT, ..Table::default() }
    }

    /// As [`Table::new`], for a table whose records may carry root
    /// constants, with `region` bytes of places.
    ///
    /// # Safety
    /// As [`Table::new`], with [`TABLE_CARRIED`] bytes at `at`.
    pub(crate) unsafe fn carrying(at: *mut u8, base: u32, sources: [u64; SOURCES], region: u32) -> Table {
        // SAFETY: the caller's.
        let mut t = unsafe { Table::new(at, base, sources) };
        // Places, then the counts on the card ([`Table::count`]).
        t.region = region.saturating_sub(4 * JOBS);
        t.carrying = true;
        // SAFETY: the table's header.
        unsafe {
            at.cast::<u32>().add(1).write_volatile(base + t.region);
            at.cast::<u32>().add(2).write_volatile(TABLE as u32 + 4 * CARRIED);
        }
        t
    }

    /// A new job of the record of `kind` at `offset` of the host copy `id`,
    /// its place `dwords` dwords of constants after the last place: the
    /// record's place in the scratch buffer and the job's number. `None` as
    /// for [`Table::place`], or if the region is full or the table does not
    /// carry.
    pub(crate) fn place_carried(&mut self, id: u64, offset: u64, kind: u32, dwords: u32) -> Option<(u64, u32)> {
        if !self.carrying || dwords == 0 || dwords > 255 {
            return None;
        }
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        let words = words(kind)?;
        offset.checked_add(words * 4)?;
        let bytes = 4 * (dwords + words);
        let i = self.times.len() as u32;
        if i == JOBS || self.used + bytes > self.region {
            return None;
        }
        let place = self.base + self.used + 4 * dwords;
        self.used += bytes;
        self.times.push(1);
        self.places.push((place, dwords));
        let table = self.at as *mut u32;
        // SAFETY: inside the table: fewer than [`JOBS`] jobs before it.
        unsafe {
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(job(source, kind, 1));
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(place);
            to.add(3).write_volatile(0);
            table.write_volatile(i + 1);
        }
        Some((u64::from(place), i))
    }

    /// The root constants job `job` ([`Table::place_carried`]) carries, as
    /// many as it was placed for. False if not, or if the table has no room
    /// left for them.
    pub(crate) fn carry(&mut self, job: u32, values: &[u32]) -> bool {
        let Some(&(_, dwords)) = self.places.get(job as usize) else {
            return false;
        };
        if values.len() != dwords as usize || dwords == 0 || self.carried + dwords > CARRIED {
            return false;
        }
        let first = TABLE as u32 / 4 + self.carried;
        self.carried += dwords;
        let table = self.at as *mut u32;
        // SAFETY: inside the table ([`TABLE_CARRIED`] bytes: `carrying`).
        unsafe {
            for (n, &v) in values.iter().enumerate() {
                table.add(first as usize + n).write_volatile(v);
            }
            table.add(4 + 4 * job as usize + 3).write_volatile(first << 8 | dwords);
        }
        true
    }

    /// A count dword for a run of carried records, 0: its byte offset in
    /// the table, where the CPU sets it ([`Table::set_count`]), and its place
    /// in the scratch buffer, where the pass puts it and an execution reads
    /// it. `None` past [`JOBS`] of them or if the table does not carry.
    pub(crate) fn count(&mut self) -> Option<(u32, u64)> {
        if !self.carrying || self.counts == JOBS {
            return None;
        }
        let at = TABLE as u32 + 4 * CARRIED + 4 * self.counts;
        let card = u64::from(self.base + self.region + 4 * self.counts);
        self.counts += 1;
        self.set_count(at, 0);
        Some((at, card))
    }

    /// Sets the count dword at `at` ([`Table::count`]) to `n`.
    pub(crate) fn set_count(&self, at: u32, n: u32) {
        debug_assert!(self.carrying && at >= TABLE as u32 + 4 * CARRIED && at < TABLE_CARRIED as u32);
        // SAFETY: a count dword of the table.
        unsafe { (self.at as *mut u8).add(at as usize).cast::<u32>().write_volatile(n) };
    }

    /// What tells this table from another: where it is.
    pub(crate) fn id(&self) -> usize {
        self.at
    }

    /// How many records `step` bytes apart fit in the region from `from` (a
    /// place in the scratch buffer) on.
    pub(crate) fn room(&self, from: u64, step: u32) -> u32 {
        let end = u64::from(self.base + self.region);
        (end.saturating_sub(from) / u64::from(step.max(1))) as u32
    }

    /// The place in the scratch buffer of the record of `kind` at `offset`
    /// of the host copy `id`, once the pass has run: a job of it is added if
    /// there is none. `None` if the pass cannot read that copy or has no
    /// room for another job.
    pub(crate) fn place(&mut self, id: u64, offset: u64, kind: u32) -> Option<u64> {
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(words(kind)? * 4)?;
        let key = (source, offset, kind);
        let table = self.at as *mut u32;
        if let Some(&i) = self.known.get(&key)
            && self.times[i as usize] < TIMES
        {
            self.times[i as usize] += 1;
            // SAFETY: the job's own word of the table ([`Table::new`]).
            unsafe { table.add(4 + 4 * i as usize).write_volatile(job(source, kind, self.times[i as usize])) };
            return Some(u64::from(self.places[i as usize].0));
        }
        let i = self.times.len() as u32;
        if i == JOBS || self.used + SLOT > self.region {
            return None;
        }
        let place = self.base + self.used;
        self.used += SLOT;
        self.times.push(1);
        self.places.push((place, 0));
        self.known.insert(key, i);
        // SAFETY: inside the table: fewer than [`JOBS`] jobs before it.
        unsafe {
            let to = table.add(4 + 4 * i as usize);
            to.write_volatile(job(source, kind, 1));
            to.add(1).write_volatile(offset);
            to.add(2).write_volatile(place);
            to.add(3).write_volatile(0);
            table.write_volatile(i + 1);
        }
        Some(u64::from(place))
    }
}

/// Records the pass over the table at `jobs` (a host address) into `dst`,
/// which is in state `before` and left in `INDIRECT_ARGUMENT`: after every
/// earlier shader write (the title's argument passes) if `wait`, before
/// what reads the clamped records.
pub(super) fn record(
    c: &Clamp,
    l: &ID3D12GraphicsCommandList,
    (dst, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    budget: u64,
    sources: [u64; SOURCES],
    jobs: u64,
    wait: bool,
) {
    let after = transition(
        dst,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
    );
    // SAFETY: an open list; our root signature and pipeline; live buffers:
    // the sources and the table are read in the common state (promoted).
    // `VICTORY_UAV_DROP=clamps|all` leaves the wait out (measuring only).
    let dropped = crate::barriers::drops(crate::barriers::mode(), crate::barriers::Origin::Batch, false);
    crate::barriers::count(crate::barriers::Origin::Batch, false, dropped);
    let first = [uav_barrier(), transition(dst, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)];
    unsafe {
        // Without `wait` (`VICTORY_QUIET_WAITS=1`, nothing written since
        // the last full wait) only the move to unordered access.
        l.ResourceBarrier(&first[usize::from(dropped || !wait)..]);
        l.SetComputeRootSignature(&c.root);
        l.SetPipelineState(&c.pso);
        for (i, source) in sources.into_iter().enumerate() {
            l.SetComputeRootShaderResourceView(i as u32, source);
        }
        l.SetComputeRootShaderResourceView(SOURCES as u32, jobs);
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 1, dst.GetGPUVirtualAddress());
        l.SetComputeRootUnorderedAccessView(SOURCES as u32 + 2, budget);
        l.Dispatch(JOBS.div_ceil(64), 1, 1);
        // Nothing else the pass writes is read before the next full wait
        // (the budget, by the next pass): only the records have to be there.
        l.ResourceBarrier(&[after]);
    }
}
