//! Indirect executions joined (`VICTORY_INDIRECT_MERGE=1`, off by default):
//! an execution of one record that comes right after another on the same
//! host list is recorded with it, as one `ExecuteIndirect` of more records,
//! when nothing could tell the two apart:
//!
//! - no title call that records into the list came between them (a draw,
//!   a barrier, a copy, a target or viewport set), and the calls between
//!   them that set what the next draw or dispatch binds (pipeline, heaps,
//!   root constants, tables and views, vertex and index buffers: recorded
//!   only at that binding) set what was set
//!   ([`crate::draw::State::rebinds`]);
//! - neither has a count buffer, and each asks for one record (the title's
//!   records with a count are clamped one execution at a time, by a pass
//!   that writes the count the host reads: two would need a pass of their
//!   own that adds the counts);
//! - the same kind and host pipeline;
//! - its record needed no clamp pass of its own (it was placed in an open
//!   batch, or found in a window clamped ahead): a pass recorded for it
//!   would run before the executions held back;
//! - the binding of the run's last execution left the list's epoch
//!   ([`crate::host::HostList::epoch`]) where it found it, and nothing moved
//!   it since: no texture changed state, no twin was written, nothing was
//!   refreshed or copied, so binding again would record the same state;
//! - its record lies right after the run's last in the same scratch buffer,
//!   the run's step apart (a window's step, or a batch's slot). The run is
//!   recorded with a signature of that stride.
//!
//! The run's execution is held back ([`Held`]) until the list records
//! anything else: every title call that may record into the list, the
//! list's close, and the clamp passes and bindings of later executions
//! record it first ([`crate::host::HostList::flush_indirect`]). An
//! execution that joins records nothing: not its binding (as above, the
//! same), not the execution.
//!
//! shortcut: what a binding reads when it is recorded (descriptors copied
//! into host slots, title memory refreshed by address) is for a joined
//! execution as the run's first found it; the title's processor could have
//! written it between the two calls (on the console the card reads it when
//! the commands run, for both).
//!
//! The counters run with the switch off too: the frame line says how many
//! executions could have joined the one before them, and what kept the
//! others apart.

use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;

/// Whether a change of the binding that only changed the title's pipeline
/// object, not the host pipeline nor anything else the next execution binds
/// (heaps, tables, root views, vertex and index buffers), keeps executions
/// apart (`VICTORY_MERGE_SAME_HOST=1`: it does not; off by default: an
/// experiment). In the opening a quarter of the executions kept apart for a
/// changed binding saw neither tables nor root views change (run gpuprof2-s):
/// title pipelines that are one host pipeline.
fn same_host() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MERGE_SAME_HOST").is_some_and(|v| v == "1"))
}

/// Whether only the title's pipeline object changed between `run` and `call`
/// of what [`Call::rebinds`] counts besides root constants.
fn pipeline_only(run: &Run, call: &Call) -> bool {
    call.rebinds[1] != run.rebinds[1] && call.rebinds[2..] == run.rebinds[2..]
}

/// Whether executions are joined (`VICTORY_INDIRECT_MERGE=1`).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_MERGE").is_some_and(|v| v == "1"))
}

/// An indirect execution as the joining weighs it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Call {
    /// The list's title calls before it ([`crate::host::HostList::title_calls`]).
    pub(crate) calls: u64,
    /// The title's changes of the binding before it, of root constants and
    /// of the rest, then of the rest by what changed: heaps, tables, root
    /// views, vertex and index buffers ([`crate::draw::State::rebinds`]).
    pub(crate) rebinds: [u64; 6],
    /// PC numbering: 0 draw, 1 indexed draw, 2 dispatch, 10 mesh dispatch.
    pub(crate) kind: u32,
    /// The host pipeline (its object's address).
    pub(crate) pipeline: usize,
    /// One record and no count buffer.
    pub(crate) single: bool,
    /// Kept alone whatever comes before or after it: structure builders,
    /// and mesh dispatches under `VICTORY_MESH_TEST=scissor` (scissors set
    /// around each).
    pub(crate) alone: bool,
    /// A clamp pass was recorded for its record (its own, a window's or a
    /// batch's that it opened).
    pub(crate) clamped: bool,
    /// The list's epoch before its binding.
    pub(crate) epoch: u64,
    /// The scratch buffer its record is in (the object's address), the
    /// record's offset there, and the bytes from one record to the next
    /// there.
    pub(crate) buffer: usize,
    pub(crate) at: u64,
    pub(crate) step: u32,
}

/// Executions recorded as one, or that could have been: the joining's
/// view of a list's last indirect executions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Run {
    pub(crate) kind: u32,
    pub(crate) pipeline: usize,
    pub(crate) single: bool,
    pub(crate) alone: bool,
    pub(crate) buffer: usize,
    /// The first record's offset, the step between records, and the
    /// records.
    pub(crate) at: u64,
    pub(crate) step: u32,
    pub(crate) records: u32,
    /// The list's title calls, the title's changes of the binding, and the
    /// list's epoch, after the last execution.
    pub(crate) calls: u64,
    pub(crate) rebinds: [u64; 6],
    pub(crate) epoch: u64,
    /// The last execution's binding left the epoch where it found it.
    pub(crate) settled: bool,
}

impl Run {
    /// A run of `call` alone, which left the list's epoch at `epoch`.
    pub(crate) fn of(call: &Call, epoch: u64) -> Run {
        Run {
            kind: call.kind,
            pipeline: call.pipeline,
            single: call.single,
            alone: call.alone,
            buffer: call.buffer,
            at: call.at,
            step: call.step,
            records: 1,
            calls: call.calls,
            rebinds: call.rebinds,
            epoch,
            settled: epoch == call.epoch,
        }
    }

    /// `call` (which [`Verdict::Joins`] it) is the run's last execution
    /// now; its binding left the epoch at `epoch` (its call's own when it
    /// was not bound again).
    pub(crate) fn join(&mut self, call: &Call, epoch: u64) {
        self.records += 1;
        self.calls = call.calls;
        self.rebinds = call.rebinds;
        self.settled = epoch == call.epoch;
        self.epoch = epoch;
    }

    /// Where the next record of the run would be.
    pub(crate) fn next(&self) -> u64 {
        self.at + u64::from(self.records) * u64::from(self.step)
    }
}

/// Whether an execution joins a list's run, and if not, why.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Joins,
    /// The first indirect execution of the list (since its reset).
    First,
    /// A title call that records into the list came between.
    Between,
    /// It or the run has a count buffer or more than one record.
    Counted,
    /// It or the run is kept alone ([`Call::alone`]).
    Alone,
    /// Another kind of execution, or another pipeline.
    Differs,
    /// A clamp pass was recorded for it.
    Clamped,
    /// The title changed the binding between (pipeline, heaps, tables,
    /// views, buffers).
    Rebound,
    /// The title changed root constants between, and nothing else of the
    /// binding (a signature that sets root constants per record could
    /// join these).
    Constants,
    /// The run's last binding moved the list's epoch, or something moved
    /// it since.
    Unsettled,
    /// Its record is not the one after the run's last in the same buffer,
    /// the run's step apart.
    Apart,
}

/// The rules (the module's): whether `call` joins `run`, the list's run
/// when the call came.
pub(crate) fn verdict(run: Option<&Run>, call: &Call) -> Verdict {
    let Some(run) = run else {
        return Verdict::First;
    };
    if call.calls != run.calls {
        Verdict::Between
    } else if !call.single || !run.single {
        Verdict::Counted
    } else if call.alone || run.alone {
        Verdict::Alone
    } else if call.kind != run.kind || call.pipeline != run.pipeline {
        Verdict::Differs
    } else if call.clamped {
        Verdict::Clamped
    } else if call.rebinds[1] != run.rebinds[1] && !(same_host() && pipeline_only(run, call)) {
        Verdict::Rebound
    } else if call.rebinds[0] != run.rebinds[0] {
        Verdict::Constants
    } else if !run.settled || call.epoch != run.epoch {
        Verdict::Unsettled
    } else if call.buffer != run.buffer || call.step != run.step || call.at != run.next() {
        Verdict::Apart
    } else {
        Verdict::Joins
    }
}

/// Executions joined with their bindings carried in every record
/// (`VICTORY_MERGE_BINDINGS`, set to anything: counted only, for the frame
/// line; nothing is recorded differently yet): a call joins the run before
/// it when what changed between them is what a command signature can set
/// per record, root constants (user data: the title's root constants and
/// tables, and with `VICTORY_ROOT_SRV_INDEX=1` its root SRVs) and root
/// CBVs. Root UAVs (one-view tables), heaps, and vertex and index buffers
/// cannot be.
pub(crate) fn bindings() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MERGE_BINDINGS").is_some_and(|v| !v.is_empty()))
}

/// Whether executions are joined with their root constants carried per
/// record (`VICTORY_MERGE_BINDINGS=1`; [`bindings`] counts them with any
/// other value). The first of a run is recorded at once, with a signature
/// of constants arguments ([`super::carried`]) and a count the CPU writes
/// into the batch table's upload memory; a later one joins it by raising
/// the count, if its binding (recorded as any other, after the execution)
/// left the list's epoch where the run's last left it: nothing it needs
/// was recorded after the execution that runs it. Turns
/// [`on`]'s held runs off.
pub(crate) fn record_bindings() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_MERGE_BINDINGS").is_some_and(|v| v == "1"))
}

/// The most records one execution of carried records may run
/// (`VICTORY_MERGE_MAX`, 1 to 64, default 16): its `MaxCommandCount`. Runs are
/// 2.6 records on average in the opening; a driver may work for as many as
/// the most. With 1 nothing joins, but every one is recorded as the first of
/// a run would be: what the signature and the count cost alone.
pub(crate) fn most_records() -> u32 {
    static MOST: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_MERGE_MAX").ok().and_then(|v| v.trim().parse::<u32>().ok()).map_or(16, |n| n.clamp(1, 64))
    })
}

/// A list's run of carried records, recorded ([`record_bindings`]): the
/// run, the count dword of its execution in the batch table, the most
/// records the execution may run, the table (its address), and the print
/// of the title root parameters after its last record.
#[derive(Clone, Debug)]
pub(crate) struct Bound {
    pub(crate) run: Run,
    pub(crate) count: u32,
    pub(crate) max: u32,
    pub(crate) table: usize,
    pub(crate) roots: Vec<u64>,
}

/// Whether `call`, carrying its root constants in batch table `table`,
/// joins the list's recorded run `bound` before its binding: as
/// [`carried`] without the epoch rule (the caller weighs the epoch after
/// the binding), in the run's table and within its execution's records,
/// with no root CBV changed and root SRVs changed only if they are read
/// through indices (`srv_index`).
pub(crate) fn bound_joins(bound: Option<&Bound>, call: &Call, changed: Changed, srv_index: bool, table: usize) -> Verdict {
    let Some(b) = bound else {
        return Verdict::First;
    };
    let verdict = carried(Some(&b.run), call, changed, false);
    if verdict != Verdict::Joins {
        verdict
    } else if changed.cbvs || changed.srvs && !srv_index {
        Verdict::Rebound
    } else if table != b.table || b.run.records >= b.max {
        Verdict::Apart
    } else {
        Verdict::Joins
    }
}

/// How a pipeline reads a title root parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Use {
    /// Through user data: root constants, a table's heap offset, an address
    /// or bias the host computes from it.
    UserData,
    Cbv,
    /// A root SRV (a user-data slot index with `VICTORY_ROOT_SRV_INDEX=1`).
    Srv,
    /// A root UAV (a one-view table).
    Uav,
}

/// What changed between two executions' title root parameters, by how the
/// pipeline reads them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Changed {
    pub(crate) constants: bool,
    pub(crate) cbvs: bool,
    pub(crate) srvs: bool,
    pub(crate) uavs: bool,
}

/// What changed from `before` to `after` (a print of each title root
/// parameter, in slot order) of the slots in `uses`; a slot one of them
/// lacks is a change.
pub(crate) fn changed(uses: &[(u8, Use)], before: &[u64], after: &[u64]) -> Changed {
    let mut c = Changed::default();
    for &(slot, how) in uses {
        let slot = usize::from(slot);
        if before.get(slot) == after.get(slot) {
            continue;
        }
        match how {
            Use::UserData => c.constants = true,
            Use::Cbv => c.cbvs = true,
            Use::Srv => c.srvs = true,
            Use::Uav => c.uavs = true,
        }
    }
    c
}

/// Whether `call` joins `run` with its bindings carried per record; the
/// list's epoch rule only with `epoch_rule` (aside: an upper bound, for
/// a binding recorded per record that leaves no state behind it).
pub(crate) fn carried(run: Option<&Run>, call: &Call, changed: Changed, epoch_rule: bool) -> Verdict {
    const HEAPS: usize = 2;
    const BUFFERS: usize = 5;
    let Some(run) = run else {
        return Verdict::First;
    };
    if call.calls != run.calls {
        Verdict::Between
    } else if !call.single || !run.single {
        Verdict::Counted
    } else if call.alone || run.alone {
        Verdict::Alone
    } else if call.kind != run.kind || call.pipeline != run.pipeline {
        Verdict::Differs
    } else if call.clamped {
        Verdict::Clamped
    } else if call.rebinds[HEAPS] != run.rebinds[HEAPS] || call.rebinds[BUFFERS] != run.rebinds[BUFFERS] || changed.uavs {
        Verdict::Rebound
    } else if epoch_rule && (!run.settled || call.epoch != run.epoch) {
        Verdict::Unsettled
    } else if call.buffer != run.buffer || call.step != run.step || call.at != run.next() {
        Verdict::Apart
    } else {
        Verdict::Joins
    }
}

/// A list's runs as they would be with bindings carried ([`carried`]), with
/// the epoch rule and without it, and the print of the title root
/// parameters after the last execution.
#[derive(Clone, Debug, Default)]
pub(crate) struct Carried {
    pub(crate) strict: Option<Run>,
    pub(crate) loose: Option<Run>,
    pub(crate) roots: Vec<u64>,
}

impl Carried {
    /// The verdicts for `call` with root parameters `roots` (with the epoch
    /// rule, then without), each with what changed.
    pub(crate) fn weigh(&self, call: &Call, roots: &[u64], uses: &[(u8, Use)]) -> ((Verdict, Changed), (Verdict, Changed)) {
        let c = changed(uses, &self.roots, roots);
        (
            (carried(self.strict.as_ref(), call, c, true), c),
            (carried(self.loose.as_ref(), call, c, false), c),
        )
    }

    /// `call` ran with the verdicts [`Carried::weigh`] gave; its binding left
    /// the list's epoch at `epoch`.
    pub(crate) fn ran(&mut self, call: &Call, strict: Verdict, loose: Verdict, epoch: u64, roots: Vec<u64>) {
        for (run, verdict) in [(&mut self.strict, strict), (&mut self.loose, loose)] {
            match run.as_mut() {
                Some(r) if verdict == Verdict::Joins => r.join(call, epoch),
                _ => *run = Some(Run::of(call, epoch)),
            }
        }
        self.roots = roots;
    }
}

/// Of executions weighed with bindings carried: all, those that join with
/// the epoch rule and without it, those kept apart by a root UAV and by
/// heaps or vertex or index buffers (either rule), and of the joins without
/// the epoch rule, those whose root SRVs and root CBVs changed.
static CARRIED: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// An execution joined a recorded run of carried records ([`Bound`]).
pub(crate) fn count_bound_join() {
    CARRIED[7].fetch_add(1, Ordering::Relaxed);
}

/// An execution weighed with bindings carried ([`Carried::weigh`]).
pub(crate) fn count_carried(strict: (Verdict, Changed), loose: (Verdict, Changed)) {
    let add = |i: usize| {
        CARRIED[i].fetch_add(1, Ordering::Relaxed);
    };
    add(0);
    if strict.0 == Verdict::Joins {
        add(1);
    }
    if loose.0 == Verdict::Joins {
        add(2);
        if loose.1.srvs {
            add(5);
        }
        if loose.1.cbvs {
            add(6);
        }
    }
    if loose.0 == Verdict::Rebound {
        add(if loose.1.uavs { 3 } else { 4 });
    }
}

/// A run's execution not recorded yet: the signature it is recorded with
/// (of the title's stride for one record, of the run's step for more) and
/// the scratch buffer it reads.
pub(crate) struct Held {
    pub(crate) signature: ID3D12CommandSignature,
    pub(crate) buffer: ID3D12Resource,
}

impl Held {
    /// Records the execution of `run`.
    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList, run: &Run) {
        // SAFETY: an open list with the run's binding set (nothing was
        // recorded since: everything that records records this first); the
        // run's records are in `buffer`, which `self` holds; the signature
        // is cached for the process.
        unsafe { list.ExecuteIndirect(&self.signature, run.records, &self.buffer, run.at, None, 0) };
    }
}

/// Of indirect executions run, by [`Verdict`], then those joined.
static COUNTS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const JOINED: usize = 11;

/// An execution ran with `verdict`; `joined` if it was recorded with the
/// run before it.
pub(crate) fn count(verdict: Verdict, joined: bool) {
    COUNTS[verdict as usize].fetch_add(1, Ordering::Relaxed);
    if joined {
        COUNTS[JOINED].fetch_add(1, Ordering::Relaxed);
    }
}

/// Of executions after the title changed their binding ([`Verdict::Rebound`]),
/// those whose heaps, tables, root views, or vertex or index buffers changed
/// (one may count in several).
static REBOUND_BY: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// `call` came after `run` with its binding changed: what changed.
pub(crate) fn rebound_by(run: &Run, call: &Call) {
    if pipeline_only(run, call) {
        REBOUND_BY[4].fetch_add(1, Ordering::Relaxed);
    }
    for (i, n) in REBOUND_BY.iter().take(4).enumerate() {
        if call.rebinds[2 + i] != run.rebinds[2 + i] {
            n.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// The frame line of the joining: per frame of the last `frames`.
pub(crate) fn line(frames: f64) {
    let [joins, first, between, counted, alone, differs, clamped, rebound, constants, unsettled, apart, joined] =
        std::array::from_fn::<f64, 12, _>(|i| COUNTS[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let all = joins + first + between + counted + alone + differs + clamped + rebound + constants + unsettled + apart;
    if all == 0.0 {
        return;
    }
    tracing::info!(
        "indirect executions per frame: {all:.0}, {joins:.0} could join the one before them in one execution \
         (VICTORY_INDIRECT_MERGE=1 joins them: now {}), {joined:.0} joined; of the others {first:.0} first on their \
         list, {between:.0} after a title call that records, {counted:.0} with a count buffer or more records (theirs \
         or the one's before), {alone:.0} kept alone, {differs:.0} of another kind or pipeline, {clamped:.0} clamped \
         by a pass of their own, {rebound:.0} after the title changed their binding, {constants:.0} after it changed \
         root constants only, {unsettled:.0} after a binding that changed the list, {apart:.0} with their record apart",
        if on() { "on" } else { "off" }
    );
    let [all, strict, loose, uavs, rest, srvs, cbvs, bound] =
        std::array::from_fn::<f64, 8, _>(|i| CARRIED[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if bound > 0.0 {
        tracing::info!("indirect executions per frame joined with their root constants carried (VICTORY_MERGE_BINDINGS=1): {bound:.0}");
    }
    if all > 0.0 {
        // Executions a run of N records takes: one; the average run is
        // executions over what they would be recorded as.
        let run = |joins: f64| all / (all - joins).max(1.0);
        tracing::info!(
            "indirect executions per frame weighed with their bindings carried per record (VICTORY_MERGE_BINDINGS:              root constants, tables, root CBVs, root SRVs as indices): {all:.0}; {strict:.0} could join the one before              them, runs of {:.2} on average; with the list's epoch rule set aside {loose:.0}, runs of {:.2} (of these              {srvs:.0} changed root SRVs, {cbvs:.0} root CBVs); kept apart by a root UAV {uavs:.0}, by heaps or vertex or              index buffers {rest:.0}",
            run(strict),
            run(loose),
        );
    }
    let [heaps, tables, views, buffers, only] = std::array::from_fn::<f64, 5, _>(|i| REBOUND_BY[i].swap(0, Ordering::Relaxed) as f64 / frames);
    tracing::info!(
        "indirect executions after the title changed their binding, per frame, by what it changed: heaps {heaps:.0},          tables {tables:.0}, root views {views:.0}, vertex or index buffers {buffers:.0}; only the title's pipeline object          {only:.0} (VICTORY_MERGE_SAME_HOST=1 lets those join: now {})",
        if same_host() { "on" } else { "off" }
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    const DRAW: u32 = 0;
    const DISPATCH: u32 = 2;

    /// A batched dispatch record in slot `slot` of buffer 0x100, after
    /// `calls` title calls, at epoch 7.
    fn call(calls: u64, slot: u64) -> Call {
        Call {
            calls,
            rebinds: [2, 5, 0, 0, 0, 0],
            kind: DISPATCH,
            pipeline: 0x5000,
            single: true,
            alone: false,
            clamped: false,
            epoch: 7,
            buffer: 0x100,
            at: 64 + slot * 32,
            step: 32,
        }
    }

    #[test]
    fn the_next_record_with_nothing_between_joins() {
        let first = call(3, 0);
        let mut run = Run::of(&first, 7);
        assert!(run.settled);
        let second = call(3, 1);
        assert_eq!(verdict(Some(&run), &second), Verdict::Joins);
        run.join(&second, second.epoch);
        assert_eq!((run.records, run.next()), (2, 64 + 2 * 32));
        // The third follows the second.
        assert_eq!(verdict(Some(&run), &call(3, 2)), Verdict::Joins);
        // Not the second again, nor one past the next.
        assert_eq!(verdict(Some(&run), &call(3, 1)), Verdict::Apart);
        assert_eq!(verdict(Some(&run), &call(3, 3)), Verdict::Apart);
    }

    #[test]
    fn the_first_of_a_list_joins_nothing() {
        assert_eq!(verdict(None, &call(0, 0)), Verdict::First);
    }

    #[test]
    fn a_title_call_between_keeps_them_apart() {
        let run = Run::of(&call(3, 0), 7);
        assert_eq!(verdict(Some(&run), &call(4, 1)), Verdict::Between);
    }

    #[test]
    fn counts_and_more_records_keep_them_apart() {
        let run = Run::of(&call(3, 0), 7);
        let counted = Call { single: false, ..call(3, 1) };
        assert_eq!(verdict(Some(&run), &counted), Verdict::Counted);
        // Nor does a single record join a run of a counted one.
        let run = Run::of(&Call { single: false, ..call(3, 0) }, 7);
        assert_eq!(verdict(Some(&run), &call(3, 1)), Verdict::Counted);
    }

    #[test]
    fn executions_kept_alone_join_nothing() {
        let run = Run::of(&call(3, 0), 7);
        assert_eq!(verdict(Some(&run), &Call { alone: true, ..call(3, 1) }), Verdict::Alone);
        let run = Run::of(&Call { alone: true, ..call(3, 0) }, 7);
        assert_eq!(verdict(Some(&run), &call(3, 1)), Verdict::Alone);
    }

    #[test]
    fn another_kind_or_pipeline_keeps_them_apart() {
        let run = Run::of(&call(3, 0), 7);
        assert_eq!(verdict(Some(&run), &Call { kind: DRAW, ..call(3, 1) }), Verdict::Differs);
        assert_eq!(verdict(Some(&run), &Call { pipeline: 0x6000, ..call(3, 1) }), Verdict::Differs);
    }

    #[test]
    fn a_binding_the_title_changed_keeps_them_apart() {
        let run = Run::of(&call(3, 0), 7);
        // Another table or view between: not joined.
        assert_eq!(verdict(Some(&run), &Call { rebinds: [2, 6, 0, 0, 0, 0], ..call(3, 1) }), Verdict::Rebound);
        // Root constants only: what a signature with root constants could join.
        assert_eq!(verdict(Some(&run), &Call { rebinds: [3, 5, 0, 0, 0, 0], ..call(3, 1) }), Verdict::Constants);
        assert_eq!(verdict(Some(&run), &Call { rebinds: [3, 6, 0, 0, 0, 0], ..call(3, 1) }), Verdict::Rebound);
        // What changed, as the frame line counts it.
        assert!(pipeline_only(&run, &Call { rebinds: [2, 6, 0, 0, 0, 0], ..call(3, 1) }));
        assert!(!pipeline_only(&run, &Call { rebinds: [2, 6, 0, 1, 0, 0], ..call(3, 1) }));
        assert!(!pipeline_only(&run, &Call { rebinds: [2, 5, 0, 0, 0, 0], ..call(3, 1) }));
        // A joined execution carries the counts on.
        let mut run = Run::of(&call(3, 0), 7);
        run.join(&call(3, 1), 7);
        assert_eq!(verdict(Some(&run), &call(3, 2)), Verdict::Joins);
    }

    #[test]
    fn a_record_clamped_by_a_pass_of_its_own_does_not_join() {
        let run = Run::of(&call(3, 0), 7);
        assert_eq!(verdict(Some(&run), &Call { clamped: true, ..call(3, 1) }), Verdict::Clamped);
    }

    #[test]
    fn a_binding_that_changed_the_list_keeps_the_next_apart() {
        // Its binding moved the epoch from 7 to 8 (a texture changed state).
        let mut run = Run::of(&call(3, 0), 8);
        assert!(!run.settled);
        assert_eq!(verdict(Some(&run), &Call { epoch: 8, ..call(3, 1) }), Verdict::Unsettled);
        // Settled, but something moved the epoch since.
        run = Run::of(&call(3, 0), 7);
        assert_eq!(verdict(Some(&run), &Call { epoch: 9, ..call(3, 1) }), Verdict::Unsettled);
        // A second execution whose binding settles starts a run the third
        // can join.
        let second = Call { epoch: 8, ..call(3, 1) };
        let mut run = Run::of(&second, 8);
        assert_eq!(verdict(Some(&run), &Call { epoch: 8, ..call(3, 2) }), Verdict::Joins);
        // A joined execution whose binding moved the epoch unsettles the run.
        run.join(&Call { epoch: 8, ..call(3, 2) }, 9);
        assert_eq!(verdict(Some(&run), &Call { epoch: 9, ..call(3, 3) }), Verdict::Unsettled);
    }

    #[test]
    fn records_must_follow_in_the_same_buffer_at_the_same_step() {
        let run = Run::of(&call(3, 0), 7);
        assert_eq!(verdict(Some(&run), &Call { buffer: 0x200, ..call(3, 1) }), Verdict::Apart);
        // A window walked at 48 bytes is not a run of 32-byte slots.
        assert_eq!(verdict(Some(&run), &Call { step: 48, at: 64 + 48, ..call(3, 1) }), Verdict::Apart);
        // The same record again (a batch gives a repeated record its slot).
        assert_eq!(verdict(Some(&run), &call(3, 0)), Verdict::Apart);
    }

    /// Title root parameters 0 (a table, user data), 1 (root CBV), 2 (root
    /// SRV), 3 (root UAV); 4 is not read.
    const USES: [(u8, Use); 4] = [(0, Use::UserData), (1, Use::Cbv), (2, Use::Srv), (3, Use::Uav)];

    #[test]
    fn changes_are_told_apart_by_how_the_pipeline_reads_the_slot() {
        let before = [10, 11, 12, 13, 14];
        let with = |slot: usize, v: u64| {
            let mut after = before;
            after[slot] = v;
            changed(&USES, &before, &after)
        };
        assert_eq!(changed(&USES, &before, &before), Changed::default());
        assert_eq!(with(0, 99), Changed { constants: true, ..Changed::default() });
        assert_eq!(with(1, 99), Changed { cbvs: true, ..Changed::default() });
        assert_eq!(with(2, 99), Changed { srvs: true, ..Changed::default() });
        assert_eq!(with(3, 99), Changed { uavs: true, ..Changed::default() });
        // A slot the pipeline does not read changes nothing it binds.
        assert_eq!(with(4, 99), Changed::default());
        // A slot set only now (the vector grew) is a change.
        assert_eq!(changed(&USES, &before[..2], &before), Changed { srvs: true, uavs: true, ..Changed::default() });
    }

    #[test]
    fn root_constants_and_views_carried_per_record_join() {
        let run = Run::of(&call(3, 0), 7);
        // Root constants only, a table (user data), a root CBV, a root SRV:
        // all carried in the records.
        let constants = Call { rebinds: [3, 5, 0, 0, 0, 0], ..call(3, 1) };
        assert_eq!(carried(Some(&run), &constants, Changed { constants: true, ..Changed::default() }, true), Verdict::Joins);
        let table = Call { rebinds: [2, 6, 0, 1, 0, 0], ..call(3, 1) };
        assert_eq!(carried(Some(&run), &table, Changed { constants: true, ..Changed::default() }, true), Verdict::Joins);
        let cbv = Call { rebinds: [2, 6, 0, 0, 1, 0], ..call(3, 1) };
        assert_eq!(carried(Some(&run), &cbv, Changed { cbvs: true, ..Changed::default() }, true), Verdict::Joins);
        assert_eq!(carried(Some(&run), &cbv, Changed { srvs: true, ..Changed::default() }, true), Verdict::Joins);
    }

    #[test]
    fn what_a_record_cannot_carry_keeps_them_apart() {
        let run = Run::of(&call(3, 0), 7);
        let uav = Call { rebinds: [2, 6, 0, 0, 1, 0], ..call(3, 1) };
        assert_eq!(carried(Some(&run), &uav, Changed { uavs: true, ..Changed::default() }, true), Verdict::Rebound);
        let heaps = Call { rebinds: [2, 6, 1, 0, 0, 0], ..call(3, 1) };
        assert_eq!(carried(Some(&run), &heaps, Changed::default(), true), Verdict::Rebound);
        let buffers = Call { rebinds: [2, 6, 0, 0, 0, 1], ..call(3, 1) };
        assert_eq!(carried(Some(&run), &buffers, Changed::default(), true), Verdict::Rebound);
        // The rules that hold without bindings hold with them.
        assert_eq!(carried(Some(&run), &call(4, 1), Changed::default(), true), Verdict::Between);
        assert_eq!(carried(Some(&run), &Call { clamped: true, ..call(3, 1) }, Changed::default(), true), Verdict::Clamped);
        assert_eq!(carried(Some(&run), &call(3, 2), Changed::default(), true), Verdict::Apart);
        assert_eq!(carried(None, &call(3, 0), Changed::default(), true), Verdict::First);
    }

    #[test]
    fn the_epoch_rule_can_be_set_aside_for_the_count() {
        let run = Run::of(&call(3, 0), 8);
        let next = Call { epoch: 8, ..call(3, 1) };
        assert_eq!(carried(Some(&run), &next, Changed::default(), true), Verdict::Unsettled);
        assert_eq!(carried(Some(&run), &next, Changed::default(), false), Verdict::Joins);
    }

    #[test]
    fn a_list_s_carried_runs_grow_with_each_join() {
        let mut c = Carried::default();
        let roots = |v: u64| vec![v, 11, 12, 13];
        // Three executions whose table changes each time, the second's
        // binding moving the epoch.
        let (s, l) = c.weigh(&call(3, 0), &roots(1), &USES);
        assert_eq!((s.0, l.0), (Verdict::First, Verdict::First));
        c.ran(&call(3, 0), s.0, l.0, 7, roots(1));
        let second = Call { rebinds: [2, 6, 0, 1, 0, 0], ..call(3, 1) };
        let (s, l) = c.weigh(&second, &roots(2), &USES);
        assert_eq!((s.0, l.0), (Verdict::Joins, Verdict::Joins));
        assert!(s.1.constants);
        c.ran(&second, s.0, l.0, 8, roots(2));
        let third = Call { rebinds: [2, 7, 0, 2, 0, 0], epoch: 8, ..call(3, 2) };
        let (s, l) = c.weigh(&third, &roots(3), &USES);
        assert_eq!((s.0, l.0), (Verdict::Unsettled, Verdict::Joins));
        c.ran(&third, s.0, l.0, 8, roots(3));
        assert_eq!(c.loose.map(|r| r.records), Some(3));
        assert_eq!(c.strict.map(|r| r.records), Some(1));
    }

    /// A recorded run of carried records after `call(3, 0)`, in table 0x77,
    /// at most `max` records, the dispatch records 32 bytes apart.
    fn bound(max: u32) -> Bound {
        Bound { run: Run::of(&call(3, 0), 7), count: 0, max, table: 0x77, roots: Vec::new() }
    }

    #[test]
    fn a_recorded_run_takes_what_its_records_carry() {
        let b = bound(4);
        let table = Call { rebinds: [2, 6, 0, 1, 0, 0], ..call(3, 1) };
        let constants = Changed { constants: true, ..Changed::default() };
        assert_eq!(bound_joins(Some(&b), &table, constants, false, 0x77), Verdict::Joins);
        // Root SRVs only through their indices in user data.
        let srvs = Changed { srvs: true, ..Changed::default() };
        assert_eq!(bound_joins(Some(&b), &table, srvs, true, 0x77), Verdict::Joins);
        assert_eq!(bound_joins(Some(&b), &table, srvs, false, 0x77), Verdict::Rebound);
        // Root CBVs are not carried.
        let cbvs = Changed { cbvs: true, ..Changed::default() };
        assert_eq!(bound_joins(Some(&b), &table, cbvs, true, 0x77), Verdict::Rebound);
    }

    #[test]
    fn a_recorded_run_ends_where_its_execution_can_read_no_further() {
        // Another batch's table: its count is not this run's.
        assert_eq!(bound_joins(Some(&bound(4)), &call(3, 1), Changed::default(), true, 0x78), Verdict::Apart);
        // As many records as its execution may run.
        let mut b = bound(2);
        b.run.join(&call(3, 1), 7);
        assert_eq!(bound_joins(Some(&b), &call(3, 2), Changed::default(), true, 0x77), Verdict::Apart);
        assert_eq!(bound_joins(None, &call(3, 2), Changed::default(), true, 0x77), Verdict::First);
        // The rules of the count hold, but the epoch is weighed after the
        // binding: a run whose first binding moved it may still grow.
        let moved = Bound { run: Run::of(&call(3, 0), 8), ..bound(4) };
        assert!(!moved.run.settled);
        assert_eq!(bound_joins(Some(&moved), &Call { epoch: 8, ..call(3, 1) }, Changed::default(), true, 0x77), Verdict::Joins);
        assert_eq!(bound_joins(Some(&bound(4)), &call(4, 1), Changed::default(), true, 0x77), Verdict::Between);
    }

    #[test]
    fn the_title_calls_come_first_among_the_reasons() {
        let run = Run::of(&call(3, 0), 8);
        let other = Call { kind: DRAW, clamped: true, single: false, epoch: 9, buffer: 0x200, ..call(4, 5) };
        assert_eq!(verdict(Some(&run), &other), Verdict::Between);
    }
}
