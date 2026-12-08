//! Global UAV barriers (a barrier on every earlier shader write, which drains
//! the card): counted by where they come from, the title's barrier groups
//! told apart by what they ask, and an experiment that leaves them out
//! (`VICTORY_UAV_DROP`, for measuring only).

use std::sync::atomic::{AtomicU64, Ordering};

/// Where a global UAV barrier comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Origin {
    /// The title's enhanced barriers (`crate::list` `barrier_groups`).
    TitleGroups,
    /// The title's barriers that name a buffer (`crate::list` `barrier`).
    TitleBuffers,
    /// The title's sync calls (`crate::list` `sync`).
    TitleSync,
    /// The title's own UAV barriers that name no resource (`crate::list`
    /// `barrier`).
    TitleUav,
    /// Our clamp of an indirect execution's records: two each.
    Clamp,
    /// Our batch clamp pass.
    Batch,
    /// Our stand-in for the indirect light (`crate::ambient`).
    Ambient,
    /// Ours in other lists: card steps, the wait for placed copies, the
    /// compare before a card plan (counted only).
    CardSteps,
    Placed,
    CardBefore,
}

/// Every origin, in counter order.
pub(crate) const ORIGINS: [Origin; 10] = [
    Origin::TitleGroups,
    Origin::TitleBuffers,
    Origin::TitleSync,
    Origin::TitleUav,
    Origin::Clamp,
    Origin::Batch,
    Origin::Ambient,
    Origin::CardSteps,
    Origin::Placed,
    Origin::CardBefore,
];

/// What the experiment leaves out (`VICTORY_UAV_DROP`): for measuring the
/// barriers' cost only. Without the waits a shader may read what another has
/// not finished writing: the picture may break, the device may be removed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Drop {
    None,
    /// The title's barrier groups.
    Groups,
    /// The title's barrier groups that only change texture layouts
    /// ([`Groups::layout_only`]): the candidate rule of a later phase.
    Layout,
    /// Our clamp passes' waits.
    Clamps,
    /// All the above, the title's other barriers and the ambient passes'.
    All,
}

/// The mode a value of `VICTORY_UAV_DROP` names.
pub(crate) fn parse(v: Option<&str>) -> Drop {
    match v {
        Some("groups") => Drop::Groups,
        Some("layout") => Drop::Layout,
        Some("clamps") => Drop::Clamps,
        Some("all") => Drop::All,
        _ => Drop::None,
    }
}

/// `VICTORY_UAV_DROP`, read once.
pub(crate) fn mode() -> Drop {
    static MODE: std::sync::OnceLock<Drop> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse(std::env::var("VICTORY_UAV_DROP").ok().as_deref());
        if mode != Drop::None {
            tracing::warn!(?mode, "VICTORY_UAV_DROP: global UAV barriers are left out, for measuring only");
        }
        mode
    })
}

/// Whether the title's barrier groups are read ([`summarize`]): only while
/// measuring (`VICTORY_UAV_CENSUS=1`, `census`) or with a drop mode on; else
/// nothing reads them, as before.
pub(crate) fn census_wanted(census: bool, mode: Drop) -> bool {
    census || mode != Drop::None
}

/// [`census_wanted`] from the switches, read once.
pub(crate) fn census_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| census_wanted(crate::switch::on("VICTORY_UAV_CENSUS"), mode()))
}

/// The text a barrier is noted with in diagnostics builds: the GPU profile
/// keys a command by its first word and its bracketed part
/// (`crate::host` `gpu_profile_key`), so each origin is an entry of its own.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn note_text(origin: Origin) -> String {
    format!("barrier [{origin:?}]")
}

/// Whether `mode` leaves out a barrier of `origin` (`layout_only`: a title
/// barrier group that only changes texture layouts).
pub(crate) fn drops(mode: Drop, origin: Origin, layout_only: bool) -> bool {
    use Origin::*;
    match mode {
        Drop::None => false,
        Drop::Groups => origin == TitleGroups,
        Drop::Layout => origin == TitleGroups && layout_only,
        Drop::Clamps => matches!(origin, Clamp | Batch),
        Drop::All => matches!(origin, TitleGroups | TitleBuffers | TitleSync | TitleUav | Clamp | Batch | Ambient),
    }
}

/// A host list's global UAV barriers against the work recorded between
/// them (an approximation: a site that records work without telling makes
/// barriers look idle, so the idle count is an upper bound).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Census {
    marks: u64,
    at_uav: u64,
    at_transition: u64,
}

impl Census {
    /// A new or reset list: its start counts as work.
    pub(crate) fn new() -> Census {
        Census { marks: 1, at_uav: 0, at_transition: 0 }
    }

    /// Work was recorded.
    pub(crate) fn work(&mut self) {
        self.marks += 1;
    }

    /// A global UAV barrier: whether no work was recorded since the last.
    pub(crate) fn uav(&mut self) -> bool {
        let idle = self.marks == self.at_uav;
        self.at_uav = self.marks;
        idle
    }

    /// A transition of ours: whether it follows another with no work
    /// between (the two could be one `ResourceBarrier` call).
    pub(crate) fn transition(&mut self) -> bool {
        let follows = self.marks == self.at_transition;
        self.at_transition = self.marks;
        follows
    }

    /// Whether no work was recorded since the last global UAV barrier: a
    /// transition now shares that barrier's wait.
    pub(crate) fn at_uav_barrier(&self) -> bool {
        self.marks == self.at_uav
    }
}

impl Default for Census {
    fn default() -> Census {
        Census::new()
    }
}

/// Per origin: recorded, of them idle, left out.
static RECORDED: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
static IDLE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
static DROPPED: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];
/// Transition barriers: the title's, ours.
static TRANSITIONS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// A global UAV barrier of `origin` was met: `idle` ([`Census::uav`]),
/// `dropped` ([`drops`]: not recorded).
pub(crate) fn count(origin: Origin, idle: bool, dropped: bool) {
    let i = origin as usize;
    if dropped {
        DROPPED[i].fetch_add(1, Ordering::Relaxed);
    } else {
        RECORDED[i].fetch_add(1, Ordering::Relaxed);
    }
    if idle {
        IDLE[i].fetch_add(1, Ordering::Relaxed);
    }
}

/// Our transitions by (before, after) host state, and how many followed
/// another with no work between ([`Census::transition`]); while measuring.
static PAIRS: std::sync::Mutex<Option<std::collections::HashMap<(u32, u32), u64>>> = std::sync::Mutex::new(None);
static FOLLOWING: AtomicU64 = AtomicU64::new(0);
/// Our transitions with no work since the last global UAV barrier.
static AT_UAV: AtomicU64 = AtomicU64::new(0);

/// One of our transitions, `before` to `after` (host states), while
/// measuring ([`census_on`]).
pub(crate) fn count_pair(before: u32, after: u32, follows: bool, at_uav: bool) {
    if follows {
        FOLLOWING.fetch_add(1, Ordering::Relaxed);
    }
    if at_uav {
        AT_UAV.fetch_add(1, Ordering::Relaxed);
    }
    let mut pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner());
    *pairs.get_or_insert_with(Default::default).entry((before, after)).or_default() += 1;
}

/// A host resource state's short name: its bits by D3D12's names.
pub(crate) fn state_name(state: u32) -> String {
    if state == 0 {
        return "COMMON".into();
    }
    const NAMES: [(u32, &str); 14] = [
        (0xC0, "SRV"),
        (0x40, "NPS"),
        (0x80, "PS"),
        (0x1, "VB"),
        (0x2, "IB"),
        (0x4, "RT"),
        (0x8, "UAV"),
        (0x10, "DW"),
        (0x20, "DR"),
        (0x200, "ARGS"),
        (0x400, "COPYDST"),
        (0x800, "COPYSRC"),
        (0x1000, "RESDST"),
        (0x2000, "RESSRC"),
    ];
    let mut left = state;
    let mut out = Vec::new();
    for (bits, name) in NAMES {
        if left & bits == bits {
            out.push(name.to_string());
            left &= !bits;
        }
    }
    if left != 0 {
        out.push(format!("{left:#x}"));
    }
    out.join("|")
}

/// The `n` commonest pairs of `pairs`, per frame, commonest first.
pub(crate) fn top_pairs(pairs: &std::collections::HashMap<(u32, u32), u64>, frames: f64, n: usize) -> String {
    let mut all: Vec<_> = pairs.iter().collect();
    all.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    all.iter()
        .take(n)
        .map(|((b, a), c)| format!("{}>{} {:.0}", state_name(*b), state_name(*a), **c as f64 / frames))
        .collect::<Vec<_>>()
        .join(", ")
}

/// For a pipelined submitting thread (measuring only): the copies the last
/// submission refreshed or declared written, and per frame the bytes the
/// next ones refreshed in all and in those copies.
static LAST_TOUCHED: std::sync::Mutex<Option<std::collections::HashSet<usize>>> = std::sync::Mutex::new(None);
static OVERLAP: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// Bytes of `spans` (copy, bytes refreshed) that lie in copies the last
/// submission touched, and in all; submissions with any.
pub(crate) fn overlap_now(spans: &[(usize, usize)]) {
    let last = LAST_TOUCHED.lock().unwrap_or_else(|e| e.into_inner());
    let (shared, all) = overlap_of(last.as_ref(), spans);
    OVERLAP[0].fetch_add(shared, Ordering::Relaxed);
    OVERLAP[1].fetch_add(all, Ordering::Relaxed);
    OVERLAP[2].fetch_add(u64::from(shared > 0), Ordering::Relaxed);
    OVERLAP[3].fetch_add(1, Ordering::Relaxed);
}

/// The copies this submission refreshed or declared written.
pub(crate) fn overlap_done(touched: impl Iterator<Item = usize>) {
    *LAST_TOUCHED.lock().unwrap_or_else(|e| e.into_inner()) = Some(touched.collect());
}

/// Of `spans`, the bytes in copies of `last`, and all of them.
pub(crate) fn overlap_of(last: Option<&std::collections::HashSet<usize>>, spans: &[(usize, usize)]) -> (u64, u64) {
    let all: u64 = spans.iter().map(|s| s.1 as u64).sum();
    let shared = last.map_or(0, |l| spans.iter().filter(|s| l.contains(&s.0)).map(|s| s.1 as u64).sum());
    (shared, all)
}

/// The lists' steps on the submitting thread by kind (copy, fill, refresh,
/// run, host, GPU write, texture, plane, placed): nanoseconds and count.
static STEPS: [[AtomicU64; 2]; 9] = [const { [const { AtomicU64::new(0) }; 2] }; 9];

/// A list step of `kind` took `took` (measuring only).
pub(crate) fn step_took(kind: usize, took: std::time::Duration) {
    if let Some(s) = STEPS.get(kind) {
        s[0].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
        s[1].fetch_add(1, Ordering::Relaxed);
    }
}

/// `n` transition barriers were recorded, the title's or ours.
pub(crate) fn count_transitions(title: bool, n: u32) {
    TRANSITIONS[usize::from(!title)].fetch_add(u64::from(n), Ordering::Relaxed);
}

/// What a call of the title's enhanced barriers asks
/// ([`summarize`]): its global, texture and buffer barriers, whether any of
/// them has unordered access before or after, and whether the groups could
/// not be read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Groups {
    pub(crate) globals: u32,
    pub(crate) textures: u32,
    pub(crate) buffers: u32,
    pub(crate) uav_access: bool,
    pub(crate) undecoded: bool,
    /// What made it undecoded first: "type", "count", "null", "sync",
    /// "access" or "layout".
    pub(crate) why: Option<&'static str>,
}

impl Groups {
    /// Texture layout changes and nothing else: no unordered access, no
    /// buffer or global barrier. The host moves every texture it uses to the
    /// state it needs itself, so such a call may need no wait for earlier
    /// shader writes (to be proved by the later phase that drops them).
    pub(crate) fn layout_only(&self) -> bool {
        !self.undecoded && self.globals == 0 && self.buffers == 0 && !self.uav_access && self.textures > 0
    }
}

/// Access bits D3D12 defines (`D3D12_BARRIER_ACCESS_*`, `NO_ACCESS` among them).
const KNOWN_ACCESS: u32 = 0x807F_FFFF;
/// Sync bits D3D12 defines (`D3D12_BARRIER_SYNC_*`, `SPLIT` among them).
const KNOWN_SYNC: u32 = 0x81F0_FFFF;

/// Whether an access word may name a shader's write: unordered access, an
/// acceleration structure written, or COMMON (any access).
fn shader_write(access: u32) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    access == D3D12_BARRIER_ACCESS_COMMON.0 as u32
        || access & (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0) as u32 != 0
}

/// Whether a texture layout lets shaders write it unordered: the
/// unordered-access layouts and the common ones.
fn writable_layout(layout: i32) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    [
        D3D12_BARRIER_LAYOUT_COMMON,
        D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_COMMON,
        D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON,
        D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_UNORDERED_ACCESS,
        D3D12_BARRIER_LAYOUT_VIDEO_QUEUE_COMMON,
    ]
    .iter()
    .any(|l| l.0 == layout)
}

/// Reads `count` barrier groups at `groups` as D3D12's enhanced barriers
/// (`D3D12_BARRIER_GROUP` and its global, texture and buffer barriers). A
/// type past buffer, more than 4096 barriers, a count with a null pointer, or
/// sync, access or layout words D3D12 does not define: undecoded (a group
/// laid out otherwise reads as such), and never layout-only.
///
/// # Safety
/// `groups` holds `count` groups whose pointers are valid as they say.
pub(crate) unsafe fn summarize(groups: *const u8, count: u32) -> Groups {
    use windows::Win32::Graphics::Direct3D12::*;
    let mut s = Groups::default();
    if groups.is_null() {
        s.undecoded = count > 0;
        s.why = s.undecoded.then_some("null");
        return s;
    }
    let groups = groups.cast::<D3D12_BARRIER_GROUP>();
    let mut why: Option<&'static str> = None;
    // A barrier's words: sync before and after, access before and after.
    let mut words = |sync: [i32; 2], access: [i32; 2]| {
        if sync.iter().any(|&w| w as u32 & !KNOWN_SYNC != 0) {
            s.undecoded = true;
            s.why = s.why.or(Some("sync"));
        } else if access.iter().any(|&w| w as u32 & !KNOWN_ACCESS != 0) {
            s.undecoded = true;
            s.why = s.why.or(Some("access"));
        }
        if access.iter().any(|&w| shader_write(w as u32)) {
            s.uav_access = true;
        }
    };
    let mut kinds = [0u32; 3];
    let (mut bad, mut layout_write) = (false, false);
    for g in 0..count as usize {
        // SAFETY: the caller's.
        let group = unsafe { groups.add(g).read_unaligned() };
        let n = group.NumBarriers as usize;
        if group.Type.0 as u32 > 2 || n > 4096 {
            bad = true;
            why = why.or(Some(if n > 4096 { "count" } else { "type" }));
            continue;
        }
        // SAFETY: a union of pointers; which one is read follows the type.
        let ptr = unsafe { group.Anonymous.pGlobalBarriers }.cast::<u8>();
        if n > 0 && ptr.is_null() {
            bad = true;
            why = why.or(Some("null"));
            continue;
        }
        kinds[group.Type.0 as usize] += n as u32;
        for b in 0..n {
            // SAFETY: the caller's; copies of the barriers, never dropped
            // (their resource fields are `ManuallyDrop`).
            unsafe {
                match group.Type {
                    D3D12_BARRIER_TYPE_GLOBAL => {
                        let w = ptr.cast::<D3D12_GLOBAL_BARRIER>().add(b).read_unaligned();
                        words([w.SyncBefore.0, w.SyncAfter.0], [w.AccessBefore.0, w.AccessAfter.0]);
                    }
                    D3D12_BARRIER_TYPE_TEXTURE => {
                        let w = ptr.cast::<D3D12_TEXTURE_BARRIER>().add(b).read_unaligned();
                        words([w.SyncBefore.0, w.SyncAfter.0], [w.AccessBefore.0, w.AccessAfter.0]);
                        for layout in [w.LayoutBefore.0, w.LayoutAfter.0] {
                            if !(-1..=30).contains(&layout) {
                                bad = true;
                                why = why.or(Some("layout"));
                            } else if writable_layout(layout) {
                                layout_write = true;
                            }
                        }
                    }
                    _ => {
                        let w = ptr.cast::<D3D12_BUFFER_BARRIER>().add(b).read_unaligned();
                        words([w.SyncBefore.0, w.SyncAfter.0], [w.AccessBefore.0, w.AccessAfter.0]);
                    }
                }
            }
        }
    }
    s.globals = kinds[0];
    s.textures = kinds[1];
    s.buffers = kinds[2];
    s.undecoded |= bad;
    s.why = s.why.or(why);
    s.uav_access |= layout_write;
    s
}

/// For the diagnostics log: the first group's type and barrier count, and
/// its first barrier's first eight words (sync, access, layout as D3D12 lays
/// them out), raw.
///
/// # Safety
/// As [`summarize`].
pub(crate) unsafe fn first_words(groups: *const u8, count: u32) -> Option<(i32, u32, [u32; 8])> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_GROUP;
    if groups.is_null() || count == 0 {
        return None;
    }
    // SAFETY: the caller's.
    let group = unsafe { groups.cast::<D3D12_BARRIER_GROUP>().read_unaligned() };
    // SAFETY: a union of pointers.
    let ptr = unsafe { group.Anonymous.pGlobalBarriers }.cast::<u32>();
    if group.NumBarriers == 0 || ptr.is_null() || group.Type.0 as u32 > 2 {
        return Some((group.Type.0, group.NumBarriers, [0; 8]));
    }
    // A global barrier has four words; read no further than they reach.
    let n = if group.Type.0 == 0 { 4 } else { 8 };
    let mut words = [0u32; 8];
    for (i, w) in words.iter_mut().enumerate().take(n) {
        // SAFETY: the caller's.
        *w = unsafe { ptr.add(i).read_unaligned() };
    }
    Some((group.Type.0, group.NumBarriers, words))
}

/// The bytes of a barrier of type `kind`, 0 for a type D3D12 does not have.
fn barrier_size(kind: i32) -> usize {
    use windows::Win32::Graphics::Direct3D12::*;
    match kind {
        0 => size_of::<D3D12_GLOBAL_BARRIER>(),
        1 => size_of::<D3D12_TEXTURE_BARRIER>(),
        2 => size_of::<D3D12_BUFFER_BARRIER>(),
        _ => 0,
    }
}

/// A copy of `count` barrier groups and their barriers that holds no pointer
/// (`crate::list::thin` records list calls and runs them later, when the
/// title's own memory may hold something else): per group its type, its
/// count and the byte offset of its barriers in the copy (`u64::MAX` for a
/// group that cannot be copied), then the barriers, each array on 8 bytes.
///
/// # Safety
/// As [`summarize`].
pub(crate) unsafe fn pack(groups: *const u8, count: u32) -> Vec<u8> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_GROUP;
    let mut head = Vec::with_capacity(16 * count as usize);
    let mut tail: Vec<u8> = Vec::new();
    if groups.is_null() {
        return head;
    }
    let header = 16 * count as usize;
    for g in 0..count as usize {
        // SAFETY: the caller's.
        let group = unsafe { groups.cast::<D3D12_BARRIER_GROUP>().add(g).read_unaligned() };
        // SAFETY: a union of pointers.
        let ptr = unsafe { group.Anonymous.pGlobalBarriers }.cast::<u8>();
        let size = barrier_size(group.Type.0);
        let n = group.NumBarriers as usize;
        let offset = if size == 0 || n > 4096 || (n > 0 && ptr.is_null()) {
            u64::MAX
        } else {
            let at = header + tail.len();
            // SAFETY: the caller's: `n` barriers of `size` bytes.
            tail.extend_from_slice(unsafe { std::slice::from_raw_parts(ptr, n * size) });
            tail.resize(tail.len().next_multiple_of(8), 0);
            at as u64
        };
        head.extend_from_slice(&group.Type.0.to_le_bytes());
        head.extend_from_slice(&group.NumBarriers.to_le_bytes());
        head.extend_from_slice(&offset.to_le_bytes());
    }
    head.extend_from_slice(&tail);
    head
}

/// The groups of a copy ([`pack`]) of `count` groups held in `words`, their
/// barriers pointing into `words` (null where the copy has none or would
/// reach past its end, which [`summarize`] reads as undecoded); none if the
/// groups themselves do not fit.
pub(crate) fn unpack(words: &[u64], count: u32) -> Vec<windows::Win32::Graphics::Direct3D12::D3D12_BARRIER_GROUP> {
    use windows::Win32::Graphics::Direct3D12::*;
    let bytes = words.len() * 8;
    if 16 * count as usize > bytes {
        return Vec::new();
    }
    let base = words.as_ptr().cast::<u8>();
    (0..count as usize)
        .map(|g| {
            let word = |at: usize| words[(16 * g + at) / 8];
            let first = word(0);
            let (kind, n, offset) = (first as u32 as i32, (first >> 32) as u32, word(8));
            let end = (offset as usize).saturating_add(n as usize * barrier_size(kind));
            let ptr = if offset == u64::MAX || barrier_size(kind) == 0 || end > bytes {
                std::ptr::null()
            } else {
                // SAFETY: inside `words`.
                unsafe { base.add(offset as usize) }
            };
            D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE(kind),
                NumBarriers: n,
                Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: ptr.cast() },
            }
        })
        .collect()
}

/// The title's barrier group calls: all, layout-only, undecoded.
static GROUP_CALLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// A call of the title's barrier groups summarized as `s`.
pub(crate) fn count_groups(s: &Groups) {
    GROUP_CALLS[0].fetch_add(1, Ordering::Relaxed);
    if s.layout_only() {
        GROUP_CALLS[1].fetch_add(1, Ordering::Relaxed);
    }
    if s.undecoded {
        GROUP_CALLS[2].fetch_add(1, Ordering::Relaxed);
    }
}

/// The frame line: per frame of the last `frames`.
pub(crate) fn line(frames: f64) {
    let take = |c: &[AtomicU64]| c.iter().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames).collect::<Vec<_>>();
    let (recorded, idle, dropped, transitions) = (take(&RECORDED), take(&IDLE), take(&DROPPED), take(&TRANSITIONS));
    let groups = take(&GROUP_CALLS);
    let all: f64 = recorded.iter().chain(&dropped).sum();
    if all == 0.0 && transitions.iter().sum::<f64>() == 0.0 {
        return;
    }
    let by: Vec<String> = ORIGINS
        .iter()
        .enumerate()
        .filter(|&(i, _)| recorded[i] + dropped[i] > 0.0)
        .map(|(i, o)| format!("{o:?} {:.0} ({:.0} idle, {:.0} left out)", recorded[i] + dropped[i], idle[i], dropped[i]))
        .collect();
    tracing::info!(
        "global UAV barriers per frame: {all:.0}: {}; the title's barrier groups {:.0}, of them {:.0} only texture layout changes, {:.0} unreadable; transitions {:.0} the title's, {:.0} ours; VICTORY_UAV_DROP {:?}",
        by.join(", "),
        groups[0],
        groups[1],
        groups[2],
        transitions[0],
        transitions[1],
        mode()
    );
    let pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner()).take();
    if let Some(pairs) = pairs {
        let following = FOLLOWING.swap(0, Ordering::Relaxed) as f64 / frames;
        let at_uav = AT_UAV.swap(0, Ordering::Relaxed) as f64 / frames;
        const KINDS: [&str; 9] = ["copy", "fill", "refresh", "run", "host", "gpu write", "texture", "plane", "placed"];
        let steps: Vec<String> = STEPS
            .iter()
            .zip(KINDS)
            .map(|(s, k)| {
                let (ns, n) = (s[0].swap(0, Ordering::Relaxed) as f64, s[1].swap(0, Ordering::Relaxed) as f64);
                format!("{k} {:.2} ms in {:.0}", ns / 1e6 / frames, n / frames)
            })
            .collect();
        tracing::info!("the lists' steps per frame by kind (the submitting thread): {}", steps.join(", "));
        let o: Vec<f64> = OVERLAP.iter().map(|a| a.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "refreshes per frame against the submission before (a pipelined submitting thread): {:.1} MB refreshed, {:.1} MB of it in copies the one before refreshed or declared written; {:.0} of {:.0} submissions with any",
            o[1] / 1e6,
            o[0] / 1e6,
            o[2],
            o[3]
        );
        tracing::info!("our transitions per frame by host state: {}; {following:.0} followed another with no work between, {at_uav:.0} had no work since the last global UAV barrier", top_pairs(&pairs, frames, 12));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use windows::Win32::Graphics::Direct3D12::*;

    /// A texture barrier from `access` (before, after) and `layout` (before, after).
    fn texture(access: (D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS), layout: (D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT)) -> D3D12_TEXTURE_BARRIER {
        D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_RENDER_TARGET,
            SyncAfter: D3D12_BARRIER_SYNC_PIXEL_SHADING,
            AccessBefore: access.0,
            AccessAfter: access.1,
            LayoutBefore: layout.0,
            LayoutAfter: layout.1,
            ..Default::default()
        }
    }

    /// [`summarize`] of one group of textures.
    fn of_textures(barriers: &[D3D12_TEXTURE_BARRIER]) -> Groups {
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: barriers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: barriers.as_ptr() },
        };
        // SAFETY: one group pointing at `barriers`.
        unsafe { summarize((&raw const group).cast(), 1) }
    }

    const RT: (D3D12_BARRIER_ACCESS, D3D12_BARRIER_ACCESS) = (D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_SHADER_RESOURCE);
    const RT_LAYOUT: (D3D12_BARRIER_LAYOUT, D3D12_BARRIER_LAYOUT) = (D3D12_BARRIER_LAYOUT_RENDER_TARGET, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE);

    #[test]
    fn texture_layout_changes_alone_are_layout_only() {
        let s = of_textures(&[texture(RT, RT_LAYOUT)]);
        assert_eq!((s.textures, s.globals, s.buffers, s.uav_access, s.undecoded), (1, 0, 0, false, false));
        assert!(s.layout_only());
    }

    #[test]
    fn unordered_access_in_access_or_layout_is_not_layout_only() {
        let uav = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
        assert_eq!(uav.0, 0x10, "D3D12's value");
        assert!(!of_textures(&[texture((uav, D3D12_BARRIER_ACCESS_SHADER_RESOURCE), RT_LAYOUT)]).layout_only());
        assert!(!of_textures(&[texture((D3D12_BARRIER_ACCESS_SHADER_RESOURCE, uav), RT_LAYOUT)]).layout_only());
        // COMMON access is any access, a shader's writes among them.
        assert!(!of_textures(&[texture((D3D12_BARRIER_ACCESS_COMMON, D3D12_BARRIER_ACCESS_SHADER_RESOURCE), RT_LAYOUT)]).layout_only());
        for layout in [D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COMMON, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_COMPUTE_QUEUE_COMMON] {
            assert!(!of_textures(&[texture(RT, (layout, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE))]).layout_only(), "{layout:?} before");
            assert!(!of_textures(&[texture(RT, (D3D12_BARRIER_LAYOUT_RENDER_TARGET, layout))]).layout_only(), "{layout:?} after");
        }
        // A render target written, then read: not a shader's write.
        assert!(of_textures(&[texture((D3D12_BARRIER_ACCESS_RENDER_TARGET, D3D12_BARRIER_ACCESS_SHADER_RESOURCE), RT_LAYOUT)]).layout_only());
    }

    #[test]
    fn buffers_and_globals_are_not_layout_only() {
        let buffer = [D3D12_BUFFER_BARRIER { AccessBefore: D3D12_BARRIER_ACCESS_SHADER_RESOURCE, AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE, ..Default::default() }];
        let group = D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_BUFFER, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: buffer.as_ptr() } };
        // SAFETY: one group pointing at `buffer`.
        let s = unsafe { summarize((&raw const group).cast(), 1) };
        assert!(s.buffers == 1 && !s.layout_only());
        let global = [D3D12_GLOBAL_BARRIER { AccessBefore: D3D12_BARRIER_ACCESS_SHADER_RESOURCE, AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE, ..Default::default() }];
        let group = D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_GLOBAL, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: global.as_ptr() } };
        // SAFETY: one group pointing at `global`.
        let s = unsafe { summarize((&raw const group).cast(), 1) };
        assert!(s.globals == 1 && !s.layout_only());
    }

    #[test]
    fn what_cannot_be_read_is_undecoded_and_never_layout_only() {
        let barriers = [texture(RT, RT_LAYOUT)];
        let group = D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE(7), NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: barriers.as_ptr() } };
        // SAFETY: one group; its barriers are not read for an unknown type.
        let s = unsafe { summarize((&raw const group).cast(), 1) };
        assert!(s.undecoded && !s.layout_only());
        // A count with a null pointer.
        let group = D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: std::ptr::null() } };
        // SAFETY: the null pointer is not followed.
        let s = unsafe { summarize((&raw const group).cast(), 1) };
        assert!(s.undecoded && !s.layout_only());
        // Words no D3D12 barrier has: access, layout and sync bits nobody defines.
        let odd_access = texture((D3D12_BARRIER_ACCESS(0x4000_0000), D3D12_BARRIER_ACCESS_SHADER_RESOURCE), RT_LAYOUT);
        assert!(of_textures(&[odd_access]).undecoded);
        let odd_layout = texture(RT, (D3D12_BARRIER_LAYOUT(99), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE));
        assert!(of_textures(&[odd_layout]).undecoded);
        let mut odd_sync = texture(RT, RT_LAYOUT);
        odd_sync.SyncBefore = D3D12_BARRIER_SYNC(0x0008_0000);
        assert!(of_textures(&[odd_sync]).undecoded);
    }

    #[test]
    fn an_undecoded_group_says_which_word_failed() {
        let layout = of_textures(&[texture(RT, (D3D12_BARRIER_LAYOUT(31), D3D12_BARRIER_LAYOUT_SHADER_RESOURCE))]);
        assert_eq!(layout.why, Some("layout"));
        let access = of_textures(&[texture((D3D12_BARRIER_ACCESS(0x4000_0000), D3D12_BARRIER_ACCESS_SHADER_RESOURCE), RT_LAYOUT)]);
        assert_eq!(access.why, Some("access"));
        let mut odd_sync = texture(RT, RT_LAYOUT);
        odd_sync.SyncAfter = D3D12_BARRIER_SYNC(0x0008_0000);
        assert_eq!(of_textures(&[odd_sync]).why, Some("sync"));
        assert_eq!(of_textures(&[texture(RT, RT_LAYOUT)]).why, None);
    }

    #[test]
    fn groups_copied_into_a_recording_read_as_the_title_s() {
        let textures = [texture(RT, RT_LAYOUT), texture((D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_BARRIER_ACCESS_SHADER_RESOURCE), RT_LAYOUT)];
        let buffer = [D3D12_BUFFER_BARRIER { AccessBefore: D3D12_BARRIER_ACCESS_SHADER_RESOURCE, AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE, ..Default::default() }];
        let groups = [
            D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: 2, Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr() } },
            D3D12_BARRIER_GROUP { Type: D3D12_BARRIER_TYPE_BUFFER, NumBarriers: 1, Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: buffer.as_ptr() } },
        ];
        // SAFETY: two groups pointing at live barriers.
        let (blob, original) = unsafe { (pack(groups.as_ptr().cast(), 2), summarize(groups.as_ptr().cast(), 2)) };
        // The copy holds no pointer into the title's memory.
        drop(groups);
        let words: Vec<u64> = blob.chunks(8).map(|c| { let mut w = [0u8; 8]; w[..c.len()].copy_from_slice(c); u64::from_le_bytes(w) }).collect();
        let back = unpack(&words, 2);
        // SAFETY: groups pointing into `words`, which outlives the read.
        let copied = unsafe { summarize(back.as_ptr().cast(), 2) };
        assert_eq!(copied, original);
        assert_eq!((copied.textures, copied.buffers, copied.uav_access), (2, 1, true));
        // What cannot be copied is read as undecoded, never as layout-only.
        assert!(unpack(&words[..1], 2).is_empty());
    }

    #[test]
    fn the_groups_are_read_only_when_measuring() {
        assert!(!census_wanted(false, Drop::None));
        assert!(census_wanted(true, Drop::None));
        assert!(census_wanted(false, Drop::Layout));
    }

    #[test]
    fn profile_entries_are_keyed_by_origin() {
        assert_eq!(note_text(Origin::TitleGroups), "barrier [TitleGroups]");
        assert_eq!(note_text(Origin::Clamp), "barrier [Clamp]");
    }

    #[test]
    fn the_title_s_own_global_barriers_are_an_origin_of_their_own() {
        assert!(ORIGINS.contains(&Origin::TitleUav));
        assert!(drops(Drop::All, Origin::TitleUav, false));
        assert!(!drops(Drop::Groups, Origin::TitleUav, false) && !drops(Drop::Layout, Origin::TitleUav, true));
    }

    #[test]
    fn host_states_are_named_by_their_bits() {
        assert_eq!(state_name(0), "COMMON");
        assert_eq!(state_name(0xC0), "SRV");
        assert_eq!(state_name(0x80), "PS");
        assert_eq!(state_name(0x20 | 0xC0), "SRV|DR");
        assert_eq!(state_name(0x4), "RT");
        assert_eq!(state_name(0x8_0000), "0x80000");
    }

    #[test]
    fn the_commonest_pairs_come_first() {
        let mut p = std::collections::HashMap::new();
        p.insert((0x4, 0xC0), 30);
        p.insert((0xC0, 0x4), 10);
        p.insert((0x8, 0xC0), 20);
        assert_eq!(top_pairs(&p, 10.0, 2), "RT>SRV 3, UAV>SRV 2");
    }

    #[test]
    fn transitions_with_no_work_between_follow_each_other() {
        let mut c = Census::new();
        assert!(!c.transition());
        assert!(c.transition());
        c.work();
        assert!(!c.transition());
    }

    #[test]
    fn refreshes_in_copies_the_last_submission_touched_are_counted() {
        let last: std::collections::HashSet<usize> = [1, 2].into_iter().collect();
        assert_eq!(overlap_of(Some(&last), &[(1, 10), (3, 5), (2, 1)]), (11, 16));
        assert_eq!(overlap_of(None, &[(1, 10)]), (0, 10));
    }

    #[test]
    fn a_transition_right_after_a_global_barrier_shares_its_wait() {
        let mut c = Census::new();
        c.uav();
        assert!(c.at_uav_barrier());
        c.work();
        assert!(!c.at_uav_barrier());
    }

    #[test]
    fn the_switch_names_its_modes() {
        assert_eq!(parse(None), Drop::None);
        assert_eq!(parse(Some("groups")), Drop::Groups);
        assert_eq!(parse(Some("layout")), Drop::Layout);
        assert_eq!(parse(Some("clamps")), Drop::Clamps);
        assert_eq!(parse(Some("all")), Drop::All);
        assert_eq!(parse(Some("1")), Drop::None);
    }

    #[test]
    fn nothing_is_dropped_by_default() {
        for o in ORIGINS {
            assert!(!drops(Drop::None, o, true));
            assert!(!drops(Drop::None, o, false));
        }
    }

    #[test]
    fn each_mode_drops_only_what_it_names() {
        assert!(drops(Drop::Groups, Origin::TitleGroups, false));
        assert!(!drops(Drop::Groups, Origin::Clamp, false));
        assert!(drops(Drop::Layout, Origin::TitleGroups, true));
        assert!(!drops(Drop::Layout, Origin::TitleGroups, false));
        assert!(!drops(Drop::Layout, Origin::TitleBuffers, true));
        assert!(drops(Drop::Clamps, Origin::Clamp, false) && drops(Drop::Clamps, Origin::Batch, false));
        assert!(!drops(Drop::Clamps, Origin::TitleGroups, false));
        for o in [Origin::CardSteps, Origin::Placed, Origin::CardBefore] {
            assert!(!drops(Drop::All, o, true));
        }
        assert!(drops(Drop::All, Origin::TitleSync, false) && drops(Drop::All, Origin::Ambient, false));
    }

    #[test]
    fn a_barrier_is_idle_only_after_another_with_no_work_between() {
        let mut c = Census::new();
        assert!(!c.uav(), "a list's first barrier follows its start, which counts as work");
        assert!(c.uav(), "two in a row: the second is idle");
        c.work();
        assert!(!c.uav());
        assert!(c.uav());
    }
}
