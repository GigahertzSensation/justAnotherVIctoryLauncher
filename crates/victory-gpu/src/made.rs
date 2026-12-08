//! D3D12 objects made per frame, by kind and by the call site that made
//! them (`VICTORY_MADE_METER=1`; off by default: a measurement, nothing
//! changes).
//!
//! Every `CreateCommittedResource`, `CreatePlacedResource`,
//! `CreateReservedResource`, `CreateHeap`, `CreateCommandAllocator`,
//! `CreateCommandList`, `CreateQueryHeap` and `CreateDescriptorHeap` of the
//! game's path is noted with a short name of its site (`file:function`),
//! whether the call succeeds or not; with the bytes of a buffer or a heap
//! where the description is at hand (a texture's are not: its size needs
//! the driver). The frame-rate line is followed by the totals per kind and
//! the sites that made the most ([`line`]).

use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{D3D12_HEAP_DESC, D3D12_RESOURCE_DESC, D3D12_RESOURCE_DIMENSION_BUFFER};

/// What was made.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Kind {
    Committed,
    Placed,
    Reserved,
    Heap,
    Allocator,
    List,
    QueryHeap,
    DescriptorHeap,
}

const KINDS: usize = 8;
const NAMES: [&str; KINDS] =
    ["committed", "placed", "reserved", "heaps", "allocators", "lists", "query heaps", "descriptor heaps"];

/// Since the last frame-rate line, per kind: calls, and bytes noted.
static TOTALS: [[AtomicU64; 2]; KINDS] = [const { [const { AtomicU64::new(0) }; 2] }; KINDS];

/// Since the last frame-rate line, per kind and site: calls, bytes.
static SITES: Mutex<Option<HashMap<(Kind, &'static str), (u64, u64)>>> = Mutex::new(None);

/// 0 not read yet, 1 off, 2 on.
static STATE: AtomicU8 = AtomicU8::new(0);

/// Whether the meter is on (`VICTORY_MADE_METER=1`): one relaxed load once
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
    let on = std::env::var_os("VICTORY_MADE_METER").is_some_and(|v| v == "1");
    STATE.store(if on { 2 } else { 1 }, Relaxed);
    if on {
        tracing::info!("VICTORY_MADE_METER=1: D3D12 objects made per frame, by kind and site, on the frame-rate line");
    }
    on
}

/// A `kind` is about to be made at `site`, of `bytes` (0: not known).
#[inline]
pub(crate) fn note(kind: Kind, site: &'static str, bytes: u64) {
    if on() {
        noted(kind, site, bytes);
    }
}

/// [`note`] of a resource from its description: a buffer's width is its
/// bytes; a texture's are not counted.
#[inline]
pub(crate) fn resource(kind: Kind, site: &'static str, desc: &D3D12_RESOURCE_DESC) {
    if on() {
        let bytes = if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER { desc.Width } else { 0 };
        noted(kind, site, bytes);
    }
}

/// [`note`] of a heap from its description.
#[inline]
pub(crate) fn heap(site: &'static str, desc: &D3D12_HEAP_DESC) {
    if on() {
        noted(Kind::Heap, site, desc.SizeInBytes);
    }
}

#[cold]
fn noted(kind: Kind, site: &'static str, bytes: u64) {
    let k = kind as usize;
    TOTALS[k][0].fetch_add(1, Relaxed);
    TOTALS[k][1].fetch_add(bytes, Relaxed);
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = sites.get_or_insert_with(HashMap::new).entry((kind, site)).or_default();
    e.0 += 1;
    e.1 += bytes;
}

/// The meter's line, after the frame-rate line.
pub(crate) fn line(frames: f64) {
    if !on() || frames <= 0.0 {
        return;
    }
    let totals: [(f64, f64); KINDS] = std::array::from_fn(|k| {
        (TOTALS[k][0].swap(0, Relaxed) as f64 / frames, TOTALS[k][1].swap(0, Relaxed) as f64 / frames)
    });
    let mut sites: Vec<((Kind, &'static str), (u64, u64))> =
        SITES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default().into_iter().collect();
    sites.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.0.1.cmp(b.0.1)));
    let kinds: Vec<String> = NAMES
        .iter()
        .zip(totals)
        .map(|(name, (n, bytes))| {
            if bytes > 0.0 {
                format!("{name} {n:.2} ({:.0} KB)", bytes / 1024.0)
            } else {
                format!("{name} {n:.2}")
            }
        })
        .collect();
    let top: Vec<String> = sites
        .iter()
        .take(8)
        .map(|((kind, site), (n, bytes))| {
            let n = *n as f64 / frames;
            if *bytes > 0 {
                format!("{site} {} {n:.2} ({:.0} KB)", NAMES[*kind as usize], *bytes as f64 / frames / 1024.0)
            } else {
                format!("{site} {} {n:.2}", NAMES[*kind as usize])
            }
        })
        .collect();
    tracing::info!(
        "made meter per frame: {}; top sites: {}",
        kinds.join(", "),
        if top.is_empty() { "none".to_string() } else { top.join(", ") },
    );
}
