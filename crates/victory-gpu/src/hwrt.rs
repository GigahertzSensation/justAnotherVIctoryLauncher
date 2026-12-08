//! Hardware ray-tracing support (DXR 1.1: native BLAS/TLAS builds via
//! `ID3D12Device5` / `ID3D12GraphicsCommandList4` and SM 6.6 `RayQuery`
//! execution on the host GPU's RT cores).
//!
//! Gated behind `VICTORY_HW_RT=1`. When enabled and the host GPU supports
//! `D3D12_RAYTRACING_TIER_1_1`, VIctory intercepts `XboxBvhBuilder.dll` via
//! HLE, builds native host BLASes and TLASes keyed by console GPU VA, remaps
//! TLAS `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` addresses on
//! the GPU with a tiny compute shader, and hands host TLAS GPU VAs to lifted
//! `RayQuery` trace shaders.
//!
//! Ported from Leslie-d-a/VIctory-NVIDIA-HWRT 61e389e0 + 5f55bca8 (hwrt branch
//! 7fdb87fa); original by dakisback2/VIctory-Nvidia-Linux ecc49d5b and 72f8316a
//! (GPL-3.0). Adapted to this tree: its descriptor views, residency books and
//! counters.
//!
//! What the card is given is made safe at each build (#3706, a device removal
//! after minutes with no command of the title's among those it stopped):
//! - indices are copied on the card and a triangle naming a vertex at or past
//!   `VertexCount` becomes `0,0,0` (`clamp_ib`), at every build and refit,
//!   whatever the CPU could read of the title's buffer, and a geometry that
//!   cannot be given keeps its place as an inactive one, so `GeometryIndex`
//!   stays the title's (idea from mrvdkpro/VIctory-NativeRT);
//! - positions that are not finite or farther than 1e10 become NaN, which DXR
//!   takes for an inactive triangle (`copy_vb`, and [`sane_position`] for the
//!   vertices decoded here) (idea from mrvdkpro/VIctory-NativeRT);
//! - every build has scratch and instance memory of its own, used again only
//!   once the list that used it has run its last time ([`LeasePool`]), and a
//!   TLAS keeps the BLASes it may name until it is built again or let go
//!   (idea from akimfomin/VIctory-NVIDIA-Lab issue #8 (TuxBox #455)).

// The `XboxBvhBuilder` entry points take the title's pointers as the DLL's do
// (`victory-hle`'s `xboxbvh` calls them from its exports), as `descriptor.rs`.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, s};

use crate::host::{HostList, host, retire, retire_resource};
use crate::object::{E_INVALIDARG, HRESULT, S_OK, This};

/// `VICTORY_HW_RT=1` (off by default; being measured): hardware ray tracing.
/// The title's `XboxBvhBuilder` calls (`victory-hle`'s `xboxbvh` module, in
/// place of the title's DLL) become DXR 1.1 structures built by the host, and
/// the translator lifts the console's traversal loops to `RayQuery`
/// (`victory_shader::emit::hw_rt`, the same variable). Not with
/// `VICTORY_BVH_BUILDER=1`: the DLL is replaced, so its builder never runs;
/// with both set hardware ray tracing is kept and `VICTORY_BVH_BUILDER` is
/// made `0` here, at load, before anything reads it.
pub fn requested() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HW_RT").is_some_and(|v| v == "1");
        if on && std::env::var_os("VICTORY_BVH_BUILDER").is_some_and(|v| v == "1") {
            tracing::warn!(
                "VICTORY_HW_RT=1 with VICTORY_BVH_BUILDER=1: hardware ray tracing kept, the title's structure builder off"
            );
            // SAFETY: read once at load (the HLE module list), before the
            // threads that read the builder's switch run.
            unsafe { std::env::set_var("VICTORY_BVH_BUILDER", "0") };
        }
        if on && std::env::var_os("VICTORY_BVH_MISS").is_some_and(|v| v != "1") {
            tracing::warn!(
                "VICTORY_BVH_MISS=0 overridden: with VICTORY_HW_RT=1 the console structures are never written, so loops left on the software walk miss every node"
            );
        }
        if on && !victory_shader::emit::hw_rt_lift() {
            tracing::warn!(
                "VICTORY_HW_RT_LIFT=0 (diagnostic): structures built as usual, no traversal loop lifted, every ray misses"
            );
        }
        on
    })
}

/// Whether per-frame dynamic BLAS `PERFORM_UPDATE` refits are enabled
/// (on by default when `VICTORY_HW_RT=1`; set `VICTORY_HW_RT_REFIT=0` to
/// force full BLAS rebuilds).
fn blas_refit_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_REFIT").is_none_or(|v| v != "0"))
}

/// `VICTORY_HW_RT_REFIT_EVERY=<n>` (n >= 2; off by default): an in-place refit
/// (`PERFORM_UPDATE` with the source its own destination, a structure that
/// can be refitted, no postbuild info asked) of a BLAS refitted fewer than n
/// frames ago is not given: the structure stays as it was (not masked), its
/// geometry up to n - 1 frames old. Each BLAS is refitted on its own frames of
/// every n (by its address, [`refit_due`]), so the refits of a frame drop to
/// about 1/n, with no frame taking all of them. The deck save gave about 38
/// refits a frame (188,606 over ~5,000 frames), each with its vertex copies
/// (127 vertex buffers sanitised a frame), and the card column went from 4 to
/// 16-33 ms with hardware RT. What it costs: moving characters' and objects'
/// shadows, reflections and bounce light trail them by up to n - 1 frames.
fn refit_every() -> u64 {
    static N: OnceLock<u64> = OnceLock::new();
    *N.get_or_init(|| {
        let n = std::env::var("VICTORY_HW_RT_REFIT_EVERY").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0);
        if n >= 2 {
            tracing::info!(n, "VICTORY_HW_RT_REFIT_EVERY: a BLAS is refitted on one frame of every n");
            n
        } else {
            0
        }
    })
}

/// Whether a BLAS at `key` last refitted (or built) at frame `last` is
/// refitted at `frame`, one of every `every` frames ([`refit_every`]): on the
/// frames its address picks, or once `every` frames have passed (a BLAS not
/// asked for on its own frames is never left behind longer). Never twice in a
/// frame.
fn refit_due(frame: u64, last: Option<u64>, key: u64, every: u64) -> bool {
    let Some(last) = last else { return true };
    if every < 2 {
        return true;
    }
    let age = frame.saturating_sub(last);
    age >= every || (age > 0 && (frame + u64::from(hash_u64(key))).is_multiple_of(every))
}

/// `VICTORY_HW_RT_WC_NO_BACK=1` (off by default): `VICTORY_WC_NO_BACK` is
/// used with hardware ray tracing too (it is ignored there otherwise), except
/// for the copies the structure builds read (vertices, indices, transforms,
/// instances, boxes: [`Shadow::rt_reads`](crate::shadow::Shadow::rt_reads)),
/// whose shader writes still come back. With RT the copy-back went from 6 to
/// 14 ms a frame in the deck save. Why those copies keep it: upstream
/// 9a427c14 saw the DXR lighting swap between two states each frame with
/// `WC_NO_BACK`; a page of a buffer both the title's CPU and shaders write
/// goes up whole from title memory and takes back what shaders wrote there,
/// and the instances and skinned vertices the builds read are such buffers
/// (shortcut: which buffers caused it upstream was not found; watch for
/// lighting that blinks).
pub(crate) fn wc_no_back_kept() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_WC_NO_BACK").is_some_and(|v| v == "1"))
}

/// `VICTORY_HW_RT_MASK=dynamic|static` (a diagnostic, off by default): the
/// instances of the BLASes of one kind are masked in every TLAS (rays pass
/// through them, as through a BLAS not built yet): `dynamic` those built to be
/// refitted (`ALLOW_UPDATE`: characters, vehicles, things that move),
/// `static` the others (rehydrated scenery). An artefact that goes away with
/// one of them comes from that kind's structures (a dark smear beside a
/// character with `dynamic`: its skinned BLAS, stale or misplaced).
fn mask_kind() -> Option<bool> {
    static KIND: OnceLock<Option<bool>> = OnceLock::new();
    *KIND.get_or_init(|| {
        let kind = match std::env::var("VICTORY_HW_RT_MASK").ok().as_deref().map(str::trim) {
            Some("dynamic") => Some(true),
            Some("static") => Some(false),
            _ => None,
        };
        if let Some(dynamic) = kind {
            tracing::warn!(
                "VICTORY_HW_RT_MASK (diagnostic): the {} BLASes' instances are masked in every TLAS",
                if dynamic { "dynamic" } else { "static" }
            );
        }
        kind
    })
}

// ---------------------------------------------------------------------------
// Trace cost (rt-trace): with the static world's instances masked
// (`VICTORY_HW_RT_MASK=static`) the card column went from 16-35 ms to 3.4 ms,
// so the cost is the lifted queries' traversal of the static structures.
// What the lifted queries ask (census of the RT cache's 16 programs the deck
// save runs): most have a candidate callback (the title's any-hit, inlined),
// many of them with the title's own RAY_FLAG_FORCE_NON_OPAQUE, so every
// triangle a ray crosses goes back to the shader (on the console's software
// walk that costs nothing extra; on the card's hardware walk it stops the
// walk at each one). None of those callbacks takes a hit unconditionally
// (they keep the closest front face, test materials), so no ray or geometry
// flag can make them opaque without changing the picture. What is left on the
// host: how the structures are built, and measuring which program costs.
// ---------------------------------------------------------------------------

/// `VICTORY_HW_RT_FAST_TRACE=1` (off by default): every TLAS, and every BLAS
/// that is not built to be refitted (the static world, rehydrated ones
/// already are), is built `PREFER_FAST_TRACE`, without `PREFER_FAST_BUILD`
/// or `MINIMIZE_MEMORY` (and a TLAS without `ALLOW_UPDATE`: ours are always
/// rebuilt whole, never updated). The same triangles and instances, so the
/// same hits: the picture is the same; builds take longer, rays fewer steps.
fn fast_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HW_RT_FAST_TRACE").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_HW_RT_FAST_TRACE: TLASes and static BLASes built PREFER_FAST_TRACE");
        }
        on
    })
}

/// `VICTORY_HW_RT_DUP_ANYHIT=1` (off by default): the title's
/// `NO_DUPLICATE_ANYHIT_INVOCATION` geometry flag is dropped, so the card's
/// builder may put a triangle in more than one leaf (splitting long ones), as
/// it does for opaque geometry. A ray may then see the same non-opaque
/// triangle twice: the lifted callbacks seen keep a minimum or commit the
/// closest hit (the same result twice over), but one that adds up what it
/// sees (transmittance) would count it twice: watch translucent shadows.
fn dup_anyhit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HW_RT_DUP_ANYHIT").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_HW_RT_DUP_ANYHIT: NO_DUPLICATE_ANYHIT_INVOCATION dropped from geometries");
        }
        on
    })
}

/// `VICTORY_HW_RT_FORCE_OPAQUE=static|all` (a diagnostic, off by default;
/// the picture changes): the geometries of static BLASes (`static`) or of
/// all (`all`) are built `OPAQUE`, so queries that leave opacity to the
/// geometry take their triangles without the callback (alpha-tested leaves
/// and fences become solid to them). Queries whose rays the title forces
/// non-opaque still call it for each (the ray's flag wins). How much of the
/// card's time the callbacks of the others cost. `Some(true)` for all.
fn force_opaque() -> Option<bool> {
    static KIND: OnceLock<Option<bool>> = OnceLock::new();
    *KIND.get_or_init(|| {
        let kind = match std::env::var("VICTORY_HW_RT_FORCE_OPAQUE").ok().as_deref().map(str::trim) {
            Some("static") => Some(false),
            Some("all") => Some(true),
            _ => None,
        };
        if let Some(all) = kind {
            tracing::warn!(
                "VICTORY_HW_RT_FORCE_OPAQUE (diagnostic): {} geometries built OPAQUE",
                if all { "all" } else { "static BLASes'" }
            );
        }
        kind
    })
}

/// `VICTORY_HW_RT_CENSUS=1` (diagnostic, off by default): the instance remap
/// counts the instances it gives each TLAS by instance flag and mask bit
/// ([`REMAP_HLSL`]); a 5 s line says what share has each.
fn census() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_CENSUS").is_some_and(|v| v == "1"))
}

// ---------------------------------------------------------------------------
// The slow state (rt-settle):
// about half the runs the deck view costs the card 10-20 ms more a frame from
// the first big area load on, until the title frees an area. Nothing counted
// differs; masking the static instances removes it and the water's
// reflections change with it. Best explanation: a static BLAS of that load is
// built from wrong bytes. Static geometry is decoded on the CPU from title
// memory (quant24 vertices with their header at vb - 0x20, meshlet indices)
// while the list is recorded, with no wait for the card's writes and copies
// there (`VICTORY_CARD_STEPS=2` copies on the card, the relay lands them
// later; a copy earlier in the same list has not run at all), and the BLAS is
// never looked at again. Three switches, host side only (the shader cache
// stays valid).
// ---------------------------------------------------------------------------

/// `VICTORY_HW_RT_STATIC_RECHECK=1` (off by default): the title memory each
/// static BLAS (a rehydrate, or a build not to be refitted) was decoded from
/// on the CPU is hashed at the decode ([`Piece`]); about 30, 120 and 600
/// frames after the build, and when a TLAS first names it, it is hashed
/// again ([`StaticBook`], at most [`RECHECK_PER_FRAME`] a frame). Bytes that
/// changed: its decoded indices are dropped from the cache and it is built
/// again from the title's request, as an evicted one is. The 5 s line
/// "hardware RT static recheck" counts them.
fn static_recheck() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HW_RT_STATIC_RECHECK").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_HW_RT_STATIC_RECHECK: static BLAS inputs hashed and checked again after their build");
        }
        on
    })
}

/// `VICTORY_HW_RT_DECODE_SETTLE=1` (off by default): a static BLAS build
/// ([`settles`]) that decodes title memory on the CPU waits (masked, as one
/// past the budget)
/// until every submission begun or queued when it was asked has landed in
/// title memory ([`Ticket`]), and, when a copy recorded before it in the same
/// list writes what it decodes, until the submissions of the frame after
/// have too. The host copies of what it decodes are marked as read by the
/// builds ([`crate::shadow::Shadow::rt_reads_first`]), so
/// `VICTORY_HW_RT_WC_NO_BACK` brings their shader writes back. A build whose
/// postbuild info the title reads is never held (decoded at once, counted).
fn decode_settle() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("VICTORY_HW_RT_DECODE_SETTLE").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_HW_RT_DECODE_SETTLE: BLAS decodes of title memory wait for its writes to land");
        }
        on
    })
}

/// `VICTORY_HW_RT_BOUNDS=1` (diagnostic, off by default): the box of the
/// positions decoded on the CPU for each static BLAS (the geometries'
/// transforms not applied); each 5 s the five largest and the count over a
/// kilometre ([`BoundsTop`]).
fn bounds_log() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_BOUNDS").is_some_and(|v| v == "1"))
}

const AS_ALLOW_UPDATE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0;
const AS_FAST_TRACE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0;
const AS_FAST_BUILD: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0;
const AS_MINIMIZE_MEMORY: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_MINIMIZE_MEMORY.0;
const AS_PERFORM_UPDATE: i32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
const GEOMETRY_OPAQUE: u32 = D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE.0 as u32;
const GEOMETRY_NO_DUPLICATE_ANYHIT: u32 = D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION.0 as u32;

/// A BLAS build's flags with [`fast_trace`] (`fast`): one built to be
/// refitted (`dynamic`) keeps the title's.
fn blas_trace_flags(flags: i32, dynamic: bool, fast: bool) -> i32 {
    if !fast || dynamic {
        return flags;
    }
    (flags | AS_FAST_TRACE) & !(AS_FAST_BUILD | AS_MINIMIZE_MEMORY)
}

/// A TLAS build's flags with [`fast_trace`] (`fast`).
fn tlas_trace_flags(flags: i32, fast: bool) -> i32 {
    if !fast {
        return flags;
    }
    (flags | AS_FAST_TRACE) & !(AS_FAST_BUILD | AS_MINIMIZE_MEMORY | AS_ALLOW_UPDATE | AS_PERFORM_UPDATE)
}

/// A geometry's flags as a build is given them: the title's, without
/// `NO_DUPLICATE_ANYHIT_INVOCATION` with [`dup_anyhit`] (`dup`), `OPAQUE`
/// with [`force_opaque`] (`opaque`: `Some(true)` all, `Some(false)` those of
/// BLASes not `dynamic`).
fn geometry_flags(flags: u32, dynamic: bool, dup: bool, opaque: Option<bool>) -> u32 {
    let mut f = flags;
    if dup {
        f &= !GEOMETRY_NO_DUPLICATE_ANYHIT;
    }
    if opaque.is_some_and(|all| all || !dynamic) {
        f |= GEOMETRY_OPAQUE;
    }
    f
}

/// What the title asks of its builds, since the start (the 5 s line "trace
/// census"): full BLAS builds (refits not counted) 0 static, 1 of them
/// `PREFER_FAST_TRACE`, 2 `PREFER_FAST_BUILD`, 3 `MINIMIZE_MEMORY`; 4 dynamic,
/// 5 fast trace, 6 fast build; their triangle geometries: 7 static, 8 of them
/// `OPAQUE`, 9 `NO_DUPLICATE_ANYHIT`, 10 dynamic, 11 opaque, 12 no duplicate;
/// 13 box (procedural) geometries; triangles 14 static, 15 dynamic; TLAS
/// builds 16, 17 fast trace, 18 fast build, 19 `ALLOW_UPDATE`; 20 instances
/// in them, 21 the most in one; 22 geometries (builds and refits) whose
/// vertex count was widened to their largest index (a shared vertex pool).
/// Rehydrated BLASes are not among the builds (we build them fast trace);
/// their geometries are, as static, with the title's flags.
static TRACE_CENSUS: [AtomicU64; 23] = [const { AtomicU64::new(0) }; 23];

fn note_blas_census(b: &OwnedBuild, flags: i32, dynamic: bool) {
    let c = |i: usize, n: u64| {
        if n != 0 {
            TRACE_CENSUS[i].fetch_add(n, Ordering::Relaxed);
        }
    };
    // A rehydrated BLAS's build flags are ours (fast trace), not the title's.
    if !b.is_rehydrate {
        let at = if dynamic { 4 } else { 0 };
        c(at, 1);
        c(at + 1, u64::from(flags & AS_FAST_TRACE != 0));
        c(at + 2, u64::from(flags & AS_FAST_BUILD != 0));
        if !dynamic {
            c(3, u64::from(flags & AS_MINIMIZE_MEMORY != 0));
        }
    }
    let g = if dynamic { 10 } else { 7 };
    for geometry in &b.geometries {
        match *geometry {
            OwnedGeometry::Triangles { flags, index_count, vertex_count, index_format, .. } => {
                c(g, 1);
                c(g + 1, u64::from(flags & GEOMETRY_OPAQUE != 0));
                c(g + 2, u64::from(flags & GEOMETRY_NO_DUPLICATE_ANYHIT != 0));
                let count = if index_format != 0 { index_count } else { vertex_count };
                c(if dynamic { 15 } else { 14 }, u64::from(count / 3));
            }
            OwnedGeometry::Aabbs { .. } => c(13, 1),
        }
    }
}

fn note_tlas_census(flags: i32, instances: u32) {
    TRACE_CENSUS[16].fetch_add(1, Ordering::Relaxed);
    for (i, bit) in [(17, AS_FAST_TRACE), (18, AS_FAST_BUILD), (19, AS_ALLOW_UPDATE)] {
        if flags & bit != 0 {
            TRACE_CENSUS[i].fetch_add(1, Ordering::Relaxed);
        }
    }
    TRACE_CENSUS[20].fetch_add(u64::from(instances), Ordering::Relaxed);
    TRACE_CENSUS[21].fetch_max(u64::from(instances), Ordering::Relaxed);
}

/// The "trace census" line: what the builds were asked, and (with
/// [`census`]) what the instances of the TLASes carry, from the remap's
/// counts copied back (`words`: the stats buffer's first 96 bytes).
fn trace_census_line(words: Option<&[u32]>) {
    let t = |i: usize| TRACE_CENSUS[i].load(Ordering::Relaxed);
    let share = |n: u64, of: u64| if of == 0 { 0.0 } else { 100.0 * n as f64 / of as f64 };
    tracing::info!(
        "hardware RT trace census: the title's full BLAS builds static {} (fast trace {:.0}%, fast build {:.0}%, \
         min memory {:.0}%; rehydrated ones not counted: ours, fast trace), dynamic {} (fast trace {:.0}%, fast \
         build {:.0}%); triangle geometries (rehydrated in) static {} (OPAQUE {:.0}%, NO_DUPLICATE_ANYHIT {:.0}%, {} triangles), dynamic {} (OPAQUE \
         {:.0}%, NO_DUPLICATE_ANYHIT {:.0}%, {} triangles), box geometries {}; TLAS builds {} (fast trace \
         {:.0}%, fast build {:.0}%, ALLOW_UPDATE {:.0}%), instances {:.0} a build, at most {}; vertex counts \
         widened to the indices {}; switches: FAST_TRACE={} DUP_ANYHIT={} FORCE_OPAQUE={}",
        t(0),
        share(t(1), t(0)),
        share(t(2), t(0)),
        share(t(3), t(0)),
        t(4),
        share(t(5), t(4)),
        share(t(6), t(4)),
        t(7),
        share(t(8), t(7)),
        share(t(9), t(7)),
        t(14),
        t(10),
        share(t(11), t(10)),
        share(t(12), t(10)),
        t(15),
        t(13),
        t(16),
        share(t(17), t(16)),
        share(t(18), t(16)),
        share(t(19), t(16)),
        if t(16) == 0 { 0.0 } else { t(20) as f64 / t(16) as f64 },
        t(21),
        t(22),
        u8::from(fast_trace()),
        u8::from(dup_anyhit()),
        match force_opaque() {
            None => "0",
            Some(false) => "static",
            Some(true) => "all",
        },
    );
    if let Some(w) = words.filter(|w| w.len() >= 21) {
        let total = u64::from(w[8]);
        let p = |k: usize| share(u64::from(w[8 + k]), total);
        tracing::info!(
            "hardware RT instance census (VICTORY_HW_RT_CENSUS): {total} instances given since the start; flags \
             TRIANGLE_CULL_DISABLE {:.0}%, FRONT_COUNTERCLOCKWISE {:.0}%, FORCE_OPAQUE {:.0}%, FORCE_NON_OPAQUE \
             {:.0}%; mask bits 0x01 {:.0}%, 0x02 {:.0}%, 0x04 {:.0}%, 0x08 {:.0}%, 0x10 {:.0}%, 0x20 {:.0}%, 0x40 \
             {:.0}%, 0x80 {:.0}%",
            p(1),
            p(2),
            p(3),
            p(4),
            p(5),
            p(6),
            p(7),
            p(8),
            p(9),
            p(10),
            p(11),
            p(12),
        );
    }
}

// ---------------------------------------------------------------------------
// `VICTORY_HW_RT_TIME=1`: the card's time per lifted program
// ---------------------------------------------------------------------------

/// Timed dispatches (pairs of timestamps) kept before the oldest is used
/// again: some 6 lifted dispatches a frame, read every 5 s.
const TIMED: usize = 8192;

/// Key of the structure builds' time (all of a `HwRtOp::Build`).
const TIMED_BUILDS: u64 = 1;

struct Timer {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    /// The mapping of `back`: a start and an end tick per slot.
    data: usize,
    next: std::sync::atomic::AtomicUsize,
    /// The program (its short hash) each slot timed.
    keys: Vec<AtomicU64>,
    ticks_per_ms: f64,
}

// SAFETY: free-threaded objects, and a mapping read and cleared by one thread
// (the report line) behind `TIMER_READ`.
unsafe impl Send for Timer {}
// SAFETY: as above.
unsafe impl Sync for Timer {}

/// `VICTORY_HW_RT_TIME=1` (diagnostic, off by default): timestamps around each
/// dispatch of a program with lifted ray queries, and around the structure
/// builds, on the lists themselves; the 5 s line "card time per ray program"
/// says how many ms a frame each took. Dispatches without a barrier between
/// them may overlap on the card: a program's time can include some of its
/// neighbours'.
fn timer() -> Option<&'static Timer> {
    static TIMER: OnceLock<Option<Timer>> = OnceLock::new();
    TIMER
        .get_or_init(|| {
            if !std::env::var_os("VICTORY_HW_RT_TIME").is_some_and(|v| v == "1") {
                return None;
            }
            let host = host()?;
            let made = (|| -> windows::core::Result<Timer> {
                // SAFETY: plain object creation and a persistent map of a
                // readback buffer.
                unsafe {
                    let mut heap: Option<ID3D12QueryHeap> = None;
                    crate::made::note(crate::made::Kind::QueryHeap, "hwrt:timer", 0);
                    host.device.CreateQueryHeap(
                        &D3D12_QUERY_HEAP_DESC {
                            Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                            Count: 2 * TIMED as u32,
                            NodeMask: 0,
                        },
                        &mut heap,
                    )?;
                    let heap = heap.ok_or_else(windows::core::Error::empty)?;
                    let back = host.read_back_buffer(16 * TIMED as u64).ok_or_else(windows::core::Error::empty)?;
                    let mut data = std::ptr::null_mut();
                    back.Map(0, None, Some(&mut data))?;
                    std::ptr::write_bytes(data.cast::<u8>(), 0, 16 * TIMED);
                    Ok(Timer {
                        heap,
                        back,
                        data: data as usize,
                        next: std::sync::atomic::AtomicUsize::new(0),
                        keys: (0..TIMED).map(|_| AtomicU64::new(0)).collect(),
                        ticks_per_ms: host.queue().GetTimestampFrequency()? as f64 / 1000.0,
                    })
                }
            })();
            match made {
                Ok(t) => {
                    tracing::info!("VICTORY_HW_RT_TIME: the card's time per lifted ray program and for the structure builds");
                    Some(t)
                }
                Err(e) => {
                    tracing::warn!(error = %e, "VICTORY_HW_RT_TIME: no timestamps");
                    None
                }
            }
        })
        .as_ref()
}

/// A program's short hash (16 hex digits) as a key; never 0 or [`TIMED_BUILDS`].
fn timed_key(hash: &str) -> u64 {
    u64::from_str_radix(hash, 16).unwrap_or(2).max(2)
}

/// Before a dispatch of a program with lifted ray queries (`q`), with
/// [`timer`]: its first timestamp; the slot for [`time_end`].
pub(crate) fn time_begin(
    list: &ID3D12GraphicsCommandList,
    hash: &str,
    q: &victory_shader::emit::RayQueries,
) -> Option<usize> {
    if q.lifted() == 0 {
        return None;
    }
    time_begin_key(list, timed_key(hash))
}

fn time_begin_key(list: &ID3D12GraphicsCommandList, key: u64) -> Option<usize> {
    let t = timer()?;
    let slot = t.next.fetch_add(1, Ordering::Relaxed) % TIMED;
    t.keys[slot].store(key, Ordering::Relaxed);
    // SAFETY: an open list; the heap lives for the process.
    unsafe { list.EndQuery(&t.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot as u32) };
    Some(slot)
}

/// After the dispatch [`time_begin`] gave `slot` for.
pub(crate) fn time_end(list: &ID3D12GraphicsCommandList, slot: usize) {
    let Some(t) = timer() else { return };
    // SAFETY: an open list; the heap and the readback buffer live for the
    // process (a readback buffer stays in COPY_DEST).
    unsafe {
        list.EndQuery(&t.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot as u32 + 1);
        list.ResolveQueryData(&t.heap, D3D12_QUERY_TYPE_TIMESTAMP, 2 * slot as u32, 2, &t.back, 16 * slot as u64);
    }
}

/// Sums the slots the card has written since the last call (and clears
/// them) by key: (ticks, how many). Pairs with an end before their start
/// are left out.
fn timed_sums(data: &mut [u64], keys: &[u64]) -> HashMap<u64, (u64, u64)> {
    let mut sums: HashMap<u64, (u64, u64)> = HashMap::new();
    for (slot, &key) in keys.iter().enumerate() {
        let (start, end) = (data[2 * slot], data[2 * slot + 1]);
        if start == 0 || end == 0 {
            continue;
        }
        data[2 * slot] = 0;
        data[2 * slot + 1] = 0;
        if end < start || key == 0 {
            continue;
        }
        let e = sums.entry(key).or_default();
        e.0 += end - start;
        e.1 += 1;
    }
    sums
}

/// The "card time per ray program" line, over `frames` frames.
fn timer_line(frames: f64) {
    let Some(t) = timer() else { return };
    static TIMER_READ: Mutex<()> = Mutex::new(());
    let _one = TIMER_READ.lock().unwrap_or_else(|e| e.into_inner());
    let keys: Vec<u64> = t.keys.iter().map(|k| k.load(Ordering::Relaxed)).collect();
    // A copy of the mapping (volatile reads), cleared where read.
    let at = t.data as *mut u64;
    // SAFETY: inside the mapping of 2 * TIMED ticks; the card writes whole words.
    let mut data: Vec<u64> = (0..2 * TIMED).map(|i| unsafe { at.add(i).read_volatile() }).collect();
    let before = data.clone();
    let sums = timed_sums(&mut data, &keys);
    for (i, (&was, &now)) in before.iter().zip(&data).enumerate() {
        if was != now {
            // SAFETY: as above.
            unsafe { at.add(i).write_volatile(0) };
        }
    }
    let mut rows: Vec<(u64, (u64, u64))> = sums.into_iter().collect();
    rows.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    let frames = frames.max(1.0);
    let ms = |ticks: u64| ticks as f64 / t.ticks_per_ms / frames;
    let total: f64 = rows.iter().filter(|r| r.0 != TIMED_BUILDS).map(|r| ms(r.1.0)).sum();
    let text: Vec<String> = rows
        .iter()
        .map(|&(key, (ticks, n))| {
            let name = if key == TIMED_BUILDS { "structure builds".to_owned() } else { format!("{key:016x}") };
            format!("{name} {:.2} ms ({:.1} x)", ms(ticks), n as f64 / frames)
        })
        .collect();
    tracing::info!(
        "hardware RT card time per ray program a frame (VICTORY_HW_RT_TIME): lifted programs {total:.2} ms: {}",
        if text.is_empty() { "none timed".to_owned() } else { text.join(", ") }
    );
}

/// Queries the host D3D12 device's DXR raytracing tier.
pub(crate) fn raytracing_tier(device: &ID3D12Device) -> D3D12_RAYTRACING_TIER {
    let mut opts5 = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: plain CheckFeatureSupport query for OPTIONS5.
    let ok = unsafe {
        device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut opts5).cast(),
            size_of_val(&opts5) as u32,
        )
    }
    .is_ok();
    if ok {
        opts5.RaytracingTier
    } else {
        D3D12_RAYTRACING_TIER_NOT_SUPPORTED
    }
}

/// Whether the host GPU supports DXR 1.1 (`RayQuery` + `ID3D12Device5` +
/// `ID3D12GraphicsCommandList4`).
pub(crate) fn supported(device: &ID3D12Device) -> bool {
    raytracing_tier(device).0 >= D3D12_RAYTRACING_TIER_1_1.0
        && device.cast::<ID3D12Device5>().is_ok()
}

/// Whether hardware RT is both requested and active on the host GPU.
pub(crate) fn active() -> bool {
    requested() && manager().is_some()
}

// ---------------------------------------------------------------------------
// Xbox GDK / D3D12 DXR ABI structs (verified against XboxBvhBuilder.dll)
// ---------------------------------------------------------------------------

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildInputs {
    /// 0 = TOP_LEVEL, 1 = BOTTOM_LEVEL.
    pub kind: u32,
    pub flags: u32,
    pub num_descs: u32,
    /// 0 = ARRAY, 1 = ARRAY_OF_POINTERS.
    pub descs_layout: u32,
    /// `InstanceDescs` (GPU VA) for TLAS, or `pGeometryDescs` / `ppGeometryDescs` for BLAS.
    pub descs: u64,
}
const _: () = assert!(size_of::<XboxBuildInputs>() == 0x18);

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxGeometryDesc {
    /// 0 = TRIANGLES, 1 = PROCEDURAL_PRIMITIVE_AABBS.
    pub kind: u32,
    pub flags: u32,
    /// Triangles or AABBs payload (48 bytes).
    pub data: [u64; 6],
}
const _: () = assert!(size_of::<XboxGeometryDesc>() == 0x38);

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC` (48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBuildDesc {
    pub dest_va: u64,
    pub inputs: XboxBuildInputs,
    pub source_va: u64,
    pub scratch_va: u64,
}
const _: () = assert!(size_of::<XboxBuildDesc>() == 0x30);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC` (16 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxPostbuildDesc {
    pub dest_buffer: u64,
    pub info_type: u32,
    pub _pad: u32,
}
const _: () = assert!(size_of::<XboxPostbuildDesc>() == 0x10);

/// `D3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2` (80 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct XboxBatchedBuildDesc2 {
    pub desc: XboxBuildDesc,
    pub num_postbuild_info_descs: u32,
    pub _pad: u32,
    pub postbuild_info_descs: *const XboxPostbuildDesc,
    pub stream_desc: [u64; 2],
}
const _: () = assert!(size_of::<XboxBatchedBuildDesc2>() == 0x50);

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO` (24 bytes).
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct XboxPrebuildInfo {
    pub result_data_max_size: u64,
    pub scratch_data_size: u64,
    pub update_scratch_data_size: u64,
}
const _: () = assert!(size_of::<XboxPrebuildInfo>() == 0x18);

// ---------------------------------------------------------------------------
// Owned recording ops (safe across `VICTORY_THIN=1` worker threads)
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub(crate) enum OwnedGeometry {
    Triangles {
        flags: u32,
        transform3x4: u64,
        index_format: u32,
        vertex_format: u32,
        index_count: u32,
        vertex_count: u32,
        index_buffer: u64,
        vertex_buffer: u64,
        vertex_stride: u64,
    },
    Aabbs {
        flags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    },
}

#[derive(Clone)]
pub(crate) struct OwnedBuild {
    pub dest_va: u64,
    pub source_va: u64,
    pub is_tlas: bool,
    pub is_rehydrate: bool,
    pub flags: u32,
    pub num_descs: u32,
    pub instance_descs_va: u64,
    pub geometries: Vec<OwnedGeometry>,
    pub postbuild: Vec<(u64, u32)>,
}

pub(crate) enum HwRtOp {
    Build(Vec<OwnedBuild>),
    Copy { dest: u64, src: u64, mode: u32 },
}

/// Converts a slice of `XboxGeometryDesc` (array or array-of-pointers) into
/// owned geometry descriptions.
///
/// # Safety
/// `inputs` must point to valid geometry descriptors for `inputs.num_descs`.
unsafe fn read_geometries(inputs: &XboxBuildInputs) -> Vec<OwnedGeometry> {
    if inputs.kind != 1 || inputs.num_descs == 0 || inputs.descs == 0 {
        return Vec::new();
    }
    let n = inputs.num_descs as usize;
    let mut out = Vec::with_capacity(n);
    // A null pointer keeps its place (`GeometryIndex`): it becomes an
    // inactive geometry of the kind of the others, given at the end.
    let mut nulls = Vec::new();
    for i in 0..n {
        let g = if inputs.descs_layout == 1 {
            // SAFETY: ARRAY_OF_POINTERS layout.
            let ptr = unsafe { *(inputs.descs as *const *const XboxGeometryDesc).add(i) };
            if ptr.is_null() {
                nulls.push(out.len());
                out.push(OwnedGeometry::Triangles {
                    flags: 0,
                    transform3x4: 0,
                    index_format: 0,
                    vertex_format: 0,
                    index_count: 0,
                    vertex_count: 0,
                    index_buffer: 0,
                    vertex_buffer: 0,
                    vertex_stride: 0,
                });
                continue;
            }
            // SAFETY: non-null geometry descriptor pointer.
            unsafe { ptr.read_unaligned() }
        } else {
            // SAFETY: contiguous ARRAY layout.
            unsafe { (inputs.descs as *const XboxGeometryDesc).add(i).read_unaligned() }
        };
        if g.kind == 0 {
            let transform3x4 = g.data[0];
            let index_format = g.data[1] as u32;
            let vertex_format = (g.data[1] >> 32) as u32;
            let index_count = g.data[2] as u32;
            let vertex_count = (g.data[2] >> 32) as u32;
            let index_buffer = g.data[3];
            let vertex_buffer = g.data[4];
            let vertex_stride = g.data[5];
            out.push(OwnedGeometry::Triangles {
                flags: g.flags & 0x3,
                transform3x4,
                index_format,
                vertex_format,
                index_count,
                vertex_count,
                index_buffer,
                vertex_buffer,
                vertex_stride,
            });
        } else {
            out.push(OwnedGeometry::Aabbs {
                flags: g.flags & 0x3,
                count: g.data[0],
                start_address: g.data[1],
                stride: g.data[2],
            });
        }
    }
    if out.iter().any(|g| matches!(g, OwnedGeometry::Aabbs { .. })) {
        for i in nulls {
            out[i] = OwnedGeometry::Aabbs { flags: 0, count: 0, start_address: 0, stride: 0 };
        }
    }
    out
}

/// Masks console build flags to PC-valid `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS`.
fn pc_build_flags(flags: u32, want_compaction: bool) -> D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS {
    // PC bits: ALLOW_UPDATE(0x1) | ALLOW_COMPACTION(0x2) | PREFER_FAST_TRACE(0x4)
    //        | PREFER_FAST_BUILD(0x8) | MINIMIZE_MEMORY(0x10) | PERFORM_UPDATE(0x20)
    let mut f = flags & 0x3F;
    if want_compaction {
        f |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;
    }
    // D3D12 forbids both PREFER_FAST_TRACE and PREFER_FAST_BUILD together.
    if (f & 0x4) != 0 && (f & 0x8) != 0 {
        f &= !0x8;
    }
    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(f as i32)
}

/// The title builder's own geometry formats (worked out from
/// `XboxBvhBuilder.dll::LoadTriangles`):
/// - `IndexFormat == 53` (`DXGI_FORMAT_R16_TYPELESS`): meshlet-compressed index buffer.
/// - `VertexFormat == 16` (`DXGI_FORMAT_R32G32_FLOAT`): 24-24-16 quantized 3D
///   positions (8 bytes/vertex) with a 32-byte `(bias.xyz, swizzle, scale.xyz)`
///   header at `VertexBuffer.StartAddress - 0x20`.
const TITLE_MESHLET_IFMT: u32 = 53;
const TITLE_QUANT24_VFMT: u32 = 16;

fn pc_vertex_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        // D3D12 DXR forbids 4-component float32 and typeless vertex formats;
        // XYZ layout is identical to R32G32B32_FLOAT (and XY to R32G32_FLOAT)
        // with the original stride. the title's quant24 (16) is decoded to float3.
        1 | 2 | 5 | TITLE_QUANT24_VFMT => DXGI_FORMAT_R32G32B32_FLOAT,
        15 => DXGI_FORMAT_R32G32_FLOAT,
        f => DXGI_FORMAT(f as i32),
    }
}

/// Returns the required byte alignment for a DXR 1.1 supported `VertexFormat`,
/// or `None` if `fmt` is not a valid DXR triangle vertex format.
fn dxr_vertex_align(fmt: DXGI_FORMAT) -> Option<u64> {
    match fmt {
        DXGI_FORMAT_R32G32B32_FLOAT
        | DXGI_FORMAT_R32G32_FLOAT
        | DXGI_FORMAT_R10G10B10A2_UNORM => Some(4),
        DXGI_FORMAT_R16G16B16A16_FLOAT
        | DXGI_FORMAT_R16G16_FLOAT
        | DXGI_FORMAT_R16G16B16A16_SNORM
        | DXGI_FORMAT_R16G16_SNORM
        | DXGI_FORMAT_R16G16B16A16_UNORM
        | DXGI_FORMAT_R16G16_UNORM => Some(2),
        DXGI_FORMAT_R8G8B8A8_UNORM
        | DXGI_FORMAT_R8G8_UNORM
        | DXGI_FORMAT_R8G8B8A8_SNORM
        | DXGI_FORMAT_R8G8_SNORM => Some(1),
        _ => None,
    }
}

fn pc_index_format(console_fmt: u32) -> DXGI_FORMAT {
    match crate::resource::pc_format(console_fmt) {
        0 => DXGI_FORMAT_UNKNOWN,
        39 | 42 => DXGI_FORMAT_R32_UINT,
        TITLE_MESHLET_IFMT | 57 => DXGI_FORMAT_R16_UINT,
        other => DXGI_FORMAT(other as i32),
    }
}

fn format_bytes(fmt: DXGI_FORMAT) -> u64 {
    crate::resource::element(fmt.0 as u32).map_or(12, |(b, _)| b)
}

/// Returns how many contiguous committed, CPU-readable bytes exist starting at
/// `addr` (capped at `max_bytes`). Its caller is the one `VICTORY_MATERIALIZE_LOG` names.
#[track_caller]
fn readable_len(addr: u64, max_bytes: u64) -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct MemBasicInfo {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        _pad: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        ty: u32,
        _pad2: u32,
    }
    unsafe extern "system" {
        fn VirtualQuery(
            address: *const std::ffi::c_void,
            buffer: *mut MemBasicInfo,
            length: usize,
        ) -> usize;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_NOACCESS: u32 = 0x01;
    const PAGE_GUARD: u32 = 0x100;

    if addr == 0 || max_bytes == 0 {
        return 0;
    }
    // Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
    // placeholders to Windows until something touches them: make them
    // mappings of the host's before asking about the pages, as every touch
    // the fault handler does not see must (`watch::materialize`). Without
    // this nearly every the title's quant24 VB and meshlet IB read as not there
    // and the ray-tracing scene had 7 meshes instead of ~950 (nvrt-1).
    crate::watch::materialize(addr as usize, max_bytes as usize);
    let mut cur = addr;
    let end = addr.saturating_add(max_bytes);
    while cur < end {
        let mut mbi = MemBasicInfo::default();
        // SAFETY: plain VirtualQuery on a process VA.
        let got = unsafe { VirtualQuery(cur as *const std::ffi::c_void, &mut mbi, size_of::<MemBasicInfo>()) };
        if got == 0 || mbi.state != MEM_COMMIT {
            break;
        }
        if (mbi.protect & 0xFF) == PAGE_NOACCESS || (mbi.protect & PAGE_GUARD) != 0 {
            break;
        }
        let next = (mbi.base_address as u64).saturating_add(mbi.region_size as u64);
        if next <= cur {
            break;
        }
        cur = next.min(end);
    }
    cur.saturating_sub(addr)
}

#[track_caller]
fn title_readable(addr: u64, len: u64) -> bool {
    len > 0 && readable_len(addr, len) >= len
}

/// The decoders, the pieces' hashes, the index buffer scan and the transform
/// copy the title's bytes with [`crate::host::read_into`], which reads views
/// in the runtime's books alone from their pages, instead of making them
/// mappings of the host's to read through pointers (t1a2-X,: ~14k
/// views made real, 7-10 s; t1d-X: 307, 0.9 s, low5 13-14 -> 16.9).
/// `VICTORY_HW_RT_COPY_READ=0`: through pointers, as before.
static COPY_READ: std::sync::LazyLock<bool> =
    std::sync::LazyLock::new(|| std::env::var("VICTORY_HW_RT_COPY_READ").map_or(true, |v| v != "0"));

/// A copy of the `len` bytes of title memory at `addr`; `None` unless all
/// of them are there.
#[track_caller]
fn title_bytes(addr: u64, len: u64) -> Option<Vec<u8>> {
    if addr == 0 || len == 0 {
        return None;
    }
    let mut out = vec![0u8; usize::try_from(len).ok()?];
    if *COPY_READ {
        return crate::host::read_into(addr as *const u8, &mut out).then_some(out);
    }
    if !title_readable(addr, len) {
        return None;
    }
    // SAFETY: `title_readable` verified the whole range.
    unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), out.len()) };
    Some(out)
}

/// A copy of what is readable from `addr` on, `want` bytes at most.
#[track_caller]
fn title_prefix(addr: u64, want: u64) -> Vec<u8> {
    if *COPY_READ && let Some(all) = title_bytes(addr, want) {
        return all;
    }
    // (Past the end of what is there: asked page by page, as before.)
    let n = readable_len(addr, want) as usize;
    let mut out = vec![0u8; n];
    // SAFETY: `readable_len` verified `n` bytes.
    unsafe { std::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), n) };
    out
}

#[inline]
fn align_stage(stage: &mut Vec<u8>) -> u64 {
    let rem = stage.len() & 15;
    if rem != 0 {
        stage.resize(stage.len() + (16 - rem), 0);
    }
    stage.len() as u64
}

/// The furthest a meshlet index buffer's vertex indices start from its header
/// ([`decode_title_meshlet_ib`]).
const MESHLET_IB_MAX_BYTES: u64 = 32 << 20;

/// Decodes the title's meshlet-compressed index buffer (`IndexFormat == 53`,
/// `DXGI_FORMAT_R16_TYPELESS`) into standard `DXGI_FORMAT_R16_UINT` indices
/// appended into `stage`.
///
/// Format (verified against `XboxBvhBuilder.dll::LoadTriangles`):
/// - `[0..4]`: `num_meshlets = w0 & 0x1FFFF`
/// - `[4..8]`: `num_packed_tris = w1`
/// - `[12 .. 12 + num_meshlets*16]`: 16-byte meshlet headers;
///   `base_vi = ((m0 << 2) & 0x10000) | (m1 & 0xFFFF)`
/// - `[packed_tris_off .. packed_tris_off + num_packed_tris*4]`: 4-byte packed
///   triangles `(i0_loc:7, i1_loc:7, i2_loc:7, meshlet_id:11)`
/// - `[vertex_indices_off ..]`: `u16` vertex indices referenced by `base_vi + i_loc`
///
/// The offset in `stage`, the index count, and the bytes of title memory
/// from `ib_va & !3` the decode depends on (header, meshlets, packed
/// triangles and the vertex indices up to the last one named).
fn decode_title_meshlet_ib(
    ib_va: u64,
    icount: u32,
    vertex_count: u32,
    flip_winding: bool,
    stage: &mut Vec<u8>,
) -> Option<(u64, u32, u64)> {
    let ib = ib_va & !3;
    let req_tris = icount / 3;
    if ib == 0 || req_tris == 0 || vertex_count == 0 {
        return None;
    }
    let header = title_bytes(ib, 12)?;
    let (w0, w1) = (
        u32::from_le_bytes([header[0], header[1], header[2], header[3]]),
        u32::from_le_bytes([header[4], header[5], header[6], header[7]]),
    );
    let num_meshlets = w0 & 0x1_FFFF;
    let num_packed_tris = w1;
    let tris = req_tris.min(num_packed_tris);
    if num_meshlets == 0 || tris == 0 {
        return None;
    }
    let packed_tris_off = 12u64.checked_add(u64::from(num_meshlets) * 16)?;
    let vertex_indices_off = packed_tris_off.checked_add(u64::from(num_packed_tris) * 4)?;
    // A header whose triangles reach past this is not one (8M triangles): asking whether all of
    // it was readable turned those away before, at the price of asking about gigabytes.
    if vertex_indices_off > MESHLET_IB_MAX_BYTES {
        return None;
    }
    // Only the packed triangles read below are asked about (and made mappings of the host's):
    // asking up to the vertex indices took the whole `num_packed_tris`, 120 MB a call on average
    // and terabytes for a header that is not one (mlog2-rt-S,: 2.4 TB in 20k calls,
    // 1.8 s of 3.5 s making views real).
    let head = title_bytes(ib, packed_tris_off.checked_add(u64::from(tris) * 4)?)?;
    let word = |at: usize| u32::from_le_bytes([head[at], head[at + 1], head[at + 2], head[at + 3]]);
    let base_of = |m: usize| ((word(12 + m * 16) << 2) & 0x1_0000) | (word(12 + m * 16 + 4) & 0xFFFF);
    let vi_addr = ib.checked_add(vertex_indices_off)?;
    // A triangle reaches at most its meshlet's `base_vi` (17 bits) + a 7-bit local index: no
    // further than the highest meshlet's is asked about (it was 256 KiB at every call).
    let highest_base = (0..num_meshlets as usize).map(base_of).max().unwrap_or(0);
    let vis = title_prefix(vi_addr, (u64::from(highest_base) + 0x7F + 1) * 2);
    let max_vi_u16s = vis.len() as u64 / 2;
    if max_vi_u16s == 0 {
        return None;
    }
    let vi = |i: u32| u16::from_le_bytes([vis[i as usize * 2], vis[i as usize * 2 + 1]]);

    let stage_off = align_stage(stage);
    stage.reserve((tris as usize) * 6);
    let mut bad_tris = 0u32;
    // The vertex indices read: one past the last.
    let mut vi_end = 0u64;

    for t in 0..tris as usize {
        let packed = word(packed_tris_off as usize + t * 4);
        let i0_loc = packed & 0x7F;
        let i1_loc = (packed >> 7) & 0x7F;
        let i2_loc = (packed >> 14) & 0x7F;
        let meshlet_id = (packed >> 21) & 0x7FF;
        if meshlet_id >= num_meshlets {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        let base_vi = base_of(meshlet_id as usize);
        let max_loc = i0_loc.max(i1_loc).max(i2_loc);
        if u64::from(base_vi + max_loc) >= max_vi_u16s {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        vi_end = vi_end.max(u64::from(base_vi + max_loc) + 1);
        let (mut v0, v1, mut v2) = (vi(base_vi + i0_loc), vi(base_vi + i1_loc), vi(base_vi + i2_loc));
        if flip_winding {
            std::mem::swap(&mut v0, &mut v2);
        }
        let tri = [u32::from(v0), u32::from(v1), u32::from(v2)];
        if sane_triangle(tri, vertex_count) != tri {
            bad_tris += 1;
            stage.extend_from_slice(&[0u8; 6]);
            continue;
        }
        stage.extend_from_slice(&v0.to_le_bytes());
        stage.extend_from_slice(&v1.to_le_bytes());
        stage.extend_from_slice(&v2.to_le_bytes());
    }
    if bad_tris > 0 {
        static BAD_MESHLET: AtomicU64 = AtomicU64::new(0);
        if BAD_MESHLET.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                ib = format_args!("{ib_va:#x}"),
                tris,
                bad_tris,
                num_meshlets,
                vertex_count,
                "hwrt: meshlet IB had out-of-range triangles (degenerated)"
            );
        }
    }
    Some((stage_off, tris * 3, vertex_indices_off + vi_end * 2))
}

/// Decodes the title's 24-24-16 quantized 3D vertex buffer (`VertexFormat == 16`,
/// `DXGI_FORMAT_R32G32_FLOAT`, 8 bytes/vertex) into standard
/// `DXGI_FORMAT_R32G32B32_FLOAT` (`stride = 12`) appended into `stage`.
///
/// Quantization header lives at `vb_va - 0x20` (`XboxBvhBuilder.dll` binds
/// `vb_va - 0x80` and reads `+0x60` and `+0x70`):
/// - `vb - 0x20`: `bias: [f32; 3]`, `swizzle: u32` (`0`, `1`, `2`)
/// - `vb - 0x10`: `scale: [f32; 3]`
///
/// With `bounds` ([`bounds_log`]), the box of the positions decoded (those
/// made NaN left out) is joined to it.
fn decode_title_quant24_vb(
    vb_va: u64,
    vcount: u32,
    stride: u64,
    stage: &mut Vec<u8>,
    mut bounds: Option<&mut Option<Aabb>>,
) -> Option<(u64, [f32; 3], [f32; 3], u32, [f32; 3])> {
    let actual_stride = (stride & 0x7FFF).max(8);
    if vb_va < 0x20 || vcount == 0 {
        return None;
    }
    let vbytes = u64::from(vcount.saturating_sub(1))
        .checked_mul(actual_stride)?
        .checked_add(8)?;
    // The header and the vertices in one copy.
    let all = title_bytes(vb_va - 0x20, vbytes.checked_add(0x20)?)?;
    let word = |at: usize| u32::from_le_bytes([all[at], all[at + 1], all[at + 2], all[at + 3]]);
    let bias = [0, 4, 8].map(|at| f32::from_bits(word(at)));
    let swizzle = word(12);
    let scale = [16, 20, 24].map(|at| f32::from_bits(word(at)));
    if !bias.iter().all(|f| f.is_finite()) || !scale.iter().all(|f| f.is_finite()) {
        return None;
    }

    let stage_off = align_stage(stage);
    stage.reserve((vcount as usize) * 12);
    let mut first_pos = [0.0f32; 3];
    for i in 0..vcount as usize {
        let at = 0x20 + i * actual_stride as usize;
        let (w0, w1) = (word(at), word(at + 4));
        let q0 = w0 >> 8;
        let q1 = ((w1 & 0xFFFF) << 8) | (w0 & 0xFF);
        let q2 = w1 >> 16;
        let a = scale[0].mul_add(q0 as f32, bias[0]);
        let b = scale[1].mul_add(q1 as f32, bias[1]);
        let c = scale[2].mul_add(q2 as f32, bias[2]);
        let pos = sane_position(match swizzle {
            0 => [c, b, a],
            1 => [b, c, a],
            _ => [a, b, c],
        });
        if i == 0 {
            first_pos = pos;
        }
        if let Some(b) = bounds.as_deref_mut()
            && !pos[0].is_nan()
        {
            aabb_join(b, (pos, pos));
        }
        stage.extend_from_slice(&pos[0].to_le_bytes());
        stage.extend_from_slice(&pos[1].to_le_bytes());
        stage.extend_from_slice(&pos[2].to_le_bytes());
    }
    Some((stage_off, bias, scale, swizzle, first_pos))
}

// ---------------------------------------------------------------------------
// What a static BLAS was decoded from (`VICTORY_HW_RT_STATIC_RECHECK`,
// `VICTORY_HW_RT_DECODE_SETTLE`, `VICTORY_HW_RT_BOUNDS`)
// ---------------------------------------------------------------------------

/// A box: its least and greatest corners.
type Aabb = ([f32; 3], [f32; 3]);

/// `into` grown to hold `b`.
fn aabb_join(into: &mut Option<Aabb>, b: Aabb) {
    match into {
        Some((lo, hi)) => {
            for k in 0..3 {
                lo[k] = lo[k].min(b.0[k]);
                hi[k] = hi[k].max(b.1[k]);
            }
        }
        None => *into = Some(b),
    }
}

/// A box's longest side.
fn aabb_extent(a: &Aabb) -> f32 {
    (0..3).map(|k| a.1[k] - a.0[k]).fold(0.0, f32::max)
}

/// What a piece of title memory decoded on the CPU held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PieceKind {
    /// Quant24 vertices with their header (at `vb - 0x20`).
    Vertices,
    /// A meshlet index buffer.
    Indices,
    /// A transform read on the CPU (not 16-byte aligned on the card).
    Transform,
}

/// Title memory a build decoded on the CPU, and the hash of its bytes then.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Piece {
    at: u64,
    len: u64,
    kind: PieceKind,
    hash: u64,
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let h = blake3::hash(bytes);
    let mut first = [0u8; 8];
    first.copy_from_slice(&h.as_bytes()[..8]);
    u64::from_le_bytes(first)
}

/// The hash of `len` bytes of title memory at `at`; `None` where they
/// cannot all be read (freed, unmapped).
fn hash_title(at: u64, len: u64) -> Option<u64> {
    // (A copy, not views made real for it: what the decoders read without making real would be made so here.)
    if *COPY_READ {
        return title_bytes(at, len).map(|bytes| hash_bytes(&bytes));
    }
    if len == 0 || !title_readable(at, len) {
        return None;
    }
    // SAFETY: `title_readable` verified the whole range.
    let bytes = unsafe { std::slice::from_raw_parts(at as *const u8, len as usize) };
    Some(hash_bytes(bytes))
}

fn piece_of(at: u64, len: u64, kind: PieceKind) -> Option<Piece> {
    hash_title(at, len).map(|hash| Piece { at, len, kind, hash })
}

/// What a BLAS's preparation read of title memory on the CPU: the pieces
/// with their hashes (`track`: a static one, [`static_recheck`]), the box of
/// the positions decoded ([`bounds_log`]) and how many geometries' vertices
/// were decoded.
#[derive(Default)]
struct Seen {
    track: bool,
    pieces: Vec<Piece>,
    bounds: Option<Aabb>,
    decoded: u32,
}

/// Frames after its build at which a static BLAS's inputs are hashed again.
const RECHECK_AGES: [u64; 3] = [30, 120, 600];
/// Static BLASes checked a frame, at most, and the bytes hashed for them
/// (one is always checked, whatever its size).
const RECHECK_PER_FRAME: usize = 64;
const RECHECK_BYTES_PER_FRAME: u64 = 16 << 20;
/// Times one BLAS is built again for inputs that changed; past it, it is
/// no longer followed (memory the title rewrites all the time).
const RECHECK_REBUILDS: u8 = 3;

/// A static BLAS followed by [`static_recheck`].
#[derive(Debug)]
struct Tracked {
    pieces: Vec<Piece>,
    /// The frame of the build the pieces are of.
    built: u64,
    /// Of [`RECHECK_AGES`], how many were checked (or passed).
    ages: u8,
    /// A TLAS named it since the build and it was not checked for that.
    named: bool,
    named_checked: bool,
    rehydrate: bool,
}

impl Tracked {
    fn due(&self, frame: u64) -> bool {
        let age = frame.saturating_sub(self.built);
        RECHECK_AGES.get(usize::from(self.ages)).is_some_and(|&a| age >= a) || (self.named && !self.named_checked)
    }

    fn bytes(&self) -> u64 {
        self.pieces.iter().map(|p| p.len).sum()
    }
}

/// What a check of a static BLAS's inputs found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Verdict {
    Same,
    Changed(PieceKind),
    /// Some of it cannot be read now (the title let it go).
    Gone,
}

/// `pieces` hashed again with `hash`.
fn verdict(pieces: &[Piece], hash: impl Fn(u64, u64) -> Option<u64>) -> Verdict {
    for p in pieces {
        match hash(p.at, p.len) {
            None => return Verdict::Gone,
            Some(h) if h != p.hash => return Verdict::Changed(p.kind),
            Some(_) => {}
        }
    }
    Verdict::Same
}

/// What is done with a static BLAS after a check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Recheck {
    /// The same bytes: followed on.
    Keep,
    /// Changed: to be built again from the title's request.
    Rebuild,
    /// Changed, built again [`RECHECK_REBUILDS`] times already: let be.
    Limit,
    /// No longer readable: let be.
    Gone,
}

/// The static BLASes followed ([`static_recheck`]), by console address.
#[derive(Default)]
struct StaticBook {
    tracked: HashMap<u64, Tracked>,
    /// Times each was built again for changed inputs.
    rebuilds: HashMap<u64, u8>,
}

impl StaticBook {
    /// `key` was built at `frame` from `pieces` (none: not followed).
    fn track(&mut self, key: u64, pieces: Vec<Piece>, frame: u64, rehydrate: bool) {
        if pieces.is_empty() {
            self.tracked.remove(&key);
            return;
        }
        noted(key);
        self.tracked.insert(key, Tracked { pieces, built: frame, ages: 0, named: false, named_checked: false, rehydrate });
    }

    fn forget(&mut self, key: u64) {
        self.tracked.remove(&key);
    }

    /// The title freed the memory of those `gone` names.
    fn forget_where(&mut self, gone: impl Fn(u64) -> bool) {
        self.tracked.retain(|&k, _| !gone(k));
        self.rebuilds.retain(|&k, _| !gone(k));
    }

    /// `dest` is a copy of `src` (compaction): followed as `src` is, and
    /// built again from its own request.
    fn copied(&mut self, dest: u64, src: u64) {
        match self.tracked.get(&src) {
            Some(t) => {
                noted(dest);
                let t = Tracked { pieces: t.pieces.clone(), named: false, named_checked: false, ..*t };
                self.tracked.insert(dest, t);
            }
            None => {
                self.tracked.remove(&dest);
            }
        }
    }

    /// A TLAS's instances named `keys`.
    fn named(&mut self, keys: &[u64]) {
        for k in keys {
            if let Some(t) = self.tracked.get_mut(k)
                && !t.named_checked
            {
                t.named = true;
            }
        }
    }

    /// Those due at `frame`: at most `most`, and no more than `most_bytes`
    /// of pieces (one at least). Key, build frame, whether for a TLAS
    /// naming it, pieces.
    fn due(&self, frame: u64, most: usize, most_bytes: u64) -> Vec<(u64, u64, bool, Vec<Piece>)> {
        let mut out = Vec::new();
        let mut bytes = 0u64;
        for (&key, t) in &self.tracked {
            if out.len() >= most {
                break;
            }
            if !t.due(frame) {
                continue;
            }
            let b = t.bytes();
            if !out.is_empty() && bytes.saturating_add(b) > most_bytes {
                continue;
            }
            bytes = bytes.saturating_add(b);
            out.push((key, t.built, t.named && !t.named_checked, t.pieces.clone()));
        }
        out
    }

    /// `key`, built at `built`, was checked at `frame` and found `v`. `None`
    /// if it was built again meanwhile (the check was of older pieces).
    fn checked(&mut self, key: u64, built: u64, frame: u64, v: Verdict) -> Option<Recheck> {
        let t = self.tracked.get_mut(&key).filter(|t| t.built == built)?;
        Some(match v {
            Verdict::Same => {
                let age = frame.saturating_sub(t.built);
                t.ages = RECHECK_AGES.iter().filter(|&&a| age >= a).count() as u8;
                if t.named {
                    t.named_checked = true;
                }
                Recheck::Keep
            }
            Verdict::Changed(_) => {
                self.tracked.remove(&key);
                noted(key);
                let n = self.rebuilds.entry(key).or_insert(0);
                *n = n.saturating_add(1);
                if *n <= RECHECK_REBUILDS { Recheck::Rebuild } else { Recheck::Limit }
            }
            Verdict::Gone => {
                self.tracked.remove(&key);
                Recheck::Gone
            }
        })
    }
}

/// The decoded meshlet index buffers of `cache` read from the index pieces
/// of `pieces` (keyed by their address, `ib_va & !3`): dropped. How many.
fn drop_decoded<V>(cache: &mut HashMap<(u64, u32, u32, bool), V>, pieces: &[Piece]) -> usize {
    let before = cache.len();
    cache.retain(|k, _| !pieces.iter().any(|p| p.kind == PieceKind::Indices && p.at == k.0));
    before - cache.len()
}

/// The static BLASes `keys`, whose inputs changed, wait in `waiting` to be
/// built again from the title's last request for each (`lru`'s, as an
/// evicted one is; `job` says its kind), unless a newer request of the
/// title's waits there already. How many were queued, and how many had no
/// request to build from.
fn rebuild_into(
    waiting: &mut Backlog<OwnedBuild>,
    lru: &BlasLru,
    keys: &[u64],
    job: impl Fn(&OwnedBuild) -> BlasJob,
) -> (usize, usize) {
    let (mut queued, mut unknown) = (0, 0);
    for &key in keys {
        let Some(recipe) = lru.recipes.get(&key) else {
            unknown += 1;
            continue;
        };
        if waiting.contains(key) {
            continue;
        }
        let (j, bytes) = (job(recipe), input_bytes(recipe));
        waiting.push(key, recipe.clone(), j, bytes);
        queued += 1;
    }
    (queued, unknown)
}

/// [`static_recheck`], since the start: 0 checks, 1 inputs changed after
/// the build, 2 built again (queued), 3 changed with no request to build
/// from, 4 changed past [`RECHECK_REBUILDS`], 5 no longer readable, 6 bytes
/// hashed at checks, 7 checks for a TLAS naming it first; changed: 8
/// vertices, 9 indices, 10 transforms.
static RECHECK: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];

/// Frames a build waits for its inputs to land, at most
/// ([`decode_settle`]); then it is decoded as it is (counted).
const SETTLE_MOST_FRAMES: u64 = 60;

/// When a BLAS build that decodes title memory on the CPU may decode it
/// ([`decode_settle`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ticket {
    /// The submissions (begun and queued) that must have landed first:
    /// `None` until taken.
    landed: Option<u64>,
    /// The frame from which it is taken: a copy recorded before the build
    /// in its own list writes what it decodes, and that list is submitted
    /// after the ask; by the next frame it is among those begun.
    take_at: u64,
    /// The frame it was first asked.
    since: u64,
}

/// What a [`Ticket`] says now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Settle {
    Ready,
    Wait,
    /// Waited [`SETTLE_MOST_FRAMES`]: decoded as it is.
    GaveUp,
}

impl Ticket {
    /// Asked at `frame` with `now` submissions begun and queued; `same_list`:
    /// a copy before it in its own list writes what it decodes.
    fn new(frame: u64, now: u64, same_list: bool) -> Ticket {
        if same_list {
            Ticket { landed: None, take_at: frame + 1, since: frame }
        } else {
            Ticket { landed: Some(now), take_at: frame, since: frame }
        }
    }

    /// At `frame`, with `now` submissions begun and queued and `finished`
    /// landed (`crate::host::submissions`).
    fn ready(&mut self, frame: u64, now: u64, finished: u64) -> Settle {
        if self.landed.is_none() && frame >= self.take_at {
            self.landed = Some(now);
        }
        match self.landed {
            Some(t) if finished >= t => Settle::Ready,
            _ if frame.saturating_sub(self.since) >= SETTLE_MOST_FRAMES => Settle::GaveUp,
            _ => Settle::Wait,
        }
    }
}

/// Whether [`decode_settle`] may hold request `b`: a static one (a
/// rehydrate, or a build neither refittable nor a refit).
fn settles(b: &OwnedBuild) -> bool {
    const REFITTABLE: u32 = (AS_ALLOW_UPDATE | AS_PERFORM_UPDATE) as u32;
    !b.is_tlas && (b.is_rehydrate || b.flags & REFITTABLE == 0)
}

/// The title memory a request decodes on the CPU (quant24 vertices with
/// their header, meshlet index buffers), address and bytes. The end of a
/// meshlet index buffer's vertex indices is not known before the decode:
/// taken as two per vertex past its packed triangles.
fn cpu_ranges(b: &OwnedBuild) -> Vec<(u64, u64)> {
    let mut out = Vec::new();
    for g in &b.geometries {
        let OwnedGeometry::Triangles { index_format, vertex_format, index_count, vertex_count, index_buffer, vertex_buffer, vertex_stride, .. } =
            *g
        else {
            continue;
        };
        if vertex_format == TITLE_QUANT24_VFMT && vertex_buffer >= 0x20 && vertex_count > 0 {
            let stride = (vertex_stride & 0x7FFF).max(8);
            let bytes = u64::from(vertex_count - 1).saturating_mul(stride).saturating_add(8);
            out.push((vertex_buffer - 0x20, bytes.saturating_add(0x20)));
        }
        if index_format == TITLE_MESHLET_IFMT && index_buffer != 0 && index_count >= 3 {
            let ib = index_buffer & !3;
            let mut len = 12u64;
            // Read as the runtime reads (`host::read_into`): a view kept in its books alone stays
            // so. `title_readable` made one real per build asked about (mlog t1a2-X: 37k calls,
            // 5k views made real, 3 s, the most of any caller).
            let mut words = [0u8; 8];
            if crate::host::read_into(ib as *const u8, &mut words) {
                let w0 = u32::from_le_bytes([words[0], words[1], words[2], words[3]]);
                let w1 = u32::from_le_bytes([words[4], words[5], words[6], words[7]]);
                let header = 12 + u64::from(w0 & 0x1_FFFF) * 16 + u64::from(w1) * 4;
                // A header that is not one ([`MESHLET_IB_MAX_BYTES`]) is not decoded: its header alone.
                if header <= MESHLET_IB_MAX_BYTES {
                    len = header + u64::from(vertex_count) * 2;
                }
            }
            out.push((ib, len));
        }
    }
    out
}

/// What [`settle_plan`] is told of a request that decodes title memory on
/// the CPU: whether a copy before it in its own list writes what it decodes.
#[derive(Clone, Copy, Debug)]
struct Probe {
    same_list: bool,
}

/// A request of [`settle_plan`]'s: the build, its kind and its input bytes.
type Asked = (OwnedBuild, BlasJob, u64);

/// [`decode_settle`]: of `go` (with `fresh`: a request of the title's just
/// now, not one that waited), those to give now and those held until what
/// was asked before them has landed in title memory ([`Ticket`]), with `now`
/// submissions begun and queued and `finished` landed. `probe` looks at what
/// a request decodes (`None`: nothing on the CPU) for those not held
/// already; it is called with no lock of ours held, `tickets` only taken
/// around the tickets themselves.
fn settle_plan(
    go: Vec<Asked>,
    fresh: &[bool],
    frame: u64,
    now: u64,
    finished: u64,
    tickets: &Mutex<HashMap<u64, Ticket>>,
    probe: impl Fn(&OwnedBuild) -> Option<Probe>,
) -> (Vec<Asked>, Vec<Asked>) {
    let lock = || tickets.lock().unwrap_or_else(|e| e.into_inner());
    // Static ones only: a refittable BLAS may be asked for in full every
    // frame (a refit it cannot have), and held each time it would lag its
    // skinning for good.
    let candidate = |g: &Asked| g.1 != BlasJob::Refit && settles(&g.0);
    let held_before: std::collections::HashSet<u64> = {
        let mut t = lock();
        if frame.is_multiple_of(600) {
            // Held builds that went another way (dropped for a copy): forgotten.
            t.retain(|_, t| frame.saturating_sub(t.since) < 600);
        }
        go.iter().filter(|g| candidate(g)).map(|g| g.0.dest_va).filter(|k| t.contains_key(k)).collect()
    };
    // Outside the lock: what each decodes. `None` in the outer option: not
    // looked at (held already, and not asked anew).
    let probes: Vec<Option<Option<Probe>>> = go
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let fresh = fresh.get(i).copied().unwrap_or(true);
            if !candidate(g) || (!fresh && held_before.contains(&g.0.dest_va)) {
                None
            } else {
                Some(probe(&g.0))
            }
        })
        .collect();
    let mut kept = Vec::with_capacity(go.len());
    let mut held = Vec::new();
    let mut tickets = lock();
    for (i, (g, looked)) in go.into_iter().zip(probes).enumerate() {
        let key = g.0.dest_va;
        let fresh = fresh.get(i).copied().unwrap_or(true);
        if !candidate(&g) {
            kept.push(g);
            continue;
        }
        let known = tickets.get(&key).copied();
        let same = match looked {
            // Held already: its ticket (or, gone meanwhile, a new one).
            None => false,
            Some(None) => {
                tickets.remove(&key);
                kept.push(g);
                continue;
            }
            Some(Some(p)) => p.same_list,
        };
        if !g.0.postbuild.is_empty() {
            // The title reads what the build says: never held.
            SETTLE[3].fetch_add(1, Ordering::Relaxed);
            tickets.remove(&key);
            kept.push(g);
            continue;
        }
        let mut ticket = match known {
            Some(t) if !fresh => t,
            _ => {
                if same {
                    SETTLE[6].fetch_add(1, Ordering::Relaxed);
                }
                let mut t = Ticket::new(frame, now, same);
                // A newer request for one held: its own landing, the first
                // one's clock.
                if let Some(k) = known {
                    t.since = k.since;
                }
                t
            }
        };
        match ticket.ready(frame, now, finished) {
            Settle::Ready => {
                tickets.remove(&key);
                if known.is_some() {
                    SETTLE[1].fetch_add(1, Ordering::Relaxed);
                    SETTLE[9].fetch_max(frame.saturating_sub(ticket.since), Ordering::Relaxed);
                } else {
                    SETTLE[2].fetch_add(1, Ordering::Relaxed);
                }
                kept.push(g);
            }
            Settle::GaveUp => {
                tickets.remove(&key);
                SETTLE[5].fetch_add(1, Ordering::Relaxed);
                SETTLE[9].fetch_max(frame.saturating_sub(ticket.since), Ordering::Relaxed);
                kept.push(g);
            }
            Settle::Wait => {
                noted(key);
                tickets.insert(key, ticket);
                SETTLE[0].fetch_add(1, Ordering::Relaxed);
                held.push(g);
            }
        }
    }
    (kept, held)
}

/// [`decode_settle`], since the start: 0 times a build was held for its
/// inputs to land, 1 held builds given once landed, 2 builds given at once
/// (landed already), 3 not held: postbuild info asked, 4 given for a copy
/// before landing, 5 given after waiting [`SETTLE_MOST_FRAMES`], 6 copies
/// before the build in its own list, 7 host copies marked read by the
/// builds, 8 of them after shader writes were declared; 9 the most frames a
/// build waited (since the last line).
static SETTLE: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// Of [`bounds_log`]'s line: the five largest boxes.
const BOUNDS_TOP: usize = 5;

/// A static BLAS's box of decoded positions.
#[derive(Clone, Copy, Debug)]
struct BoundsEntry {
    key: u64,
    rehydrate: bool,
    /// Geometries whose positions were decoded, of all.
    decoded: u32,
    geometries: u32,
    aabb: Aabb,
}

/// The static BLASes' boxes since the last line ([`bounds_log`]).
#[derive(Debug)]
struct BoundsTop {
    seen: u64,
    over_km: u64,
    /// Largest first, one per BLAS (its latest).
    top: Vec<BoundsEntry>,
}

impl BoundsTop {
    const fn new() -> Self {
        BoundsTop { seen: 0, over_km: 0, top: Vec::new() }
    }

    fn note(&mut self, e: BoundsEntry) {
        let extent = aabb_extent(&e.aabb);
        self.seen += 1;
        if extent > 1000.0 {
            self.over_km += 1;
        }
        self.top.retain(|t| t.key != e.key);
        let at = self.top.partition_point(|t| aabb_extent(&t.aabb) >= extent);
        if at < BOUNDS_TOP {
            self.top.insert(at, e);
            self.top.truncate(BOUNDS_TOP);
        }
    }

    fn take(&mut self) -> BoundsTop {
        std::mem::replace(self, BoundsTop::new())
    }
}

static BOUNDS: Mutex<BoundsTop> = Mutex::new(BoundsTop::new());

// ---------------------------------------------------------------------------
// What the builds are given: indices in range, sane positions, a place for
// every geometry (#3706)
// ---------------------------------------------------------------------------

/// The bits of 1e10 as an `f32`: a position component whose magnitude's bits
/// are above these is farther than 1e10, infinite or NaN (`copy_vb` compares
/// the same bits).
const FAR_BITS: u32 = 0x5015_02F9;
/// A quiet NaN: a vertex DXR is given with it makes its triangle inactive.
const NAN_BITS: u32 = 0x7FC0_0000;

/// A vertex position as the builds are given it: with a component not finite
/// or farther than 1e10, NaN (an inactive triangle, which a build must take;
/// infinities and huge values it need not). The rule of `copy_vb`, for the
/// vertices decoded on the CPU. (Idea from mrvdkpro/VIctory-NativeRT.)
fn sane_position(p: [f32; 3]) -> [f32; 3] {
    if p.iter().any(|c| c.to_bits() & 0x7FFF_FFFF > FAR_BITS) {
        [f32::from_bits(NAN_BITS); 3]
    } else {
        p
    }
}

/// A triangle's indices as the builds are given them: one naming a vertex at
/// or past `vertex_count` becomes `0,0,0` (degenerate: it keeps its place, so
/// `PrimitiveIndex` stays the title's). The rule of `clamp_ib`, for the
/// indices decoded on the CPU. (Idea from mrvdkpro/VIctory-NativeRT.)
fn sane_triangle(t: [u32; 3], vertex_count: u32) -> [u32; 3] {
    if t.iter().any(|&i| i >= vertex_count) { [0; 3] } else { t }
}

/// The copies made on the card before a BLAS build: `clamp_ib` (title
/// indices, 16 or 32 bits, to 32-bit ones in range) and `copy_vb` (float
/// positions to float3 with [`sane_position`]'s rule). Integer work on the
/// bits only, so no compiler folds a NaN test away. Sources are read through
/// a root view 16-byte aligned, `src_bias` bytes in.
const SANITIZE_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), UAV(u0)"

cbuffer Params : register(b0) {
    uint count;     // triangles (clamp_ib) or vertices (copy_vb)
    uint limit;     // vertex count (clamp_ib) or source stride in bytes (copy_vb)
    uint src_bias;
    uint mode;      // clamp_ib: 1 for 32-bit indices; copy_vb: components (2 or 3)
};
ByteAddressBuffer g_src : register(t0);
RWByteAddressBuffer g_dst : register(u0);

uint index_at(uint i) {
    if (mode == 1) {
        return g_src.Load(src_bias + i * 4);
    }
    uint at = src_bias + i * 2;
    uint w = g_src.Load(at & ~3u);
    return (at & 2u) != 0 ? (w >> 16) : (w & 0xFFFFu);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void clamp_ib(uint3 tid : SV_DispatchThreadID) {
    uint t = tid.x;
    if (t >= count) {
        return;
    }
    uint3 tri = uint3(index_at(t * 3), index_at(t * 3 + 1), index_at(t * 3 + 2));
    if (tri.x >= limit || tri.y >= limit || tri.z >= limit) {
        tri = uint3(0, 0, 0);
    }
    g_dst.Store3(t * 12, tri);
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void copy_vb(uint3 tid : SV_DispatchThreadID) {
    uint v = tid.x;
    if (v >= count) {
        return;
    }
    uint at = src_bias + v * limit;
    uint3 p = uint3(g_src.Load(at), g_src.Load(at + 4), mode >= 3 ? g_src.Load(at + 8) : 0u);
    uint3 m = p & 0x7FFFFFFFu;
    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
        p = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    g_dst.Store3(v * 12, p);
}
"#;

/// The most threads one of the sanitising copies is given (one dimension of
/// 64-thread groups).
const SANITIZE_MOST: u32 = 65_535 * 64;

/// The smallest piece of scratch or instance memory handed out.
const LEASE_MIN: u64 = 64 << 10;
/// The most bytes of pieces given back kept for the next builds; past it a
/// piece given back is let go.
const LEASE_SPARE: u64 = 256 << 20;

/// Pieces of card memory for the structure builds' scratch, instances and
/// sanitised copies, by size (powers of two from [`LEASE_MIN`]). A piece
/// taken is the taker's alone until it is given back, which happens when the
/// list that used it is reset after its last execution ([`HostList::hold`]):
/// two lists, or two executions in flight, never share one. Before, one
/// scratch buffer and one instance buffer served every list. (Idea from
/// akimfomin/VIctory-NVIDIA-Lab issue #8 (TuxBox #455).)
struct LeasePool<T> {
    free: Vec<(u64, T)>,
    free_bytes: u64,
}

impl<T> LeasePool<T> {
    const fn new() -> Self {
        Self { free: Vec::new(), free_bytes: 0 }
    }

    /// The size of the piece that holds `bytes`.
    fn bucket(bytes: u64) -> u64 {
        bytes.max(LEASE_MIN).next_power_of_two()
    }

    /// A free piece of size `bucket`, if one was given back.
    fn take(&mut self, bucket: u64) -> Option<T> {
        let i = self.free.iter().rposition(|(b, _)| *b == bucket)?;
        let (b, piece) = self.free.swap_remove(i);
        self.free_bytes -= b;
        Some(piece)
    }

    /// `piece` (of size `bucket`) given back; returned when the spare
    /// pieces are at their most, to be let go.
    fn give(&mut self, bucket: u64, piece: T) -> Option<T> {
        if self.free_bytes + bucket > LEASE_SPARE {
            return Some(piece);
        }
        self.free_bytes += bucket;
        self.free.push((bucket, piece));
        None
    }
}

/// A piece of [`LeasePool`] that a list holds until it is reset.
struct Lease {
    buffer: Option<ID3D12Resource>,
    bucket: u64,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Lease {}

impl Drop for Lease {
    fn drop(&mut self) {
        let Some(buffer) = self.buffer.take() else { return };
        let over = match manager() {
            Some(mgr) => mgr.leases.lock().unwrap_or_else(|e| e.into_inner()).give(self.bucket, buffer),
            None => Some(buffer),
        };
        if let Some(buffer) = over {
            retire_resource(buffer);
        }
    }
}

/// The BLAS buffers a TLAS may name (those of the remap table it was built
/// from): kept with it until it is built again or let go, then retired, so
/// that a BLAS built anew elsewhere or evicted is never freed under a TLAS
/// still used. (Idea from akimfomin/VIctory-NVIDIA-Lab issue #8 (TuxBox
/// #455).)
#[derive(Default)]
struct BlasRefs {
    #[allow(dead_code)]
    held: Vec<ID3D12Resource>,
    /// Their memory ([`BlasMemory`]): counted pinned while a TLAS or a
    /// table in flight holds it.
    #[allow(dead_code)]
    memory: Vec<Arc<BlasMemory>>,
    /// The console BLAS of each slot of the table (0: empty): what the
    /// card's marks of use ([`Feedback`]) name.
    slots: Vec<u64>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for BlasRefs {}
// SAFETY: as above.
unsafe impl Sync for BlasRefs {}

// ---------------------------------------------------------------------------
// BLAS memory budget, least recently used out (#3706)
// ---------------------------------------------------------------------------

// #3706: BLASes went only when the title freed their memory. RTX 4090: AS
// memory 370 MB at 3 min, 1,583 MB at 20 min (10.2k BLAS live); RTX 5070 Ti
// 16 GB: the card's memory grew 1.1-1.2 GB per 3 min, past the budget within
// 4 min, then a device loss. Past a budget, the BLASes no TLAS instance named
// for longest go; one named again is built again from the title's last
// request (through the per-frame budget, its instances masked meanwhile).
// Which BLASes the instances name is known only on the card: the remap marks
// the table slots it finds ([`REMAP_HLSL`], `g_used`), copied back and read
// once the list is reset after its last execution ([`Feedback`]). (Point of
// akimfomin on #3706: never free under a TLAS still in flight.)

/// The BLAS budget: this share (percent) of the card's local budget (DXGI)...
const BLAS_BUDGET_SHARE: u64 = 10;
/// ...at most...
const BLAS_BUDGET_MOST: u64 = 1536 << 20;
/// ...and at least (before the budget is known too).
const BLAS_BUDGET_LEAST: u64 = 256 << 20;
/// Past the budget, BLASes go until live is this share (percent) of it.
const BLAS_EVICT_DOWN_TO: u64 = 90;
/// A BLAS named by an instance (or asked for by the title) in the last this
/// many frames whose TLASes all came back stays.
const BLAS_KEEP_FRAMES: u64 = 120;
/// BLASes evicted per frame, at most.
const BLAS_EVICT_PER_FRAME: usize = 512;
/// A TLAS whose marks have not come back after this many frames (a list
/// never reset) no longer holds the judgement back.
const FEEDBACK_LOST_FRAMES: u64 = 600;
/// Frames between two looks at the card's budget.
const BUDGET_LOOK_FRAMES: u64 = 300;

/// The BLAS budget for a card's local budget of `local` bytes (0: unknown).
fn blas_budget(local: u64) -> u64 {
    (local / 100 * BLAS_BUDGET_SHARE).clamp(BLAS_BUDGET_LEAST, BLAS_BUDGET_MOST)
}

/// BLAS memory since the start: made, and let go after the last fence that
/// could see it (all, and of those evicted).
#[derive(Default)]
struct Ledger {
    alive: AtomicU64,
    freed: AtomicU64,
    freed_evicted: AtomicU64,
}

static LEDGER: Ledger = Ledger {
    alive: AtomicU64::new(0),
    freed: AtomicU64::new(0),
    freed_evicted: AtomicU64::new(0),
};

/// The bytes of one BLAS, from its making until no holder is left: the
/// lookup table ([`HostAs`], retired past the fences at its drop) and every
/// TLAS or table in flight that may name it ([`BlasRefs`], retired likewise).
/// Counted freed at its drop, never before.
struct BlasMemory {
    bytes: u64,
    evicted: std::sync::atomic::AtomicBool,
    ledger: &'static Ledger,
}

impl BlasMemory {
    fn new(bytes: u64, ledger: &'static Ledger) -> Self {
        ledger.alive.fetch_add(bytes, Ordering::Relaxed);
        BlasMemory { bytes, evicted: std::sync::atomic::AtomicBool::new(false), ledger }
    }
}

impl Drop for BlasMemory {
    fn drop(&mut self) {
        self.ledger.alive.fetch_sub(self.bytes, Ordering::Relaxed);
        self.ledger.freed.fetch_add(self.bytes, Ordering::Relaxed);
        if self.evicted.load(Ordering::Relaxed) {
            self.ledger.freed_evicted.fetch_add(self.bytes, Ordering::Relaxed);
        }
    }
}

/// A BLAS of the lookup table as the eviction sees it: its console keys
/// (copies share one structure) and bytes.
struct LiveBlas {
    keys: Vec<u64>,
    bytes: u64,
}

/// When each BLAS was last named or asked for, the title's last request for
/// each (what it is built again from), and those evicted.
struct BlasLru {
    keep: u64,
    last: HashMap<u64, u64>,
    recipes: HashMap<u64, OwnedBuild>,
    evicted: HashMap<u64, OwnedBuild>,
    /// TLAS builds whose marks have not come back: stamp, frame.
    in_flight: std::collections::BTreeMap<u32, u64>,
    stamp: u32,
    /// Evicted BLASes an instance named: to build again.
    wanted: Vec<u64>,
    /// Queued to be built again; counted when given.
    rebuilding: std::collections::HashSet<u64>,
}

impl BlasLru {
    fn new(keep: u64) -> Self {
        BlasLru {
            keep,
            last: HashMap::new(),
            recipes: HashMap::new(),
            evicted: HashMap::new(),
            in_flight: std::collections::BTreeMap::new(),
            stamp: 0,
            wanted: Vec::new(),
            rebuilding: std::collections::HashSet::new(),
        }
    }

    /// The title asked for `b` at `frame`: in use, and its request is what
    /// it is built again from (a full build: no update, no postbuild).
    fn asked(&mut self, b: &OwnedBuild, frame: u64) {
        let key = b.dest_va;
        noted(key);
        self.last.insert(key, frame);
        self.evicted.remove(&key);
        let mut recipe = b.clone();
        recipe.flags &= !(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32);
        recipe.source_va = 0;
        recipe.postbuild = Vec::new();
        self.recipes.insert(key, recipe);
    }

    /// `dest` is a copy of `src` at `frame`.
    fn copied(&mut self, dest: u64, src: u64, frame: u64) {
        noted(dest);
        let recipe = self.recipes.get(&src).or_else(|| self.evicted.get(&src)).cloned();
        self.evicted.remove(&dest);
        match recipe {
            Some(mut r) => {
                r.dest_va = dest;
                self.recipes.insert(dest, r);
            }
            None => {
                self.recipes.remove(&dest);
            }
        }
        self.last.insert(dest, frame);
    }

    /// Forgets the BLASes `gone` names (the title freed their memory).
    fn forget(&mut self, gone: impl Fn(u64) -> bool) {
        self.last.retain(|&k, _| !gone(k));
        self.recipes.retain(|&k, _| !gone(k));
        self.evicted.retain(|&k, _| !gone(k));
        self.rebuilding.retain(|&k| !gone(k));
        self.wanted.retain(|&k| !gone(k));
    }

    /// A TLAS built at `frame` whose marks will come back: its stamp
    /// (never 0, never one in flight).
    fn submit(&mut self, frame: u64) -> u32 {
        loop {
            self.stamp = self.stamp.wrapping_add(1);
            if self.stamp != 0 && !self.in_flight.contains_key(&self.stamp) {
                break;
            }
        }
        self.in_flight.insert(self.stamp, frame);
        self.stamp
    }

    /// The marks of TLAS `stamp` came back: the instances named `used`.
    fn complete(&mut self, stamp: u32, used: impl IntoIterator<Item = u64>) {
        let Some(frame) = self.in_flight.remove(&stamp) else { return };
        for key in used {
            if key == 0 {
                continue;
            }
            noted(key);
            let last = self.last.entry(key).or_insert(frame);
            *last = (*last).max(frame);
            if self.evicted.contains_key(&key) && !self.rebuilding.contains(&key) && !self.wanted.contains(&key) {
                self.wanted.push(key);
            }
        }
    }

    /// The newest frame up to which every TLAS's marks are known: nothing
    /// is judged on a frame whose TLASes are still in flight.
    fn horizon(&mut self, now: u64) -> u64 {
        self.in_flight.retain(|_, &mut f| f.saturating_add(FEEDBACK_LOST_FRAMES) > now);
        self.in_flight.values().copied().min().map_or(now, |f| f.min(now))
    }

    /// The BLASes of `live` to evict to free `excess` bytes, least recently
    /// used first: only those with a recipe, not `skip`ped, and named by no
    /// TLAS for [`Self::keep`] frames before the horizon.
    fn victims(&mut self, now: u64, live: &[LiveBlas], excess: u64, most: usize, skip: impl Fn(u64) -> bool) -> Vec<usize> {
        let horizon = self.horizon(now);
        let mut old: Vec<(u64, usize)> = live
            .iter()
            .enumerate()
            .filter(|(_, b)| !b.keys.is_empty())
            .filter(|(_, b)| b.keys.iter().all(|k| self.recipes.contains_key(k) && !skip(*k)))
            .filter_map(|(i, b)| {
                let last = b.keys.iter().map(|k| self.last.get(k).copied().unwrap_or(0)).max().unwrap_or(0);
                (last.saturating_add(self.keep) <= horizon).then_some((last, i))
            })
            .collect();
        old.sort_unstable();
        let mut out = Vec::new();
        let mut freed = 0u64;
        for (_, i) in old {
            if freed >= excess || out.len() >= most {
                break;
            }
            freed = freed.saturating_add(live[i].bytes);
            out.push(i);
        }
        out
    }

    /// `key` was evicted: kept to be built again when named.
    fn evict(&mut self, key: u64) {
        if let Some(recipe) = self.recipes.remove(&key) {
            noted(key);
            self.evicted.insert(key, recipe);
        }
    }

    /// The evicted BLASes named since, with what to build them from.
    fn take_wanted(&mut self) -> Vec<(u64, OwnedBuild)> {
        let wanted = std::mem::take(&mut self.wanted);
        let mut out = Vec::with_capacity(wanted.len());
        for key in wanted {
            if let Some(recipe) = self.evicted.remove(&key) {
                noted(key);
                self.rebuilding.insert(key);
                self.recipes.insert(key, recipe.clone());
                out.push((key, recipe));
            }
        }
        out
    }
}

/// The eviction, since the start: 0 BLASes evicted, 1 their bytes, 2 built
/// again after eviction, 3 named again after eviction, 4 the budget (bytes),
/// 5 TLAS marks read, 6 lost (a list dropped unread).
static LRU: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

/// The card's marks of the BLASes a TLAS's instances named
/// ([`REMAP_HLSL`]'s `g_used`, a `u32` per table slot equal to `stamp`
/// where found), copied into `readback`. Held by the list
/// ([`HostList::hold`]): read when it is reset after its last execution.
struct Feedback {
    stamp: u32,
    cap: u32,
    readback: Option<ID3D12Resource>,
    bucket: u64,
    /// The table the list was given at submission ([`BlasRefs::slots`]).
    table: Arc<Mutex<Option<Arc<BlasRefs>>>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Feedback {}

/// The slots of `marks` equal to `stamp`, as the keys `slots` names.
fn marked(marks: &[u32], stamp: u32, slots: &[u64]) -> Vec<u64> {
    marks
        .iter()
        .zip(slots)
        .filter(|&(&m, &k)| m == stamp && k != 0)
        .map(|(_, &k)| k)
        .collect()
}

impl Drop for Feedback {
    fn drop(&mut self) {
        let Some(mgr) = manager() else { return };
        let table = self.table.lock().unwrap_or_else(|e| e.into_inner()).take();
        let mut used = Vec::new();
        if let (Some(rb), Some(table)) = (&self.readback, &table) {
            let n = (self.cap as usize).min(table.slots.len());
            let mut ptr = std::ptr::null_mut();
            let range = D3D12_RANGE { Begin: 0, End: n * 4 };
            // SAFETY: a readback buffer of at least `cap` words, the list
            // that copied into it reset after its last execution.
            if unsafe { rb.Map(0, Some(&range), Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                // SAFETY: mapped above, `n` words.
                let marks = unsafe { std::slice::from_raw_parts(ptr.cast::<u32>(), n) };
                used = marked(marks, self.stamp, &table.slots);
                // SAFETY: mapped above; nothing written.
                unsafe { rb.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
                LRU[5].fetch_add(1, Ordering::Relaxed);
            }
        } else {
            LRU[6].fetch_add(1, Ordering::Relaxed);
        }
        if static_recheck() && !used.is_empty() {
            // `VICTORY_HW_RT_STATIC_RECHECK`: checked when first named.
            mgr.statics.lock().unwrap_or_else(|e| e.into_inner()).named(&used);
        }
        mgr.lru.lock().unwrap_or_else(|e| e.into_inner()).complete(self.stamp, used);
        drop(table);
        if let Some(rb) = self.readback.take()
            && let Some(over) = mgr.readbacks.lock().unwrap_or_else(|e| e.into_inner()).give(self.bucket, rb)
        {
            retire_resource(over);
        }
    }
}

/// The sanitised copies of one BLAS batch: pieces of [`LeasePool`] filled in
/// turn, 16-byte aligned.
#[derive(Default)]
struct Work {
    /// The piece being filled: its buffer, GPU address and size.
    piece: Option<(ID3D12Resource, u64, u64)>,
    used: u64,
    /// The pieces written since the last flush: made readable by the builds
    /// (`NON_PIXEL_SHADER_RESOURCE`) before them, unordered access again
    /// after.
    touched: Vec<ID3D12Resource>,
}

// ---------------------------------------------------------------------------
// Per-frame budget of BLAS work (#3706)
// ---------------------------------------------------------------------------

// #3706 (RTX 5070 Ti, 235 s): hitches of 0.46-3.7 s walking into newly
// streamed areas, with 14,763 builds and 2,319 rehydrates (11.3 s of CPU
// preparation); a 4070 Ti SUPER lost the device within 120 s. Thousands of
// builds in one submission can pass Windows' 2 s TDR. What a frame gives the
// card is bounded; the rest waits, in order of first request, for the next
// frames, and instances naming a structure that waits are masked (0) in the
// TLAS meanwhile.

/// Builds and rehydrates given per frame, at most. At least one is always
/// given, whatever its size, so nothing waits for ever.
const BUILDS_PER_FRAME: u32 = 256;
/// Bytes of their inputs (indices, vertices, boxes) per frame, at most.
const BUILD_BYTES_PER_FRAME: u64 = 64 << 20;
/// Refits per frame, at most: cheap each, but thousands still add up.
const REFITS_PER_FRAME: u32 = 2048;
/// One chunk of BLAS work (its own DRED marker): builds and input bytes.
const CHUNK_BUILDS: usize = 64;
const CHUNK_BYTES: u64 = 16 << 20;

/// What a BLAS request costs: builds and rehydrates share one budget.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlasJob {
    Build,
    Rehydrate,
    Refit,
}

#[derive(Clone, Copy, Debug)]
struct Caps {
    builds: u32,
    bytes: u64,
    refits: u32,
}

const CAPS: Caps = Caps { builds: BUILDS_PER_FRAME, bytes: BUILD_BYTES_PER_FRAME, refits: REFITS_PER_FRAME };

/// What the current frame has given so far.
#[derive(Debug)]
struct Budget {
    caps: Caps,
    frame: u64,
    builds: u32,
    bytes: u64,
    refits: u32,
    deferred: u32,
}

impl Budget {
    fn new(caps: Caps) -> Self {
        Budget { caps, frame: u64::MAX, builds: 0, bytes: 0, refits: 0, deferred: 0 }
    }

    /// At `frame`: a new one starts afresh. The builds and deferrals of the
    /// frame that ended.
    fn roll(&mut self, frame: u64) -> Option<(u32, u32)> {
        if frame == self.frame {
            return None;
        }
        let ended = (self.frame != u64::MAX).then_some((self.builds, self.deferred));
        *self = Budget { frame, ..Budget::new(self.caps) };
        ended
    }

    /// Whether `job` of `bytes` of inputs fits, counted if so.
    fn admit(&mut self, job: BlasJob, bytes: u64) -> bool {
        let fits = match job {
            BlasJob::Refit => self.refits < self.caps.refits,
            _ => {
                self.builds == 0
                    || (self.builds < self.caps.builds && self.bytes.saturating_add(bytes) <= self.caps.bytes)
            }
        };
        if fits {
            self.force(job, bytes);
        }
        fits
    }

    /// Counted whether it fits or not.
    fn force(&mut self, job: BlasJob, bytes: u64) {
        if job == BlasJob::Refit {
            self.refits += 1;
        } else {
            self.builds += 1;
            self.bytes = self.bytes.saturating_add(bytes);
        }
    }

    /// One admitted that is not given after all (it waits again): its part
    /// of the frame's budget back.
    fn give_back(&mut self, job: BlasJob, bytes: u64) {
        if job == BlasJob::Refit {
            self.refits = self.refits.saturating_sub(1);
        } else {
            self.builds = self.builds.saturating_sub(1);
            self.bytes = self.bytes.saturating_sub(bytes);
        }
    }
}

struct Waiting<T> {
    item: T,
    job: BlasJob,
    bytes: u64,
}

/// Requests waiting for a later frame, by destination, in order of first
/// request.
struct Backlog<T> {
    order: std::collections::VecDeque<u64>,
    items: HashMap<u64, Waiting<T>>,
}

impl<T> Backlog<T> {
    fn new() -> Self {
        Backlog { order: std::collections::VecDeque::new(), items: HashMap::new() }
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    fn contains(&self, key: u64) -> bool {
        self.items.contains_key(&key)
    }

    fn keys(&self) -> impl Iterator<Item = u64> + '_ {
        self.order.iter().copied()
    }

    /// `item` waits; a newer request for the same destination replaces what
    /// waits there, at its first place. Whether it is new.
    fn push(&mut self, key: u64, item: T, job: BlasJob, bytes: u64) -> bool {
        noted(key);
        if let Some(w) = self.items.get_mut(&key) {
            *w = Waiting { item, job, bytes };
            return false;
        }
        self.order.push_back(key);
        self.items.insert(key, Waiting { item, job, bytes });
        true
    }

    fn remove(&mut self, key: u64) -> Option<(T, BlasJob, u64)> {
        let w = self.items.remove(&key)?;
        self.order.retain(|&k| k != key);
        Some((w.item, w.job, w.bytes))
    }

    /// Those that `budget` admits, oldest first. Builds (with rehydrates) and
    /// refits each stop at their first refused: none passes one older.
    fn take(&mut self, budget: &mut Budget) -> Vec<(u64, T, BlasJob)> {
        let mut out = Vec::new();
        let (mut builds_stopped, mut refits_stopped) = (false, false);
        let mut kept = std::collections::VecDeque::with_capacity(self.order.len());
        while let Some(key) = self.order.pop_front() {
            if builds_stopped && refits_stopped {
                kept.push_back(key);
                continue;
            }
            let (job, bytes) = match self.items.get(&key) {
                Some(w) => (w.job, w.bytes),
                None => continue,
            };
            let stopped = if job == BlasJob::Refit { &mut refits_stopped } else { &mut builds_stopped };
            if !*stopped && budget.admit(job, bytes) {
                if let Some(w) = self.items.remove(&key) {
                    out.push((key, w.item, job));
                }
            } else {
                *stopped = true;
                kept.push_back(key);
            }
        }
        self.order = kept;
        out
    }

    /// Keeps those whose destination `keep` says; how many went.
    fn retain(&mut self, keep: impl Fn(u64) -> bool) -> usize {
        let before = self.items.len();
        self.items.retain(|&k, _| keep(k));
        let items = &self.items;
        self.order.retain(|k| items.contains_key(k));
        before - self.items.len()
    }
}

/// `items` (their input bytes, in order) cut into chunks of at most `most`
/// and `most_bytes` (one alone may pass `most_bytes`).
fn chunks(bytes: &[u64], most: usize, most_bytes: u64) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut start, mut sum) = (0usize, 0u64);
    for (i, &b) in bytes.iter().enumerate() {
        if i > start && (i - start >= most || sum.saturating_add(b) > most_bytes) {
            out.push(start..i);
            start = i;
            sum = 0;
        }
        sum = sum.saturating_add(b);
    }
    if start < bytes.len() {
        out.push(start..bytes.len());
    }
    out
}

/// Bytes a BLAS request reads: its indices, vertices and boxes.
fn input_bytes(b: &OwnedBuild) -> u64 {
    b.geometries
        .iter()
        .map(|g| match *g {
            OwnedGeometry::Triangles { index_format, index_count, vertex_format, vertex_count, vertex_stride, .. } => {
                let index = match pc_index_format(index_format) {
                    DXGI_FORMAT_R16_UINT => 2,
                    _ => 4,
                };
                let stride = if vertex_format == TITLE_QUANT24_VFMT { 12 } else { (vertex_stride & 0x7FFF).max(12) };
                u64::from(index_count)
                    .saturating_mul(index)
                    .saturating_add(u64::from(vertex_count).saturating_mul(stride))
            }
            OwnedGeometry::Aabbs { count, stride, .. } => count.saturating_mul(stride.max(24)),
        })
        .fold(0u64, u64::saturating_add)
}

/// The waiting requests and the frame's budget.
struct BlasQueue {
    budget: Budget,
    waiting: Backlog<OwnedBuild>,
}

/// The budget, since the start: 0 builds deferred, 1 rehydrates deferred,
/// 2 refits deferred, 3 frames that began with requests waiting, 4 chunks,
/// 5 given past the budget (with postbuild info, or a copy's source); since
/// the last line: 6 the most builds and rehydrates a frame gave, 7 the most
/// a frame deferred, 8 the most waiting at once; 9 instances masked for a
/// BLAS not built yet at the last line (the card's count).
static BUDGET: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// The remap table ([`REMAP_HLSL`]) of `cap` (a power of two) slots: `live`
/// (console BLAS, host BLAS) by linear probing, those in `waiting` with host
/// address 0 (the shader masks their instances: a brief miss, never a stale
/// structure). The places in `live` of the BLASes the table names.
fn table_entries(cap: u32, live: &[(u64, u64)], waiting: &std::collections::HashSet<u64>) -> (Vec<[u64; 2]>, Vec<usize>) {
    let mut entries = vec![[0u64, 0u64]; cap as usize];
    let mask = (cap - 1) as usize;
    let limit = (cap as usize * 3) / 4;
    let mut inserted = 0usize;
    let mut named = Vec::new();
    let mut put = |entries: &mut Vec<[u64; 2]>, key: u64, host: u64| -> bool {
        if inserted >= limit {
            return false;
        }
        let mut slot = (hash_u64(key) as usize) & mask;
        for _ in 0..64 {
            if entries[slot][0] == 0 {
                entries[slot] = [key, host];
                inserted += 1;
                return true;
            }
            slot = (slot + 1) & mask;
        }
        false
    };
    for (i, &(key, host)) in live.iter().enumerate() {
        if key == 0 {
            continue;
        }
        if waiting.contains(&key) {
            put(&mut entries, key, 0);
        } else if put(&mut entries, key, host) {
            named.push(i);
        }
    }
    if !waiting.is_empty() {
        let known: std::collections::HashSet<u64> = live.iter().map(|&(k, _)| k).collect();
        for &key in waiting {
            if key != 0 && !known.contains(&key) {
                put(&mut entries, key, 0);
            }
        }
    }
    (entries, named)
}

/// What [`REMAP_HLSL`] finds for console BLAS `key` in `entries`.
#[cfg(test)]
#[derive(PartialEq, Eq, Debug)]
enum Remap {
    Host(u64),
    NotReady,
    Missing,
}

#[cfg(test)]
fn remap_lookup(entries: &[[u64; 2]], key: u64) -> Remap {
    let mask = entries.len() - 1;
    let slot = (hash_u64(key) as usize) & mask;
    for step in 0..64 {
        let e = entries[(slot + step) & mask];
        if e[0] == 0 {
            break;
        }
        if e[0] == key {
            return if e[1] != 0 { Remap::Host(e[1]) } else { Remap::NotReady };
        }
    }
    Remap::Missing
}

// ---------------------------------------------------------------------------
// GPU instance-VA remap compute shader (`console_blas_va -> host_blas_va`)
// ---------------------------------------------------------------------------

/// Remaps `D3D12_RAYTRACING_INSTANCE_DESC::AccelerationStructure` (+0x38)
/// from console BLAS GPU VA to host DXR BLAS GPU VA via a power-of-2 linear
/// probing hash table. Missing/zero BLASes get `InstanceMask = 0` and VA = 0
/// so hardware traversal cleanly skips them without page faulting.
const REMAP_HLSL: &str = r#"
#define RS "RootConstants(num32BitConstants=5, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2)"

cbuffer Params : register(b0) {
    uint num_instances;
    uint table_mask;
    uint src_bias;
    // This build's mark (never 0) in `g_used`, a word per table slot.
    uint stamp;
    // `VICTORY_HW_RT_CENSUS=1`: the instances given, counted in `g_stats`
    // from byte 32 (total, each instance flag bit, each mask bit).
    uint census;
};
ByteAddressBuffer g_src : register(t0);
ByteAddressBuffer g_table : register(t1);
RWByteAddressBuffer g_dst : register(u0);
RWByteAddressBuffer g_stats : register(u1);
RWByteAddressBuffer g_used : register(u2);

uint hash_u64(uint lo, uint hi) {
    uint h = lo ^ (hi * 0x9e3779b9u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    h *= 0xc2b2ae35u;
    h ^= h >> 16;
    return h;
}

groupshared uint gs_matched;
groupshared uint gs_census[13];

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void remap(uint3 tid : SV_DispatchThreadID, uint gtid : SV_GroupIndex) {
    if (gtid == 0) {
        gs_matched = 0;
    }
    if (gtid < 13) {
        gs_census[gtid] = 0;
    }
    GroupMemoryBarrierWithGroupSync();

    uint idx = tid.x;
    if (idx < num_instances) {
        uint src_off = src_bias + idx * 64;
        uint dst_off = idx * 64;

        uint4 d0 = g_src.Load4(src_off + 0);
        uint4 d1 = g_src.Load4(src_off + 16);
        uint4 d2 = g_src.Load4(src_off + 32);
        uint4 d3 = g_src.Load4(src_off + 48);

        uint c_lo = d3.z;
        uint c_hi = d3.w;
        uint h_lo = 0;
        uint h_hi = 0;
        bool found = false;
        bool not_ready = false;

        if ((c_lo | c_hi) != 0) {
            uint slot = hash_u64(c_lo, c_hi) & table_mask;
            // Probe up to 64 slots (table load factor <= 0.5).
            [loop]
            for (uint step = 0; step < 64; ++step) {
                uint at = (slot + step) & table_mask;
                uint4 entry = g_table.Load4(at * 16);
                if ((entry.x | entry.y) == 0) {
                    break;
                }
                if (entry.x == c_lo && entry.y == c_hi) {
                    // Named by an instance (built, waiting or evicted): the
                    // LRU's mark, read back once the list has run.
                    g_used.Store(at * 4, stamp);
                    h_lo = entry.z;
                    h_hi = entry.w;
                    // Host address 0: its build waits for a later frame
                    // (the per-frame budget): masked meanwhile.
                    found = (h_lo | h_hi) != 0;
                    not_ready = !found;
                    break;
                }
            }
        }

        if (found) {
            d3.z = h_lo;
            d3.w = h_hi;
            uint dummy;
            InterlockedAdd(gs_matched, 1, dummy);
            if (census != 0) {
                // dword 13: contribution (24) | instance flags (8);
                // dword 12: InstanceID (24) | InstanceMask (8).
                uint iflags = d3.y >> 24;
                uint imask = d3.x >> 24;
                uint seen;
                InterlockedAdd(gs_census[0], 1, seen);
                [unroll]
                for (uint f = 0; f < 4; ++f) {
                    if ((iflags >> f) & 1) {
                        InterlockedAdd(gs_census[1 + f], 1, seen);
                    }
                }
                [unroll]
                for (uint m = 0; m < 8; ++m) {
                    if ((imask >> m) & 1) {
                        InterlockedAdd(gs_census[5 + m], 1, seen);
                    }
                }
            }
        } else {
            // Mask off InstanceMask (high 8 bits of dword 12 = d3.x) and clear VA.
            d3.x &= 0x00FFFFFFu;
            d3.z = 0;
            d3.w = 0;
            if (not_ready) {
                uint seen;
                g_stats.InterlockedAdd(16, 1, seen);
            } else if ((c_lo | c_hi) != 0) {
                uint prev;
                g_stats.InterlockedAdd(4, 1, prev);
                if (prev == 0) {
                    g_stats.Store2(8, uint2(c_lo, c_hi));
                }
            }
        }

        g_dst.Store4(dst_off + 0, d0);
        g_dst.Store4(dst_off + 16, d1);
        g_dst.Store4(dst_off + 32, d2);
        g_dst.Store4(dst_off + 48, d3);
    }

    GroupMemoryBarrierWithGroupSync();
    if (gtid == 0 && gs_matched != 0) {
        uint dummy;
        g_stats.InterlockedAdd(0, gs_matched, dummy);
    }
    if (census != 0 && gtid < 13 && gs_census[gtid] != 0) {
        uint dummy;
        g_stats.InterlockedAdd(32 + gtid * 4, gs_census[gtid], dummy);
    }
}
"#;

#[inline]
fn hash_u64(va: u64) -> u32 {
    let lo = va as u32;
    let hi = (va >> 32) as u32;
    let mut h = lo ^ hi.wrapping_mul(0x9e37_79b9);
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^= h >> 16;
    h
}

// ---------------------------------------------------------------------------
// Host DXR Acceleration Structure Manager
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AsKind {
    Blas,
    Tlas,
}

#[derive(Clone, PartialEq, Eq, Debug)]
enum GeomKey {
    Triangles {
        flags: i32,
        has_transform: bool,
        index_format: i32,
        vertex_format: i32,
        index_count: u32,
        vertex_count: u32,
        /// The title's index buffer (0 without one): the topology must be
        /// the same under a DXR 1.1 `PERFORM_UPDATE` refit. The host's copy
        /// moves at every build (`clamp_ib`), the title's buffer does not.
        index_buffer: u64,
    },
    Aabbs {
        flags: i32,
        count: u64,
    },
}

/// `topology`: the title's index buffer of each geometry ([`GeomKey`]).
fn geom_keys_from_descs(geoms: &[D3D12_RAYTRACING_GEOMETRY_DESC], topology: &[u64]) -> Vec<GeomKey> {
    geoms
        .iter()
        .zip(topology)
        .map(|(g, &index_buffer)| {
            if g.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                // SAFETY: `Type == TRIANGLES`.
                let tri = unsafe { &g.Anonymous.Triangles };
                GeomKey::Triangles {
                    flags: g.Flags.0,
                    has_transform: tri.Transform3x4 != 0,
                    index_format: tri.IndexFormat.0,
                    vertex_format: tri.VertexFormat.0,
                    index_count: tri.IndexCount,
                    vertex_count: tri.VertexCount,
                    index_buffer,
                }
            } else {
                // SAFETY: `Type == PROCEDURAL_PRIMITIVE_AABBS`.
                let aabb = unsafe { &g.Anonymous.AABBs };
                GeomKey::Aabbs {
                    flags: g.Flags.0,
                    count: aabb.AABBCount,
                }
            }
        })
        .collect()
}

struct PreparedBlas<'a> {
    dest_va: u64,
    source_va: u64,
    was_update_req: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    /// The title's index buffer of each geometry ([`GeomKey`]).
    topology: Vec<u64>,
    patches: Vec<(usize, u8)>,
    postbuild: &'a [(u64, u32)],
}

struct ReadyBlas<'a> {
    was_update_req: bool,
    is_refit: bool,
    flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS,
    geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    dest_as: Arc<HostAs>,
    src_as: Option<Arc<HostAs>>,
    source_gpu_va: u64,
    scratch_off: u64,
    postbuild: &'a [(u64, u32)],
}

struct HostAs {
    kind: AsKind,
    buffer: ID3D12Resource,
    gpu_va: u64,
    size: u64,
    allow_update: bool,
    base_flags: i32,
    update_scratch: u64,
    geom_keys: Vec<GeomKey>,
    num_descs: u32,
    /// A TLAS: the BLASes its last build may name ([`BlasRefs`]).
    refs: Mutex<Option<Arc<BlasRefs>>>,
    /// A BLAS: its bytes in the budget's ledger ([`BlasMemory`]).
    memory: Option<Arc<BlasMemory>>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for HostAs {}
// SAFETY: as above.
unsafe impl Sync for HostAs {}

impl Drop for HostAs {
    fn drop(&mut self) {
        STATS[14].fetch_sub(self.size, Ordering::Relaxed);
        // Defer GPU resource release past in-flight submissions; a BLAS's
        // bytes are counted freed then too.
        match self.memory.take() {
            Some(memory) => retire((self.buffer.clone(), memory)),
            None => retire_resource(self.buffer.clone()),
        }
        if let Some(refs) = self.refs.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            retire(refs);
        }
    }
}

struct ScratchPool {
    postbuild: ID3D12Resource,
    stats: ID3D12Resource,
    stats_rb: Option<(ID3D12Resource, *const u32)>,
}

// SAFETY: D3D12 resources and persistently mapped readback pointer are
// free-threaded; accessed under `Mutex`.
unsafe impl Send for ScratchPool {}

/// CPU-cached linear-probing BLAS remap hash table (`console_va -> host_va`).
/// Rebuilt in cached RAM only when `as_map_version` changes, then copied
/// sequentially (write-only) into each TLAS upload buffer with zero WC reads.
#[derive(Default)]
struct CachedBlasTable {
    version: u64,
    cap: u32,
    entries: Vec<[u64; 2]>,
    /// The buffers of the BLASes in `entries`.
    refs: Option<Arc<BlasRefs>>,
}

struct DecodedIb {
    /// Its own buffer (one too large for [`IbArena`], or with the arena off).
    buffer: Option<ID3D12Resource>,
    /// Or its place in [`IbArena`].
    slot: Option<Arc<IbSlot>>,
    gpu_va: u64,
    icount: u32,
    /// With [`static_recheck`]: the title memory it was decoded from, and
    /// its hash then.
    piece: Option<Piece>,
}

// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for DecodedIb {}
// SAFETY: as above.
unsafe impl Sync for DecodedIb {}

impl Drop for DecodedIb {
    fn drop(&mut self) {
        if let Some(buffer) = self.buffer.take() {
            retire_resource(buffer);
        }
    }
}

impl DecodedIb {
    /// Keeps what the indices live in until `list` is reset.
    fn keep_on(&self, list: &HostList) {
        if let Some(buffer) = &self.buffer {
            list.keep(buffer);
        }
        if let Some(slot) = &self.slot {
            list.keep(&slot.chunk.buffer);
            list.hold(Box::new(slot.clone()));
        }
    }
}

/// The decoded meshlet index buffers' upload memory: chunks of
/// [`IB_CHUNK`] mapped once, given out from the top; a chunk's top goes back
/// to its start once none of its places is held (by [`decoded_ibs`] or by a
/// list not reset yet). Before, every decode made a committed buffer of its
/// own (36k a run, 64 KiB each at least): the driver's address-space work
/// that M1 suspects of slowing the title's unmaps (Series X:
/// 35-41 µs without ray tracing, 64-76 µs with). `VICTORY_HW_RT_IB_ARENA=0`:
/// a committed buffer each, as before.
///
/// [`decoded_ibs`]: HwRtManager::decoded_ibs
struct IbArena {
    chunks: Mutex<Vec<Arc<IbChunk>>>,
}

const IB_CHUNK: u64 = 16 << 20;
/// At most this many chunks (512 MiB); past them, committed buffers again.
const IB_CHUNKS_MAX: usize = 32;

fn ib_arena_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HW_RT_IB_ARENA").is_none_or(|v| v != "0"))
}

struct IbChunk {
    buffer: ID3D12Resource,
    gpu_va: u64,
    cpu: *mut u8,
    /// Its top, and how many places are held.
    state: Mutex<(u64, u32)>,
}

// SAFETY: D3D12 resources are free-threaded; `cpu` is written only in the
// places given out, each by its one owner.
unsafe impl Send for IbChunk {}
// SAFETY: as above.
unsafe impl Sync for IbChunk {}

/// A place in an [`IbChunk`].
struct IbSlot {
    chunk: Arc<IbChunk>,
}

impl Drop for IbSlot {
    fn drop(&mut self) {
        let mut state = self.chunk.state.lock().unwrap_or_else(|e| e.into_inner());
        state.1 -= 1;
        if state.1 == 0 {
            state.0 = 0;
        }
    }
}

impl IbArena {
    fn new() -> Self {
        Self { chunks: Mutex::new(Vec::new()) }
    }

    /// A place holding `bytes`, and its GPU address; `None` for one larger
    /// than a quarter chunk, or with all the chunks full.
    fn put(&self, device: &ID3D12Device, bytes: &[u8]) -> Option<(Arc<IbSlot>, u64)> {
        let size = (bytes.len() as u64).max(256).next_multiple_of(256);
        if size > IB_CHUNK / 4 {
            return None;
        }
        let take = |chunk: &Arc<IbChunk>| {
            let mut state = chunk.state.lock().unwrap_or_else(|e| e.into_inner());
            (state.0 + size <= IB_CHUNK).then(|| {
                let at = state.0;
                state.0 += size;
                state.1 += 1;
                (chunk.clone(), at)
            })
        };
        let (chunk, at) = {
            let mut chunks = self.chunks.lock().unwrap_or_else(|e| e.into_inner());
            match chunks.iter().find_map(take) {
                Some(found) => found,
                None => {
                    if chunks.len() >= IB_CHUNKS_MAX {
                        return None;
                    }
                    let chunk = Arc::new(IbChunk::new(device)?);
                    chunks.push(chunk.clone());
                    tracing::info!(
                        chunks = chunks.len(),
                        mib = chunks.len() as u64 * (IB_CHUNK >> 20),
                        "hwrt: decoded index buffers' arena (VICTORY_HW_RT_IB_ARENA) grew"
                    );
                    take(&chunk)?
                }
            }
        };
        // SAFETY: `[at, at + size)` of the mapped chunk is this place's alone.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), chunk.cpu.add(at as usize), bytes.len()) };
        let gpu_va = chunk.gpu_va + at;
        Some((Arc::new(IbSlot { chunk }), gpu_va))
    }
}

impl IbChunk {
    fn new(device: &ID3D12Device) -> Option<Self> {
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: a committed UPLOAD buffer, mapped for good.
        unsafe {
            crate::made::note(crate::made::Kind::Committed, "hwrt:IbChunk::new", IB_CHUNK);
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: IB_CHUNK,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )
                .ok()?;
            let buffer = res?;
            let mut cpu = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut cpu)).ok()?;
            let gpu_va = buffer.GetGPUVirtualAddress();
            Some(Self { buffer, gpu_va, cpu: cpu.cast(), state: Mutex::new((0, 0)) })
        }
    }
}

struct HwRtManager {
    device: ID3D12Device,
    device5: ID3D12Device5,
    remap_root: ID3D12RootSignature,
    remap_pso: ID3D12PipelineState,
    /// `SANITIZE_HLSL`: its root signature, `clamp_ib`, `copy_vb`.
    sanitize_root: ID3D12RootSignature,
    clamp_ib_pso: ID3D12PipelineState,
    copy_vb_pso: ID3D12PipelineState,
    /// Three NaN vertices (at 0) and a NaN box (at 64): what a geometry that
    /// cannot be given is built from, inactive, in its place.
    inactive: ID3D12Resource,
    leases: Mutex<LeasePool<ID3D12Resource>>,
    empty_tlas: Arc<HostAs>,
    as_map: RwLock<HashMap<u64, Arc<HostAs>>>,
    /// Monotonically incremented whenever a BLAS `console_va -> host_va`
    /// mapping is inserted, replaced with a new GPU VA, copied, or evicted.
    as_map_version: AtomicU64,
    blas_table: Mutex<CachedBlasTable>,
    /// Cache of decoded title meshlet index buffers (`(ib_va, icount, vcount, flip)` -> UPLOAD buffer).
    /// Skinned dynamic BLAS updates reuse the same immutable meshlet IB every frame.
    decoded_ibs: RwLock<HashMap<(u64, u32, u32, bool), Arc<DecodedIb>>>,
    /// Where those indices live.
    ib_arena: IbArena,
    /// Cache of scanned `max_idx` for standard (non-meshlet) index buffers so
    /// per-frame dynamic BLAS updates skip `VirtualQuery` + linear CPU scans.
    /// Only a hint for widening `VertexCount`: every build's indices are
    /// clamped on the card against the count given (`clamp_ib`).
    validated_ibs: RwLock<HashMap<(u64, u32, i32), u32>>,
    pool: Mutex<ScratchPool>,
    /// BLAS requests past the frame's budget (#3706). Lock order:
    /// `blas_table`, this, `as_map`.
    queue: Mutex<BlasQueue>,
    /// The BLAS budget's LRU (#3706). Lock order: `blas_table`, `queue`,
    /// this, `as_map`.
    lru: Mutex<BlasLru>,
    /// Readback buffers for the TLASes' marks ([`Feedback`]).
    readbacks: Mutex<LeasePool<ID3D12Resource>>,
    /// The BLAS budget in bytes and the frame it was looked at.
    blas_budget: Mutex<(u64, u64)>,
    /// With [`refit_every`]: the frame each BLAS was last refitted (or
    /// built) in place, by its console address.
    refits_given: Mutex<HashMap<u64, u64>>,
    /// With [`static_recheck`]: the static BLASes followed. Taken alone or
    /// last (after `queue`, `lru`).
    statics: Mutex<StaticBook>,
    /// With [`static_recheck`]: the frame of the last pass.
    rechecked: AtomicU64,
    /// With [`decode_settle`]: the builds held for their inputs to land, by
    /// console address. Taken alone.
    settling: Mutex<HashMap<u64, Ticket>>,
}

// SAFETY: D3D12 devices, roots, PSOs and synchronized maps are free-threaded.
unsafe impl Send for HwRtManager {}
// SAFETY: as above.
unsafe impl Sync for HwRtManager {}

static STATS: [AtomicU64; 16] = [const { AtomicU64::new(0) }; 16];
// 0: blas_builds, 1: blas_refits, 2: tlas_builds, 3: rehydrates, 4: copies,
// 5: evictions, 6: tlas_hits, 7: tlas_misses, 8: decoded_quant24_vbs,
// 9: decoded_meshlet_ibs, 10: blas_update_fallbacks, 11: blas_waves,
// 12: blas_prep_us, 13: tlas_prep_us,
// (ours) 14: bytes of host structures alive, 15: bytes decoded (quant24
// vertices, meshlet indices)

/// What the builds were given since the start (#3706): 0 index buffers
/// clamped on the card, 1 vertex buffers sanitised on the card, 2 geometries
/// given inactive in their place, 3 geometries whose `VertexCount` stays
/// below an index the CPU saw (those triangles degenerate), 4 pieces of
/// scratch/instance/copy memory made, 5 their bytes.
static SANITY: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Since the last report line: 0 in-place refits not given
/// ([`refit_every`]), 1 those given; bytes of the title's memory the builds
/// asked to have up to date on the card: 2 vertices, 3 indices, 4 transforms
/// and instances; 5 bytes of vertices and indices copied on the card for
/// the builds (`copy_vb`, `clamp_ib`).
static CUTS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

/// Compute programs with traversal loops, as their translations come (from
/// the translator or the shader cache): all lifted, some, none.
static PROGRAMS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Their dispatches since the last report line: all lifted, some, none.
static DISPATCHES: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// 0: every loop lifted, 1: some, 2: none; `None` without loops.
fn lift_class(q: &victory_shader::emit::RayQueries) -> Option<usize> {
    let (found, lifted) = (q.found(), q.lifted());
    (found > 0).then_some(if lifted == found { 0 } else if lifted > 0 { 1 } else { 2 })
}

/// A compute program's translation is there (`crate::pipeline`): one line
/// for one with traversal loops, how many of them run on the card's ray
/// tracing hardware and why the first that does not.
pub(crate) fn note_program(container: &[u8], q: &victory_shader::emit::RayQueries) {
    if !requested() {
        return;
    }
    let Some(class) = lift_class(q) else { return };
    PROGRAMS[class].fetch_add(1, Ordering::Relaxed);
    tracing::info!(
        program = %&blake3::hash(container).to_hex()[..16],
        "ray queries lifted {} of {} (bvh64 {}/{}, bvh32 {}/{}), fell back: {}",
        q.lifted(),
        q.found(),
        q.lifted[0],
        q.found[0],
        q.lifted[1],
        q.found[1],
        q.why.as_deref().unwrap_or("none")
    );
}

/// A dispatch of a compute program ([`note_program`]).
pub(crate) fn note_dispatch(q: &victory_shader::emit::RayQueries) {
    if let Some(class) = lift_class(q) {
        DISPATCHES[class].fetch_add(1, Ordering::Relaxed);
    }
}

/// The lines of the log every five seconds, over `frames` frames.
pub(crate) fn report_line(frames: f64) {
    if !requested() {
        return;
    }
    let [whole, partly, none] = PROGRAMS.each_ref().map(|c| c.load(Ordering::Relaxed));
    let [dw, dp, dn] = DISPATCHES.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64 / frames.max(1.0));
    tracing::info!(
        "ray queries: lifted shaders {whole}, partly {partly}, fell back {none} (software); per frame \
         {dw:.1} dispatches all lifted, {dp:.1} partly, {dn:.1} none"
    );
    let Some(mgr) = manager() else {
        tracing::info!("hardware RT: no DXR 1.1 manager (the card lacks tier 1.1, or it failed to start)");
        return;
    };
    let (blas, tlas) = {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        map.values().fold((0u32, 0u32), |(b, t), e| if e.kind == AsKind::Blas { (b + 1, t) } else { (b, t + 1) })
    };
    let s = |i: usize| STATS[i].load(Ordering::Relaxed);
    tracing::info!(
        "hardware RT: BLAS live {blas} (built {}, refit {}, refit->rebuild {}, rehydrated {}), TLAS live {tlas} \
         (builds {}), TLAS asked {} found / {} misses (console TLAS with no host one), copies {}, evicted {}, \
         quant24 VB {} / meshlet IB {} decoded ({} MB), BLAS prep {} ms, TLAS prep {} ms, AS memory {} MB",
        s(0),
        s(1),
        s(10),
        s(3),
        s(2),
        s(6),
        s(7),
        s(4),
        s(5),
        s(8),
        s(9),
        s(15) >> 20,
        s(12) / 1000,
        s(13) / 1000,
        s(14) >> 20,
    );
    {
        let c = |i: usize| CUTS[i].swap(0, Ordering::Relaxed);
        let per = |n: u64| n as f64 / frames.max(1.0);
        let mb = |n: u64| n as f64 / frames.max(1.0) / f64::from(1 << 20);
        let (skipped, given) = (c(0), c(1));
        tracing::info!(
            "hardware RT per frame: build inputs asked up to date {:.1} MB vertices/boxes, {:.1} MB indices, \
             {:.2} MB transforms/instances; copied on the card for the builds {:.1} MB; in-place refits not given \
             {:.1}, given {:.1} (VICTORY_HW_RT_REFIT_EVERY={}); shader writes left on the card with RT: {}",
            mb(c(2)),
            mb(c(3)),
            mb(c(4)),
            mb(c(5)),
            per(skipped),
            per(given),
            refit_every(),
            if wc_no_back_kept() { "VICTORY_HW_RT_WC_NO_BACK=1 (but the builds' inputs)" } else { "none" },
        );
    }
    let z = |i: usize| SANITY[i].load(Ordering::Relaxed);
    let spare = mgr.leases.lock().unwrap_or_else(|e| e.into_inner()).free_bytes;
    tracing::info!(
        "hardware RT inputs: index buffers clamped on the card {}, vertex buffers sanitised {}, geometries \
         given inactive in their place {}, with indices past their vertex count {}; build memory pieces made {} \
         ({} MB), spare {} MB",
        z(0),
        z(1),
        z(2),
        z(3),
        z(4),
        z(5) >> 20,
        spare >> 20,
    );
    let waiting = mgr.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.len();
    // The card's count of instances masked for a BLAS not built yet, as of
    // its last copy back (every TLAS build).
    let masked_total = {
        let pool = mgr.pool.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: persistently mapped 256-byte readback buffer.
        pool.stats_rb.as_ref().map_or(0, |&(_, ptr)| u64::from(unsafe { ptr.add(4).read_volatile() }))
    };
    let masked = masked_total.saturating_sub(BUDGET[9].swap(masked_total, Ordering::Relaxed));
    let census_words: Option<Vec<u32>> = census().then(|| {
        let pool = mgr.pool.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: persistently mapped 256-byte readback buffer (96 bytes copied
        // into it at every TLAS build with the census).
        pool.stats_rb.as_ref().map_or_else(Vec::new, |&(_, ptr)| (0..24).map(|i| unsafe { ptr.add(i).read_volatile() }).collect())
    });
    trace_census_line(census_words.as_deref());
    timer_line(frames);
    let b = |i: usize| BUDGET[i].load(Ordering::Relaxed);
    let most = |i: usize| BUDGET[i].swap(0, Ordering::Relaxed);
    tracing::info!(
        "hardware RT budget (per frame {BUILDS_PER_FRAME} builds+rehydrates / {} MB inputs, {REFITS_PER_FRAME} refits): \
         deferred builds {}, rehydrates {}, refits {}; per frame at most {} given, {} deferred; at most {} waiting, \
         {waiting} now; frames with a backlog {}; chunks {}; past the budget (postbuild/copy) {}; instances masked \
         for a BLAS not built yet {masked}",
        BUILD_BYTES_PER_FRAME >> 20,
        b(0),
        b(1),
        b(2),
        most(6),
        most(7),
        most(8),
        b(3),
        b(4),
        b(5),
    );
    // The BLAS budget (#3706): live in the lookup table (each structure
    // once), pinned (out of it, still held by a TLAS or a list in flight),
    // freed only past the last fence that could see them.
    let (live_n, live_bytes) = {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        let mut seen = std::collections::HashSet::new();
        map.values()
            .filter(|e| e.kind == AsKind::Blas && seen.insert(Arc::as_ptr(e) as usize))
            .fold((0u64, 0u64), |(n, b), e| (n + 1, b + e.size))
    };
    let alive = LEDGER.alive.load(Ordering::Relaxed);
    let (evicted_now, kept) = {
        let lru = mgr.lru.lock().unwrap_or_else(|e| e.into_inner());
        (lru.evicted.len(), lru.recipes.len())
    };
    let l = |i: usize| LRU[i].load(Ordering::Relaxed);
    tracing::info!(
        "hardware RT BLAS memory: budget {} MB, live {} MB ({live_n} BLAS), pinned {} MB; evicted {} ({} MB), {evicted_now}          evicted now, named again {}, rebuilt after eviction {}; bytes freed past their fence {} MB (of them evicted {} MB);          requests kept {kept}; TLAS marks read {}, lost {}",
        l(4) >> 20,
        live_bytes >> 20,
        alive.saturating_sub(live_bytes) >> 20,
        l(0),
        l(1) >> 20,
        l(3),
        l(2),
        LEDGER.freed.load(Ordering::Relaxed) >> 20,
        LEDGER.freed_evicted.load(Ordering::Relaxed) >> 20,
        l(5),
        l(6),
    );
    settle_lines(mgr);
}

/// The 5 s lines of the rt-settle switches ([`static_recheck`],
/// [`decode_settle`], [`bounds_log`]), each only while it is on.
fn settle_lines(mgr: &HwRtManager) {
    if static_recheck() {
        let r = |i: usize| RECHECK[i].load(Ordering::Relaxed);
        let followed = mgr.statics.lock().unwrap_or_else(|e| e.into_inner()).tracked.len();
        tracing::info!(
            "hardware RT static recheck (VICTORY_HW_RT_STATIC_RECHECK): static BLAS inputs changed after their build: {} \
             (vertices {}, indices {}, transforms {}; built again {}, no request to build from {}, past {RECHECK_REBUILDS} \
             rebuilds {}); checks {} (when first named {}), {} MB hashed, no longer readable {}, followed now {followed}",
            r(1),
            r(8),
            r(9),
            r(10),
            r(2),
            r(3),
            r(4),
            r(0),
            r(7),
            r(6) >> 20,
            r(5),
        );
    }
    if decode_settle() {
        let s = |i: usize| SETTLE[i].load(Ordering::Relaxed);
        let held_now = mgr.settling.lock().unwrap_or_else(|e| e.into_inner()).len();
        tracing::info!(
            "hardware RT decode settle (VICTORY_HW_RT_DECODE_SETTLE): builds held for their inputs to land {} times, given \
             once landed {}, landed already {}; not held: postbuild info asked {}, given for a copy {}, waited past \
             {SETTLE_MOST_FRAMES} frames {}; copies before the build in its own list {}; host copies marked read by the \
             builds {} (after shader writes were declared {}); held now {held_now}, the longest wait {} frames",
            s(0),
            s(1),
            s(2),
            s(3),
            s(4),
            s(5),
            s(6),
            s(7),
            s(8),
            SETTLE[9].swap(0, Ordering::Relaxed),
        );
    }
    if bounds_log() {
        let top = BOUNDS.lock().unwrap_or_else(|e| e.into_inner()).take();
        let largest: Vec<String> = top
            .top
            .iter()
            .map(|e| {
                let (lo, hi) = e.aabb;
                format!(
                    "{:#x} {} ({}/{} geometries decoded) {:.0} x {:.0} x {:.0} m from ({:.0}, {:.0}, {:.0}) to ({:.0}, {:.0}, {:.0})",
                    e.key,
                    if e.rehydrate { "rehydrate" } else { "build" },
                    e.decoded,
                    e.geometries,
                    hi[0] - lo[0],
                    hi[1] - lo[1],
                    hi[2] - lo[2],
                    lo[0],
                    lo[1],
                    lo[2],
                    hi[0],
                    hi[1],
                    hi[2],
                )
            })
            .collect();
        tracing::info!(
            "hardware RT bounds (VICTORY_HW_RT_BOUNDS): static BLASes decoded {}, over 1 km {}; largest: {}",
            top.seen,
            top.over_km,
            if largest.is_empty() { "none".to_string() } else { largest.join("; ") },
        );
    }
}

fn create_default_buffer(
    device: &ID3D12Device,
    bytes: u64,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut res: Option<ID3D12Resource> = None;
    let width = bytes.max(256).next_multiple_of(256);
    // SAFETY: plain committed default buffer creation.
    unsafe {
        crate::made::note(crate::made::Kind::Committed, "hwrt:create_default_buffer", width);
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: width,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            },
            state,
            None,
            &mut res,
        )?;
    }
    res.ok_or_else(windows::core::Error::empty)
}

impl HwRtManager {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let device5: ID3D12Device5 = device.cast()?;
        let code = crate::host::compile(REMAP_HLSL, s!("remap"), s!("cs_5_1"))?;
        // SAFETY: compiled shader carries its own root signature.
        let (remap_root, remap_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso: ID3D12PipelineState =
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })?;
            (root, pso)
        };
        let clamp_code = crate::host::compile(SANITIZE_HLSL, s!("clamp_ib"), s!("cs_5_1"))?;
        let copy_code = crate::host::compile(SANITIZE_HLSL, s!("copy_vb"), s!("cs_5_1"))?;
        // SAFETY: compiled shaders carrying the same root signature.
        let (sanitize_root, clamp_ib_pso, copy_vb_pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &clamp_code)?;
            let pso = |code: &[u8]| -> windows::core::Result<ID3D12PipelineState> {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: code.as_ptr().cast(),
                        BytecodeLength: code.len(),
                    },
                    ..Default::default()
                })
            };
            let clamp = pso(&clamp_code)?;
            let copy = pso(&copy_code)?;
            (root, clamp, copy)
        };
        let inactive = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain upload buffer creation, filled once through a map.
            unsafe {
                crate::made::note(crate::made::Kind::Committed, "hwrt:HwRtManager::new", 256);
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_UPLOAD,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut res,
                )?;
                let buffer = res.ok_or_else(windows::core::Error::empty)?;
                let mut ptr = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut ptr))?;
                // NaN everywhere: nine vertex components, then the box.
                std::slice::from_raw_parts_mut(ptr.cast::<u32>(), 64).fill(NAN_BITS);
                buffer.Unmap(0, None);
                buffer
            }
        };

        // Build one valid 0-instance empty TLAS so unbound/missing TLAS slots
        // cleanly miss every ray without page faulting.
        let empty_tlas = Self::build_empty_tlas(device, &device5)?;
        let postbuild = create_default_buffer(
            device,
            4096,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats = create_default_buffer(
            device,
            256,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let stats_rb = {
            let mut res: Option<ID3D12Resource> = None;
            // SAFETY: plain readback buffer creation + persistent map.
            let ok = unsafe {
                crate::made::note(crate::made::Kind::Committed, "hwrt:HwRtManager::new#2", 256);
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut res,
                )
            }
            .is_ok();
            if ok && let Some(rb) = res {
                let mut ptr = std::ptr::null_mut();
                // SAFETY: valid readback buffer mapping.
                if unsafe { rb.Map(0, None, Some(&mut ptr)) }.is_ok() && !ptr.is_null() {
                    Some((rb, ptr.cast::<u32>() as *const u32))
                } else {
                    None
                }
            } else {
                None
            }
        };

        tracing::info!(
            tier = raytracing_tier(device).0,
            empty_tlas = format_args!("{:#x}", empty_tlas.gpu_va),
            "hardware DXR 1.1 RT manager initialized (VICTORY_HW_RT=1)"
        );

        Ok(HwRtManager {
            device: device.clone(),
            device5,
            remap_root,
            remap_pso,
            sanitize_root,
            clamp_ib_pso,
            copy_vb_pso,
            inactive,
            leases: Mutex::new(LeasePool::new()),
            empty_tlas,
            as_map: RwLock::new(HashMap::new()),
            as_map_version: AtomicU64::new(1),
            blas_table: Mutex::new(CachedBlasTable::default()),
            decoded_ibs: RwLock::new(HashMap::new()),
            ib_arena: IbArena::new(),
            validated_ibs: RwLock::new(HashMap::new()),
            pool: Mutex::new(ScratchPool {
                postbuild,
                stats,
                stats_rb,
            }),
            queue: Mutex::new(BlasQueue { budget: Budget::new(CAPS), waiting: Backlog::new() }),
            lru: Mutex::new(BlasLru::new(BLAS_KEEP_FRAMES)),
            readbacks: Mutex::new(LeasePool::new()),
            blas_budget: Mutex::new((BLAS_BUDGET_LEAST, u64::MAX)),
            refits_given: Mutex::new(HashMap::new()),
            statics: Mutex::new(StaticBook::default()),
            rechecked: AtomicU64::new(u64::MAX),
            settling: Mutex::new(HashMap::new()),
        })
    }

    fn build_empty_tlas(
        device: &ID3D12Device,
        device5: &ID3D12Device5,
    ) -> windows::core::Result<Arc<HostAs>> {
        let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE,
            NumDescs: 0,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: valid inputs and out pointer.
        unsafe { device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let size = info.ResultDataMaxSizeInBytes.max(256);
        let buffer = create_default_buffer(
            device,
            size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )?;
        let scratch = create_default_buffer(
            device,
            info.ScratchDataSizeInBytes.max(256),
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        // SAFETY: one-shot build of empty TLAS on a temporary direct queue.
        let gpu_va = unsafe {
            let gpu_va = buffer.GetGPUVirtualAddress();
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            crate::made::note(crate::made::Kind::Allocator, "hwrt:build_empty_tlas", 0);
            let alloc: ID3D12CommandAllocator =
                device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
            crate::made::note(crate::made::Kind::List, "hwrt:build_empty_tlas", 0);
            let list: ID3D12GraphicsCommandList4 =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)?;
            list.BuildRaytracingAccelerationStructure(
                &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu_va,
                    Inputs: inputs,
                    SourceAccelerationStructureData: 0,
                    ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                },
                None,
            );
            list.Close()?;
            let cl: ID3D12CommandList = list.cast()?;
            queue.ExecuteCommandLists(&[Some(cl)]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
            queue.Signal(&fence, 1)?;
            while fence.GetCompletedValue() < 1 {
                std::thread::yield_now();
            }
            gpu_va
        };
        STATS[14].fetch_add(size, Ordering::Relaxed);
        Ok(Arc::new(HostAs {
            kind: AsKind::Tlas,
            buffer,
            gpu_va,
            size,
            allow_update: false,
            base_flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0,
            update_scratch: 0,
            geom_keys: Vec::new(),
            num_descs: 0,
            refs: Mutex::new(None),
            memory: None,
        }))
    }

    /// A piece of card memory of at least `bytes` (unordered access, as a
    /// build's scratch and the instance remap's output need) that only
    /// `list` uses until it is reset after its last execution
    /// ([`LeasePool`]): its buffer and its GPU address.
    fn lease(&self, list: &HostList, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        let spare = self.leases.lock().unwrap_or_else(|e| e.into_inner()).take(bucket);
        let buffer = match spare {
            Some(buffer) => buffer,
            None => {
                let made = create_default_buffer(
                    &self.device,
                    bucket,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
                .ok()?;
                SANITY[4].fetch_add(1, Ordering::Relaxed);
                SANITY[5].fetch_add(bucket, Ordering::Relaxed);
                made
            }
        };
        // SAFETY: live resource.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        list.hold(Box::new(Lease { buffer: Some(buffer.clone()), bucket }));
        Some((buffer, gpu_va))
    }

    /// A readback buffer of at least `bytes` (copy destination) for one
    /// [`Feedback`], which gives it back: its buffer and size.
    fn readback(&self, bytes: u64) -> Option<(ID3D12Resource, u64)> {
        let bucket = LeasePool::<ID3D12Resource>::bucket(bytes);
        if let Some(buffer) = self.readbacks.lock().unwrap_or_else(|e| e.into_inner()).take(bucket) {
            return Some((buffer, bucket));
        }
        let mut res: Option<ID3D12Resource> = None;
        // SAFETY: plain readback buffer creation.
        unsafe {
            crate::made::note(crate::made::Kind::Committed, "hwrt:HwRtManager::readback", bucket);
            self.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: bucket,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut res,
            )
        }
        .ok()?;
        res.map(|r| (r, bucket))
    }

    /// The BLAS budget (#3706): [`blas_budget`] of the card's local budget,
    /// looked at every [`BUDGET_LOOK_FRAMES`] frames.
    fn blas_budget_now(&self, frame: u64) -> u64 {
        let mut b = self.blas_budget.lock().unwrap_or_else(|e| e.into_inner());
        if b.1 == u64::MAX || frame.saturating_sub(b.1) >= BUDGET_LOOK_FRAMES {
            if let Some([local, ..]) = host().and_then(|h| h.video_memory()) {
                b.0 = blas_budget(local);
            }
            b.1 = frame;
            LRU[4].store(b.0, Ordering::Relaxed);
        }
        b.0
    }

    /// Past the BLAS budget, the least recently named BLASes go from the
    /// lookup table, down to [`BLAS_EVICT_DOWN_TO`] percent of it (#3706).
    /// Their memory stays while a TLAS or a list in flight holds it
    /// ([`BlasMemory`]); named again, they are built again (`blas_work`).
    /// Never one waiting, nor one without a request to build it from.
    fn evict_over_budget(&self, frame: u64, waiting: &std::collections::HashSet<u64>) {
        let budget = self.blas_budget_now(frame);
        let live: Vec<LiveBlas> = {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let mut by_buffer: HashMap<usize, LiveBlas> = HashMap::new();
            for (&key, entry) in map.iter() {
                if entry.kind != AsKind::Blas || key == 0 {
                    continue;
                }
                by_buffer
                    .entry(Arc::as_ptr(entry) as usize)
                    .or_insert_with(|| LiveBlas { keys: Vec::new(), bytes: entry.size })
                    .keys
                    .push(key);
            }
            by_buffer.into_values().collect()
        };
        let total: u64 = live.iter().map(|b| b.bytes).sum();
        if total <= budget {
            return;
        }
        let excess = total - budget / 100 * BLAS_EVICT_DOWN_TO;
        let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
        let victims = lru.victims(frame, &live, excess, BLAS_EVICT_PER_FRAME, |k| waiting.contains(&k));
        if victims.is_empty() {
            return;
        }
        let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
        let mut gone = Vec::new();
        for i in victims {
            let b = &live[i];
            let mut bytes = 0;
            for &key in &b.keys {
                if let Some(entry) = map.get(&key)
                    && entry.kind == AsKind::Blas
                {
                    if let Some(m) = &entry.memory {
                        m.evicted.store(true, Ordering::Relaxed);
                    }
                    bytes = entry.size;
                    gone.push(map.remove(&key));
                    lru.evict(key);
                    LRU[0].fetch_add(1, Ordering::Relaxed);
                }
            }
            LRU[1].fetch_add(bytes, Ordering::Relaxed);
        }
        drop(map);
        drop(lru);
        self.as_map_version.fetch_add(1, Ordering::Release);
        // (Dropped out of the locks: each structure retires past the fences.)
        drop(gone);
    }

    /// `bytes` of [`Work`] (16-byte aligned): a new piece when the one being
    /// filled is full. Its GPU address.
    fn work(&self, list: &HostList, work: &mut Work, bytes: u64) -> Option<u64> {
        let bytes = bytes.next_multiple_of(16);
        if let Some((buffer, va, cap)) = &work.piece
            && work.used + bytes <= *cap
        {
            let (buffer, at) = (buffer.clone(), va + work.used);
            work.used += bytes;
            if !work.touched.iter().any(|b| b.as_raw() == buffer.as_raw()) {
                work.touched.push(buffer);
            }
            return Some(at);
        }
        let size = bytes.max(4 << 20);
        let (buffer, va) = self.lease(list, size)?;
        work.piece = Some((buffer.clone(), va, LeasePool::<ID3D12Resource>::bucket(size)));
        work.used = bytes;
        work.touched.push(buffer);
        Some(va)
    }
    /// One of `SANITIZE_HLSL`'s copies: `count` threads from `src` (any
    /// 4-byte aligned card address) to `dst` (16-byte aligned).
    #[allow(clippy::too_many_arguments)]
    fn sanitize(
        &self,
        list4: &ID3D12GraphicsCommandList4,
        pso: &ID3D12PipelineState,
        src: u64,
        dst: u64,
        count: u32,
        limit: u32,
        mode: u32,
    ) {
        let params: [u32; 4] = [count, limit, (src & 15) as u32, mode];
        // SAFETY: open list; the source is a shadow kept on the list, the
        // destination a lease it holds; the title's binding is set again
        // after it (`bound`).
        unsafe {
            list4.SetComputeRootSignature(&self.sanitize_root);
            list4.SetPipelineState(pso);
            list4.SetComputeRoot32BitConstants(0, 4, params.as_ptr().cast(), 0);
            list4.SetComputeRootShaderResourceView(1, src & !15);
            list4.SetComputeRootUnorderedAccessView(2, dst);
            list4.Dispatch(count.div_ceil(64), 1, 1);
        }
    }

    /// A geometry that cannot be given, inactive in its place (NaN vertices
    /// or box), so the geometries after it keep their `GeometryIndex`.
    fn inactive_geometry(&self, triangles: bool, flags: u32) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        SANITY[2].fetch_add(1, Ordering::Relaxed);
        // SAFETY: live resource.
        let at = unsafe { self.inactive.GetGPUVirtualAddress() };
        if triangles {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: 0,
                        IndexFormat: DXGI_FORMAT_UNKNOWN,
                        VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                        IndexCount: 0,
                        VertexCount: 3,
                        IndexBuffer: 0,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: at, StrideInBytes: 12 },
                    },
                },
            }
        } else {
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                        AABBCount: 1,
                        AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: at + 64, StrideInBytes: 24 },
                    },
                },
            }
        }
    }

    /// Allocates or reuses a `HostAs` buffer for `console_va`.
    /// Never overwrites a buffer shared with a compacted/cloned copy
    /// (`Arc::strong_count > 1`).
    #[allow(clippy::too_many_arguments)]
    fn alloc_or_reuse_as(
        &self,
        console_va: u64,
        kind: AsKind,
        size: u64,
        allow_update: bool,
        base_flags: i32,
        update_scratch: u64,
        geom_keys: Vec<GeomKey>,
        num_descs: u32,
        force_new: bool,
    ) -> Option<Arc<HostAs>> {
        let need = size.max(256).next_multiple_of(256);
        if !force_new {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&console_va)
                && existing.kind == kind
                && existing.size >= need
                && (kind == AsKind::Tlas
                    || (existing.allow_update == allow_update
                        && existing.base_flags == base_flags
                        && existing.update_scratch == update_scratch
                        && existing.num_descs == num_descs
                        && existing.geom_keys == geom_keys))
                && Arc::strong_count(existing) == 1
            {
                return Some(existing.clone());
            }
        }
        // Round TLAS capacity up to a power of two so per-frame instance count
        // fluctuations reuse the same VRAM buffer and host GPU VA in place.
        let alloc_size = if kind == AsKind::Tlas {
            need.next_power_of_two().max(4096)
        } else {
            need
        };
        let buffer = create_default_buffer(
            &self.device,
            alloc_size,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        )
        .ok()?;
        // SAFETY: live resource.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        STATS[14].fetch_add(alloc_size, Ordering::Relaxed);
        let entry = Arc::new(HostAs {
            kind,
            buffer,
            gpu_va,
            size: alloc_size,
            allow_update,
            base_flags,
            update_scratch,
            geom_keys,
            num_descs,
            refs: Mutex::new(None),
            memory: (kind == AsKind::Blas).then(|| Arc::new(BlasMemory::new(alloc_size, &LEDGER))),
        });
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            noted(console_va);
            map.insert(console_va, entry.clone());
        }
        if kind == AsKind::Blas {
            self.as_map_version.fetch_add(1, Ordering::Release);
        } else {
            crate::descriptor::refresh_tlas_views(console_va, entry.gpu_va, &entry.buffer);
        }
        Some(entry)
    }

    /// Populates `dst_ptr` (write-combined `UPLOAD` buffer of `cap` `[u64; 2]`
    /// slots) with a linear-probing `console_blas_va -> host_blas_va` hash
    /// table. Rebuilds the table in cached CPU RAM only when `as_map_version`
    /// changes, then issues one sequential write-only `memcpy` into WC memory.
    /// The BLASes the table names ([`BlasRefs`]).
    fn fill_blas_table(&self, cap: u32, dst_ptr: *mut [u64; 2]) -> Arc<BlasRefs> {
        let ver = self.as_map_version.load(Ordering::Acquire);
        let mut cached = self.blas_table.lock().unwrap_or_else(|e| e.into_inner());
        if cached.version != ver
            || cached.cap != cap
            || cached.entries.len() != cap as usize
            || cached.refs.is_none()
        {
            // Those waiting for their build, and those evicted (#3706):
            // host address 0, masked; an evicted one named is marked, and
            // built again.
            let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let mut waiting: std::collections::HashSet<u64> = queue.waiting.keys().collect();
            waiting.extend(self.lru.lock().unwrap_or_else(|e| e.into_inner()).evicted.keys().copied());
            drop(queue);
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            let mut live = Vec::new();
            let mut entries_of = Vec::new();
            let mask = mask_kind();
            for (&c_va, entry) in map.iter() {
                if entry.kind == AsKind::Blas && c_va != 0 {
                    // `VICTORY_HW_RT_MASK`: masked as one not built yet.
                    if mask == Some(entry.allow_update) {
                        waiting.insert(c_va);
                    }
                    live.push((c_va, entry.gpu_va));
                    entries_of.push(entry);
                }
            }
            let (entries, named) = table_entries(cap, &live, &waiting);
            let mut held = Vec::with_capacity(named.len());
            let mut memory = Vec::with_capacity(named.len());
            for i in named {
                held.push(entries_of[i].buffer.clone());
                if let Some(m) = &entries_of[i].memory {
                    memory.push(m.clone());
                }
            }
            drop(entries_of);
            drop(map);
            let slots = entries.iter().map(|e| e[0]).collect();
            cached.entries = entries;
            cached.version = ver;
            cached.cap = cap;
            // The snapshot it replaces may still be held by TLASes: retired
            // with them.
            if let Some(old) = cached.refs.replace(Arc::new(BlasRefs { held, memory, slots })) {
                retire(old);
            }
        }
        // SAFETY: `dst_ptr` points to `cap` writable `[u64; 2]` slots from `plane_upload`.
        unsafe {
            std::ptr::copy_nonoverlapping(cached.entries.as_ptr(), dst_ptr, cap as usize);
        }
        cached.refs.clone().unwrap_or_default()
    }

    /// Looks up or decodes a title meshlet index buffer (`IndexFormat == 53`)
    /// into a cached host `UPLOAD` buffer (in system RAM under `no_upload_hvv`),
    /// avoiding repeated CPU decodes on per-frame skinned BLAS updates.
    fn cached_meshlet_ib(
        &self,
        list: &HostList,
        ib_va: u64,
        icount: u32,
        vertex_count: u32,
        flip_winding: bool,
    ) -> Option<(u64, u32, Option<Piece>)> {
        let key = (ib_va & !3, icount, vertex_count, flip_winding);
        {
            let cache = self.decoded_ibs.read().unwrap_or_else(|e| e.into_inner());
            if let Some(entry) = cache.get(&key) {
                entry.keep_on(list);
                return Some((entry.gpu_va, entry.icount, entry.piece));
            }
        }
        let mut bytes = Vec::new();
        let (_, decoded_icount, extent) =
            decode_title_meshlet_ib(ib_va, icount, vertex_count, flip_winding, &mut bytes)?;
        let piece = if static_recheck() { piece_of(ib_va & !3, extent, PieceKind::Indices) } else { None };
        STATS[15].fetch_add(bytes.len() as u64, Ordering::Relaxed);
        let placed = if ib_arena_on() { self.ib_arena.put(&self.device, &bytes) } else { None };
        let width = (bytes.len() as u64).max(256).next_multiple_of(256);
        let mut res: Option<ID3D12Resource> = None;
        let entry = if let Some((slot, gpu_va)) = placed {
            Arc::new(DecodedIb { buffer: None, slot: Some(slot), gpu_va, icount: decoded_icount, piece })
        } else {
            // SAFETY: plain committed UPLOAD buffer creation + one-shot fill + Unmap.
            unsafe {
                crate::made::note(crate::made::Kind::Committed, "hwrt:cached_meshlet_ib", width);
                self.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_UPLOAD,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                            Width: width,
                            Height: 1,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                        None,
                        &mut res,
                    )
                    .ok()?;
                let buffer = res?;
                let mut ptr = std::ptr::null_mut();
                buffer.Map(0, None, Some(&mut ptr)).ok()?;
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr.cast::<u8>(), bytes.len());
                buffer.Unmap(0, None);
                let gpu_va = buffer.GetGPUVirtualAddress();
                Arc::new(DecodedIb {
                    buffer: Some(buffer),
                    slot: None,
                    gpu_va,
                    icount: decoded_icount,
                    piece,
                })
            }
        };
        entry.keep_on(list);
        let ret = (entry.gpu_va, entry.icount, entry.piece);
        let mut cache = self.decoded_ibs.write().unwrap_or_else(|e| e.into_inner());
        noted(key.0);
        cache.insert(key, entry);
        STATS[9].fetch_add(1, Ordering::Relaxed);
        Some(ret)
    }

    fn emit_blas_wave(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        wave: &mut Vec<ReadyBlas<'_>>,
        wave_scratch: u64,
    ) {
        if wave.is_empty() {
            return;
        }
        // The wave's own scratch: no other list, nor another execution of
        // this one in flight, builds in it.
        let Some((_, scratch_base)) = self.lease(list, wave_scratch) else {
            wave.clear();
            return;
        };
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };

        for r in wave.iter() {
            list.keep(&r.dest_as.buffer);
            if let Some(ref src) = r.src_as {
                list.keep(&src.buffer);
            }
            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                Flags: r.flags,
                NumDescs: r.geoms.len() as u32,
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    pGeometryDescs: r.geoms.as_ptr(),
                },
            };


            // SAFETY: open list, live resources kept on `list`, disjoint scratch slices.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: r.dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: r.source_gpu_va,
                        ScratchAccelerationStructureData: scratch_base + r.scratch_off,
                    },
                    None,
                );
            }
        }
        // One UAV barrier completes all concurrent BLAS builds/refits in this wave.
        // SAFETY: open list.
        unsafe { list4.ResourceBarrier(&[uav_barrier]) };
        STATS[11].fetch_add(1, Ordering::Relaxed);

        let mut builds = 0u64;
        let mut refits = 0u64;
        let mut fallbacks = 0u64;
        for r in wave.drain(..) {
            if !r.postbuild.is_empty() {
                self.emit_postbuild(list, list4, r.dest_as.gpu_va, r.dest_as.size, r.postbuild);
            }
            if r.is_refit {
                refits += 1;
            } else if r.was_update_req {
                fallbacks += 1;
            } else {
                builds += 1;
            }
        }
        if builds > 0 {
            STATS[0].fetch_add(builds, Ordering::Relaxed);
        }
        if refits > 0 {
            STATS[1].fetch_add(refits, Ordering::Relaxed);
        }
        if fallbacks > 0 {
            STATS[10].fetch_add(fallbacks, Ordering::Relaxed);
        }
    }

    fn flush_blas_batch(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
        work: &mut Work,
    ) {
        if prepared.is_empty() {
            stage.clear();
            return;
        }
        // The sanitised copies, written by `SANITIZE_HLSL` in unordered
        // access, are read by the builds as their inputs: readable for them
        // (the transition waits for the writes), unordered access again after.
        let touched = std::mem::take(&mut work.touched);
        let to_read: Vec<D3D12_RESOURCE_BARRIER> = touched
            .iter()
            .map(|b| {
                crate::host::transition(
                    b,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                )
            })
            .collect();
        if !to_read.is_empty() {
            // SAFETY: open list, pieces the list holds.
            unsafe { list4.ResourceBarrier(&to_read) };
        }
        self.flush_blas_waves(list, list4, stage, prepared);
        let to_uav: Vec<D3D12_RESOURCE_BARRIER> = touched
            .iter()
            .map(|b| {
                crate::host::transition(
                    b,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                )
            })
            .collect();
        if !to_uav.is_empty() {
            // SAFETY: as above.
            unsafe { list4.ResourceBarrier(&to_uav) };
        }
    }

    fn flush_blas_waves(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        stage: &mut Vec<u8>,
        prepared: &mut Vec<PreparedBlas<'_>>,
    ) {
        let stage_base = if !stage.is_empty() {
            let bytes = std::mem::take(stage);
            let len = bytes.len() as u64;
            let Some(buf) = list.plane_upload(len, (0, 0), move |dst| {
                // SAFETY: `plane_upload` allocated `len` writable bytes.
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst as *mut u8, bytes.len());
                }
            }) else {
                prepared.clear();
                return;
            };
            list.keep(&buf);
            // SAFETY: live upload buffer kept on `list`.
            unsafe { buf.GetGPUVirtualAddress() }
        } else {
            0
        };

        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        // Ensure prior skinning/compute writes to VBs/IBs and prior BLAS builds
        // are visible to this batch.
        // SAFETY: open list.
        unsafe { list4.ResourceBarrier(&[uav_barrier]) };

        const ALLOW_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0;
        const ALLOW_COMPACT: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0;
        const PERFORM_UPDATE: i32 =
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
        // Cap per-wave scratch at 32 MiB so huge static rehydrate bursts stay
        // VRAM-friendly while per-frame dynamic refit batches run in 1 wave.
        const MAX_WAVE_SCRATCH: u64 = 32 << 20;

        let refit_on = blas_refit_enabled();
        let mut wave: Vec<ReadyBlas<'_>> = Vec::with_capacity(prepared.len());
        let mut wave_scratch = 0u64;

        for pb in prepared.drain(..) {
            let mut host_geoms = pb.geoms;
            if stage_base != 0 {
                for (gi, kind) in pb.patches {
                    // SAFETY: patched entries are always `TRIANGLES` descriptors.
                    let tri = unsafe { &mut host_geoms[gi].Anonymous.Triangles };
                    match kind {
                        1 => tri.VertexBuffer.StartAddress += stage_base,
                        2 => tri.IndexBuffer += stage_base,
                        3 => tri.Transform3x4 += stage_base,
                        _ => {}
                    }
                }
            }
            let geom_keys = geom_keys_from_descs(&host_geoms, &pb.topology);
            // If the title requested PERFORM_UPDATE, ensure ALLOW_UPDATE is set
            // so even a first-time fallback rebuild is refittable on subsequent frames.
            let mut cur_base_flags = pb.flags.0 & !PERFORM_UPDATE;
            if pb.was_update_req {
                cur_base_flags |= ALLOW_UPDATE;
            }

            // Attempt a spec-compliant DXR 1.1 BLAS PERFORM_UPDATE refit when
            // source exists with ALLOW_UPDATE, identical base flags, and exact
            // geometry topology parity (no PrebuildInfo COM call needed!).
            let refit_match: Option<(Arc<HostAs>, Arc<HostAs>, i32, u64)> = if pb.was_update_req
                && refit_on
                && pb.source_va != 0
            {
                enum RefitPlan {
                    Ready(Arc<HostAs>, Arc<HostAs>, i32, u64),
                    AllocDest(Arc<HostAs>),
                    None,
                }
                let plan = {
                    let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
                    if let Some(src_entry) = map.get(&pb.source_va)
                        && src_entry.kind == AsKind::Blas
                        && src_entry.allow_update
                        && src_entry.update_scratch > 0
                        && (cur_base_flags & !ALLOW_COMPACT)
                            == (src_entry.base_flags & !ALLOW_COMPACT)
                        && src_entry.geom_keys == geom_keys
                    {
                        let uf = src_entry.base_flags | PERFORM_UPDATE;
                        let us = src_entry.update_scratch;
                        if pb.dest_va == pb.source_va && Arc::strong_count(src_entry) == 1 {
                            let a = src_entry.clone();
                            RefitPlan::Ready(a.clone(), a, uf, us)
                        } else if let Some(dst_entry) = map.get(&pb.dest_va)
                            && dst_entry.kind == AsKind::Blas
                            && dst_entry.gpu_va != src_entry.gpu_va
                            && dst_entry.size >= src_entry.size
                            && dst_entry.allow_update == src_entry.allow_update
                            && dst_entry.base_flags == src_entry.base_flags
                            && dst_entry.update_scratch == src_entry.update_scratch
                            && dst_entry.geom_keys == src_entry.geom_keys
                            && Arc::strong_count(dst_entry) == 1
                        {
                            RefitPlan::Ready(src_entry.clone(), dst_entry.clone(), uf, us)
                        } else {
                            RefitPlan::AllocDest(src_entry.clone())
                        }
                    } else {
                        RefitPlan::None
                    }
                };
                match plan {
                    RefitPlan::Ready(src_as, dest_as, uf, us) => Some((src_as, dest_as, uf, us)),
                    RefitPlan::AllocDest(src_as) => self
                        .alloc_or_reuse_as(
                            pb.dest_va,
                            AsKind::Blas,
                            src_as.size,
                            src_as.allow_update,
                            src_as.base_flags,
                            src_as.update_scratch,
                            src_as.geom_keys.clone(),
                            src_as.num_descs,
                            true,
                        )
                        .map(|dest_as| {
                            let uf = src_as.base_flags | PERFORM_UPDATE;
                            let us = src_as.update_scratch;
                            (src_as, dest_as, uf, us)
                        }),
                    RefitPlan::None => None,
                }
            } else {
                None
            };

            let (ready_flags, dest_as, src_as, source_gpu_va, scratch_need, is_refit) =
                if let Some((src_as, dest_as, update_flags, update_scratch)) = refit_match {
                    let src_va = src_as.gpu_va;
                    (
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(update_flags),
                        dest_as,
                        Some(src_as),
                        src_va,
                        update_scratch,
                        true,
                    )
                } else {
                    let build_flags =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(cur_base_flags);
                    let allow_update = (cur_base_flags & ALLOW_UPDATE) != 0;
                    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
                        Flags: build_flags,
                        NumDescs: host_geoms.len() as u32,
                        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                        Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                            pGeometryDescs: host_geoms.as_ptr(),
                        },
                    };
                    let mut info =
                        D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
                    // SAFETY: valid inputs and out pointer.
                    unsafe {
                        self.device5
                            .GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info)
                    };
                    let update_scratch = if allow_update {
                        info.UpdateScratchDataSizeInBytes
                    } else {
                        0
                    };
                    let Some(dest_as) = self.alloc_or_reuse_as(
                        pb.dest_va,
                        AsKind::Blas,
                        info.ResultDataMaxSizeInBytes,
                        allow_update,
                        cur_base_flags,
                        update_scratch,
                        geom_keys,
                        host_geoms.len() as u32,
                        false,
                    ) else {
                        continue;
                    };
                    (
                        build_flags,
                        dest_as,
                        None,
                        0,
                        info.ScratchDataSizeInBytes,
                        false,
                    )
                };

            let need_aligned = scratch_need.max(256).next_multiple_of(256);
            let dest_gpu = dest_as.gpu_va;
            let hazard = wave.iter().any(|w| {
                w.dest_as.gpu_va == dest_gpu
                    || (source_gpu_va != 0 && w.dest_as.gpu_va == source_gpu_va)
                    || (w.source_gpu_va != 0 && w.source_gpu_va == dest_gpu)
            });
            if !wave.is_empty() && (hazard || wave_scratch + need_aligned > MAX_WAVE_SCRATCH) {
                self.emit_blas_wave(list, list4, &mut wave, wave_scratch);
                wave_scratch = 0;
            }
            let scratch_off = wave_scratch;
            wave_scratch += need_aligned;
            wave.push(ReadyBlas {
                was_update_req: pb.was_update_req,
                is_refit,
                flags: ready_flags,
                geoms: host_geoms,
                dest_as,
                src_as,
                source_gpu_va,
                scratch_off,
                postbuild: pb.postbuild,
            });
        }
        self.emit_blas_wave(list, list4, &mut wave, wave_scratch);
    }

    /// What a BLAS request costs ([`Budget`]): a refit only when its source
    /// can be refitted.
    fn job_of(&self, b: &OwnedBuild) -> BlasJob {
        if b.is_rehydrate {
            return BlasJob::Rehydrate;
        }
        let update = b.flags & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32 != 0;
        if update && b.source_va != 0 && blas_refit_enabled() {
            let map = self.as_map.read().unwrap_or_else(|e| e.into_inner());
            if map.get(&b.source_va).is_some_and(|e| e.kind == AsKind::Blas && e.allow_update) {
                return BlasJob::Refit;
            }
        }
        BlasJob::Build
    }

    /// [`decode_settle`]: of `go` (with `fresh`: a request of the title's
    /// just now), those to give now and those held until what was asked
    /// before them has landed in title memory ([`Ticket`]).
    #[allow(clippy::type_complexity)]
    fn settle_go(
        &self,
        list: &HostList,
        frame: u64,
        go: Vec<(OwnedBuild, BlasJob, u64)>,
        fresh: &[bool],
    ) -> (Vec<(OwnedBuild, BlasJob, u64)>, Vec<(OwnedBuild, BlasJob, u64)>) {
        let (started, finished) = crate::host::submissions();
        let now = started + crate::queue::queued();
        // What a request decodes, read outside every lock of ours (title
        // memory, the host copies' books, the list's steps): the runtime
        // calls `title_memory_freed` (which takes `settling`) with its own
        // lock held, the one a read of title memory may need
        // (`watch::materialize`). Held across them, the two waited for each
        // other (rtsettle hang).
        let probe = |b: &OwnedBuild| -> Option<Probe> {
            let ranges = cpu_ranges(b);
            if ranges.is_empty() {
                return None;
            }
            // What it decodes is read by the builds: shader writes there
            // come back even with `VICTORY_HW_RT_WC_NO_BACK`.
            for &(at, _) in &ranges {
                if let Some(sh) = crate::shadow::peek(at, 1) {
                    SETTLE[7].fetch_add(1, Ordering::Relaxed);
                    if sh.rt_reads_first() {
                        SETTLE[8].fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
            let same = b.postbuild.is_empty()
                && ranges.iter().any(|&(at, len)| list.copies_into(at as usize, at.saturating_add(len) as usize));
            Some(Probe { same_list: same })
        };
        settle_plan(go, fresh, frame, now, finished, &self.settling, probe)
    }

    /// [`static_recheck`], once a frame: the static BLASes due are hashed
    /// again; those whose inputs changed lose their decoded indices and wait
    /// to be built again from the title's request.
    fn recheck(&self, frame: u64) {
        if self.rechecked.swap(frame, Ordering::Relaxed) == frame {
            return;
        }
        let due = self.statics.lock().unwrap_or_else(|e| e.into_inner()).due(frame, RECHECK_PER_FRAME, RECHECK_BYTES_PER_FRAME);
        if due.is_empty() {
            return;
        }
        let mut rebuild = Vec::new();
        for (key, built, named, pieces) in due {
            let v = verdict(&pieces, hash_title);
            RECHECK[0].fetch_add(1, Ordering::Relaxed);
            RECHECK[6].fetch_add(pieces.iter().map(|p| p.len).sum(), Ordering::Relaxed);
            if named {
                RECHECK[7].fetch_add(1, Ordering::Relaxed);
            }
            let (outcome, rehydrate) = {
                let mut book = self.statics.lock().unwrap_or_else(|e| e.into_inner());
                let rehydrate = book.tracked.get(&key).is_some_and(|t| t.rehydrate);
                (book.checked(key, built, frame, v), rehydrate)
            };
            let Some(outcome) = outcome else { continue };
            match outcome {
                Recheck::Keep => {}
                Recheck::Gone => {
                    RECHECK[5].fetch_add(1, Ordering::Relaxed);
                }
                Recheck::Rebuild | Recheck::Limit => {
                    let n = RECHECK[1].fetch_add(1, Ordering::Relaxed);
                    let kind = match v {
                        Verdict::Changed(k) => k,
                        _ => PieceKind::Vertices,
                    };
                    RECHECK[match kind {
                        PieceKind::Vertices => 8,
                        PieceKind::Indices => 9,
                        PieceKind::Transform => 10,
                    }]
                    .fetch_add(1, Ordering::Relaxed);
                    if n < 32 {
                        tracing::info!(
                            blas = format_args!("{key:#x}"),
                            age = frame.saturating_sub(built),
                            first_named = named,
                            rehydrate,
                            changed = ?kind,
                            again = outcome == Recheck::Rebuild,
                            "hardware RT static recheck: a static BLAS's inputs changed after its build"
                        );
                    }
                    if outcome == Recheck::Limit {
                        RECHECK[4].fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    drop_decoded(&mut self.decoded_ibs.write().unwrap_or_else(|e| e.into_inner()), &pieces);
                    rebuild.push(key);
                }
            }
        }
        if rebuild.is_empty() {
            return;
        }
        let moved = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
            let (queued, unknown) = rebuild_into(&mut q.waiting, &lru, &rebuild, |r| self.job_of(r));
            RECHECK[2].fetch_add(queued as u64, Ordering::Relaxed);
            RECHECK[3].fetch_add(unknown as u64, Ordering::Relaxed);
            queued > 0
        };
        if moved {
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
    }

    /// The BLAS requests `new` (in the title's order) within the frame's
    /// budget, after those waiting from earlier frames (oldest first); the
    /// rest waits ([`Backlog`]), its instances masked in the TLAS meanwhile.
    /// A request with postbuild info is never deferred (the title reads it).
    /// Given in chunks, each behind a DRED marker naming its counts.
    fn blas_work(&self, list: &HostList, bound: &mut bool, new: Vec<OwnedBuild>) {
        let mut go: Vec<(OwnedBuild, BlasJob, u64)> = Vec::new();
        // Of `go`: a request of the title's just now (not one that waited).
        let mut fresh: Vec<bool> = Vec::new();
        let frame = crate::frame::current();
        if static_recheck() {
            self.recheck(frame);
        }
        let mut moved = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let BlasQueue { budget, waiting } = &mut *q;
            let mut moved = false;
            if let Some((given, deferred)) = budget.roll(frame) {
                BUDGET[6].fetch_max(u64::from(given), Ordering::Relaxed);
                BUDGET[7].fetch_max(u64::from(deferred), Ordering::Relaxed);
                if !waiting.is_empty() {
                    BUDGET[3].fetch_add(1, Ordering::Relaxed);
                }
                // Once a frame (#3706): the evicted BLASes an instance named
                // wait for their build again, behind those waiting; then,
                // past the BLAS budget, the least recently named go.
                let wanted = self.lru.lock().unwrap_or_else(|e| e.into_inner()).take_wanted();
                for (key, recipe) in wanted {
                    LRU[3].fetch_add(1, Ordering::Relaxed);
                    let (job, bytes) = (self.job_of(&recipe), input_bytes(&recipe));
                    moved |= waiting.push(key, recipe, job, bytes);
                }
                let held: std::collections::HashSet<u64> = waiting.keys().collect();
                self.evict_over_budget(frame, &held);
            }
            let mut taken: HashMap<u64, usize> = HashMap::new();
            for (key, b, job) in waiting.take(budget) {
                moved = true;
                taken.insert(key, go.len());
                let bytes = input_bytes(&b);
                go.push((b, job, bytes));
                fresh.push(false);
            }
            {
                let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                for b in new.iter().filter(|b| b.dest_va != 0 && !b.is_tlas) {
                    lru.asked(b, frame);
                }
            }
            let every = refit_every();
            let mut given = (every > 0).then(|| self.refits_given.lock().unwrap_or_else(|e| e.into_inner()));
            if let Some(given) = given.as_mut()
                && frame.is_multiple_of(1024)
            {
                // BLASes not refitted for a long while (let go, or static now).
                given.retain(|_, &mut at| frame.saturating_sub(at) < 1024);
            }
            for b in new {
                if b.dest_va == 0 || b.is_tlas {
                    continue;
                }
                let (job, bytes) = (self.job_of(&b), input_bytes(&b));
                let key = b.dest_va;
                // `VICTORY_HW_RT_REFIT_EVERY`: an in-place refit of a BLAS
                // that is there (not waiting) on a frame not its own is not
                // given; the structure stays as it is.
                if let Some(given) = given.as_mut()
                    && job == BlasJob::Refit
                    && b.source_va == key
                    && b.postbuild.is_empty()
                    && !waiting.contains(key)
                    && !taken.contains_key(&key)
                {
                    if !refit_due(frame, given.get(&key).copied(), key, every) {
                        CUTS[0].fetch_add(1, Ordering::Relaxed);
                        continue;
                    }
                    given.insert(key, frame);
                    CUTS[1].fetch_add(1, Ordering::Relaxed);
                }
                if let Some(&at) = taken.get(&key) {
                    // Taken from the backlog just now: the newer request
                    // in its place.
                    go[at] = (b, job, bytes);
                    fresh[at] = true;
                    continue;
                }
                if waiting.contains(key) {
                    if b.postbuild.is_empty() {
                        waiting.push(key, b, job, bytes);
                        continue;
                    }
                    waiting.remove(key);
                    moved = true;
                }
                if !b.postbuild.is_empty() {
                    budget.force(job, bytes);
                    BUDGET[5].fetch_add(1, Ordering::Relaxed);
                    go.push((b, job, bytes));
                    fresh.push(true);
                } else if budget.admit(job, bytes) {
                    go.push((b, job, bytes));
                    fresh.push(true);
                } else {
                    let i = match job {
                        BlasJob::Build => 0,
                        BlasJob::Rehydrate => 1,
                        BlasJob::Refit => 2,
                    };
                    BUDGET[i].fetch_add(1, Ordering::Relaxed);
                    budget.deferred += 1;
                    moved |= waiting.push(key, b, job, bytes);
                }
            }
            BUDGET[8].fetch_max(waiting.len() as u64, Ordering::Relaxed);
            {
                let mut lru = self.lru.lock().unwrap_or_else(|e| e.into_inner());
                if !lru.rebuilding.is_empty() {
                    for (b, ..) in &go {
                        if lru.rebuilding.remove(&b.dest_va) {
                            LRU[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            moved
        };
        // `VICTORY_HW_RT_DECODE_SETTLE`: builds that decode title memory on
        // the CPU before what was asked ahead of them landed there wait.
        if decode_settle() && !go.is_empty() {
            let (kept, held) = self.settle_go(list, frame, go, &fresh);
            go = kept;
            if !held.is_empty() {
                let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                for (b, job, bytes) in held {
                    q.budget.give_back(job, bytes);
                    // A newer request that came meanwhile keeps its place.
                    if !q.waiting.contains(b.dest_va) {
                        q.waiting.push(b.dest_va, b, job, bytes);
                    }
                }
                moved = true;
            }
        }
        if moved {
            // The remap table masks those waiting, names those built.
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        if go.is_empty() {
            return;
        }
        let bytes: Vec<u64> = go.iter().map(|g| g.2).collect();
        let parts = chunks(&bytes, CHUNK_BUILDS, CHUNK_BYTES);
        let count = parts.len();
        let mut go = go.into_iter();
        for (k, r) in parts.into_iter().enumerate() {
            let chunk: Vec<(OwnedBuild, BlasJob, u64)> = go.by_ref().take(r.len()).collect();
            BUDGET[4].fetch_add(1, Ordering::Relaxed);
            // A marker before each chunk (diagnostics, `VICTORY_D3D12_DRED=1`):
            // a device removal among the structure builds names it (#3706).
            #[cfg(feature = "diagnostics")]
            {
                let n = |j: BlasJob| chunk.iter().filter(|c| c.1 == j).count();
                let (builds, rehydrates, refits) = (n(BlasJob::Build), n(BlasJob::Rehydrate), n(BlasJob::Refit));
                let mb = chunk.iter().map(|c| c.2).sum::<u64>() as f64 / (1 << 20) as f64;
                let first = chunk.first().map_or(0, |c| c.0.dest_va);
                list.note_op(|| {
                    format!(
                        "hardware RT: BLAS chunk {} of {count}: {builds} builds, {rehydrates} rehydrates, {refits} \
                         refits, {mb:.1} MB inputs, first {first:#x}",
                        k + 1
                    )
                });
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = (k, count);
            let builds: Vec<OwnedBuild> = chunk.into_iter().map(|c| c.0).collect();
            self.execute_blas_batch(list, bound, &builds);
        }
    }

    /// A copy (or compaction) from `src` to `dest`: a build of `src` that
    /// waits is given now, before it; one of `dest` is dropped (the copy
    /// replaces it).
    fn copy_waiting(&self, list: &HostList, bound: &mut bool, dest: u64, src: u64) {
        let (from, dropped) = {
            let mut q = self.queue.lock().unwrap_or_else(|e| e.into_inner());
            let from = q.waiting.remove(src);
            if let Some((_, job, bytes)) = &from {
                q.budget.force(*job, *bytes);
                BUDGET[5].fetch_add(1, Ordering::Relaxed);
            }
            (from, q.waiting.remove(dest).is_some())
        };
        if from.is_some() || dropped {
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        if let Some((b, _, _)) = from {
            // `VICTORY_HW_RT_DECODE_SETTLE`: one held for its inputs goes
            // now all the same (the copy needs it).
            if decode_settle() && self.settling.lock().unwrap_or_else(|e| e.into_inner()).remove(&src).is_some() {
                SETTLE[4].fetch_add(1, Ordering::Relaxed);
            }
            BUDGET[4].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hardware RT: BLAS chunk for a copy: 1 waiting build {src:#x} (to {dest:#x})"));
            self.execute_blas_batch(list, bound, std::slice::from_ref(&b));
        }
    }

    /// `bound`: set when it bound a pipeline of its own (the sanitising
    /// copies; the title's is set again before its next dispatch).
    fn execute_blas_batch(&self, list: &HostList, bound: &mut bool, builds: &[OwnedBuild]) {
        let _span = crate::timeline::span("hwrt: BLAS batch");
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        let started = std::time::Instant::now();
        let mut stage: Vec<u8> = Vec::new();
        let mut work = Work::default();
        let mut prepared: Vec<PreparedBlas<'_>> = Vec::with_capacity(builds.len().min(64));

        for b in builds {
            if b.dest_va == 0 || b.is_tlas {
                continue;
            }
            let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
            let mut flags = pc_build_flags(b.flags, want_compaction);
            let was_update_req = (flags.0 as u32
                & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32)
                != 0;
            // Clear PERFORM_UPDATE during geometry preparation; `flush_blas_batch`
            // re-enables it only when DXR 1.1 flag/topology parity is verified.
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
            // Refittable (what `VICTORY_HW_RT_MASK` calls dynamic): asked as
            // such, or an update asked (`flush_blas_batch` adds ALLOW_UPDATE).
            let dynamic = was_update_req
                || flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 != 0;
            if !was_update_req {
                note_blas_census(b, flags.0, dynamic);
            }
            flags.0 = blas_trace_flags(flags.0, dynamic, fast_trace());

            let mut host_geoms: Vec<D3D12_RAYTRACING_GEOMETRY_DESC> =
                Vec::with_capacity(b.geometries.len());
            let mut topology: Vec<u64> = Vec::with_capacity(b.geometries.len());
            let mut patches: Vec<(usize, u8)> = Vec::new();
            // `VICTORY_HW_RT_STATIC_RECHECK` / `_BOUNDS`: what a static one
            // decoded, from where.
            let mut seen = Seen { track: !dynamic && static_recheck(), ..Seen::default() };

            // Every geometry of the title's keeps its place (`GeometryIndex`):
            // one that cannot be given is given inactive.
            for g in &b.geometries {
                let gi = host_geoms.len();
                match *g {
                    OwnedGeometry::Triangles { flags: gflags, index_buffer, .. } => {
                        match self.prepare_triangles(list, &list4, bound, b, g, &mut stage, &mut work, was_update_req, &mut seen) {
                            Some((desc, staged)) => {
                                for (bit, kind) in [(1u8, 1u8), (2, 2), (4, 3)] {
                                    if staged & bit != 0 {
                                        patches.push((gi, kind));
                                    }
                                }
                                // SAFETY: a `TRIANGLES` descriptor of ours.
                                let indexed = unsafe { desc.Anonymous.Triangles.IndexCount } != 0;
                                host_geoms.push(desc);
                                topology.push(if indexed { index_buffer } else { 0 });
                            }
                            None => {
                                host_geoms.push(self.inactive_geometry(true, gflags));
                                topology.push(0);
                            }
                        }
                    }
                    OwnedGeometry::Aabbs { flags: gflags, count, start_address, stride } => {
                        let desc = self
                            .prepare_aabbs(list, gflags, count, start_address, stride)
                            .unwrap_or_else(|| self.inactive_geometry(false, gflags));
                        host_geoms.push(desc);
                        topology.push(0);
                    }
                }
            }

            if static_recheck() {
                let mut book = self.statics.lock().unwrap_or_else(|e| e.into_inner());
                if seen.track {
                    book.track(b.dest_va, std::mem::take(&mut seen.pieces), crate::frame::current(), b.is_rehydrate);
                } else {
                    book.forget(b.dest_va);
                }
            }
            if !dynamic
                && bounds_log()
                && let Some(aabb) = seen.bounds
            {
                BOUNDS.lock().unwrap_or_else(|e| e.into_inner()).note(BoundsEntry {
                    key: b.dest_va,
                    rehydrate: b.is_rehydrate,
                    decoded: seen.decoded,
                    geometries: b.geometries.len() as u32,
                    aabb,
                });
            }

            // `VICTORY_HW_RT_DUP_ANYHIT`, `VICTORY_HW_RT_FORCE_OPAQUE`: at
            // every build and refit alike (a refit's geometry keys match).
            let (dup, opaque) = (dup_anyhit(), force_opaque());
            if dup || opaque.is_some() {
                for d in &mut host_geoms {
                    d.Flags = D3D12_RAYTRACING_GEOMETRY_FLAGS(
                        geometry_flags(d.Flags.0 as u32, dynamic, dup, opaque) as i32,
                    );
                }
            }

            if !host_geoms.is_empty() {
                prepared.push(PreparedBlas {
                    dest_va: b.dest_va,
                    source_va: b.source_va,
                    was_update_req,
                    flags,
                    geoms: host_geoms,
                    topology,
                    patches,
                    postbuild: &b.postbuild,
                });
                // Cap per-chunk staging buffer at 16 MiB so large initial rehydrate
                // batches stay friendly to upload-chunk pooling.
                if stage.len() >= (16 << 20) {
                    self.flush_blas_batch(list, &list4, &mut stage, &mut prepared, &mut work);
                }
            }
        }
        self.flush_blas_batch(list, &list4, &mut stage, &mut prepared, &mut work);
        STATS[12].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
    }

    /// A procedural geometry as the build is given it, `None` if it cannot be.
    fn prepare_aabbs(
        &self,
        list: &HostList,
        gflags: u32,
        count: u64,
        start_address: u64,
        stride: u64,
    ) -> Option<D3D12_RAYTRACING_GEOMETRY_DESC> {
        if start_address == 0 || count == 0 || stride < 24 {
            return None;
        }
        let bytes = count.saturating_mul(stride);
        let sh = crate::shadow::find(start_address, bytes)?;
        sh.refresh(list, start_address, bytes);
        sh.rt_reads();
        CUTS[2].fetch_add(bytes, Ordering::Relaxed);
        list.keep(&sh.buffer);
        let host_aabb = sh.gpu(start_address);
        if host_aabb == 0 || !host_aabb.is_multiple_of(8) {
            return None;
        }
        Some(D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                    AABBCount: count,
                    AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                        StartAddress: host_aabb,
                        StrideInBytes: stride,
                    },
                },
            },
        })
    }

    /// A triangle geometry as the build is given it, and which of its
    /// addresses are offsets into `stage` (bits: 1 vertices, 2 indices, 4
    /// transform); `None` if it cannot be given. Indices are in range of the
    /// vertex count given and positions sane whatever the title's buffers
    /// hold: decoded on the CPU with [`sane_triangle`] / [`sane_position`],
    /// else copied on the card (`clamp_ib`, `copy_vb`) at every build and
    /// refit.
    #[allow(clippy::too_many_arguments)]
    fn prepare_triangles(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        bound: &mut bool,
        b: &OwnedBuild,
        g: &OwnedGeometry,
        stage: &mut Vec<u8>,
        work: &mut Work,
        was_update_req: bool,
        seen: &mut Seen,
    ) -> Option<(D3D12_RAYTRACING_GEOMETRY_DESC, u8)> {
        let OwnedGeometry::Triangles {
            flags: gflags,
            transform3x4,
            index_format,
            vertex_format,
            index_count,
            vertex_count,
            index_buffer,
            vertex_buffer,
            vertex_stride,
        } = *g
        else {
            return None;
        };
        if vertex_buffer == 0 || vertex_count == 0 {
            return None;
        }
        let mut staged = 0u8;
        // Bit 15 of StrideInBytes is title's winding-flip flag
        // for meshlet index buffers (`LoadTriangles`: `s14 >> 15`).
        let flip_winding = (vertex_stride & 0x8000) != 0;
        let actual_stride = vertex_stride & 0x7FFF;

        // Where the vertices come from: decoded into `stage` (sane already),
        // or the title's buffer on the card.
        let (mut vfmt, mut host_vb, mut vstride, vb_staged) = if vertex_format == TITLE_QUANT24_VFMT {
            let bounds = bounds_log().then_some(&mut seen.bounds);
            let Some((vb_off, bias, scale, swizzle, first_pos)) =
                decode_title_quant24_vb(vertex_buffer, vertex_count, actual_stride, stage, bounds)
            else {
                static BAD_Q24: AtomicU64 = AtomicU64::new(0);
                if BAD_Q24.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        rehydrate = b.is_rehydrate,
                        dest = format_args!("{:#x}", b.dest_va),
                        vb = format_args!("{vertex_buffer:#x}"),
                        vertex_count,
                        actual_stride,
                        "hwrt: failed to decode the title's quant24 VB; geometry given inactive"
                    );
                }
                return None;
            };
            seen.decoded += 1;
            if seen.track {
                // The bytes the decode read: header and vertices
                // (`decode_title_quant24_vb`'s stride rule).
                let vbytes = u64::from(vertex_count - 1).saturating_mul(actual_stride.max(8)).saturating_add(8);
                seen.pieces.extend(piece_of(vertex_buffer - 0x20, vbytes + 0x20, PieceKind::Vertices));
            }
            STATS[15].fetch_add(u64::from(vertex_count) * 12, Ordering::Relaxed);
            let qn = STATS[8].fetch_add(1, Ordering::Relaxed);
            if qn < 6 {
                tracing::debug!(
                    idx = qn,
                    rehydrate = b.is_rehydrate,
                    dest = format_args!("{:#x}", b.dest_va),
                    vcount = vertex_count,
                    swizzle,
                    bias = ?bias,
                    scale = ?scale,
                    v0 = ?first_pos,
                    "hwrt: decoded the title's quant24 3D vertex buffer"
                );
            }
            staged |= 1;
            (DXGI_FORMAT_R32G32B32_FLOAT, vb_off, 12u64, true)
        } else {
            let vfmt = pc_vertex_format(vertex_format);
            let Some(valign) = dxr_vertex_align(vfmt) else {
                static BAD_FMT: AtomicU64 = AtomicU64::new(0);
                if BAD_FMT.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        console_fmt = vertex_format,
                        pc_fmt = vfmt.0,
                        rehydrate = b.is_rehydrate,
                        "hwrt: unsupported BLAS vertex format; geometry given inactive"
                    );
                }
                return None;
            };
            let fmt_sz = format_bytes(vfmt);
            let vstride = if actual_stride != 0 { actual_stride } else { fmt_sz };
            let vbytes = u64::from(vertex_count.saturating_sub(1))
                .saturating_mul(vstride)
                .saturating_add(fmt_sz.max(vstride))
                .max(16);
            let sh = crate::shadow::find(vertex_buffer, vbytes)?;
            sh.refresh(list, vertex_buffer, vbytes);
            sh.rt_reads();
            CUTS[2].fetch_add(vbytes, Ordering::Relaxed);
            list.keep(&sh.buffer);
            let host_vb = sh.gpu(vertex_buffer);
            if host_vb == 0 || !host_vb.is_multiple_of(valign) || !vstride.is_multiple_of(valign) {
                return None;
            }
            (vfmt, host_vb, vstride, false)
        };

        let (host_ib, icount, ifmt_eff, vcount_eff) = if index_format == TITLE_MESHLET_IFMT {
            if index_buffer == 0 || index_count < 3 {
                return None;
            }
            // Decoded on the CPU: triangles out of range are `0,0,0`
            // ([`sane_triangle`]).
            let decoded = if !b.is_rehydrate {
                // Dynamic/skinned BLASes rebuild every frame with the same
                // immutable meshlet IB: cache the decoded buffer once.
                self.cached_meshlet_ib(list, index_buffer, index_count, vertex_count, flip_winding).map(
                    |(va, n, piece)| {
                        // What the cached decode was made from, as it was then.
                        if seen.track {
                            seen.pieces.extend(piece);
                        }
                        (va, n)
                    },
                )
            } else {
                // Static rehydrated BLASes are built once: pack into the
                // shared batch upload chunk without allocating per-mesh buffers.
                decode_title_meshlet_ib(index_buffer, index_count, vertex_count, flip_winding, stage).map(
                    |(off, n, extent)| {
                        STATS[9].fetch_add(1, Ordering::Relaxed);
                        STATS[15].fetch_add(u64::from(n) * 2, Ordering::Relaxed);
                        staged |= 2;
                        if seen.track {
                            seen.pieces.extend(piece_of(index_buffer & !3, extent, PieceKind::Indices));
                        }
                        (off, n)
                    },
                )
            };
            let Some((ib, decoded_icount)) = decoded else {
                static BAD_MIB: AtomicU64 = AtomicU64::new(0);
                if BAD_MIB.fetch_add(1, Ordering::Relaxed) < 16 {
                    tracing::warn!(
                        rehydrate = b.is_rehydrate,
                        dest = format_args!("{:#x}", b.dest_va),
                        ib = format_args!("{index_buffer:#x}"),
                        index_count,
                        vertex_count,
                        "hwrt: failed to decode title meshlet IB; geometry given inactive"
                    );
                }
                return None;
            };
            (ib, decoded_icount, DXGI_FORMAT_R16_UINT, vertex_count)
        } else {
            let ifmt = pc_index_format(index_format);
            if index_count > 0 || (index_buffer != 0 && ifmt != DXGI_FORMAT_UNKNOWN) {
                if index_buffer == 0
                    || index_count < 3
                    || !matches!(ifmt, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT)
                {
                    return None;
                }
                let icount = (index_count / 3) * 3;
                let isize = if ifmt == DXGI_FORMAT_R16_UINT { 2u64 } else { 4u64 };
                let ibytes = u64::from(icount).saturating_mul(isize).max(4);
                let sh = crate::shadow::find(index_buffer, ibytes)?;
                sh.refresh(list, index_buffer, ibytes);
                sh.rt_reads();
                CUTS[3].fetch_add(ibytes, Ordering::Relaxed);
                list.keep(&sh.buffer);
                let host_ib = sh.gpu(index_buffer);
                if host_ib == 0 || !host_ib.is_multiple_of(isize) {
                    return None;
                }
                let mut eff_vc = vertex_count;
                // Shared terrain/patch pools sometimes pass a sub-patch
                // `vertex_count` smaller than `max_idx + 1`: widen the vertex
                // count when the same shadow buffer covers it. What the CPU
                // reads is a hint only (a buffer it cannot read, or one the
                // card writes, may hold other indices): the indices the build
                // reads are clamped on the card against the count given.
                let ib_key = (index_buffer, icount, ifmt.0);
                let cached_max = if was_update_req {
                    self.validated_ibs.read().unwrap_or_else(|e| e.into_inner()).get(&ib_key).copied()
                } else {
                    None
                };
                let scanned_max = if let Some(m) = cached_max {
                    Some(m)
                } else if let Some(ib) = title_bytes(index_buffer, ibytes) {
                    // (`ibytes` is 4 at least.)
                    let ib = &ib[..(u64::from(icount) * isize) as usize];
                    let m: u32 = if ifmt == DXGI_FORMAT_R16_UINT {
                        ib.chunks_exact(2).map(|c| u32::from(u16::from_le_bytes([c[0], c[1]]))).max().unwrap_or(0)
                    } else {
                        ib.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).max().unwrap_or(0)
                    };
                    if !b.is_rehydrate {
                        let mut vibs = self.validated_ibs.write().unwrap_or_else(|e| e.into_inner());
                        noted(ib_key.0);
                        vibs.insert(ib_key, m);
                    }
                    Some(m)
                } else {
                    None
                };
                if let Some(max_idx) = scanned_max
                    && max_idx >= vertex_count
                {
                    let exp_vc = max_idx.saturating_add(1);
                    let exp_bytes = u64::from(max_idx)
                        .saturating_mul(vstride)
                        .saturating_add(format_bytes(vfmt).max(vstride));
                    if !vb_staged
                        && let Some(sh_exp) = crate::shadow::find(vertex_buffer, exp_bytes)
                        && sh_exp.gpu(vertex_buffer) == host_vb
                    {
                        sh_exp.refresh(list, vertex_buffer, exp_bytes);
                        sh_exp.rt_reads();
                        list.keep(&sh_exp.buffer);
                        eff_vc = exp_vc;
                        TRACE_CENSUS[22].fetch_add(1, Ordering::Relaxed);
                    } else {
                        // Before, the whole geometry was left out (and those
                        // after it took its `GeometryIndex`): now only its
                        // triangles past the vertex count degenerate.
                        SANITY[3].fetch_add(1, Ordering::Relaxed);
                        static OOB_IB: AtomicU64 = AtomicU64::new(0);
                        if OOB_IB.fetch_add(1, Ordering::Relaxed) < 16 {
                            tracing::warn!(
                                rehydrate = b.is_rehydrate,
                                dest = format_args!("{:#x}", b.dest_va),
                                console_ifmt = index_format,
                                vertex_count,
                                icount,
                                max_idx,
                                "hwrt: BLAS index past the vertex count; those triangles degenerate"
                            );
                        }
                    }
                }
                // The build's indices: the title's copied on the card, each
                // triangle naming a vertex at or past `eff_vc` made `0,0,0`.
                let tris = icount / 3;
                if tris > SANITIZE_MOST {
                    return None;
                }
                let dst = self.work(list, work, u64::from(tris) * 12)?;
                CUTS[5].fetch_add(u64::from(tris) * 12, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                list.note_op(|| format!("hardware RT: index clamp, {tris} triangles, {eff_vc} vertices"));
                self.sanitize(list4, &self.clamp_ib_pso, host_ib, dst, tris, eff_vc, u32::from(isize == 4));
                *bound = true;
                SANITY[0].fetch_add(1, Ordering::Relaxed);
                (dst, icount, DXGI_FORMAT_R32_UINT, eff_vc)
            } else {
                let vc = (vertex_count / 3) * 3;
                if vc < 3 {
                    return None;
                }
                (0, 0, DXGI_FORMAT_UNKNOWN, vc)
            }
        };

        // Float positions from the title's buffer: copied on the card with
        // those not finite or farther than 1e10 made NaN (an inactive
        // triangle). Packed formats cannot hold such values.
        if !vb_staged && matches!(vfmt, DXGI_FORMAT_R32G32B32_FLOAT | DXGI_FORMAT_R32G32_FLOAT) {
            if vcount_eff > SANITIZE_MOST {
                return None;
            }
            let dst = self.work(list, work, u64::from(vcount_eff) * 12)?;
            CUTS[5].fetch_add(u64::from(vcount_eff) * 12, Ordering::Relaxed);
            let components = if vfmt == DXGI_FORMAT_R32G32B32_FLOAT { 3 } else { 2 };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("hardware RT: vertex copy, {vcount_eff} vertices"));
            self.sanitize(list4, &self.copy_vb_pso, host_vb, dst, vcount_eff, vstride as u32, components);
            *bound = true;
            SANITY[1].fetch_add(1, Ordering::Relaxed);
            (vfmt, host_vb, vstride) = (DXGI_FORMAT_R32G32B32_FLOAT, dst, 12);
        }

        let host_tx = if transform3x4 != 0 {
            if let Some(sh) = crate::shadow::find(transform3x4, 48) {
                sh.refresh(list, transform3x4, 48);
                sh.rt_reads();
                CUTS[4].fetch_add(48, Ordering::Relaxed);
                list.keep(&sh.buffer);
                let tx = sh.gpu(transform3x4);
                if tx.is_multiple_of(16) {
                    tx
                } else if let Some(slice) = title_bytes(transform3x4, 48) {
                    let tx_off = align_stage(stage);
                    if seen.track {
                        seen.pieces.push(Piece { at: transform3x4, len: 48, kind: PieceKind::Transform, hash: hash_bytes(&slice) });
                    }
                    stage.extend_from_slice(&slice);
                    staged |= 4;
                    tx_off
                } else {
                    0
                }
            } else {
                0
            }
        } else {
            0
        };

        Some((
            D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(gflags as i32),
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                    Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                        Transform3x4: host_tx,
                        IndexFormat: ifmt_eff,
                        VertexFormat: vfmt,
                        IndexCount: icount,
                        VertexCount: vcount_eff,
                        IndexBuffer: host_ib,
                        VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                            StartAddress: host_vb,
                            StrideInBytes: vstride,
                        },
                    },
                },
            },
            staged,
        ))
    }

    /// `bound`: set when it bound a pipeline of its own (the title's are set
    /// again before its next dispatch, `crate::list::external`).
    fn execute_build(&self, list: &HostList, bound: &mut bool, b: &OwnedBuild) {
        if !b.is_tlas {
            self.execute_blas_batch(list, bound, std::slice::from_ref(b));
            return;
        }
        let _span = crate::timeline::span("hwrt: TLAS build");
        let Ok(list4) = list.list.cast::<ID3D12GraphicsCommandList4>() else {
            return;
        };
        if b.dest_va == 0 {
            return;
        }
        let started = std::time::Instant::now();
        let want_compaction = b.postbuild.iter().any(|&(_, kind)| kind == 0);
        let mut flags = pc_build_flags(b.flags, want_compaction);
        note_tlas_census(flags.0, b.num_descs);
        flags.0 = tlas_trace_flags(flags.0, fast_trace());
        let uav_barrier = D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            ..Default::default()
        };
        {
            // --- TLAS BUILD ---
            // Always perform full TLAS rebuild (fast on RT cores, avoids stale
            // instance-count / source-mismatch hazards).
            flags.0 &= !D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0;
            let allow_update =
                (flags.0 & D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0) != 0;

            let n = b.num_descs;
            let mut host_inst_va = 0u64;
            let mut dst_inst_used: Option<ID3D12Resource> = None;
            if n > 0 && b.instance_descs_va != 0 {
                let ibytes = u64::from(n) * 64;
                let Some(src_shadow) = crate::shadow::find(b.instance_descs_va, ibytes) else {
                    tracing::warn!(
                        va = format_args!("{:#x}", b.instance_descs_va),
                        n,
                        "hwrt: TLAS InstanceDescs shadow not found"
                    );
                    return;
                };
                src_shadow.refresh(list, b.instance_descs_va, ibytes);
                src_shadow.rt_reads();
                CUTS[4].fetch_add(ibytes, Ordering::Relaxed);
                list.keep(&src_shadow.buffer);
                let src_gpu = src_shadow.gpu(b.instance_descs_va);
                let src_bias = (src_gpu & 15) as u32;
                let src_aligned = src_gpu & !15;

                // Instances of this build's own: another list's remap, or
                // another execution of this one in flight, never writes them.
                let Some((dst_inst_buf, _)) = self.lease(list, ibytes) else {
                    return;
                };
                // Snapshot-at-submit hash table of all currently live BLAS mappings!
                // Rebuilt in cached CPU RAM only when `as_map_version` changes and
                // sequentially copied into the upload chunk (zero WC memory reads).
                let approx_blas = self.queue.lock().unwrap_or_else(|e| e.into_inner()).waiting.len()
                    + self.lru.lock().unwrap_or_else(|e| e.into_inner()).evicted.len()
                    + self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
                let cap = ((approx_blas + 1024) * 2).next_power_of_two().max(4096) as u32;
                let table_bytes = u64::from(cap) * 16;
                let tlas_va = b.dest_va;
                // The marks of the BLASes its instances name (#3706): a
                // word per slot, copied back, read when the list is reset.
                let Some((used_buf, used_va)) = self.lease(list, u64::from(cap) * 4) else {
                    return;
                };
                let Some((readback, rb_bucket)) = self.readback(u64::from(cap) * 4) else {
                    return;
                };
                let given: Arc<Mutex<Option<Arc<BlasRefs>>>> = Arc::new(Mutex::new(None));
                let given_fill = given.clone();
                let Some(table_buf) = list.plane_upload(table_bytes, (0, 0), move |dst_ptr| {
                    let Some(mgr) = manager() else { return };
                    let t0 = std::time::Instant::now();
                    let refs = mgr.fill_blas_table(cap, dst_ptr as *mut [u64; 2]);
                    *given_fill.lock().unwrap_or_else(|e| e.into_inner()) = Some(refs.clone());
                    // The TLAS keeps the BLASes the table names until its
                    // next build (those its builds in flight name are
                    // retired, past them).
                    let tlas = {
                        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
                        map.get(&tlas_va).filter(|e| e.kind == AsKind::Tlas).cloned()
                    };
                    let old = match &tlas {
                        Some(tlas) => tlas.refs.lock().unwrap_or_else(|e| e.into_inner()).replace(refs),
                        None => Some(refs),
                    };
                    drop(tlas);
                    if let Some(old) = old {
                        retire(old);
                    }
                    STATS[13].fetch_add(t0.elapsed().as_micros() as u64, Ordering::Relaxed);
                }) else {
                    return;
                };
                list.keep(&table_buf);
                let stamp = self.lru.lock().unwrap_or_else(|e| e.into_inner()).submit(crate::frame::current());
                list.keep(&readback);
                list.hold(Box::new(Feedback { stamp, cap, readback: Some(readback.clone()), bucket: rb_bucket, table: given }));

                let stats_buf = {
                    let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    list.keep(&pool.stats);
                    pool.stats.clone()
                };

                // Run GPU instance-VA remapping compute shader right before TLAS build.
                let params: [u32; 5] = [n, cap - 1, src_bias, stamp, u32::from(census())];
                #[cfg(feature = "diagnostics")]
                list.note_op(|| format!("hardware RT: instance remap, {n} instances (table {cap})"));
                let inst_to_read = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                            pResource: unsafe { std::mem::transmute_copy(&dst_inst_buf) },
                            Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                            StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            StateAfter: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                        }),
                    },
                };
                // SAFETY: open list, live buffers kept on list, the title's binding is set again after it (`bound`).
                unsafe {
                    list4.ResourceBarrier(std::slice::from_ref(&uav_barrier));
                    list4.SetComputeRootSignature(&self.remap_root);
                    list4.SetPipelineState(&self.remap_pso);
                    list4.SetComputeRoot32BitConstants(0, 5, params.as_ptr().cast(), 0);
                    list4.SetComputeRootShaderResourceView(1, src_aligned);
                    list4.SetComputeRootShaderResourceView(2, table_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(3, dst_inst_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(4, stats_buf.GetGPUVirtualAddress());
                    list4.SetComputeRootUnorderedAccessView(5, used_va);
                    list4.Dispatch(n.div_ceil(64), 1, 1);
                    list4.ResourceBarrier(&[
                        inst_to_read,
                        crate::host::transition(
                            &used_buf,
                            D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        ),
                    ]);
                    list4.CopyBufferRegion(&readback, 0, &used_buf, 0, u64::from(cap) * 4);
                    list4.ResourceBarrier(&[crate::host::transition(
                        &used_buf,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                    host_inst_va = dst_inst_buf.GetGPUVirtualAddress();
                }
                *bound = true;
                dst_inst_used = Some(dst_inst_buf);
            }

            let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
                Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
                Flags: flags,
                NumDescs: if host_inst_va != 0 { n } else { 0 },
                DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
                Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                    InstanceDescs: host_inst_va,
                },
            };
            let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
            // SAFETY: valid inputs and out pointer.
            unsafe { self.device5.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
            let Some((_, scratch_va)) = self.lease(list, info.ScratchDataSizeInBytes) else {
                return;
            };
            let Some(dest_as) = self.alloc_or_reuse_as(
                b.dest_va,
                AsKind::Tlas,
                info.ResultDataMaxSizeInBytes,
                allow_update,
                flags.0,
                0,
                Vec::new(),
                inputs.NumDescs,
                false,
            ) else {
                return;
            };
            list.keep(&dest_as.buffer);

            // SAFETY: open list, live resources kept on list.
            unsafe {
                list4.BuildRaytracingAccelerationStructure(
                    &D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                        DestAccelerationStructureData: dest_as.gpu_va,
                        Inputs: inputs,
                        SourceAccelerationStructureData: 0,
                        ScratchAccelerationStructureData: scratch_va,
                    },
                    None,
                );
                if let Some(ref dst_inst_buf) = dst_inst_used {
                    let inst_to_uav = D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(
                                D3D12_RESOURCE_TRANSITION_BARRIER {
                                    pResource: std::mem::transmute_copy(dst_inst_buf),
                                    Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                    StateBefore: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                    StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                },
                            ),
                        },
                    };
                    list4.ResourceBarrier(&[uav_barrier, inst_to_uav]);
                } else {
                    list4.ResourceBarrier(&[uav_barrier]);
                }
            }
            self.emit_postbuild(list, &list4, dest_as.gpu_va, info.ResultDataMaxSizeInBytes, &b.postbuild);
            STATS[13].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
            let tlas_n = STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
            // The card's counts are copied back at every TLAS build (32
            // bytes): the 5 s line reads its instances masked for a BLAS
            // not built yet (`report_line`).
            {
                let (remap_matched, remap_missed, first_missed_blas) = {
                    let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((ref rb, ptr)) = pool.stats_rb {
                        // Zero-stall read of the previously completed snapshot,
                        // then queue a fresh GPU copy of `pool.stats` for the next log.
                        // SAFETY: persistently mapped 256-byte readback buffer.
                        let words = unsafe { std::slice::from_raw_parts(ptr, 4) };
                        let matched = words[0];
                        let missed = words[1];
                        let miss_va = u64::from(words[2]) | (u64::from(words[3]) << 32);
                        list.keep(&pool.stats);
                        list.keep(rb);
                        let to_src = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                    },
                                ),
                            },
                        };
                        let to_uav = D3D12_RESOURCE_BARRIER {
                            Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                                Transition: std::mem::ManuallyDrop::new(
                                    D3D12_RESOURCE_TRANSITION_BARRIER {
                                        pResource: unsafe { std::mem::transmute_copy(&pool.stats) },
                                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                    },
                                ),
                            },
                        };
                        // SAFETY: open list, buffers kept on list.
                        unsafe {
                            list4.ResourceBarrier(&[to_src]);
                            // With the census (`VICTORY_HW_RT_CENSUS=1`) its
                            // 13 words after the first 32 bytes too.
                            list4.CopyBufferRegion(rb, 0, &pool.stats, 0, if census() { 96 } else { 32 });
                            list4.ResourceBarrier(&[to_uav]);
                        }
                        (matched, missed, miss_va)
                    } else {
                        (0, 0, 0)
                    }
                };
                if !(tlas_n <= 5 || tlas_n.is_multiple_of(600)) {
                    return;
                }
                let live = self.as_map.read().unwrap_or_else(|e| e.into_inner()).len();
                tracing::info!(
                    tlas_builds = tlas_n,
                    blas_builds = STATS[0].load(Ordering::Relaxed),
                    blas_refits = STATS[1].load(Ordering::Relaxed),
                    blas_update_fb = STATS[10].load(Ordering::Relaxed),
                    blas_waves = STATS[11].load(Ordering::Relaxed),
                    blas_prep_ms = STATS[12].load(Ordering::Relaxed) / 1000,
                    tlas_prep_ms = STATS[13].load(Ordering::Relaxed) / 1000,
                    rehydrates = STATS[3].load(Ordering::Relaxed),
                    copies = STATS[4].load(Ordering::Relaxed),
                    evictions = STATS[5].load(Ordering::Relaxed),
                    tlas_hits = STATS[6].load(Ordering::Relaxed),
                    tlas_misses = STATS[7].load(Ordering::Relaxed),
                    q24_vbs = STATS[8].load(Ordering::Relaxed),
                    meshlet_ibs = STATS[9].load(Ordering::Relaxed),
                    remap_matched,
                    remap_missed,
                    first_missed_blas = format_args!("{first_missed_blas:#x}"),
                    live_as = live,
                    instances = inputs.NumDescs,
                    dest_va = format_args!("{:#x}", b.dest_va),
                    "hwrt: built native DXR TLAS"
                );
            }
        }
    }

    fn emit_postbuild(
        &self,
        list: &HostList,
        list4: &ID3D12GraphicsCommandList4,
        as_gpu_va: u64,
        told: u64,
        descs: &[(u64, u32)],
    ) {
        if descs.is_empty() {
            return;
        }
        let pb_buf = {
            let pool = self.pool.lock().unwrap_or_else(|e| e.into_inner());
            list.keep(&pool.postbuild);
            pool.postbuild.clone()
        };
        for &(dest_va, info_type) in descs {
            if dest_va == 0 {
                continue;
            }
            let (pc_type, bytes) = match postbuild_answer(info_type, told) {
                PostbuildAnswer::Skip => continue,
                PostbuildAnswer::Size(size) => {
                    let Some(sh) = crate::shadow::find(dest_va, 8) else {
                        continue;
                    };
                    sh.refresh(list, dest_va, 8);
                    sh.gpu_writes(list, dest_va, 8);
                    list.keep(&sh.buffer);
                    // SAFETY: live buffer.
                    let at = unsafe { sh.buffer.GetGPUVirtualAddress() } + sh.offset(dest_va);
                    let words = [(0u64, size as u32), (4, (size >> 32) as u32)].map(|(k, v)| {
                        D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: at + k, Value: v }
                    });
                    // SAFETY: open list; the shadow buffer is written by
                    // copies here as below (common state, promoted).
                    unsafe { list4.WriteBufferImmediate(2, words.as_ptr(), None) };
                    #[cfg(feature = "diagnostics")]
                    note_answer(if info_type == 0 { "compacted" } else { "current" }, [size, 0, 0]);
                    continue;
                }
                PostbuildAnswer::Host(t, bytes) => (t, bytes),
            };
            let Some(sh) = crate::shadow::find(dest_va, bytes) else {
                continue;
            };
            sh.refresh(list, dest_va, bytes);
            sh.gpu_writes(list, dest_va, bytes);
            list.keep(&sh.buffer);
            let pb_desc = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                // SAFETY: live resource.
                DestBuffer: unsafe { pb_buf.GetGPUVirtualAddress() },
                InfoType: pc_type,
            };
            let to_src = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: unsafe { std::mem::transmute_copy(&pb_buf) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        StateAfter: D3D12_RESOURCE_STATE_COPY_SOURCE,
                    }),
                },
            };
            let to_uav = D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        pResource: unsafe { std::mem::transmute_copy(&pb_buf) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: D3D12_RESOURCE_STATE_COPY_SOURCE,
                        StateAfter: D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    }),
                },
            };
            // SAFETY: open list, live buffers kept on list.
            unsafe {
                list4.EmitRaytracingAccelerationStructurePostbuildInfo(&pb_desc, &[as_gpu_va]);
                list4.ResourceBarrier(&[to_src]);
                list4.CopyBufferRegion(&sh.buffer, sh.offset(dest_va), &pb_buf, 0, bytes);
                list4.ResourceBarrier(&[to_uav]);
            }
        }
    }

    fn execute_copy(&self, dest: u64, src: u64, _mode: u32) {
        if dest == 0 || src == 0 || dest == src {
            return;
        }
        let mut is_blas = false;
        {
            let mut map = self.as_map.write().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = map.get(&src).cloned() {
                is_blas = existing.kind == AsKind::Blas;
                // Zero-overhead Arc copy; `alloc_or_reuse_as` checks `Arc::strong_count`
                // so a future build/update at `src` allocates a fresh buffer without
                // mutating `dest`!
                noted(dest);
                map.insert(dest, existing);
                STATS[4].fetch_add(1, Ordering::Relaxed);
            }
        }
        if is_blas {
            self.as_map_version.fetch_add(1, Ordering::Release);
        }
        if is_blas {
            self.lru.lock().unwrap_or_else(|e| e.into_inner()).copied(dest, src, crate::frame::current());
            if static_recheck() {
                self.statics.lock().unwrap_or_else(|e| e.into_inner()).copied(dest, src);
            }
        }
    }
}

fn manager() -> Option<&'static HwRtManager> {
    static MGR: OnceLock<Option<HwRtManager>> = OnceLock::new();
    MGR.get_or_init(|| {
        let host = host()?;
        if !supported(&host.device) {
            tracing::warn!(
                tier = raytracing_tier(&host.device).0,
                "VICTORY_HW_RT=1 requested, but host GPU lacks DXR 1.1"
            );
            return None;
        }
        HwRtManager::new(&host.device)
            .inspect_err(|e| tracing::warn!(error = %e, "hwrt: failed to initialize DXR 1.1 manager"))
            .ok()
    })
    .as_ref()
}

// ---------------------------------------------------------------------------
// Public API for `victory-hle` (`XboxBvhBuilder.dll`) and `victory-gpu`
// ---------------------------------------------------------------------------

/// `XboxBvhBuilder::GetRaytracingAccelerationStructurePrebuildInfo`.
pub fn prebuild_info(
    inputs: *const XboxBuildInputs,
    _stream_desc: *const u8,
    out: *mut XboxPrebuildInfo,
) {
    if out.is_null() {
        return;
    }
    // SAFETY: checked non-null out pointer.
    let out = unsafe { &mut *out };
    *out = XboxPrebuildInfo {
        result_data_max_size: 256,
        scratch_data_size: 256,
        update_scratch_data_size: 256,
    };
    if inputs.is_null() {
        return;
    }
    let Some(mgr) = manager() else { return };
    // SAFETY: checked non-null inputs.
    let inp = unsafe { inputs.read_unaligned() };
    let mut host_geoms = Vec::new();
    let host_inputs = if inp.kind == 0 {
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: inp.num_descs,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                InstanceDescs: 0,
            },
        }
    } else {
        // SAFETY: title passed valid geometry descriptors for `num_descs`.
        let geoms = unsafe { read_geometries(&inp) };
        host_geoms.reserve(geoms.len());
        for g in geoms {
            match g {
                OwnedGeometry::Triangles {
                    flags,
                    transform3x4,
                    index_format,
                    vertex_format,
                    index_count,
                    vertex_count,
                    vertex_stride,
                    ..
                } => {
                    let vfmt = pc_vertex_format(vertex_format);
                    if dxr_vertex_align(vfmt).is_none() || vertex_count == 0 {
                        continue;
                    }
                    let ifmt_raw = pc_index_format(index_format);
                    let (ifmt, icount) = if index_count > 0 {
                        if !matches!(ifmt_raw, DXGI_FORMAT_R16_UINT | DXGI_FORMAT_R32_UINT) {
                            continue;
                        }
                        (ifmt_raw, (index_count / 3) * 3)
                    } else {
                        (DXGI_FORMAT_UNKNOWN, 0)
                    };
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                                // Only non-zero vs zero matters for prebuild sizing.
                                Transform3x4: if transform3x4 != 0 { 16 } else { 0 },
                                IndexFormat: ifmt,
                                VertexFormat: vfmt,
                                IndexCount: icount,
                                VertexCount: vertex_count,
                                IndexBuffer: 0,
                                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: if vertex_format == TITLE_QUANT24_VFMT {
                                        12
                                    } else {
                                        (vertex_stride & 0x7FFF).max(format_bytes(vfmt))
                                    },
                                },
                            },
                        },
                    });
                }
                OwnedGeometry::Aabbs {
                    flags,
                    count,
                    stride,
                    ..
                } => {
                    if count == 0 || stride < 24 {
                        continue;
                    }
                    host_geoms.push(D3D12_RAYTRACING_GEOMETRY_DESC {
                        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32),
                        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                            AABBs: D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                                AABBCount: count,
                                AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                                    StartAddress: 0,
                                    StrideInBytes: stride,
                                },
                            },
                        },
                    });
                }
            }
        }
        if host_geoms.is_empty() {
            return;
        }
        D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL,
            Flags: pc_build_flags(inp.flags, false),
            NumDescs: host_geoms.len() as u32,
            DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
            Anonymous: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 {
                pGeometryDescs: host_geoms.as_ptr(),
            },
        }
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: valid inputs and out pointer.
    unsafe { mgr.device5.GetRaytracingAccelerationStructurePrebuildInfo(&host_inputs, &mut info) };
    // Return aligned sizes; keep title scratch tiny since host manages its own VRAM scratch.
    out.result_data_max_size = told_size(info.ResultDataMaxSizeInBytes);
    out.scratch_data_size = 256;
    out.update_scratch_data_size = 256;
    #[cfg(feature = "diagnostics")]
    note_answer(
        "prebuild",
        [out.result_data_max_size, out.scratch_data_size, out.update_scratch_data_size],
    );
}

/// Diagnostics (upstream #3706): one line per distinct size answer told the
/// title. (Upstream's `dxr::note_answer`, without its input-shape key: this
/// tree has no `dxr.rs`.)
#[cfg(feature = "diagnostics")]
fn note_answer(what: &'static str, sizes: [u64; 3]) {
    static SEEN: std::sync::LazyLock<Mutex<std::collections::HashSet<(&'static str, [u64; 3])>>> =
        std::sync::LazyLock::new(Mutex::default);
    const MOST: usize = 8192;
    {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= MOST || !seen.insert((what, sizes)) {
            return;
        }
    }
    tracing::info!(
        builder = "hardware",
        what,
        result = sizes[0],
        scratch = sizes[1],
        update_scratch = sizes[2],
        off_256 = sizes[0] % 256,
        "BVH size answer"
    );
}

/// The size the title is told a structure takes: the host's, at least
/// 256 bytes and a multiple of 256 (the structures' address alignment), so
/// what the title places after it stays aligned.
fn told_size(host: u64) -> u64 {
    host.max(256).next_multiple_of(256)
}

/// How a postbuild-info request of the title is answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PostbuildAnswer {
    /// Written as a constant (`WriteBufferImmediate`, two dwords): a size.
    Size(u64),
    /// Emitted by the host and copied: this type, this many bytes.
    Host(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_TYPE, u64),
    Skip,
}

/// The compacted and current sizes are the size told at prebuild
/// ([`told_size`]), as the title's own builder path answers them
/// (`VICTORY_BVH_SIZE_ANSWER`, on by default): the title copies the
/// structure into memory of that size and places what follows after it.
/// The host's own numbers are another card's layout, with no promise of
/// being a multiple of 256, and nothing of the title's structure memory is
/// read on this path (the host holds the structures), so only the
/// placement they cause matters (#3706: misaligned views on NVIDIA).
fn postbuild_answer(info_type: u32, told: u64) -> PostbuildAnswer {
    match info_type {
        0 | 3 => PostbuildAnswer::Size(told_size(told)),
        2 => PostbuildAnswer::Host(D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_SERIALIZATION, 16),
        _ => PostbuildAnswer::Skip,
    }
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructureBatched2X`.
pub fn build_batched2(list: This, num_descs: u32, descs: *const XboxBatchedBuildDesc2) {
    if list.is_null() || descs.is_null() || num_descs == 0 {
        return;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        let is_tlas = d.desc.inputs.kind == 0;
        // SAFETY: valid geometry array when BLAS.
        let geometries = unsafe { read_geometries(&d.desc.inputs) };
        let mut postbuild = Vec::new();
        if d.num_postbuild_info_descs > 0 && !d.postbuild_info_descs.is_null() {
            for j in 0..d.num_postbuild_info_descs as usize {
                // SAFETY: title passed `num_postbuild_info_descs` descriptors.
                let p = unsafe { d.postbuild_info_descs.add(j).read_unaligned() };
                postbuild.push((p.dest_buffer, p.info_type));
            }
        }
        builds.push(OwnedBuild {
            dest_va: d.desc.dest_va,
            source_va: d.desc.source_va,
            is_tlas,
            is_rehydrate: false,
            flags: d.desc.inputs.flags,
            num_descs: d.desc.inputs.num_descs,
            instance_descs_va: if is_tlas { d.desc.inputs.descs } else { 0 },
            geometries,
            postbuild,
        });
    }
    crate::list::record_hwrt(list, HwRtOp::Build(builds));
}

/// `XboxBvhBuilder::BuildRaytracingAccelerationStructure`.
pub fn build_single(
    list: This,
    desc: *const XboxBuildDesc,
    num_postbuild: u32,
    postbuild: *const XboxPostbuildDesc,
) {
    if list.is_null() || desc.is_null() {
        return;
    }
    // SAFETY: checked non-null.
    let d = unsafe { desc.read_unaligned() };
    let batched = XboxBatchedBuildDesc2 {
        desc: d,
        num_postbuild_info_descs: num_postbuild,
        _pad: 0,
        postbuild_info_descs: postbuild,
        stream_desc: [0, 0],
    };
    build_batched2(list, 1, &batched);
}

/// `XboxBvhBuilder::RehydrateRaytracingAccelerationStructureBatched2X` (and `BatchedX`).
pub fn rehydrate_batched2(
    list: This,
    num_descs: u32,
    descs: *const XboxBuildDesc,
    _src_vas: *const u64,
) -> HRESULT {
    if list.is_null() || (num_descs > 0 && descs.is_null()) {
        return E_INVALIDARG;
    }
    if num_descs == 0 {
        return S_OK;
    }
    let mut builds = Vec::with_capacity(num_descs as usize);
    for i in 0..num_descs as usize {
        // SAFETY: title passed `num_descs` descriptors.
        let d = unsafe { descs.add(i).read_unaligned() };
        // SAFETY: rehydration descriptors contain full `D3D12_RAYTRACING_GEOMETRY_DESC` buffers!
        let geometries = unsafe { read_geometries(&d.inputs) };
        builds.push(OwnedBuild {
            dest_va: d.dest_va,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: true,
            flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32,
            num_descs: d.inputs.num_descs,
            instance_descs_va: 0,
            geometries,
            postbuild: Vec::new(),
        });
    }
    STATS[3].fetch_add(u64::from(num_descs), Ordering::Relaxed);
    crate::list::record_hwrt(list, HwRtOp::Build(builds));
    S_OK
}

/// `XboxBvhBuilder::CopyRaytracingAccelerationStructure`.
pub fn copy_as(list: This, dest_va: u64, src_va: u64, mode: u32) {
    if list.is_null() || dest_va == 0 || src_va == 0 {
        return;
    }
    crate::list::record_hwrt(
        list,
        HwRtOp::Copy {
            dest: dest_va,
            src: src_va,
            mode,
        },
    );
}

/// Executes a recorded `HwRtOp` on a real `HostList` (now, or in the title
/// list's order with `VICTORY_THIN=1`: `crate::list::external`). Whether it
/// bound a pipeline of its own.
pub(crate) fn execute_op(list: &HostList, op: HwRtOp) -> bool {
    let Some(mgr) = manager() else { return false };
    let mut bound = false;
    let _span = crate::timeline::span("hwrt: an op");
    match op {
        HwRtOp::Build(builds) => {
            // `VICTORY_HW_RT_TIME`: the builds' card time, all of the op.
            let timed = time_begin_key(&list.list, TIMED_BUILDS);
            // A marker before each piece of our own work on the card
            // (diagnostics, `VICTORY_D3D12_DRED=1`): a device removal among
            // the structure builds names them (#3706: none of the title's
            // commands was among those a removal stopped). BLAS work goes
            // in chunks with markers of their own (`blas_work`).
            let mut run: Vec<OwnedBuild> = Vec::new();
            for b in builds {
                if !b.is_tlas {
                    run.push(b);
                    continue;
                }
                // The BLAS requests before it, and those waiting from
                // earlier frames within the budget, first.
                mgr.blas_work(list, &mut bound, std::mem::take(&mut run));
                #[cfg(feature = "diagnostics")]
                {
                    let (dest, source) = (b.dest_va, b.source_va);
                    list.note_op(|| format!("hardware RT: TLAS build {dest:#x} (from {source:#x}, instance remap first)"));
                }
                mgr.execute_build(list, &mut bound, &b);
            }
            if !run.is_empty() {
                mgr.blas_work(list, &mut bound, run);
            }
            if let Some(slot) = timed {
                time_end(&list.list, slot);
            }
        }
        HwRtOp::Copy { dest, src, mode } => {
            mgr.copy_waiting(list, &mut bound, dest, src);
            mgr.execute_copy(dest, src, mode);
        }
    }
    bound
}

/// Returns the host DXR TLAS GPU VA for `console_tlas_va` (keeping its buffer
/// alive on `list`), or the valid empty dummy TLAS if not built yet.
pub(crate) fn tlas_gpu_va(list: &HostList, console_tlas_va: u64) -> u64 {
    let Some(mgr) = manager() else { return 0 };
    if console_tlas_va != 0 {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&console_tlas_va)
            && entry.kind == AsKind::Tlas
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            list.keep(&entry.buffer);
            return entry.gpu_va;
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    list.keep(&mgr.empty_tlas.buffer);
    mgr.empty_tlas.gpu_va
}

/// Returns `(host_tlas_gpu_va, kept_resource)` for a host descriptor heap SRV.
pub(crate) fn tlas_for_descriptor(console_tlas_va: u64) -> Option<(u64, ID3D12Resource)> {
    let mgr = manager()?;
    if console_tlas_va != 0 {
        let map = mgr.as_map.read().unwrap_or_else(|e| e.into_inner());
        if let Some(entry) = map.get(&console_tlas_va)
            && entry.kind == AsKind::Tlas
        {
            STATS[6].fetch_add(1, Ordering::Relaxed);
            return Some((entry.gpu_va, entry.buffer.clone()));
        }
        STATS[7].fetch_add(1, Ordering::Relaxed);
    }
    Some((mgr.empty_tlas.gpu_va, mgr.empty_tlas.buffer.clone()))
}

/// Evicts any host acceleration structures keyed inside `[at, at + len)` when
/// the title frees or unmaps that memory.
///
/// Called for each view the runtime unmaps, and it looks at every structure,
/// request and index buffer kept (thousands in an RT scene) under their
/// locks, the structures' write lock among them, which the BLAS builds wait
/// for. With [`free_batch`] the calls of one change of mapping
/// ([`FreeBatch`]) are one, at its end, and none at all when no address ever
/// kept lies near what was freed ([`KeyBuckets`]).
pub(crate) fn title_memory_freed(at: usize, len: usize) {
    if len == 0 || !requested() {
        return;
    }
    let lo = at as u64;
    let hi = lo.saturating_add(len as u64);
    if free_batch() {
        let batched = BATCH.with(|b| match b.borrow_mut().as_mut() {
            Some(ranges) => {
                ranges.push((lo, hi));
                true
            }
            None => false,
        });
        if !batched {
            freed_ranges(vec![(lo, hi)]);
        }
        return;
    }
    let Some(mgr) = manager() else { return };
    let removed = mgr.freeable().forget(|va| lo <= va && va < hi);
    mgr.forgotten(removed);
}

/// [`title_memory_freed`] of every range of `ranges` (`[lo, hi)`) at once:
/// the same entries go as went with a call for each, each kept map looked
/// at once.
fn freed_ranges(ranges: Vec<(u64, u64)>) {
    let Some(mgr) = manager() else { return };
    let removed = forget_ranges(&KEYS, &mgr.freeable(), ranges);
    mgr.forgotten(removed);
}

/// What [`freed_ranges`] does to `books`, with the addresses noted in
/// `keys`: nothing if no address noted lies near `ranges`, else each book
/// looked at once. How many structures and requests went.
fn forget_ranges<A, D, T>(keys: &KeyBuckets, books: &Freeable<'_, A, D, T>, ranges: Vec<(u64, u64)>) -> usize {
    let ranges = joined(ranges);
    if ranges.is_empty() || !keys.maybe_any(&ranges) {
        return 0;
    }
    books.forget(|va| inside(&ranges, va))
}

/// `VICTORY_HWRT_FREE_BATCH=1` (off by default; with it off nothing of it
/// runs): ray tracing's books of what the title freed are told once per
/// change of mapping, not once per view, and not at all where no address
/// it keeps lies ([`title_memory_freed`]). With hardware ray tracing alone.
pub(crate) fn free_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_HWRT_FREE_BATCH").is_some_and(|v| v == "1"))
}

thread_local! {
    /// The ranges freed in the change of mapping under way on this thread
    /// ([`FreeBatch`]); `None`: none is under way.
    static BATCH: std::cell::RefCell<Option<Vec<(u64, u64)>>> = const { std::cell::RefCell::new(None) };
}

/// While it lives, what this thread's [`title_memory_freed`] calls free is
/// gathered, and forgotten at once when it ends ([`FreeBatch::end`]). Held
/// by the runtime's change of mapping (`crate::watch::Remapping`): ended
/// before the change's lock is let go of, so nothing reads title memory in
/// place, and no mapping call returns, before the entries are gone. Nothing
/// without [`free_batch`] and hardware ray tracing, and nothing inside one
/// under way.
pub(crate) struct FreeBatch {
    began: bool,
}

/// See [`FreeBatch`].
pub(crate) fn free_batch_begin() -> FreeBatch {
    if !free_batch() || !requested() {
        return FreeBatch { began: false };
    }
    FreeBatch { began: batch_begin() }
}

/// Whether a batch began on this thread (none was under way).
fn batch_begin() -> bool {
    BATCH.with(|b| {
        let mut b = b.borrow_mut();
        if b.is_some() {
            return false;
        }
        *b = Some(Vec::new());
        true
    })
}

/// The ranges this thread's batch gathered, and it is over.
fn batch_take() -> Vec<(u64, u64)> {
    BATCH.with(|b| b.borrow_mut().take()).unwrap_or_default()
}

impl FreeBatch {
    /// What was freed since it began is forgotten (once).
    pub(crate) fn end(&mut self) {
        if std::mem::take(&mut self.began) {
            let ranges = batch_take();
            if !ranges.is_empty() {
                // Counted where the calls one by one were (`crate::copymap`'s
                // line), though it runs as the change ends.
                let _telling = crate::copymap::part(crate::copymap::Part::Telling);
                freed_ranges(ranges);
            }
        }
    }
}

impl Drop for FreeBatch {
    fn drop(&mut self) {
        self.end();
    }
}

/// `ranges` (`[lo, hi)`), the empty ones left out, in order and joined where
/// they overlap or touch.
fn joined(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.retain(|r| r.0 < r.1);
    ranges.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for (lo, hi) in ranges {
        match out.last_mut() {
            Some(last) if lo <= last.1 => last.1 = last.1.max(hi),
            _ => out.push((lo, hi)),
        }
    }
    out
}

/// Whether `va` lies in one of `joined` ([`joined`]'s).
fn inside(joined: &[(u64, u64)], va: u64) -> bool {
    let i = joined.partition_point(|r| r.0 <= va);
    i > 0 && va < joined[i - 1].1
}

/// Bytes of title memory a bit of [`KeyBuckets`] stands for (2 MiB).
const BUCKET_SHIFT: u32 = 21;

/// Which stretches of [`1 << BUCKET_SHIFT`](BUCKET_SHIFT) bytes ever held
/// an address ray tracing keeps something by (a structure, a request, an
/// index buffer), a bit each, the stretches [`KeyBuckets::bits`] apart on
/// one bit. Noted before the address goes into any of the books
/// ([`noted`]), never taken out: it may say "maybe" of a range where
/// nothing is kept any more, never "no" of one where something is.
struct KeyBuckets {
    words: Box<[AtomicU64]>,
}

impl KeyBuckets {
    /// `bits` a power of two.
    fn new(bits: usize) -> Self {
        assert!(bits.is_power_of_two() && bits >= 64);
        KeyBuckets { words: (0..bits / 64).map(|_| AtomicU64::new(0)).collect() }
    }

    fn bits(&self) -> u64 {
        self.words.len() as u64 * 64
    }

    fn bit(&self, bucket: u64) -> (usize, u64) {
        let b = bucket & (self.bits() - 1);
        ((b / 64) as usize, 1 << (b % 64))
    }

    fn note(&self, va: u64) {
        let (word, bit) = self.bit(va >> BUCKET_SHIFT);
        self.words[word].fetch_or(bit, Ordering::SeqCst);
    }

    /// Whether an address noted may lie in one of `ranges` (`[lo, hi)`).
    fn maybe_any(&self, ranges: &[(u64, u64)]) -> bool {
        ranges.iter().filter(|r| r.0 < r.1).any(|&(lo, hi)| {
            let (first, last) = (lo >> BUCKET_SHIFT, (hi - 1) >> BUCKET_SHIFT);
            if last - first >= self.bits() {
                return true;
            }
            (first..=last).any(|bucket| {
                let (word, bit) = self.bit(bucket);
                self.words[word].load(Ordering::SeqCst) & bit != 0
            })
        })
    }
}

/// The addresses ray tracing ever kept something by: 2^20 bits (128 KiB),
/// one per 2 MiB, 2 TiB apart on one bit.
static KEYS: std::sync::LazyLock<KeyBuckets> = std::sync::LazyLock::new(|| KeyBuckets::new(1 << 20));

/// Something is about to be kept by `va` (with [`free_batch`]; else
/// nothing): before it goes into the books, so that a range found with
/// nothing noted holds nothing kept.
#[inline]
fn noted(va: u64) {
    // (Always in tests: they check the books' own paths note what they keep.)
    if free_batch() || cfg!(test) {
        KEYS.note(va);
    }
}

/// Ray tracing's books kept by the title's addresses, which its freeing or
/// unmapping makes stale: the manager's, or a test's ([`HwRtManager::freeable`]).
struct Freeable<'a, A, D, T> {
    as_map: &'a RwLock<HashMap<u64, A>>,
    queue: &'a Mutex<BlasQueue>,
    lru: &'a Mutex<BlasLru>,
    /// With [`static_recheck`].
    statics: Option<&'a Mutex<StaticBook>>,
    /// With [`decode_settle`].
    settling: Option<&'a Mutex<HashMap<u64, T>>>,
    decoded_ibs: &'a RwLock<HashMap<(u64, u32, u32, bool), D>>,
    validated_ibs: &'a RwLock<HashMap<(u64, u32, i32), u32>>,
}

/// `take`, a lock: its wait a step of its own (`crate::copymap`).
fn held<G>(take: impl FnOnce() -> G) -> G {
    let _wait = crate::copymap::step(crate::copymap::Step::FreedLock);
    take()
}

impl<A, D, T> Freeable<'_, A, D, T> {
    /// Forgets what is kept by an address `gone` says, each book under its
    /// own lock in turn: how many structures and waiting requests went.
    fn forget(&self, gone: impl Fn(u64) -> bool) -> usize {
        use crate::copymap::{Step, step};
        let mut removed = {
            let mut map = held(|| self.as_map.write().unwrap_or_else(|e| e.into_inner()));
            let _books = step(Step::Freed);
            let before = map.len();
            map.retain(|&va, _| !gone(va));
            before - map.len()
        };
        // Requests waiting for a structure there go with it.
        removed += {
            let mut queue = held(|| self.queue.lock().unwrap_or_else(|e| e.into_inner()));
            let _books = step(Step::Freed);
            queue.waiting.retain(|va| !gone(va))
        };
        // Nor are those evicted built again.
        {
            let mut lru = held(|| self.lru.lock().unwrap_or_else(|e| e.into_inner()));
            let _books = step(Step::Freed);
            lru.forget(&gone);
        }
        if let Some(statics) = self.statics {
            let mut statics = held(|| statics.lock().unwrap_or_else(|e| e.into_inner()));
            let _books = step(Step::Freed);
            statics.forget_where(&gone);
        }
        if let Some(settling) = self.settling {
            let mut settling = held(|| settling.lock().unwrap_or_else(|e| e.into_inner()));
            let _books = step(Step::Freed);
            settling.retain(|&va, _| !gone(va));
        }
        {
            let mut ibs = held(|| self.decoded_ibs.write().unwrap_or_else(|e| e.into_inner()));
            let _books = step(Step::Freed);
            ibs.retain(|&(ib_va, ..), _| !gone(ib_va));
        }
        {
            let mut vibs = held(|| self.validated_ibs.write().unwrap_or_else(|e| e.into_inner()));
            let _books = step(Step::Freed);
            vibs.retain(|&(ib_va, ..), _| !gone(ib_va));
        }
        removed
    }
}

impl HwRtManager {
    /// The books [`title_memory_freed`] looks at.
    fn freeable(&self) -> Freeable<'_, Arc<HostAs>, Arc<DecodedIb>, Ticket> {
        Freeable {
            as_map: &self.as_map,
            queue: &self.queue,
            lru: &self.lru,
            statics: static_recheck().then_some(&self.statics),
            settling: decode_settle().then_some(&self.settling),
            decoded_ibs: &self.decoded_ibs,
            validated_ibs: &self.validated_ibs,
        }
    }

    /// `removed` structures and requests went for memory the title freed.
    fn forgotten(&self, removed: usize) {
        if removed > 0 {
            self.as_map_version.fetch_add(1, Ordering::Release);
            STATS[5].fetch_add(removed as u64, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{FAR_BITS, LEASE_MIN, LEASE_SPARE, LeasePool, NAN_BITS, SANITIZE_HLSL, lift_class, sane_position, sane_triangle};
    use super::{Backlog, BlasJob, Budget, Caps, Remap, chunks, remap_lookup, table_entries};
    use std::collections::HashSet;
    use victory_shader::emit::RayQueries;

    const SMALL: Caps = Caps { builds: 2, bytes: 100, refits: 3 };

    /// #3706: every size the title is told, at prebuild and after a build,
    /// is a multiple of 256, so what the title places after a structure
    /// keeps its alignment, whatever the host's own numbers are.
    #[test]
    fn every_size_told_to_the_title_is_a_multiple_of_256() {
        use super::{PostbuildAnswer, postbuild_answer, told_size};
        for host in [0, 1, 8, 200, 256, 257, 0x1234_5678, 0x1_0000_0008] {
            let told = told_size(host);
            assert!(told >= host.max(256) && told.is_multiple_of(256) && told - host.max(256) < 256, "{host:#x} -> {told:#x}");
            for kind in [0, 3] {
                assert_eq!(postbuild_answer(kind, host), PostbuildAnswer::Size(told), "kind {kind}");
            }
        }
        // A compacted size is never more than the size told at prebuild.
        assert_eq!(postbuild_answer(0, told_size(1000)), PostbuildAnswer::Size(told_size(1000)));
        assert!(matches!(postbuild_answer(2, 0x1234), PostbuildAnswer::Host(_, 16)));
        for kind in [1, 0x10, 7] {
            assert_eq!(postbuild_answer(kind, 0x1234), PostbuildAnswer::Skip);
        }
    }

    fn order(taken: Vec<(u64, u64, BlasJob)>) -> Vec<u64> {
        taken.into_iter().map(|(k, _, _)| k).collect()
    }

    /// `VICTORY_HW_RT_REFIT_EVERY`: a BLAS asked for a refit every frame is
    /// refitted on one frame of every n, never twice in a frame, never left
    /// longer than n frames; many BLASes spread over the n frames.
    #[test]
    fn refits_go_one_frame_in_n_spread_and_none_left_behind() {
        use super::refit_due;
        for every in [2u64, 3, 4] {
            let mut per_frame = vec![0u32; 64];
            for key in (0..400u64).map(|k| 0x9_0000_0000 + k * 0x1_0000) {
                let mut last = None;
                let mut gaps = Vec::new();
                for frame in 100..164u64 {
                    if refit_due(frame, last, key, every) {
                        if let Some(l) = last {
                            gaps.push(frame - l);
                        }
                        last = Some(frame);
                        per_frame[(frame - 100) as usize] += 1;
                    }
                }
                assert!(gaps.iter().all(|&g| g >= 1 && g <= every), "every {every}, key {key:#x}: gaps {gaps:?}");
                assert!(gaps.iter().filter(|&&g| g == every).count() + 2 >= gaps.len(), "mostly one in {every}");
            }
            // After the first frame (all refitted: none before), about 400/n a frame.
            let rest = &per_frame[every as usize..];
            let (lo, hi) = (rest.iter().min().copied().unwrap(), rest.iter().max().copied().unwrap());
            assert!(u64::from(hi) < 400 * 2 / every && lo > 0, "every {every}: {lo}..{hi} a frame");
        }
        // Not twice in a frame; off (n < 2) always.
        assert!(!refit_due(10, Some(10), 0x1000, 3));
        assert!(refit_due(10, Some(10), 0x1000, 0));
        assert!(refit_due(10, None, 0x1000, 3));
        assert!(refit_due(13, Some(10), 0x1000, 3), "n frames passed");
    }

    #[test]
    fn waiting_builds_go_oldest_first_and_none_waits_for_ever() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        for k in 1..=5 {
            q.push(k, k, BlasJob::Build, 10);
        }
        budget.roll(1);
        assert_eq!(order(q.take(&mut budget)), [1, 2]);
        // A newer request for one waiting keeps its first place.
        assert!(!q.push(4, 40, BlasJob::Rehydrate, 10));
        q.push(6, 6, BlasJob::Build, 10);
        assert_eq!(order(q.take(&mut budget)), Vec::<u64>::new(), "the frame's budget is spent");
        budget.roll(2);
        let taken = q.take(&mut budget);
        assert_eq!(taken.iter().map(|t| (t.0, t.1)).collect::<Vec<_>>(), [(3, 3), (4, 40)]);
        budget.roll(3);
        assert_eq!(order(q.take(&mut budget)), [5, 6]);
        assert_eq!(q.len(), 0);
    }

    #[test]
    fn one_build_past_the_byte_cap_still_goes_alone_and_none_passes_it() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        q.push(1, 1, BlasJob::Build, 10);
        q.push(2, 2, BlasJob::Build, 1_000);
        q.push(3, 3, BlasJob::Build, 1);
        budget.roll(1);
        // 2 does not fit after 1; 3 would, but does not pass it.
        assert_eq!(order(q.take(&mut budget)), [1]);
        budget.roll(2);
        assert_eq!(order(q.take(&mut budget)), [2], "alone in its frame, whatever its size");
        budget.roll(3);
        assert_eq!(order(q.take(&mut budget)), [3]);
    }

    #[test]
    fn refits_have_their_own_budget_and_order() {
        let mut budget = Budget::new(SMALL);
        let mut q: Backlog<u64> = Backlog::new();
        for k in 1..=3 {
            q.push(k, k, BlasJob::Build, 10);
        }
        for k in 10..=14 {
            q.push(k, k, BlasJob::Refit, 0);
        }
        budget.roll(1);
        assert_eq!(order(q.take(&mut budget)), [1, 2, 10, 11, 12]);
        budget.roll(2);
        assert_eq!(order(q.take(&mut budget)), [3, 13, 14]);
        assert_eq!(budget.roll(3), Some((1, 0)));
    }

    #[test]
    fn a_freed_structure_stops_waiting() {
        let mut q: Backlog<u64> = Backlog::new();
        for k in [0x100, 0x200, 0x300] {
            q.push(k, k, BlasJob::Build, 1);
        }
        assert_eq!(q.retain(|k| k != 0x200), 1);
        assert_eq!(q.keys().collect::<Vec<_>>(), [0x100, 0x300]);
        assert!(q.remove(0x100).is_some());
        assert_eq!(q.keys().collect::<Vec<_>>(), [0x300]);
    }

    #[test]
    fn instances_of_a_blas_not_built_yet_are_masked_never_given_its_old_structure() {
        let live = [(0x1000, 0xA000), (0x2000, 0xB000)];
        // 0x2000 has an old structure but its new build waits; 0x3000 has none yet.
        let waiting: HashSet<u64> = [0x2000, 0x3000].into_iter().collect();
        let (table, named) = table_entries(4096, &live, &waiting);
        assert_eq!(remap_lookup(&table, 0x1000), Remap::Host(0xA000));
        assert_eq!(remap_lookup(&table, 0x2000), Remap::NotReady);
        assert_eq!(remap_lookup(&table, 0x3000), Remap::NotReady);
        assert_eq!(remap_lookup(&table, 0x4000), Remap::Missing);
        assert_eq!(named, [0], "the table keeps alive only what it names");
        // Built: named again.
        let (table, _) = table_entries(4096, &live, &HashSet::new());
        assert_eq!(remap_lookup(&table, 0x2000), Remap::Host(0xB000));
    }

    #[test]
    fn the_remap_masks_and_counts_a_blas_not_built_yet_and_compiles() {
        assert!(super::REMAP_HLSL.contains("not_ready = !found;"));
        assert!(super::REMAP_HLSL.contains("g_stats.InterlockedAdd(16, 1, seen)"));
        let code = crate::host::compile(super::REMAP_HLSL, windows::core::s!("remap"), windows::core::s!("cs_5_1"));
        assert!(code.is_ok_and(|c| !c.is_empty()), "REMAP_HLSL compiles");
    }

    #[test]
    fn blas_work_is_cut_into_chunks_by_count_and_bytes_in_order() {
        assert_eq!(chunks(&[], 4, 100), Vec::<std::ops::Range<usize>>::new());
        assert_eq!(chunks(&[1; 10], 4, 100), [0..4, 4..8, 8..10]);
        assert_eq!(chunks(&[60, 60, 30, 10, 500, 1], 4, 100), [0..1, 1..4, 4..5, 5..6]);
    }

    #[test]
    fn positions_not_finite_or_past_1e10_become_nan_and_others_stay() {
        assert_eq!(FAR_BITS, 1e10f32.to_bits(), "the bound is 1e10");
        let kept = [[0.0, -0.0, 1.0], [1e10, -1e10, 5e9], [f32::MIN_POSITIVE, -3.5, 123_456.78]];
        for p in kept {
            assert_eq!(sane_position(p).map(f32::to_bits), p.map(f32::to_bits), "{p:?} kept as is");
        }
        let far = f32::from_bits(FAR_BITS + 1);
        for p in [[f32::INFINITY, 0.0, 0.0], [0.0, f32::NEG_INFINITY, 0.0], [0.0, 0.0, f32::NAN], [far, 0.0, 0.0], [0.0, -far, 0.0], [1.0, 2.0, -3e38]] {
            let s = sane_position(p);
            assert!(s.iter().all(|c| c.to_bits() == NAN_BITS), "{p:?} becomes NaN (an inactive triangle), got {s:?}");
        }
    }

    #[test]
    fn triangles_naming_a_vertex_past_the_count_become_0_0_0_in_their_place() {
        assert_eq!(sane_triangle([0, 1, 2], 3), [0, 1, 2]);
        assert_eq!(sane_triangle([2, 2, 2], 3), [2, 2, 2]);
        assert_eq!(sane_triangle([0, 1, 3], 3), [0, 0, 0], "one index at the count");
        assert_eq!(sane_triangle([u32::MAX, 0, 1], 3), [0, 0, 0]);
        assert_eq!(sane_triangle([0, 0, 0], 0), [0, 0, 0], "no vertex: degenerate");
        // A buffer keeps one triangle per triangle: `PrimitiveIndex` stays.
        let ib = [0u32, 1, 2, 7, 1, 2, 3, 4, 5];
        let out: Vec<[u32; 3]> = ib.chunks(3).map(|t| sane_triangle([t[0], t[1], t[2]], 6)).collect();
        assert_eq!(out, [[0, 1, 2], [0, 0, 0], [3, 4, 5]]);
    }

    #[test]
    fn the_card_copies_follow_the_cpu_rules_and_compile() {
        assert!(SANITIZE_HLSL.contains("0x501502F9u"), "copy_vb compares FAR_BITS");
        assert!(SANITIZE_HLSL.contains("0x7FC00000u"), "copy_vb writes NAN_BITS");
        assert!(SANITIZE_HLSL.contains("tri.x >= limit || tri.y >= limit || tri.z >= limit"));
        for entry in [windows::core::s!("clamp_ib"), windows::core::s!("copy_vb")] {
            let code = crate::host::compile(SANITIZE_HLSL, entry, windows::core::s!("cs_5_1"));
            assert!(code.is_ok_and(|c| !c.is_empty()), "SANITIZE_HLSL compiles");
        }
    }

    #[test]
    fn a_lease_is_never_handed_out_twice_while_held_and_is_reused_once_given_back() {
        let mut pool: LeasePool<u32> = LeasePool::new();
        assert_eq!(LeasePool::<u32>::bucket(1), LEASE_MIN);
        assert_eq!(LeasePool::<u32>::bucket(LEASE_MIN + 1), LEASE_MIN * 2);
        assert_eq!(LeasePool::<u32>::bucket(3 << 20), 4 << 20);
        let b = LeasePool::<u32>::bucket(1 << 20);
        // Two builds in flight (two lists): neither finds a spare, both make
        // their own.
        assert_eq!(pool.take(b), None);
        assert_eq!(pool.take(b), None);
        // The first list is reset: its piece is the next build's.
        assert_eq!(pool.give(b, 1), None);
        assert_eq!(pool.take(LeasePool::<u32>::bucket(2 << 20)), None, "another size: not that piece");
        assert_eq!(pool.take(b), Some(1));
        assert_eq!(pool.take(b), None, "taken: not handed out again");
        // Past the spare bound a piece given back is let go.
        let big = LEASE_SPARE / 2;
        assert_eq!(pool.give(big, 2), None);
        assert_eq!(pool.give(big, 3), None);
        assert_eq!(pool.give(b, 4), Some(4), "over the spare bound: let go");
        assert_eq!(pool.free_bytes, LEASE_SPARE);
        assert!(pool.take(big).is_some());
        assert_eq!(pool.free_bytes, big);
    }

    #[test]
    fn a_program_is_counted_by_how_many_of_its_loops_were_lifted() {
        let q = |found: [u16; 2], lifted: [u16; 2]| RayQueries { found, lifted, ..Default::default() };
        assert_eq!(lift_class(&RayQueries::default()), None, "no traversal loop: not counted");
        assert_eq!(lift_class(&q([2, 3], [2, 3])), Some(0), "all lifted");
        assert_eq!(lift_class(&q([2, 3], [1, 3])), Some(1), "partly");
        assert_eq!(lift_class(&q([0, 4], [0, 0])), Some(2), "none: the software walk");
    }

    // --- BLAS budget, least recently used out (#3706) ---

    use super::{BlasLru, BlasMemory, Ledger, LiveBlas, OwnedBuild, OwnedGeometry, blas_budget, marked};

    fn blas(dest: u64, flags: u32) -> OwnedBuild {
        OwnedBuild {
            dest_va: dest,
            source_va: dest,
            is_tlas: false,
            is_rehydrate: false,
            flags,
            num_descs: 1,
            instance_descs_va: 0,
            geometries: vec![OwnedGeometry::Aabbs { flags: 0, count: 1, start_address: 0x1000, stride: 24 }],
            postbuild: vec![(0x2000, 0)],
        }
    }

    fn live(keys: &[u64]) -> Vec<LiveBlas> {
        keys.iter().map(|&k| LiveBlas { keys: vec![k], bytes: 100 }).collect()
    }

    fn keys_of(live: &[LiveBlas], picked: Vec<usize>) -> Vec<u64> {
        picked.into_iter().map(|i| live[i].keys[0]).collect()
    }

    #[test]
    fn the_budget_is_a_tenth_of_the_cards_capped_at_1_5_gb() {
        assert_eq!(blas_budget(0), 256 << 20, "unknown: the least");
        assert_eq!(blas_budget(10_000 << 20), 1000 << 20);
        assert_eq!(blas_budget(22_000 << 20), 1536 << 20, "RTX 4090: capped");
    }

    /// Nothing is judged on a frame whose TLASes have not come back: a BLAS
    /// a TLAS in flight may name stays, however old its last known use.
    #[test]
    fn a_blas_a_tlas_in_flight_may_name_is_never_evicted() {
        let mut lru = BlasLru::new(100);
        lru.asked(&blas(0xA, 0), 5);
        let l = live(&[0xA]);
        let stamp = lru.submit(10);
        assert!(lru.victims(300, &l, 1, 8, |_| false).is_empty(), "the TLAS of frame 10 is in flight");
        // It came back naming 0xA: used at 10.
        lru.complete(stamp, [0xA]);
        let stamp2 = lru.submit(100);
        assert!(lru.victims(300, &l, 1, 8, |_| false).is_empty(), "horizon 100: used at 10, kept 100 frames");
        lru.complete(stamp2, []);
        assert_eq!(keys_of(&l, lru.victims(300, &l, 1, 8, |_| false)), vec![0xA], "all back, unused since 10");
        // One whose list was never reset stops holding the judgement back.
        let mut lru = BlasLru::new(100);
        lru.asked(&blas(0xA, 0), 5);
        let _lost = lru.submit(10);
        assert!(lru.victims(500, &l, 1, 8, |_| false).is_empty());
        assert_eq!(lru.victims(10 + super::FEEDBACK_LOST_FRAMES, &l, 1, 8, |_| false).len(), 1);
    }

    #[test]
    fn the_least_recently_named_go_first_and_only_as_many_as_needed() {
        let mut lru = BlasLru::new(10);
        for (k, f) in [(0xA, 50), (0xB, 20), (0xC, 30), (0xD, 95)] {
            lru.asked(&blas(k, 0), f);
        }
        let l = live(&[0xA, 0xB, 0xC, 0xD]);
        assert_eq!(keys_of(&l, lru.victims(100, &l, 250, 8, |_| false)), vec![0xB, 0xC, 0xA], "oldest first; 0xD too recent");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 150, 8, |_| false)), vec![0xB, 0xC], "enough bytes");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 1, |_| false)), vec![0xB], "at most one");
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 8, |k| k == 0xB)), vec![0xC, 0xA], "one waiting stays");
        // A mark of use moves one to the back.
        let s = lru.submit(95);
        lru.complete(s, [0xB]);
        assert_eq!(keys_of(&l, lru.victims(100, &l, 1000, 8, |_| false)), vec![0xC, 0xA]);
        // One with no request to build it from again never goes.
        let mut l2 = live(&[0xE]);
        l2[0].keys.push(0xC);
        assert!(lru.victims(100, &l2, 1000, 8, |_| false).is_empty(), "0xE has no request");
    }

    /// Bytes stay counted (pinned) while the lookup table, a TLAS or a list
    /// in flight holds them, and freed only once the last holder is let go
    /// past its fence.
    #[test]
    fn memory_is_counted_freed_only_past_the_last_fence() {
        let ledger: &'static Ledger = Box::leak(Box::default());
        let memory = std::sync::Arc::new(BlasMemory::new(4096, ledger));
        let in_tlas = memory.clone();
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 4096);
        memory.evicted.store(true, super::Ordering::Relaxed);
        // Out of the lookup table: retired with its buffer (here, a list of
        // what waits for the fences).
        let mut retired = vec![memory];
        drop(in_tlas);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 0, "still retired, under a fence");
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 4096);
        retired.clear();
        assert_eq!(ledger.alive.load(super::Ordering::Relaxed), 0);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096);
        assert_eq!(ledger.freed_evicted.load(super::Ordering::Relaxed), 4096);
        // The other way round: the fence passes first, a TLAS holds it on.
        let memory = std::sync::Arc::new(BlasMemory::new(512, ledger));
        let in_tlas = memory.clone();
        drop(memory);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096, "the TLAS still holds it");
        drop(in_tlas);
        assert_eq!(ledger.freed.load(super::Ordering::Relaxed), 4096 + 512);
        assert_eq!(ledger.freed_evicted.load(super::Ordering::Relaxed), 4096, "not evicted");
    }

    #[test]
    fn an_evicted_blas_named_again_is_built_again_from_the_titles_last_request() {
        let update = super::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;
        let mut lru = BlasLru::new(10);
        lru.asked(&blas(0xA, 0), 1);
        // A refit later: its geometries are the newest.
        let mut refit = blas(0xA, update | 4);
        refit.geometries = vec![OwnedGeometry::Aabbs { flags: 0, count: 2, start_address: 0x3000, stride: 24 }];
        lru.asked(&refit, 2);
        lru.evict(0xA);
        assert!(lru.take_wanted().is_empty(), "not named");
        // The card marks the slot of 0xA (the table lists it masked).
        let slots = [0, 0xA, 0xB, 0];
        let s = lru.submit(50);
        lru.complete(s, marked(&[0, s, s.wrapping_sub(1), s], s, &slots));
        let wanted = lru.take_wanted();
        assert_eq!(wanted.len(), 1);
        let (key, r) = &wanted[0];
        assert_eq!(*key, 0xA);
        assert_eq!(r.flags, 4, "a full build, not an update");
        assert_eq!(r.source_va, 0);
        assert!(r.postbuild.is_empty(), "the title reads no postbuild of ours");
        assert!(matches!(r.geometries[0], OwnedGeometry::Aabbs { count: 2, start_address: 0x3000, .. }));
        assert!(lru.rebuilding.contains(&0xA));
        // Its build goes through the frame's budget like any other.
        let mut backlog = Backlog::new();
        backlog.push(*key, r.clone(), BlasJob::Build, 48);
        let mut budget = Budget::new(SMALL);
        budget.roll(51);
        assert_eq!(backlog.take(&mut budget).len(), 1);
        // The title asking for it itself first replaces what was evicted.
        lru.evict(0xA);
        lru.asked(&blas(0xA, 0), 60);
        let s = lru.submit(61);
        lru.complete(s, [0xA]);
        assert!(lru.take_wanted().is_empty(), "the title's own build, nothing to build again");
        // Freed by the title: forgotten.
        lru.evict(0xA);
        lru.forget(|k| k == 0xA);
        let s = lru.submit(70);
        lru.complete(s, [0xA]);
        assert!(lru.take_wanted().is_empty());
    }

    #[test]
    fn a_copy_is_built_again_from_its_sources_request() {
        let mut lru = BlasLru::new(10);
        lru.asked(&blas(0xA, 0), 1);
        lru.copied(0xC, 0xA, 2);
        lru.evict(0xC);
        let s = lru.submit(3);
        lru.complete(s, [0xC]);
        let wanted = lru.take_wanted();
        assert_eq!(wanted.len(), 1);
        assert_eq!(wanted[0].1.dest_va, 0xC);
    }

    /// `VICTORY_HW_RT_FAST_TRACE`: TLASes and static BLASes are built for
    /// tracing; refittable BLASes keep the title's flags; off, nothing changes.
    #[test]
    fn fast_trace_builds_tlases_and_static_blases_for_tracing_and_keeps_refittable_ones() {
        use super::{
            AS_ALLOW_UPDATE, AS_FAST_BUILD, AS_FAST_TRACE, AS_MINIMIZE_MEMORY, AS_PERFORM_UPDATE, blas_trace_flags,
            tlas_trace_flags,
        };
        const COMPACT: i32 = 0x2;
        for flags in [0, AS_FAST_BUILD, AS_FAST_BUILD | AS_MINIMIZE_MEMORY | COMPACT, AS_FAST_TRACE, AS_ALLOW_UPDATE | AS_FAST_BUILD] {
            assert_eq!(blas_trace_flags(flags, false, false), flags, "off: the title's");
            assert_eq!(blas_trace_flags(flags, true, false), flags, "off: the title's");
            assert_eq!(blas_trace_flags(flags, true, true), flags, "refittable: the title's");
            assert_eq!(tlas_trace_flags(flags, false), flags, "off: the title's");
            let b = blas_trace_flags(flags, false, true);
            assert_eq!(b & AS_FAST_TRACE, AS_FAST_TRACE);
            assert_eq!(b & (AS_FAST_BUILD | AS_MINIMIZE_MEMORY), 0, "never both fast trace and fast build");
            assert_eq!(b & COMPACT, flags & COMPACT, "compaction as asked");
            let t = tlas_trace_flags(flags, true);
            assert_eq!(t & AS_FAST_TRACE, AS_FAST_TRACE);
            assert_eq!(t & (AS_FAST_BUILD | AS_MINIMIZE_MEMORY | AS_ALLOW_UPDATE | AS_PERFORM_UPDATE), 0);
            assert_eq!(t & COMPACT, flags & COMPACT, "compaction as asked");
        }
    }

    /// `VICTORY_HW_RT_DUP_ANYHIT` drops only `NO_DUPLICATE_ANYHIT`;
    /// `VICTORY_HW_RT_FORCE_OPAQUE` adds `OPAQUE` to static BLASes'
    /// geometries (`static`) or all (`all`); off, the title's flags.
    #[test]
    fn geometry_flags_drop_no_duplicate_and_add_opaque_only_as_asked() {
        use super::{GEOMETRY_NO_DUPLICATE_ANYHIT as NO_DUP, GEOMETRY_OPAQUE as OPAQUE, geometry_flags};
        for flags in [0, OPAQUE, NO_DUP, OPAQUE | NO_DUP] {
            for dynamic in [false, true] {
                assert_eq!(geometry_flags(flags, dynamic, false, None), flags, "off: the title's");
                assert_eq!(geometry_flags(flags, dynamic, true, None), flags & !NO_DUP);
                assert_eq!(geometry_flags(flags, dynamic, false, Some(true)), flags | OPAQUE);
                let static_only = geometry_flags(flags, dynamic, false, Some(false));
                assert_eq!(static_only, if dynamic { flags } else { flags | OPAQUE }, "{flags} dynamic {dynamic}");
            }
        }
        assert_eq!(geometry_flags(OPAQUE | NO_DUP, false, true, Some(false)), OPAQUE);
    }

    /// `VICTORY_HW_RT_TIME`: written slots are summed by program and cleared;
    /// slots not written yet (or half), or with an end before their start,
    /// add nothing.
    #[test]
    fn timed_slots_add_up_by_program_once_written_and_are_cleared() {
        use super::{TIMED_BUILDS, timed_key, timed_sums};
        assert_eq!(timed_key("b58eb3ca6ee46427"), 0xb58e_b3ca_6ee4_6427);
        assert_eq!(timed_key("not hex"), 2, "never 0 (no slot) nor the builds' key");
        assert_eq!(timed_key("0000000000000001"), 2);
        let (a, b) = (0xA, 0xB);
        let keys = [a, b, a, TIMED_BUILDS, b, a, 0];
        let mut data = [100, 150, 10, 30, 200, 260, 5, 9, 0, 0, 70, 0, 1, 2];
        let sums = timed_sums(&mut data, &keys);
        assert_eq!(sums[&a], (110, 2));
        assert_eq!(sums[&b], (20, 1));
        assert_eq!(sums[&TIMED_BUILDS], (4, 1));
        assert_eq!(sums.len(), 3, "a slot with no key adds nothing");
        assert_eq!(data, [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 70, 0, 0, 0], "read slots cleared, the half-written kept");
        let mut back = [300, 200];
        assert!(timed_sums(&mut back, &[a]).is_empty(), "an end before its start");
        assert_eq!(back, [0, 0]);
    }

    /// `VICTORY_HW_RT_CENSUS`: on the software adapter, the remap counts the
    /// instances it gives (found ones) by flag and mask bit, after the counts
    /// it always keeps; with the census off those words stay 0 and the
    /// instances are given the same.
    /// The index buffers' arena gives places one after another on 256 bytes
    /// in one chunk, with the bytes there; a chunk whose places are all let
    /// go is given from its start again; one too large has no place.
    #[test]
    fn warp_the_index_arena_gives_places_and_takes_a_chunk_back_when_empty() {
        use super::{IB_CHUNK, IbArena};
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        let arena = IbArena::new();
        let (a, va_a) = arena.put(&device, &[1u8; 6]).expect("a place");
        let (b, va_b) = arena.put(&device, &[2u8; 300]).expect("a place");
        assert!(std::sync::Arc::ptr_eq(&a.chunk, &b.chunk), "one chunk");
        assert_eq!(va_a, a.chunk.gpu_va);
        assert_eq!(va_b, va_a + 256);
        // SAFETY: the mapped chunk, 556 bytes written.
        let there = unsafe { std::slice::from_raw_parts(a.chunk.cpu, 556) };
        assert_eq!(&there[..6], &[1u8; 6]);
        assert_eq!(&there[256..556], &[2u8; 300]);
        assert_eq!(*a.chunk.state.lock().unwrap(), (768, 2));
        let chunk = a.chunk.clone();
        drop(a);
        assert_eq!(*chunk.state.lock().unwrap(), (768, 1), "a place still held: the top stays");
        drop(b);
        assert_eq!(*chunk.state.lock().unwrap(), (0, 0), "none held: from the start again");
        let (c, va_c) = arena.put(&device, &[3u8; 8]).expect("a place");
        assert_eq!(va_c, chunk.gpu_va);
        assert!(arena.put(&device, &vec![0u8; (IB_CHUNK / 4 + 1) as usize]).is_none(), "too large");
        drop(c);
    }

    #[test]
    fn warp_the_remap_census_counts_given_instances_by_flag_and_mask_bit() {
        use super::{REMAP_HLSL, table_entries};
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        let _turn = crate::indirect::tests::warp_turn();
        let Some(device) = crate::inplace::tests::warp() else { return };
        let code = crate::host::compile(REMAP_HLSL, windows::core::s!("remap"), windows::core::s!("cs_5_1")).expect("compiles");
        let desc = |size: u64, flags| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let make = |kind, size: u64, flags, state| -> ID3D12Resource {
            let mut r: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                device
                    .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc(size, flags), state, None, &mut r)
                    .expect("a buffer");
            }
            r.expect("a buffer")
        };
        let upload = |bytes: &[u8]| -> ID3D12Resource {
            let r = make(D3D12_HEAP_TYPE_UPLOAD, bytes.len() as u64, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
            let mut p = std::ptr::null_mut();
            // SAFETY: the mapping holds the buffer's bytes.
            unsafe {
                r.Map(0, None, Some(&mut p)).expect("mapped");
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
                r.Unmap(0, None);
            }
            r
        };
        // Two BLASes built, one the table does not know.
        let cap = 64u32;
        let (table, _) = table_entries(cap, &[(0x1000, 0xA000), (0x2000, 0xB000)], &HashSet::new());
        let table_bytes: Vec<u8> = table.iter().flat_map(|e| e.iter().flat_map(|w| w.to_le_bytes())).collect();
        // Instances: (BLAS, mask, flags).
        let given = [(0x1000u64, 0x81u32, 0x4u32), (0x2000, 0x01, 0x9), (0x3000, 0xFF, 0x4)];
        let mut inst = vec![0u8; 64 * given.len()];
        for (i, &(blas, mask, flags)) in given.iter().enumerate() {
            let at = 64 * i;
            inst[at + 48..at + 52].copy_from_slice(&(7 | (mask << 24)).to_le_bytes());
            inst[at + 52..at + 56].copy_from_slice(&(flags << 24).to_le_bytes());
            inst[at + 56..at + 64].copy_from_slice(&blas.to_le_bytes());
        }
        let (src, table_buf) = (upload(&inst), upload(&table_bytes));
        // SAFETY: the compiled shader carries its root signature.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).expect("root signature");
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .expect("pipeline");
            (root, pso)
        };
        let mut rig = crate::inplace::Rig::new(&device).expect("rig");
        for census in [1u32, 0] {
            let uav = |size| make(D3D12_HEAP_TYPE_DEFAULT, size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
            let (dst, stats, used) = (uav(inst.len() as u64), uav(256), uav(u64::from(cap) * 4));
            let params = [given.len() as u32, cap - 1, 0, 5, census];
            // SAFETY: an open list; every buffer lives through the run.
            rig.run(|list| unsafe {
                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&pso);
                list.SetComputeRoot32BitConstants(0, 5, params.as_ptr().cast(), 0);
                list.SetComputeRootShaderResourceView(1, src.GetGPUVirtualAddress());
                list.SetComputeRootShaderResourceView(2, table_buf.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(3, dst.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(4, stats.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(5, used.GetGPUVirtualAddress());
                list.Dispatch(1, 1, 1);
            })
            .expect("the remap runs");
            let words: Vec<u32> = rig
                .fetch(&stats, 0, 96)
                .expect("stats")
                .chunks(4)
                .map(|w| u32::from_le_bytes(w.try_into().unwrap()))
                .collect();
            assert_eq!((words[0], words[1]), (2, 1), "matched, missed: as before");
            let census_words = &words[8..21];
            if census == 1 {
                // total; CULL_DISABLE, FRONT_CCW, FORCE_OPAQUE, FORCE_NON_OPAQUE; mask bits 0..7.
                assert_eq!(census_words, [2, 1, 0, 1, 1, 2, 0, 0, 0, 0, 0, 0, 1], "found instances only");
            } else {
                assert!(census_words.iter().all(|&w| w == 0), "census off: {census_words:?}");
            }
            let out = rig.fetch(&dst, 0, inst.len()).expect("instances");
            let va = |i: usize| u64::from_le_bytes(out[64 * i + 56..64 * i + 64].try_into().unwrap());
            let mask = |i: usize| out[64 * i + 51];
            assert_eq!((va(0), va(1), va(2)), (0xA000, 0xB000, 0));
            assert_eq!((mask(0), mask(1), mask(2)), (0x81, 0x01, 0), "the missing BLAS's instance masked");
        }
    }

    // --- rt-settle: static BLAS inputs (`VICTORY_HW_RT_STATIC_RECHECK`,
    // `_DECODE_SETTLE`, `_BOUNDS`) ---

    use super::{
        BoundsEntry, BoundsTop, Piece, PieceKind, Recheck, Settle, StaticBook, Ticket, Verdict, aabb_extent, cpu_ranges,
        decode_title_meshlet_ib, decode_title_quant24_vb, drop_decoded, hash_title, piece_of, rebuild_into, verdict,
    };
    use std::collections::HashMap;

    /// Title-like memory: 16-byte aligned bytes that stay where they are.
    fn memory(bytes: usize) -> Vec<u128> {
        vec![0u128; bytes.div_ceil(16)]
    }

    fn base(m: &[u128]) -> u64 {
        m.as_ptr() as u64
    }

    /// One quant24 vertex (24-24-16 bits), as `decode_title_quant24_vb` reads it.
    fn quant24(q: [u32; 3]) -> [u32; 2] {
        [(q[0] << 8) | (q[1] & 0xFF), ((q[1] >> 8) & 0xFFFF) | (q[2] << 16)]
    }

    /// A quant24 vertex buffer at `at + 0x20` with its header at `at`
    /// (bias 0, swizzle 2 = xyz, scale 1).
    unsafe fn put_quant24(at: u64, verts: &[[u32; 3]]) {
        let h = at as *mut u32;
        // SAFETY: the caller's memory holds the header and the vertices.
        unsafe {
            for (i, w) in [0f32.to_bits(), 0f32.to_bits(), 0f32.to_bits(), 2, 1f32.to_bits(), 1f32.to_bits(), 1f32.to_bits(), 0]
                .into_iter()
                .enumerate()
            {
                h.add(i).write(w);
            }
            for (i, v) in verts.iter().enumerate() {
                let [w0, w1] = quant24(*v);
                h.add(8 + 2 * i).write(w0);
                h.add(9 + 2 * i).write(w1);
            }
        }
    }

    fn static_blas(dest: u64, rehydrate: bool, geometries: Vec<OwnedGeometry>) -> OwnedBuild {
        OwnedBuild {
            dest_va: dest,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: rehydrate,
            flags: 0,
            num_descs: geometries.len() as u32,
            instance_descs_va: 0,
            geometries,
            postbuild: Vec::new(),
        }
    }

    fn quant24_geometry(vb: u64, vertex_count: u32) -> OwnedGeometry {
        OwnedGeometry::Triangles {
            flags: 0,
            transform3x4: 0,
            index_format: 0,
            vertex_format: super::TITLE_QUANT24_VFMT,
            index_count: 0,
            vertex_count,
            index_buffer: 0,
            vertex_buffer: vb,
            vertex_stride: 8,
        }
    }

    /// `VICTORY_HW_RT_BOUNDS`: the decode joins the box of what it decodes
    /// (NaN positions left out); the 5 s line keeps the five largest
    /// static BLASes, one entry per BLAS, and counts those over a kilometre.
    #[test]
    fn decoded_positions_make_a_box_and_the_five_largest_are_kept() {
        let m = memory(0x100);
        let at = base(&m);
        // SAFETY: 0x20 + 3 * 8 bytes of `m`.
        unsafe { put_quant24(at, &[[0, 0, 0], [10, 20, 30], [2000, 5, 1]]) };
        let mut stage = Vec::new();
        let mut bounds = None;
        let got = decode_title_quant24_vb(at + 0x20, 3, 8, &mut stage, Some(&mut bounds));
        assert!(got.is_some(), "decoded");
        assert_eq!(bounds, Some(([0.0, 0.0, 0.0], [2000.0, 20.0, 30.0])));
        assert_eq!(aabb_extent(&bounds.unwrap()), 2000.0);
        // Without the switch nothing is gathered and the bytes are the same.
        let mut plain = Vec::new();
        decode_title_quant24_vb(at + 0x20, 3, 8, &mut plain, None).unwrap();
        assert_eq!(plain, stage);

        let entry = |key: u64, size: f32| BoundsEntry {
            key,
            rehydrate: true,
            decoded: 1,
            geometries: 1,
            aabb: ([0.0; 3], [size, 1.0, 1.0]),
        };
        let mut top = BoundsTop::new();
        for (k, size) in [(1, 10.0), (2, 5000.0), (3, 50.0), (4, 1500.0), (5, 7.0), (6, 300.0), (7, 2.0)] {
            top.note(entry(k, size));
        }
        // The same BLAS again (built again): its latest box, once.
        top.note(entry(3, 60.0));
        let got = top.take();
        assert_eq!((got.seen, got.over_km), (8, 2));
        assert_eq!(got.top.iter().map(|e| e.key).collect::<Vec<_>>(), [2, 4, 6, 3, 1], "largest first, five");
        assert_eq!(aabb_extent(&got.top[3].aabb), 60.0);
        let empty = top.take();
        assert_eq!((empty.seen, empty.over_km, empty.top.len()), (0, 0, 0), "per line");
    }

    /// `VICTORY_HW_RT_STATIC_RECHECK`: unchanged inputs are checked at 30,
    /// 120 and 600 frames and when first named, and kept; changed bytes
    /// make it built again from the title's request, its decoded indices
    /// dropped; a BLAS whose memory keeps changing is let be after
    /// [`super::RECHECK_REBUILDS`] rebuilds.
    #[test]
    fn a_static_blas_whose_bytes_changed_is_built_again_and_one_unchanged_is_not() {
        let m = memory(0x400);
        let at = base(&m);
        // SAFETY: 0x20 + 64 * 8 bytes of `m`.
        unsafe { put_quant24(at, &(0..64).map(|i| [i, 2 * i, 3 * i]).collect::<Vec<_>>()) };
        let ib_at = at + 0x300;
        let vertices = piece_of(at, 0x20 + 64 * 8, PieceKind::Vertices).expect("readable");
        let indices = piece_of(ib_at, 0x40, PieceKind::Indices).expect("readable");
        assert_eq!(hash_title(at, 0x220), Some(vertices.hash), "the same bytes, the same hash");
        assert_eq!(hash_title(0, 16), None, "unreadable");

        let mut book = StaticBook::default();
        book.track(0xA000, vec![vertices, indices], 100, true);
        book.track(0xB000, Vec::new(), 100, false);
        assert!(!book.tracked.contains_key(&0xB000), "nothing decoded on the CPU: not followed");

        let check = |book: &mut StaticBook, frame: u64| -> Vec<(u64, Recheck)> {
            let due = book.due(frame, 64, 16 << 20);
            due.into_iter()
                .filter_map(|(key, built, _, pieces)| book.checked(key, built, frame, verdict(&pieces, hash_title)).map(|r| (key, r)))
                .collect()
        };
        assert!(check(&mut book, 129).is_empty(), "not due before 30 frames");
        assert_eq!(check(&mut book, 130), [(0xA000, Recheck::Keep)], "30 frames: unchanged, kept");
        assert!(check(&mut book, 131).is_empty());
        book.named(&[0xA000, 0xC000]);
        assert_eq!(check(&mut book, 132), [(0xA000, Recheck::Keep)], "first named: checked");
        book.named(&[0xA000]);
        assert!(check(&mut book, 133).is_empty(), "named again: not again");
        assert_eq!(check(&mut book, 225), [(0xA000, Recheck::Keep)], "120 frames");
        assert!(check(&mut book, 600).is_empty());

        // The bytes change (a recycled slot, a copy landing late).
        // SAFETY: inside `m`.
        unsafe { ((at + 0x40) as *mut u32).write(0xDEAD_BEEF) };
        let due = book.due(700, 64, 16 << 20);
        assert_eq!(due.len(), 1);
        assert_eq!(verdict(&due[0].3, hash_title), Verdict::Changed(PieceKind::Vertices));
        assert_eq!(check(&mut book, 700), [(0xA000, Recheck::Rebuild)]);
        assert!(!book.tracked.contains_key(&0xA000), "until its new build");

        // Built again from the title's request; its decoded indices dropped.
        let recipe = static_blas(0xA000, true, vec![quant24_geometry(at + 0x20, 64)]);
        let mut lru = BlasLru::new(100);
        lru.asked(&recipe, 100);
        let mut waiting: Backlog<OwnedBuild> = Backlog::new();
        assert_eq!(rebuild_into(&mut waiting, &lru, &[0xA000, 0xD000], |_| BlasJob::Rehydrate), (1, 1));
        assert!(waiting.contains(0xA000), "waits to be built again (masked meanwhile)");
        assert_eq!(rebuild_into(&mut waiting, &lru, &[0xA000], |_| BlasJob::Rehydrate), (0, 0), "waits once");
        let mut cache: HashMap<(u64, u32, u32, bool), ()> = HashMap::new();
        cache.insert((ib_at, 96, 64, false), ());
        cache.insert((ib_at + 0x1000, 96, 64, false), ());
        assert_eq!(drop_decoded(&mut cache, &[vertices, indices]), 1);
        assert!(cache.contains_key(&(ib_at + 0x1000, 96, 64, false)), "others stay");

        // A check of pieces of an older build does nothing.
        book.track(0xA000, vec![piece_of(at, 0x220, PieceKind::Vertices).unwrap()], 800, true);
        assert_eq!(book.checked(0xA000, 700, 900, Verdict::Same), None);
        // Memory the title keeps rewriting: let be after the third rebuild.
        for (n, frame) in [(2, 800), (3, 1000), (4, 1200)] {
            book.track(0xA000, vec![Piece { hash: 1, ..vertices }], frame, true);
            let want = if n <= super::RECHECK_REBUILDS { Recheck::Rebuild } else { Recheck::Limit };
            assert_eq!(check(&mut book, frame + 30), [(0xA000, want)], "change {n}");
        }
        // Freed: no longer readable, let be.
        book.track(0xE000, vec![Piece { at: 0, len: 16, kind: PieceKind::Indices, hash: 0 }], 0, true);
        assert_eq!(check(&mut book, 30), [(0xE000, Recheck::Gone)]);
        // A compaction copy is followed as its source; the title freeing it forgets both.
        book.track(0xF000, vec![vertices], 0, true);
        book.copied(0xF100, 0xF000);
        assert!(book.tracked.contains_key(&0xF100));
        book.forget_where(|k| (0xF000..0xF200).contains(&k));
        assert!(book.tracked.is_empty());
    }

    /// At most so many checks a frame, and so many bytes (one always).
    #[test]
    fn rechecks_a_frame_are_bounded() {
        let mut book = StaticBook::default();
        for k in 0..100u64 {
            book.track(0x1000 + k, vec![Piece { at: 0x10, len: 1 << 20, kind: PieceKind::Vertices, hash: 0 }], 0, true);
        }
        assert_eq!(book.due(30, 64, u64::MAX).len(), 64);
        assert_eq!(book.due(30, 64, 4 << 20).len(), 4);
        assert_eq!(book.due(30, 64, 1).len(), 1, "one at least");
    }

    /// `VICTORY_HW_RT_DECODE_SETTLE`: a build waits until the submissions
    /// begun or queued when it was asked have landed; with a copy before it
    /// in its own list, until those of the next frame have; never longer
    /// than `SETTLE_MOST_FRAMES`.
    #[test]
    fn a_decode_waits_for_what_was_asked_before_it_to_land() {
        // Nothing in the air: at once.
        assert_eq!(Ticket::new(10, 5, false).ready(10, 5, 5), Settle::Ready);
        // Submissions 6 and 7 begun or queued, 4 landed: it waits.
        let mut t = Ticket::new(10, 7, false);
        assert_eq!(t.ready(10, 7, 4), Settle::Wait);
        assert_eq!(t.ready(11, 9, 6), Settle::Wait, "later ones do not count, 7 has not landed");
        assert_eq!(t.ready(11, 9, 7), Settle::Ready);
        // A copy before it in its own list: the list is submitted later.
        let mut t = Ticket::new(10, 7, true);
        assert_eq!(t.ready(10, 7, 7), Settle::Wait, "its own list has not even been submitted");
        assert_eq!(t.ready(11, 9, 8), Settle::Wait, "taken now: 9");
        assert_eq!(t.landed, Some(9));
        assert_eq!(t.ready(12, 12, 9), Settle::Ready);
        // Never for ever.
        let mut t = Ticket::new(10, 100, false);
        assert_eq!(t.ready(10 + super::SETTLE_MOST_FRAMES - 1, 100, 0), Settle::Wait);
        assert_eq!(t.ready(10 + super::SETTLE_MOST_FRAMES, 100, 0), Settle::GaveUp);

        // Held after the budget admitted it: its part given back, it waits
        // again and goes in a later call.
        let mut budget = Budget::new(SMALL);
        budget.roll(1);
        assert!(budget.admit(BlasJob::Rehydrate, 60));
        assert!(!budget.admit(BlasJob::Rehydrate, 60), "the bytes are spent");
        budget.give_back(BlasJob::Rehydrate, 60);
        assert!(budget.admit(BlasJob::Rehydrate, 60), "given back");
        let mut q: Backlog<u64> = Backlog::new();
        q.push(0xA, 0xA, BlasJob::Rehydrate, 1);
        budget.roll(2);
        assert_eq!(order(q.take(&mut budget)), [0xA]);

        // Only static requests are held: refittable ones may be asked in full every frame.
        use super::{AS_ALLOW_UPDATE, AS_FAST_TRACE, AS_PERFORM_UPDATE, settles};
        assert!(settles(&static_blas(0xA, true, Vec::new())));
        let with = |flags: i32| OwnedBuild { flags: flags as u32, ..static_blas(0xB, false, Vec::new()) };
        assert!(settles(&with(AS_FAST_TRACE)));
        assert!(!settles(&with(AS_ALLOW_UPDATE)));
        assert!(!settles(&with(AS_PERFORM_UPDATE)));
    }

    /// The rtsettle hang (every run with
    /// `VICTORY_HW_RT_DECODE_SETTLE=1`): the tickets' lock was held while
    /// title memory was read (`cpu_ranges` -> `watch::materialize` -> the
    /// runtime's lock), and the runtime unmapping memory holds that lock
    /// while it calls `title_memory_freed`, which takes the tickets' lock.
    /// What a request decodes is now looked at with no lock of ours held
    /// (the probe stands for those reads and finds the lock free), once per
    /// request: one held already is not looked at again.
    #[test]
    fn what_a_build_decodes_is_read_with_the_tickets_lock_free() {
        use super::{Probe, settle_plan};
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicU32, Ordering};
        let tickets: Mutex<HashMap<u64, Ticket>> = Mutex::new(HashMap::new());
        let probed = AtomicU32::new(0);
        let probe = |b: &OwnedBuild| -> Option<Probe> {
            assert!(tickets.try_lock().is_ok(), "the tickets' lock is held while title memory is read");
            probed.fetch_add(1, Ordering::Relaxed);
            (b.dest_va != 0xC).then_some(Probe { same_list: false })
        };
        let asked = |dest: u64, job: BlasJob| (static_blas(dest, true, Vec::new()), job, 1u64);
        // 0xA decodes and waits (6 begun, 5 landed); 0xC decodes nothing on
        // the CPU; a refit is never looked at.
        let go = vec![asked(0xA, BlasJob::Rehydrate), asked(0xC, BlasJob::Rehydrate), asked(0xD, BlasJob::Refit)];
        let (kept, held) = settle_plan(go, &[true, true, true], 10, 6, 5, &tickets, probe);
        assert_eq!(kept.iter().map(|g| g.0.dest_va).collect::<Vec<_>>(), [0xC, 0xD]);
        assert_eq!(held.iter().map(|g| g.0.dest_va).collect::<Vec<_>>(), [0xA]);
        assert_eq!(probed.load(Ordering::Relaxed), 2);
        // From the backlog, still in the air: held, not looked at again.
        let (kept, held) = settle_plan(held, &[false], 11, 8, 5, &tickets, probe);
        assert!(kept.is_empty() && held.len() == 1);
        assert_eq!(probed.load(Ordering::Relaxed), 2, "a held one is not read again");
        // Landed: given, its ticket gone.
        let (kept, held) = settle_plan(held, &[false], 12, 9, 6, &tickets, probe);
        assert!(held.is_empty() && kept.len() == 1);
        assert!(tickets.lock().unwrap().is_empty());
        // The runtime freeing memory meanwhile (its lock held, ours taken)
        // takes the tickets' lock: it is free whenever the probe runs, so
        // it is never waited for under a read of title memory.
        let (_, held) = settle_plan(vec![asked(0xE, BlasJob::Rehydrate)], &[true], 13, 20, 9, &tickets, |b| {
            let freed = tickets.try_lock().map(|mut t| t.retain(|&k, _| k != 0xE)).is_ok();
            assert!(freed, "title_memory_freed would wait here");
            probe(b)
        });
        assert_eq!(held.len(), 1);
    }

    /// What a request decodes on the CPU: quant24 vertices with their
    /// header, a meshlet index buffer to past its packed triangles; nothing
    /// for geometry copied on the card. The meshlet decode says which bytes
    /// it read.
    #[test]
    fn the_title_memory_a_build_decodes_on_the_cpu_is_known() {
        let m = memory(0x200);
        let ib = base(&m);
        // 1 meshlet (base 0), 1 packed triangle (0, 1, 2 of meshlet 0), vertex indices 5, 6, 7.
        // SAFETY: inside `m`.
        unsafe {
            let w = ib as *mut u32;
            w.write(1);
            w.add(1).write(1);
            w.add(3).write(0);
            w.add(4).write(0);
            w.add(7).write(1 << 7 | 2 << 14);
            let vi = (ib + 12 + 16 + 4) as *mut u16;
            for (i, v) in [5u16, 6, 7].into_iter().enumerate() {
                vi.add(i).write(v);
            }
        }
        let mut stage = Vec::new();
        let (off, n, extent) = decode_title_meshlet_ib(ib, 3, 8, false, &mut stage).expect("decoded");
        assert_eq!((off, n, extent), (0, 3, 12 + 16 + 4 + 3 * 2));
        assert_eq!(&stage[..6], &[5, 0, 6, 0, 7, 0]);
        // A header that claims more triangles than any mesh has is not one: no decode, and no
        // question about the gigabytes behind it.
        // SAFETY: inside `m`.
        unsafe { (ib as *mut u32).add(1).write(u32::MAX) };
        assert_eq!(decode_title_meshlet_ib(ib, 3, 8, false, &mut Vec::new()), None);
        // SAFETY: inside `m`; the one triangle again, for what follows.
        unsafe { (ib as *mut u32).add(1).write(1) };

        let meshlet = OwnedGeometry::Triangles {
            flags: 0,
            transform3x4: 0,
            index_format: super::TITLE_MESHLET_IFMT,
            vertex_format: 2,
            index_count: 3,
            vertex_count: 8,
            index_buffer: ib + 1,
            vertex_buffer: 0x10_0000,
            vertex_stride: 12,
        };
        let card = OwnedGeometry::Triangles {
            flags: 0,
            transform3x4: 0,
            index_format: 42,
            vertex_format: 2,
            index_count: 3,
            vertex_count: 8,
            index_buffer: 0x20_0000,
            vertex_buffer: 0x30_0000,
            vertex_stride: 12,
        };
        let b = static_blas(0xA, true, vec![quant24_geometry(0x40_0020, 10), meshlet, card.clone()]);
        assert_eq!(cpu_ranges(&b), [(0x40_0000, 0x20 + 9 * 8 + 8), (ib, 12 + 16 + 4 + 8 * 2)]);
        assert!(cpu_ranges(&static_blas(0xB, false, vec![card])).is_empty(), "copied on the card: not held");
    }
}

/// `VICTORY_HWRT_FREE_BATCH`: what the batched forgetting takes out, and
/// what the early-out lets through.
#[cfg(test)]
mod free_batch_tests {
    use std::collections::HashMap;
    use std::sync::{Mutex, RwLock};

    use super::{
        Backlog, BlasJob, BlasLru, BlasQueue, Budget, Caps, Freeable, KEYS, KeyBuckets, OwnedBuild, OwnedGeometry, Piece,
        PieceKind, StaticBook, Verdict, batch_begin, batch_take, forget_ranges, inside, joined, noted,
    };

    /// A small generator, the same numbers for a seed.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n.max(1)
        }
    }

    fn blas(dest: u64) -> OwnedBuild {
        OwnedBuild {
            dest_va: dest,
            source_va: 0,
            is_tlas: false,
            is_rehydrate: false,
            flags: 0,
            num_descs: 1,
            instance_descs_va: 0,
            geometries: vec![OwnedGeometry::Aabbs { flags: 0, count: 1, start_address: 0x1000, stride: 24 }],
            postbuild: Vec::new(),
        }
    }

    /// The books, as the manager keeps them (values of no interest).
    struct Books {
        as_map: RwLock<HashMap<u64, u32>>,
        queue: Mutex<BlasQueue>,
        lru: Mutex<BlasLru>,
        statics: Mutex<StaticBook>,
        settling: Mutex<HashMap<u64, u8>>,
        decoded_ibs: RwLock<HashMap<(u64, u32, u32, bool), u16>>,
        validated_ibs: RwLock<HashMap<(u64, u32, i32), u32>>,
    }

    impl Books {
        fn freeable(&self, all: bool) -> Freeable<'_, u32, u16, u8> {
            Freeable {
                as_map: &self.as_map,
                queue: &self.queue,
                lru: &self.lru,
                statics: all.then_some(&self.statics),
                settling: all.then_some(&self.settling),
                decoded_ibs: &self.decoded_ibs,
                validated_ibs: &self.validated_ibs,
            }
        }

        /// Everything kept, in a form to compare (orders kept where the
        /// books keep one).
        fn seen(&self) -> Vec<Vec<u64>> {
            let sorted = |mut v: Vec<u64>| {
                v.sort_unstable();
                v
            };
            let lru = self.lru.lock().unwrap();
            let statics = self.statics.lock().unwrap();
            let queue = self.queue.lock().unwrap();
            vec![
                sorted(self.as_map.read().unwrap().keys().copied().collect()),
                queue.waiting.keys().collect(),
                sorted(queue.waiting.items.keys().copied().collect()),
                sorted(lru.last.keys().copied().collect()),
                sorted(lru.recipes.keys().copied().collect()),
                sorted(lru.evicted.keys().copied().collect()),
                sorted(lru.rebuilding.iter().copied().collect()),
                lru.wanted.clone(),
                sorted(statics.tracked.keys().copied().collect()),
                sorted(statics.rebuilds.keys().copied().collect()),
                sorted(self.settling.lock().unwrap().keys().copied().collect()),
                sorted(self.decoded_ibs.read().unwrap().keys().map(|k| k.0 ^ (u64::from(k.1) << 48)).collect()),
                sorted(self.validated_ibs.read().unwrap().keys().map(|k| k.0 ^ (u64::from(k.1) << 48)).collect()),
            ]
        }
    }

    const BASE: u64 = 0x7_0000_0000;
    const SPAN: u64 = 48 << 20;

    /// The same books for the same seed: addresses picked from `near`
    /// (ends of ranges, so keys straddle them) and at random.
    fn books(seed: u64, near: &[u64], empty: bool) -> Books {
        let mut rng = Rng(seed);
        let pick = |rng: &mut Rng| {
            if !near.is_empty() && rng.below(3) == 0 {
                let at = near[rng.below(near.len() as u64) as usize];
                // At an end, just before it, or just past it.
                [at, at.saturating_sub(1), at + 1, at.saturating_sub(0x100)][rng.below(4) as usize]
            } else {
                BASE + rng.below(SPAN) / 0x100 * 0x100
            }
        };
        let mut b = Books {
            as_map: RwLock::new(HashMap::new()),
            queue: Mutex::new(BlasQueue { budget: Budget::new(Caps { builds: 2, bytes: 100, refits: 3 }), waiting: Backlog::new() }),
            lru: Mutex::new(BlasLru::new(10)),
            statics: Mutex::new(StaticBook::default()),
            settling: Mutex::new(HashMap::new()),
            decoded_ibs: RwLock::new(HashMap::new()),
            validated_ibs: RwLock::new(HashMap::new()),
        };
        if empty {
            return b;
        }
        let n = 40 + rng.below(200);
        for i in 0..n {
            let k = pick(&mut rng);
            match rng.below(9) {
                // The manager's own inserts (as_map, settling, the index
                // buffers) note the address first, as here; the books' methods
                // (backlog, LRU, statics) do it themselves.
                0 | 1 => {
                    noted(k);
                    b.as_map.get_mut().unwrap().insert(k, i as u32);
                }
                2 => {
                    let job = [BlasJob::Build, BlasJob::Rehydrate, BlasJob::Refit][rng.below(3) as usize];
                    b.queue.get_mut().unwrap().waiting.push(k, blas(k), job, 10);
                }
                3 => {
                    let lru = b.lru.get_mut().unwrap();
                    lru.asked(&blas(k), i);
                    match rng.below(4) {
                        0 => lru.evict(k),
                        1 => lru.copied(pick(&mut rng), k, i),
                        2 => {
                            let s = lru.submit(i);
                            lru.evict(k);
                            lru.complete(s, [k, pick(&mut rng)]);
                        }
                        _ => {}
                    }
                }
                4 => {
                    let statics = b.statics.get_mut().unwrap();
                    statics.track(k, vec![Piece { at: k, len: 0x40, kind: PieceKind::Indices, hash: i }], i, false);
                    match rng.below(3) {
                        // Built again for changed inputs: a rebuild counted.
                        0 => {
                            statics.checked(k, i, i + 1, Verdict::Changed(PieceKind::Indices));
                        }
                        1 => statics.copied(pick(&mut rng), k),
                        _ => {}
                    }
                }
                5 => {
                    noted(k);
                    b.settling.get_mut().unwrap().insert(k, 1);
                }
                6 | 7 => {
                    noted(k);
                    b.decoded_ibs.get_mut().unwrap().insert((k, rng.below(4) as u32, 3, rng.below(2) == 0), 1);
                }
                _ => {
                    noted(k);
                    b.validated_ibs.get_mut().unwrap().insert((k, rng.below(4) as u32, 0), 7);
                }
            }
        }
        // Evicted ones named since: to build again, some taken already.
        let lru = b.lru.get_mut().unwrap();
        if rng.below(2) == 0 {
            lru.take_wanted();
        }
        b
    }

    /// Freed ranges: overlapping, touching, apart, empty, repeated.
    fn ranges(rng: &mut Rng) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        for _ in 0..1 + rng.below(24) {
            let lo = BASE + rng.below(SPAN) / 0x1000 * 0x1000;
            let len = [0, 0x1_0000, 0x1000 * (1 + rng.below(64)), 2 << 20][rng.below(4) as usize];
            out.push((lo, lo + len));
            match rng.below(5) {
                // Touching the one before.
                0 => out.push((lo + len, lo + len + 0x1_0000)),
                // Inside it, or over its end.
                1 => out.push((lo + len / 2, lo + len + 0x3000)),
                // The same again.
                2 => out.push((lo, lo + len)),
                _ => {}
            }
        }
        out
    }

    /// One batched forgetting takes out exactly what a call per range takes
    /// out, from the same books, all of them looked at or not.
    #[test]
    fn a_batch_forgets_what_a_call_per_range_forgets() {
        let mut changed = 0;
        for seed in 1..=60u64 {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            let freed = ranges(&mut rng);
            let ends: Vec<u64> = freed.iter().flat_map(|r| [r.0, r.1]).collect();
            for (all, empty) in [(true, false), (false, false), (true, true)] {
                let (one, each) = (books(seed, &ends, empty), books(seed, &ends, empty));
                let through = books(seed, &ends, empty);
                assert_eq!(one.seen(), each.seen(), "the same books to begin with");
                let before = one.seen();
                let mut removed_each = 0;
                for &(lo, hi) in &freed {
                    // (`title_memory_freed` returns at once for no bytes.)
                    if lo < hi {
                        removed_each += each.freeable(all).forget(|va| lo <= va && va < hi);
                    }
                }
                let set = joined(freed.clone());
                let removed_one = one.freeable(all).forget(|va| inside(&set, va));
                assert_eq!(one.seen(), each.seen(), "seed {seed}, all {all}, ranges {freed:x?}");
                assert_eq!(removed_one, removed_each, "seed {seed}");
                // The path the runtime takes: the addresses noted by the
                // books' own inserts, the early-out, then the batch.
                let removed_through = forget_ranges(&KEYS, &through.freeable(all), freed.clone());
                assert_eq!(through.seen(), each.seen(), "early-out, seed {seed}, all {all}, ranges {freed:x?}");
                assert_eq!(removed_through, removed_each, "early-out, seed {seed}");
                if before != one.seen() {
                    changed += 1;
                }
                // Nothing kept is left in a freed range (in the books looked at).
                let left: Vec<u64> = one.as_map.read().unwrap().keys().copied().collect();
                assert!(left.iter().all(|&va| !freed.iter().any(|&(lo, hi)| lo <= va && va < hi)));
            }
        }
        assert!(changed > 60, "most batches took something out: {changed}");
    }

    #[test]
    fn joined_ranges_hold_what_the_ranges_hold() {
        assert_eq!(joined(vec![]), vec![]);
        assert_eq!(joined(vec![(5, 5), (9, 3)]), vec![], "empty ones go");
        assert_eq!(joined(vec![(10, 20), (0, 5), (5, 8), (15, 30), (40, 41), (30, 31)]), vec![(0, 8), (10, 31), (40, 41)]);
        let mut rng = Rng(77);
        for _ in 0..200 {
            let raw: Vec<(u64, u64)> = (0..rng.below(12))
                .map(|_| {
                    let lo = rng.below(1000);
                    (lo, lo + rng.below(60))
                })
                .collect();
            let set = joined(raw.clone());
            assert!(set.windows(2).all(|w| w[0].1 < w[1].0), "apart and in order: {set:?}");
            for va in 0..1100 {
                assert_eq!(inside(&set, va), raw.iter().any(|&(lo, hi)| lo <= va && va < hi), "{va} in {raw:?}");
            }
        }
    }

    /// The early-out never says "no" of a range an address noted lies in,
    /// with the buckets wrapped onto few bits or not.
    #[test]
    fn the_early_out_never_misses_a_key() {
        for bits in [64usize, 1 << 10, 1 << 20] {
            let mut rng = Rng(bits as u64 + 5);
            for _ in 0..40 {
                let keys = KeyBuckets::new(bits);
                let noted: Vec<u64> = (0..rng.below(30)).map(|_| BASE + rng.below(64 << 30)).collect();
                for &k in &noted {
                    keys.note(k);
                }
                for _ in 0..200 {
                    let lo = BASE + rng.below(64 << 30);
                    let len = [0, 1, 0x1_0000, 1 << 21, 1 << 30, rng.below(1 << 34)][rng.below(6) as usize];
                    let range = [(lo, lo + len)];
                    if noted.iter().any(|&k| lo <= k && k < lo + len) {
                        assert!(keys.maybe_any(&range), "bits {bits}: {range:x?} holds a key");
                    }
                    if len == 0 {
                        assert!(!keys.maybe_any(&range), "no bytes, nothing there");
                    }
                }
                // A key right at either end of a range.
                for &k in &noted {
                    assert!(keys.maybe_any(&[(k, k + 1)]));
                    assert!(keys.maybe_any(&[(k.saturating_sub(0x10_0000), k + 1)]));
                    assert!(keys.maybe_any(&[(0x10, 0x20), (k, k + 0x100)]), "any of several");
                }
            }
        }
        // Nothing noted: nothing there, whatever the range (unless past
        // every bit, which is "maybe").
        let keys = KeyBuckets::new(64);
        assert!(!keys.maybe_any(&[(BASE, BASE + (64 << 21))]));
        assert!(keys.maybe_any(&[(BASE, BASE + (65 << 21))]), "more stretches than bits: maybe");
        // Far apart on one bit: maybe, never no.
        keys.note(BASE);
        assert!(keys.maybe_any(&[(BASE + (64 << 21), BASE + (64 << 21) + 1)]));
        assert!(!keys.maybe_any(&[(BASE + (1 << 21), BASE + (2 << 21))]));
    }

    /// Every address the books keep was noted by the way it went in: the
    /// books' methods (backlog, LRU, statics) here, the manager's own inserts
    /// in the next test.
    #[test]
    fn what_the_books_keep_was_noted() {
        for seed in 1..=20u64 {
            let b = books(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) | 1, &[], false);
            let lru = b.lru.lock().unwrap();
            let statics = b.statics.lock().unwrap();
            let queue = b.queue.lock().unwrap();
            let kept: Vec<u64> = (lru.last.keys().chain(lru.recipes.keys()).chain(lru.evicted.keys()).chain(lru.rebuilding.iter()))
                .chain(lru.wanted.iter())
                .chain(statics.tracked.keys().chain(statics.rebuilds.keys()))
                .chain(queue.waiting.items.keys())
                .copied()
                .collect();
            assert!(!kept.is_empty());
            for va in kept {
                assert!(KEYS.maybe_any(&[(va, va + 1)]), "{va:#x} kept, not noted");
            }
        }
    }

    /// Each insert of the manager's own into the books freeing looks at
    /// (structures, settling tickets, index buffers), and each of the books'
    /// methods, notes the address before it (earlier in the same function).
    #[test]
    fn every_insert_into_the_books_is_noted() {
        let source = include_str!("hwrt.rs");
        let code = &source[..source.find("#[cfg(test)]\nmod tests {").expect("the tests")];
        let lines: Vec<&str> = code.lines().collect();
        let inserts = [
            "map.insert(",
            "cache.insert(",
            "vibs.insert(",
            "tickets.insert(",
            "self.tracked.insert(",
            "self.rebuilds.entry(",
            "self.last.insert(",
            "self.last.entry(",
            "self.recipes.insert(",
            "self.evicted.insert(",
            "self.rebuilding.insert(",
            "self.wanted.push(",
            "self.items.insert(",
        ];
        let mut found = 0;
        for (i, line) in lines.iter().enumerate() {
            if inserts.iter().any(|p| line.contains(p)) {
                found += 1;
                // Earlier in the same function.
                let from = (0..i).rev().find(|&j| lines[j].trim_start().starts_with("fn ") || lines[j].contains(" fn ")).unwrap_or(0);
                assert!(
                    lines[from..i].iter().any(|l| l.contains("noted(")),
                    "line {}: {} with no noted() before it in its function",
                    i + 1,
                    line.trim()
                );
            }
        }
        assert!(found >= 17, "the inserts were found: {found}");
    }

    /// A batch gathers on its own thread, one at a time.
    #[test]
    fn a_batch_is_one_per_thread() {
        assert!(batch_take().is_empty());
        assert!(batch_begin());
        assert!(!batch_begin(), "one under way");
        super::BATCH.with(|b| b.borrow_mut().as_mut().unwrap().push((1, 2)));
        std::thread::spawn(|| assert!(super::BATCH.with(|b| b.borrow().is_none()))).join().unwrap();
        assert_eq!(batch_take(), vec![(1, 2)]);
        assert!(super::BATCH.with(|b| b.borrow().is_none()));
        assert!(batch_begin());
        assert!(batch_take().is_empty());
    }
}
