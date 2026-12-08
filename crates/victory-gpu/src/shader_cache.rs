//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, Converter};
use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// What identifies a translation beside its container: the translator
/// (the BLAKE3 of its sources, `build.rs`), the settings it runs with, and
/// what it was told of the host. Not our executable: a rebuild of anything
/// else used to translate every shader again.
fn build() -> [u8; 32] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    static FIXED: OnceLock<Vec<u8>> = OnceLock::new();
    let fixed = FIXED.get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let mut bytes = env!("VICTORY_TRANSLATOR").as_bytes().to_vec();
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(victory_shader::emit::group_sync());
        // So are the switches that pick the form of a wave64 program:
        // without them here a run with `VICTORY_WAVE_WIDE=0` was
        // served the translations an earlier run of the same
        // executable had cached with the switch unset.
        for name in [
            "VICTORY_WAVE_WIDE",
            "VICTORY_WAVE_DEEP_SKIPS",
            "VICTORY_WAVE_OWN_BITS",
            "VICTORY_WAVE_LOCAL",
            "VICTORY_F16_NEAREST",
            "VICTORY_FILTER_3D",
            "VICTORY_HELPER_OWN",
            "VICTORY_FIRSTLANE_OWN",
            "VICTORY_FIRST_HALF",
            "VICTORY_STRICT_JOINS",
            "VICTORY_MESH_OUTPUT_STRICT",
            "VICTORY_BVH_FENCES",
            "VICTORY_BVH_BOUNDS",
            "VICTORY_THREAD_TICKET",
        ] {
            bytes.extend_from_slice(name.as_bytes());
            bytes.push(b'=');
            if let Some(value) = std::env::var_os(name) {
                bytes.extend_from_slice(value.as_encoded_bytes());
            }
            bytes.push(0);
        }
        // So is whether pixel programs keep the console's early depth test
        // (`VICTORY_EARLY_DEPTH=1`): only while it is on, so that the
        // translations cached without it are still served without it.
        if victory_shader::emit::early_depth() {
            tracing::info!(
                "VICTORY_EARLY_DEPTH=1: pixel programs whose console code tests depth before them get the host's early depth-stencil test"
            );
            bytes.extend_from_slice(b"VICTORY_EARLY_DEPTH=1");
            bytes.push(0);
        }
        // So is whether stores mark the pieces they write
        // (`VICTORY_CMP_BOUNDS=1` or `2`, `crate::host::touched`): only while
        // it is on, as above.
        if victory_shader::emit::cmp_bounds() {
            bytes.extend_from_slice(b"VICTORY_CMP_BOUNDS=1");
            bytes.push(0);
            // (And which writes mark only on a change, and whether they
            // count per site.)
            let changes = victory_shader::emit::cmp_bounds_changes();
            if changes != 0 {
                bytes.extend_from_slice(b"VICTORY_CMP_BOUNDS_CHANGES=");
                bytes.push(b'0' + changes);
                bytes.push(0);
            }
            if victory_shader::emit::cmp_bounds_sites() {
                bytes.extend_from_slice(b"VICTORY_CMP_BOUNDS_SITES=1");
                bytes.push(0);
            }
        }
        // So is whether ray-tracing node tests miss every node
        // (`VICTORY_BVH_MISS=1`, never with the builder on) and, then,
        // whether shadow rays miss too (`VICTORY_SHADOW_RAYS_LIT=1`): only
        // while it is on, so that the translations cached without it are
        // still served without it.
        let miss = victory_shader::emit::bvh_miss();
        if miss {
            tracing::info!(
                "VICTORY_BVH_MISS=1: ray-tracing node tests miss every node (shadow rays occluded)"
            );
        }
        bytes.extend(bvh_miss_key(miss, victory_shader::emit::shadow_rays_lit()));
        // Hardware ray tracing (`VICTORY_HW_RT=1`): traversal loops lifted to
        // `RayQuery`. Only when on, as above.
        if victory_shader::emit::hw_rt() {
            bytes.extend_from_slice(b"VICTORY_HW_RT=1\0");
            // `VICTORY_HW_RT_LIFT=0` (diagnostic): no loop lifted. Only when
            // set, so the lifted translations keep their key.
            if !victory_shader::emit::hw_rt_lift() {
                bytes.extend_from_slice(b"VICTORY_HW_RT_LIFT=0\0");
            }
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    for value in victory_shader::emit::host_settings() {
        hash.update(&value.to_le_bytes());
    }
    *hash.finalize().as_bytes()
}

/// The key's part for `VICTORY_BVH_MISS` and `VICTORY_SHADOW_RAYS_LIT`
/// ([`build`]): nothing while the forced miss is off, so translations
/// cached without it keep being served.
fn bvh_miss_key(miss: bool, shadow_rays_lit: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    if miss {
        bytes.extend_from_slice(b"VICTORY_BVH_MISS=1\0");
        if shadow_rays_lit {
            bytes.extend_from_slice(b"VICTORY_SHADOW_RAYS_LIT=1\0");
        }
    }
    bytes
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build()
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    host_shader(container)?;
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    // `VICTORY_SAMPLE_ZERO=<hash>:<n>[,...]`: the program of that hash
    // (16 hex digits, as the logs name it) with its `n`th sample's first
    // channel at 0 (`victory_shader::emit::with_sample_zero`), translated
    // apart from the cache.
    if let Some(nth) = sample_zero(container) {
        tracing::info!(nth, "VICTORY_SAMPLE_ZERO: a sample's first channel reads 0 in this program");
        return victory_shader::emit::with_sample_zero(nth, || victory_shader::emit::translate(container))
            .map_err(|e| e.to_string());
    }
    // `VICTORY_SMEM_SCALE=<hash>:<byte>:<factor | =value | @byte*factor>[,...]`
    // (default: the phone's screen, see `smem_scale`): that program with its
    // single-dword scalar loads from a buffer view at that byte times the
    // factor, read as the value, or read from the other byte times the factor
    // (`victory_shader::emit::with_smem_scale`), translated apart from the cache.
    if let Some((byte, how)) = smem_scale(container) {
        tracing::info!(byte, how = ?how, "VICTORY_SMEM_SCALE: a scalar load is changed in this program");
        return victory_shader::emit::with_smem_scale(byte, how, || victory_shader::emit::translate(container))
            .map_err(|e| e.to_string());
    }
    let translate = |c: &[u8]| victory_shader::emit::translate(c).map_err(|e| e.to_string());
    match CACHE.get() {
        Some(cache) => cached(cache, &build(), container, translate),
        None => translate(container),
    }
}

/// The byte and change `VICTORY_SMEM_SCALE` names for `container`, if it
/// names it.
fn smem_scale(container: &[u8]) -> Option<(u32, victory_shader::emit::SmemScale)> {
    use victory_shader::emit::SmemScale;
    static WANTED: OnceLock<Vec<(String, u32, SmemScale)>> = OnceLock::new();
    let wanted = WANTED.get_or_init(|| {
        // Unset: the phone's screen (909d7b7af414d9e0) with its exposure's
        // 1/L (byte 4) read as L/256 (byte 0 / 256): by day (L = 256) it
        // reads as on the console, and where L is lower it keeps about the
        // same brightness against the scene (x256 and =1 are the
        // same by day, 256/L^2 and 1/L too bright where L is lower).
        // `off` or `0`: none.
        std::env::var("VICTORY_SMEM_SCALE")
            .unwrap_or_else(|_| "909d7b7af414d9e0:4:@0*0.00390625".into())
            .split(',')
            .filter_map(|item| {
                let mut parts = item.trim().split(':');
                let hash = parts.next()?;
                (hash.len() >= 8).then_some(())?;
                let byte = parts.next()?.trim().parse().ok()?;
                let how = parts.next()?.trim();
                let number = |v: &str| v.trim().parse::<f32>().ok().filter(|v| v.is_finite());
                let how = if let Some(v) = how.strip_prefix('=') {
                    SmemScale::Value(number(v)?)
                } else if let Some(v) = how.strip_prefix('@') {
                    let (other, factor) = v.split_once('*').unwrap_or((v, "1"));
                    SmemScale::From(other.trim().parse().ok()?, number(factor)?)
                } else {
                    SmemScale::Times(number(how)?)
                };
                Some((hash.to_ascii_lowercase(), byte, how))
            })
            .collect()
    });
    if wanted.is_empty() {
        return None;
    }
    let hash = blake3::hash(container).to_hex();
    wanted.iter().find(|(h, ..)| hash.starts_with(h.as_str())).map(|&(_, byte, how)| (byte, how))
}

/// The sample `VICTORY_SAMPLE_ZERO` names for `container`, if it names it.
fn sample_zero(container: &[u8]) -> Option<u32> {
    static WANTED: OnceLock<Vec<(String, u32)>> = OnceLock::new();
    let wanted = WANTED.get_or_init(|| {
        std::env::var("VICTORY_SAMPLE_ZERO")
            .unwrap_or_default()
            .split(',')
            .filter_map(|pair| {
                let (hash, nth) = pair.trim().split_once(':')?;
                // (8 hex digits at least: an empty one would name every program)
                (hash.len() >= 8).then_some(())?;
                Some((hash.to_ascii_lowercase(), nth.parse().ok()?))
            })
            .collect()
    });
    if wanted.is_empty() {
        return None;
    }
    let hash = blake3::hash(container).to_hex();
    wanted.iter().find(|(h, _)| hash.starts_with(h.as_str())).map(|&(_, nth)| nth)
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out. `ran` tells a miss from a hit.
struct Translate<F> {
    translate: F,
    ran: AtomicBool,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        self.ran.store(true, Ordering::Relaxed);
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        Ok(encode(&shader))
    }
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let converter = Translate {
        translate,
        ran: AtomicBool::new(false),
    };
    for _ in 0..2 {
        let path = cache
            .get_or_convert(&converter, &input)
            .map_err(|e| format!("{e:#}"))?;
        if let Some(shader) = std::fs::read(&path).ok().and_then(|b| decode(&b)) {
            let (counter, what) = if converter.ran.load(Ordering::Relaxed) {
                (&MISSES, "translated and cached")
            } else {
                (&HITS, "from the cache")
            };
            counter.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader {what}");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "unreadable shader cache entry; translating again");
        let _ = std::fs::remove_file(&path);
    }
    MISSES.fetch_add(1, Ordering::Relaxed);
    (converter.translate)(container)
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    // With `VICTORY_HW_RT=1`: the ray queries' record after the rest, none
    // for a program without any (so every other entry is as before).
    let q = &s.ray_queries;
    if *q != victory_shader::emit::RayQueries::default() {
        word(&mut out, q.tlas_srvs.len() as u32);
        for &(tlas, table, dword) in &q.tlas_srvs {
            word(&mut out, u32::from(tlas));
            word(&mut out, u32::from(table));
            word(&mut out, dword);
        }
        word(&mut out, u32::from(q.found[0]) | u32::from(q.found[1]) << 16);
        word(&mut out, u32::from(q.lifted[0]) | u32::from(q.lifted[1]) << 16);
        let why = q.why.as_deref().unwrap_or("");
        word(&mut out, why.len() as u32);
        out.extend(why.as_bytes());
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.word()? as usize;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.word()? as usize;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.word()? as usize;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.word()? as usize;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    let mut ray_queries = victory_shader::emit::RayQueries::default();
    if !r.0.is_empty() {
        let n = r.word()? as usize;
        for _ in 0..n.min(64) {
            ray_queries.tlas_srvs.push((
                u8::try_from(r.word()?).ok()?,
                u8::try_from(r.word()?).ok()?,
                r.word()?,
            ));
        }
        if n > 64 {
            return None;
        }
        let (found, lifted) = (r.word()?, r.word()?);
        ray_queries.found = [found as u16, (found >> 16) as u16];
        ray_queries.lifted = [lifted as u16, (lifted >> 16) as u16];
        let why = r.list()?;
        if !why.is_empty() {
            ray_queries.why = Some(String::from_utf8(why).ok()?);
        }
    }
    r.0.is_empty().then_some(HostShader {
        ray_queries,
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `VICTORY_HW_RT`: a program's ray queries are kept in its entry, after
    /// the rest and only when it has any, so entries without stay as before.
    #[test]
    fn a_program_with_ray_queries_comes_back_with_them_and_one_without_as_before() {
        let plain = shader();
        let plain_bytes = encode(&plain);
        let mut lifted = shader();
        lifted.ray_queries = victory_shader::emit::RayQueries {
            tlas_srvs: vec![(victory_shader::emit::SLOT_TLAS_BASE, 1, 16)],
            found: [3, 1],
            lifted: [2, 0],
            why: Some("bvh32: orphan inner/unpaired bvh32".to_owned()),
        };
        let bytes = encode(&lifted);
        assert!(bytes.starts_with(&plain_bytes), "the record goes after the rest");
        let back = decode(&bytes).expect("decoded");
        assert_eq!(back.ray_queries, lifted.ray_queries);
        assert_eq!(decode(&plain_bytes).expect("decoded").ray_queries, Default::default());
        assert!(decode(&bytes[..bytes.len() - 1]).is_none(), "a cut record is no entry");
    }

    /// Translations with and without `VICTORY_BVH_MISS` (and, with it,
    /// `VICTORY_SHADOW_RAYS_LIT`) are cached apart; with it off the key is
    /// as before the switch existed.
    #[test]
    fn the_forced_miss_is_keyed_only_while_on() {
        assert!(bvh_miss_key(false, false).is_empty());
        assert!(bvh_miss_key(false, true).is_empty());
        let (on, lit) = (bvh_miss_key(true, false), bvh_miss_key(true, true));
        assert!(!on.is_empty());
        assert_ne!(on, lit);
    }

    fn shader() -> HostShader {
        HostShader {
            ray_queries: Default::default(),
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
        }
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail).is_err());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
    }
}
