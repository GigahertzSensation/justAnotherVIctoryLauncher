//! Which of a program's views its stores can reach.
//!
//! The host declares every UAV a storing shader reads as written, and our
//! compare after the submission then hashes all of it (the 174 MB constants
//! heap, read through a table UAV by programs that store elsewhere, was
//! compared whole about 13 times a frame). A buffer or image store or
//! atomic names its descriptor in SGPRs; [`crate::resource::track`] traces
//! where those come from. An entry of the used resources that no store's
//! descriptor comes from cannot be written by the program.
//!
//! Anything not traced to one entry counts against knowing: a store whose
//! descriptor comes from a table at a computed index reaches every entry of
//! that table and any view picked by index ([`StoredViews::indexed`]); a
//! descriptor from anywhere else (numbers in the code, memory), code that
//! calls or jumps through registers, scalar stores by address, or an
//! instruction that does not decode make the answer unknown (`None`).
//! Stores by address (`global_*`, `flat_*`) go to title memory and are
//! declared by the host's own path for them, not through views.

use std::collections::HashMap;

use crate::gfx10::Encoding;
use crate::native::{NativeProgram, RootType};
use crate::resource::{Address, Role, Site, Source};

/// Of [`NativeProgram::used`], what stores can reach.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredViews {
    /// Per used resource, in order: a store's descriptor may come from it.
    pub entries: Vec<bool>,
    /// A store's descriptor may come from a table entry picked by a
    /// computed index (any entry of that table, or a view picked by index).
    pub indexed: bool,
    /// Per used resource: the stores that reach it (byte offset in the
    /// code, name), for the diagnostics.
    pub reach: Vec<Vec<(usize, &'static str)>>,
    /// The stores that reach any entry by a computed index.
    pub indexed_by: Vec<(usize, &'static str)>,
}

/// What `native`'s stores can reach; `None` when that is not known.
pub fn stored_views(native: &NativeProgram) -> Option<StoredViews> {
    reach(native).ok()
}

/// [`stored_views`], or why it is not known.
pub fn reach(native: &NativeProgram) -> Result<StoredViews, String> {
    let p = crate::spill::build(native).map_err(|e| format!("the program does not build: {e}"))?;
    let st = crate::structure::structure(&p);
    let res = crate::resource::track(&p, &native.layout, native.stage, st.as_ref().ok())
        .map_err(|e| format!("its descriptors do not trace: {e}"))?;
    let scalar: HashMap<Site, Address> = res.scalar.iter().copied().collect();
    let mut by_site: HashMap<Site, Vec<&Source>> = HashMap::new();
    for d in res.descriptors.iter().filter(|d| d.role == Role::Resource) {
        by_site.entry(d.site).or_default().push(&d.source);
    }
    let mut out = StoredViews {
        entries: vec![false; native.used.len()],
        indexed: false,
        reach: vec![Vec::new(); native.used.len()],
        indexed_by: Vec::new(),
    };
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.machine.name();
            let stores = |n: Option<&str>| n.is_none_or(|n| n.contains("store") || n.contains("atomic"));
            match inst.machine.encoding {
                Encoding::Mubuf | Encoding::Mtbuf | Encoding::Mimg => {
                    if !stores(name) {
                        continue;
                    }
                }
                Encoding::Smem => {
                    if !stores(name) {
                        continue;
                    }
                    // A scalar store by address (not through a descriptor).
                    if !name.is_some_and(|n| n.starts_with("s_buffer_")) {
                        return Err(format!("{} at {:#x}: a scalar store by address", name.unwrap_or("?"), inst.machine.offset));
                    }
                }
                Encoding::Sop1 => {
                    if name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")) {
                        return Err(format!("{} at {:#x}: a jump through registers", name.unwrap_or("?"), inst.machine.offset));
                    }
                    continue;
                }
                // By address, or not memory.
                _ => continue,
            }
            let what = (inst.machine.offset, name.unwrap_or("?"));
            let sources = by_site
                .get(&(b, i))
                .ok_or_else(|| format!("{} at {:#x}: no traced descriptor", what.1, what.0))?;
            for leaf in sources.iter().flat_map(|s| s.leaves()) {
                mark(native, &scalar, leaf, &mut out, what)
                    .ok_or_else(|| format!("{} at {:#x}: its descriptor comes from {leaf:?}", what.1, what.0))?;
            }
        }
    }
    Ok(out)
}

/// With `VICTORY_CMP_BOUNDS` (`emit::SLOT_TOUCHED`): the table entries
/// (root parameter, dword of the entry's first descriptor dword) every
/// store and atomic of the program through which can mark the pieces it
/// writes: a buffer store or atomic (`buffer_*`) whose descriptor is loaded,
/// at one place the code fixes, from exactly the start of a used resource's
/// entry, a buffer view of unordered access. An entry any other store may
/// reach (an image store, a scalar buffer store, a descriptor chosen between
/// several or by a computed index) is left out; any store whose reach is not
/// known (see [`reach`]) leaves out every entry.
pub(crate) fn touchable(
    p: &crate::ir::Program,
    res: &crate::resource::Resources,
    native: &NativeProgram,
) -> std::collections::HashSet<(u8, u32)> {
    use std::collections::HashSet;
    let scalar: HashMap<Site, Address> = res.scalar.iter().copied().collect();
    let mut by_site: HashMap<Site, Vec<&Source>> = HashMap::new();
    for d in res.descriptors.iter().filter(|d| d.role == Role::Resource) {
        by_site.entry(d.site).or_default().push(&d.source);
    }
    let mut good: HashSet<(u8, u32)> = HashSet::new();
    let mut bad: HashSet<(u8, u32)> = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let name = inst.machine.name();
            let stores = |n: Option<&str>| n.is_none_or(|n| n.contains("store") || n.contains("atomic"));
            let buffer = match inst.machine.encoding {
                Encoding::Mubuf => {
                    if !stores(name) {
                        continue;
                    }
                    true
                }
                Encoding::Mtbuf | Encoding::Mimg => {
                    if !stores(name) {
                        continue;
                    }
                    false
                }
                Encoding::Smem => {
                    if !stores(name) {
                        continue;
                    }
                    if !name.is_some_and(|n| n.starts_with("s_buffer_")) {
                        return HashSet::new();
                    }
                    false
                }
                Encoding::Sop1 => {
                    if name.is_none_or(|n| matches!(n, "s_setpc_b64" | "s_swappc_b64")) {
                        return HashSet::new();
                    }
                    continue;
                }
                _ => continue,
            };
            let Some(sources) = by_site.get(&(b, i)) else {
                return HashSet::new();
            };
            if buffer
                && let [Source::Loaded { load, first }] = sources.as_slice()
                && let Some(entry) = exact_entry(native, &scalar, load, *first)
            {
                good.insert(entry);
                continue;
            }
            // Its entries, all of them marked as not marking.
            for leaf in sources.iter().flat_map(|s| s.leaves()) {
                let mut seen = StoredViews {
                    entries: vec![false; native.used.len()],
                    indexed: false,
                    reach: vec![Vec::new(); native.used.len()],
                    indexed_by: Vec::new(),
                };
                if mark(native, &scalar, leaf, &mut seen, (0, "")).is_none() || seen.indexed {
                    return HashSet::new();
                }
                for (u, _) in native.used.iter().zip(&seen.entries).filter(|(_, s)| **s) {
                    bad.insert((u.slot, u.table_offset_dwords));
                }
            }
        }
    }
    // (An entry of the same 32-byte record as one left out is left out too:
    // several used resources may name one descriptor.)
    good.retain(|&(slot, dword)| !bad.iter().any(|&(s, d)| s == slot && d / 8 == dword / 8));
    good
}

/// The program's buffer stores and atomics (`buffer_*`), by code offset:
/// `VICTORY_CMP_BOUNDS_SITES`'s sites, numbered in this order.
pub fn touch_sites(native: &NativeProgram) -> Vec<(usize, &'static str)> {
    crate::spill::build(native).map(|p| sites_of(&p)).unwrap_or_default()
}

/// [`touch_sites`] of a built program.
pub(crate) fn sites_of(p: &crate::ir::Program) -> Vec<(usize, &'static str)> {
    let mut sites: Vec<(usize, &'static str)> = p
        .blocks
        .iter()
        .flat_map(|b| &b.insts)
        .filter(|i| i.machine.encoding == Encoding::Mubuf)
        .filter_map(|i| {
            let name = i.machine.name()?;
            (name.contains("store") || name.contains("atomic")).then_some((i.machine.offset, name))
        })
        .collect();
    sites.sort_unstable();
    sites.dedup();
    sites
}

/// The used resource (root parameter, dword) whose entry's first dword the
/// scalar load `load` reads its descriptor from, at `first`: a buffer view
/// of unordered access in a table, at a place the code fixes.
fn exact_entry(native: &NativeProgram, scalar: &HashMap<Site, Address>, load: &Site, first: u8) -> Option<(u8, u32)> {
    let a = scalar.get(load).filter(|a| a.dynamic.is_none())?;
    let rp = native.layout.get(a.param)?;
    if rp.root != RootType::Table {
        return None;
    }
    let dword = a.offset / 4 + u32::from(first);
    let u = native.used.iter().find(|u| {
        u.root == RootType::Table
            && u.user_data == rp.user_data
            && u.table_offset_dwords == dword
            && u.kind == crate::native::ResourceType::Uav
            && u.dwords == 4
    })?;
    Some((u.slot, u.table_offset_dwords))
}

/// `leaf`, the source of a store's descriptor, marked in `out`; `None` if
/// it is not a used resource's.
fn mark(
    native: &NativeProgram,
    scalar: &HashMap<Site, Address>,
    leaf: &Source,
    out: &mut StoredViews,
    what: (usize, &'static str),
) -> Option<()> {
    match leaf {
        Source::Loaded { load, first } | Source::Fetched { load, first } => {
            let a = scalar.get(load)?;
            let rp = native.layout.get(a.param)?;
            if rp.root != RootType::Table {
                return None;
            }
            let of_table = |u: &crate::native::UsedResource| u.root == RootType::Table && u.user_data == rp.user_data;
            if a.dynamic.is_some() {
                out.indexed = true;
                out.indexed_by.push(what);
                for (k, u) in native.used.iter().enumerate() {
                    if of_table(u) {
                        out.entries[k] = true;
                        out.reach[k].push(what);
                    }
                }
                return Some(());
            }
            let dword = a.offset / 4 + u32::from(*first);
            match native
                .used
                .iter()
                .enumerate()
                .filter(|(_, u)| of_table(u) && u.table_offset_dwords <= dword)
                .max_by_key(|(_, u)| u.table_offset_dwords)
            {
                Some((k, u)) => {
                    out.entries[k] = true;
                    out.reach[k].push(what);
                    // Past that entry's 32-byte record: another record of
                    // the table, which the program does not name.
                    if dword - u.table_offset_dwords >= 8 {
                        out.indexed = true;
                        out.indexed_by.push(what);
                    }
                }
                // Past the entries the program names: a view picked from the
                // table's range.
                None => {
                    out.indexed = true;
                    out.indexed_by.push(what);
                }
            }
            Some(())
        }
        Source::Built { address, .. } => {
            let rp = native.layout.get(address.param)?;
            let mut any = false;
            for (k, u) in native.used.iter().enumerate() {
                if u.root == RootType::Descriptor && u.user_data == rp.user_data {
                    out.entries[k] = true;
                    out.reach[k].push(what);
                    any = true;
                }
            }
            any.then_some(())
        }
        _ => None,
    }
}

/// `VICTORY_KNOWN_SHADERS=<known-shaders.bin> VICTORY_STORED_HASHES=<hash,...>
/// cargo test -p victory-shader stored -- --ignored --nocapture`: what the
/// stores of those programs of a local shader cache (never in the
/// repository) reach, or why it is not known.
#[cfg(test)]
mod local {
    #[test]
    #[ignore = "reads a local shader cache of the title (VICTORY_KNOWN_SHADERS)"]
    fn what_the_stores_of_cached_programs_reach() {
        let (Some(path), Some(wanted)) = (std::env::var_os("VICTORY_KNOWN_SHADERS"), std::env::var("VICTORY_STORED_HASHES").ok())
        else {
            eprintln!("VICTORY_KNOWN_SHADERS / VICTORY_STORED_HASHES not set: skipped");
            return;
        };
        let wanted: Vec<String> = wanted.split(',').map(|h| h.trim().to_ascii_lowercase()).collect();
        let bytes = std::fs::read(&path).expect("the shader cache");
        let mut pos = 0;
        while pos + 37 <= bytes.len() {
            let hash: String = bytes[pos + 1..pos + 9].iter().map(|b| format!("{b:02x}")).collect();
            let len = u32::from_le_bytes(bytes[pos + 33..pos + 37].try_into().expect("4")) as usize;
            pos += 37;
            let Some(container) = bytes.get(pos..pos + len) else { break };
            pos += len;
            if !wanted.iter().any(|w| *w == hash) {
                continue;
            }
            let Ok(c) = crate::dxbc::Container::parse(container) else { continue };
            let Some(part) = c.part(crate::dxbc::FourCC::DXIL).or(c.part(crate::dxbc::FourCC::ACCC)) else { continue };
            let Ok(natives) = crate::native_programs(part.data) else { continue };
            for n in &natives {
                println!("== {hash} {:?}: layout {:?}", n.stage, n.layout);
                for (k, u) in n.used.iter().enumerate() {
                    println!("   used {k}: {u:?}");
                }
                match super::reach(n) {
                    Ok(r) => {
                        for (k, by) in r.reach.iter().enumerate() {
                            if !by.is_empty() {
                                println!("   used {k} reached by {by:x?}");
                            }
                        }
                        println!("   indexed {} by {:x?}", r.indexed, r.indexed_by);
                    }
                    Err(why) => println!("   not known: {why}"),
                }
                if let Ok(code) = crate::gfx10::decode(&n.code) {
                    for i in code.iter().filter(|i| i.name().is_some_and(|n| n.contains("store") || n.contains("atomic"))) {
                        println!("   {:#06x} {} {:08x?}", i.offset, i.name().unwrap_or("?"), i.words);
                    }
                }
            }
        }
    }
}
