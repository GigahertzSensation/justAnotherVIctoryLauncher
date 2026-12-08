//! Root SRVs read through a view heap index in user data
//! ([`super::set_root_srv_index`], `VICTORY_ROOT_SRV_INDEX=1` on the host):
//! the shader declares a [`super::USER_ROOT_SRV_INDEX`] dword for the root
//! parameter instead of a root SRV binding, so the host can change the view
//! from one record of an indirect execution to the next (a root constant
//! can, a descriptor table cannot).

use super::{HostShader, USER_ROOT_SRV_INDEX, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

/// The title's root parameter of the root SRV.
const SLOT: u8 = 4;

/// Loads dword 0 of the root SRV whose address is in s[0:1] (a raw buffer
/// descriptor built around it in s[4:7]) and stores it at byte 0 of the
/// raw UAV at dword 16 of the table at s2.
const PROGRAM: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0301, // s_mov_b32 s5, s1
    0xBE86_03C1, // s_mov_b32 s6, -1
    0xBE87_03FF, // s_mov_b32 s7, 0x31016fac
    0x3101_6FAC,
    0xE030_0000, // buffer_load_dword v1, off, s[4:7], 0
    0x8001_0100,
    0xBE88_0302, // s_mov_b32 s8, s2
    0xBE89_0380, // s_mov_b32 s9, 0
    0xF408_0504, // s_load_dwordx4 s[20:23], s[8:9], 64
    0xFA00_0040,
    0xE070_0000, // buffer_store_dword v1, off, s[20:23], 0
    0x8005_0100,
    0xBF81_0000, // s_endpgm
];

/// Lowers [`PROGRAM`] (one wave32 thread) with root SRVs read through an
/// index (`indexed`) or as root SRVs.
fn build(indexed: bool) -> Result<HostShader, ShaderError> {
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![
            RootParam {
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                sgprs: 2,
                base_register: 0,
                user_data: 0,
                slot: SLOT,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 2,
                slot: 0,
            },
        ],
        used: vec![
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Descriptor,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 0,
                slot: SLOT,
            },
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 16,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 2,
                slot: 0,
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 3 << 1,
            threads: [1, 1, 1],
        }),
        code: PROGRAM.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    super::shader::ROOT_SRV_INDEX_HERE.set(Some(indexed));
    let p = ir::build(&native.code, native.wave64, native.vgprs)?;
    let st = structure::structure(&p)?;
    let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    let lowered = lower::lower(&lower::Parts {
        native: &native,
        p: &p,
        st: &st,
        io: &io,
        res: &res,
        inputs: Vec::new(),
        outputs: Vec::new(),
        prims: Vec::new(),
        mesh_stride: 0,
    });
    super::shader::ROOT_SRV_INDEX_HERE.set(None);
    let lowered = lowered?;
    let shader = HostShader {
        ray_queries: Default::default(),
        stage: HwStage::Cs,
        dxil: lowered.dxil,
        user_data: lowered.user_data,
        samplers: lowered.samplers,
        static_samplers: Vec::new(),
        root_cbvs: lowered.root_cbvs,
        root_srvs: lowered.root_srvs,
        root_uavs: lowered.root_uavs,
        root_indexed_views: Vec::new(),
    };
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone())
            .expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
    Ok(shader)
}

#[test]
fn a_root_srv_is_a_root_srv_without_the_option() {
    let shader = build(false).expect("lowered");
    assert_eq!(shader.root_srvs, vec![SLOT]);
    assert!(!shader.user_data.iter().any(|u| u.root == RootType::Other(USER_ROOT_SRV_INDEX)));
}

#[test]
fn a_root_srv_is_read_through_a_user_data_index_with_the_option() {
    let shader = build(true).expect("lowered");
    assert!(shader.root_srvs.is_empty(), "root SRVs: {:?}", shader.root_srvs);
    let index: Vec<_> = shader
        .user_data
        .iter()
        .filter(|u| u.root == RootType::Other(USER_ROOT_SRV_INDEX))
        .collect();
    assert_eq!(index.len(), 1, "user data: {:?}", shader.user_data);
    assert_eq!(index[0].slot, SLOT);
}

#[test]
fn the_index_in_user_data_picks_the_view_the_shader_reads() {
    use super::host::{Dispatch, Host, Root, Stride, View};
    let shader = build(true).expect("lowered");
    let first: Vec<u32> = (0..8).map(|i| 0x1000 + i).collect();
    let second: Vec<u32> = (0..8).map(|i| 0x2000 + i).collect();
    // The two buffers at heap slots 0 and 1, the UAV at 2: the table's
    // dword 16 (64 bytes, two console descriptors) from slot 0 on.
    let views = [
        View::Buffer { data: &first, stride: Stride::Raw },
        View::Buffer { data: &second, stride: Stride::Raw },
        View::RawUav(32),
    ];
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("warp", true)] {
        let host = match Host::new(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("no SM 6.6 {label} device ({e}); skipped");
                continue;
            }
        };
        let (root, pso) = host.compute_pipeline(&shader).expect("a pipeline");
        let mut ud = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            ud[u.index as usize] = match u.root {
                RootType::Other(USER_ROOT_SRV_INDEX) => 1,
                RootType::Table => 0,
                // (`VICTORY_CMP_BOUNDS`: the marks' words, 0: our spare dwords.)
                RootType::Other(k) if (super::USER_TOUCHED..=super::USER_TOUCHED + 4).contains(&k) => 0,
                other => panic!("unexpected user data {other:?}"),
            };
        }
        let words = host
            .dispatch(
                &root,
                &pso,
                &Dispatch { roots: vec![(0, Root::Constants(ud))], views: &views, samplers: &[], groups: [1, 1, 1] },
            )
            .unwrap_or_else(|e| panic!("{label}: dispatch failed: {e}"));
        assert_eq!(words[0][0], 0x2000, "{label}");
        ran += 1;
    }
    eprintln!("ran on {ran} devices");
}

#[test]
fn the_option_is_part_of_the_host_settings_the_cache_keys_on() {
    super::shader::ROOT_SRV_INDEX_HERE.set(Some(false));
    let off = super::host_settings();
    super::shader::ROOT_SRV_INDEX_HERE.set(Some(true));
    let on = super::host_settings();
    super::shader::ROOT_SRV_INDEX_HERE.set(None);
    assert_ne!(off, on);
}
