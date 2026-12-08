//! Indirect executions whose records carry their root constants
//! (`VICTORY_MERGE_BINDINGS=1`, [`super::merge`]): a command signature of a
//! constants argument per stage with user data (all its dwords), then the
//! draw, dispatch or mesh argument, made against the pipeline's root
//! signature. Each record is the constants followed by the clamped record
//! ([`super::batch::Table::place_carried`]).

use windows::Win32::Graphics::Direct3D12::*;

/// The arguments and the stride of records of `kind` (PC numbering, the
/// D3D12 argument type) carrying the dwords of `params` (root parameter,
/// dwords), in that order. `None` for a kind without records or no dwords.
pub(crate) fn layout(kind: u32, params: &[(u32, u32)]) -> Option<(Vec<D3D12_INDIRECT_ARGUMENT_DESC>, u32)> {
    let record = super::min_stride(kind)?;
    let dwords: u32 = params.iter().map(|p| p.1).sum();
    if dwords == 0 {
        return None;
    }
    let mut args: Vec<D3D12_INDIRECT_ARGUMENT_DESC> = params
        .iter()
        .map(|&(param, n)| D3D12_INDIRECT_ARGUMENT_DESC {
            Type: D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT,
            Anonymous: D3D12_INDIRECT_ARGUMENT_DESC_0 {
                Constant: D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                    RootParameterIndex: param,
                    DestOffsetIn32BitValues: 0,
                    Num32BitValuesToSet: n,
                },
            },
        })
        .collect();
    args.push(D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32), ..Default::default() });
    Some((args, 4 * dwords + record))
}

/// The signature of [`layout`] on `device` for `root`, and its stride.
pub(crate) fn signature_on(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    kind: u32,
    params: &[(u32, u32)],
) -> windows::core::Result<(ID3D12CommandSignature, u32)> {
    let (args, stride) = layout(kind, params).ok_or_else(windows::core::Error::empty)?;
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: args.len() as u32,
        pArgumentDescs: args.as_ptr(),
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of live arguments; the root signature is the
    // pipeline's, which the constants arguments name parameters of.
    unsafe { device.CreateCommandSignature(&desc, root, &mut signature)? };
    signature.map(|s| (s, stride)).ok_or_else(windows::core::Error::empty)
}

/// Signatures made ([`signature_on`]), each with the root signature it was
/// made for, which it keeps: a root signature released while its address is
/// a key would let another made there find a signature of the first.
#[derive(Default)]
pub(crate) struct Signatures {
    made: std::collections::HashMap<(usize, u32, Vec<(u32, u32)>), (ID3D12RootSignature, Option<(ID3D12CommandSignature, u32)>)>,
}

impl Signatures {
    /// The signature for `root`, `kind` and `params` on `device`, made the
    /// first time it is asked for (`None` if refused, then and after).
    pub(crate) fn get(
        &mut self,
        device: &ID3D12Device,
        root: &ID3D12RootSignature,
        kind: u32,
        params: &[(u32, u32)],
    ) -> Option<(ID3D12CommandSignature, u32)> {
        use windows::core::Interface;
        let key = (root.as_raw() as usize, kind, params.to_vec());
        if let Some((_, s)) = self.made.get(&key) {
            return s.clone();
        }
        let s = match signature_on(device, root, kind, params) {
            Ok(s) => Some(s),
            Err(e) => {
                tracing::warn!(error = %e, kind, ?params, "a signature of carried root constants refused");
                None
            }
        };
        self.made.insert(key, (root.clone(), s.clone()));
        s
    }
}

/// [`Signatures::get`] on the host device, for the process.
pub(crate) fn signature(root: &ID3D12RootSignature, kind: u32, params: &[(u32, u32)]) -> Option<(ID3D12CommandSignature, u32)> {
    static MADE: std::sync::OnceLock<std::sync::Mutex<Signatures>> = std::sync::OnceLock::new();
    let host = crate::host::host()?;
    let mut made = MADE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    made.get(&host.device, root, kind, params)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The references held to `root`, read by taking one and giving it back.
    fn references(root: &ID3D12RootSignature) -> u32 {
        use windows::core::Interface;
        // SAFETY: a live COM object; the reference taken is given back.
        unsafe {
            let raw = root.as_raw();
            let vtable = Interface::vtable(root);
            let taken = (vtable.base__.base__.base__.AddRef)(raw);
            (vtable.base__.base__.base__.Release)(raw);
            taken - 1
        }
    }

    /// A signature cached for a root signature keeps it alive: another one
    /// made later at the same address must not find the first's signature.
    #[test]
    fn the_cache_keeps_the_root_signatures_its_signatures_were_made_for() {
        let Some(device) = crate::indirect::tests::warp_device() else {
            return;
        };
        let root = crate::indirect::tests::compute_root(&device, "RootConstants(num32BitConstants=2, b0), UAV(u0)")
            .expect("the test's root signature must compile");
        // What making a signature alone holds of it.
        let before = references(&root);
        let alone = signature_on(&device, &root, 2, &[(0, 2)]).expect("a signature");
        let held_alone = references(&root) - before;
        drop(alone);
        let mut cache = Signatures::default();
        let made = cache.get(&device, &root, 2, &[(0, 2)]).expect("a signature");
        assert_eq!(references(&root) - before, held_alone + 1, "the cache holds the root signature");
        // Found again for the same root signature, not made anew.
        let again = cache.get(&device, &root, 2, &[(0, 2)]).expect("a signature");
        use windows::core::Interface;
        assert_eq!(made.0.as_raw(), again.0.as_raw());
    }

    #[test]
    fn records_carry_each_stage_s_dwords_then_the_record() {
        let (args, stride) = layout(1, &[(0, 5), (3, 2)]).expect("a layout");
        assert_eq!(stride, 4 * 7 + 20);
        assert_eq!(args.len(), 3);
        // SAFETY: constants arguments.
        let c = |i: usize| unsafe { args[i].Anonymous.Constant };
        assert_eq!(args[0].Type, D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT);
        assert_eq!((c(0).RootParameterIndex, c(0).DestOffsetIn32BitValues, c(0).Num32BitValuesToSet), (0, 0, 5));
        assert_eq!((c(1).RootParameterIndex, c(1).Num32BitValuesToSet), (3, 2));
        assert_eq!(args[2].Type, D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED);
        assert_eq!(layout(2, &[(0, 1)]).map(|l| l.1), Some(4 + 12));
        assert_eq!(layout(10, &[(1, 3)]).map(|l| l.1), Some(12 + 12));
        assert!(layout(2, &[]).is_none());
        assert!(layout(7, &[(0, 1)]).is_none());
    }
}
