//! How long `D3D12CreateDevice` takes for this executable, twice in a row.
//!
//!     cargo build --release -p victory-gpu --example device_time
//!
//! Why: in the game's starts the host device took 10.5-13.2 s to
//! make, every time, while the driver's shader cache for victory.exe sat at its
//! 16 GB ceiling. The driver keeps its cache per executable: a copy of this one
//! named `victory.exe` against one named otherwise says whether that cache is
//! what the time goes to.

use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::{D3D12CreateDevice, ID3D12Device};

fn main() -> windows::core::Result<()> {
    for round in 1..=2 {
        let began = std::time::Instant::now();
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)? };
        let exe = std::env::current_exe().ok();
        println!(
            "device {round}: {} ms ({})",
            began.elapsed().as_millis(),
            exe.as_deref().map(|p| p.display().to_string()).unwrap_or_default()
        );
        drop(device);
    }
    Ok(())
}
