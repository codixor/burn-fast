use anyhow::{Context, Result, ensure};
pub fn check_host_headroom(bytes: usize, extra: usize) -> Result<()> {
    ensure!(usize::BITS >= 64 && cfg!(target_endian = "little"), "64-bit little-endian host required");
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let required = (bytes as u64).checked_add(extra as u64).context("host reservation overflow")?;
    ensure!(sys.available_memory() >= required, "insufficient physical memory for packed weights and host reserve");
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut status =
            MEMORYSTATUSEX { dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
        // SAFETY: initialized, correctly sized output buffer for this synchronous query.
        ensure!(
            unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.ullAvailPageFile >= required,
            "insufficient Windows commit headroom"
        );
    }
    Ok(())
}
