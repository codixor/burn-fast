//! Gates shared by both MiniCPM runtimes. No Vulkan or model work in this module.
use anyhow::{Context, Result, ensure};
use std::path::Path;
#[cfg(windows)]
mod windows;

pub(crate) const GIB: u64 = 1 << 30;
pub(crate) const RUN_FLOOR: u64 = 5 * GIB;
const START_FLOOR: u64 = 6 * GIB;
#[cfg(any(test, feature = "gpu", feature = "polaris"))]
const RX580_MAX: u64 = 3072 << 20;

#[cfg(any(test, feature = "gpu", feature = "polaris"))]
pub(crate) fn is_rx580(vendor: u32, name: &str) -> bool {
    if vendor != 0x1002 {
        return false;
    }
    // Driver names vary in case, spacing and punctuation.
    let normalized = name.chars().filter(char::is_ascii_alphanumeric).collect::<String>().to_ascii_uppercase();
    normalized.contains("RX580")
}

#[cfg(any(test, feature = "gpu", feature = "polaris"))]
pub(crate) fn cache_limit(requested: u64, rx580: bool) -> u64 {
    if rx580 { requested.min(RX580_MAX) } else { requested }
}

#[derive(Clone, Copy)]
struct Available {
    physical: u64,
    process_commit: u64,
    system_commit: u64,
}

impl Available {
    fn admit(self, request: u64, floor: u64) -> Result<()> {
        let required = request.checked_add(floor).context("host reservation overflow")?;
        ensure!(
            self.physical >= required,
            "insufficient physical RAM: {} available, {required} required",
            self.physical
        );
        ensure!(
            self.process_commit >= required,
            "insufficient Windows process commit: {} available, {required} required",
            self.process_commit
        );
        ensure!(
            self.system_commit >= required,
            "insufficient Windows system commit: {} available, {required} required",
            self.system_commit
        );
        Ok(())
    }
}

fn available() -> Result<Available> {
    ensure!(usize::BITS >= 64 && cfg!(target_endian = "little"), "64-bit little-endian host required");
    #[cfg(windows)]
    {
        windows::available()
    }
    #[cfg(not(windows))]
    {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        Ok(Available { physical: sys.available_memory(), process_commit: u64::MAX, system_commit: u64::MAX })
    }
}

pub(crate) fn host(request: u64) -> Result<()> {
    available()?.admit(request, RUN_FLOOR)
}

/// Owned until the model and its buffers have been dropped. No lock-file deletion race.
pub(crate) struct Guard {
    #[cfg(windows)]
    storage: windows::Storage,
    #[cfg(windows)]
    _lease: std::os::windows::io::OwnedHandle,
    #[cfg(not(windows))]
    _lease: std::fs::File,
}

impl Guard {
    pub(crate) fn acquire(path: &Path, weights: u64) -> Result<Self> {
        #[cfg(windows)]
        let lease = windows::lease()?;
        #[cfg(not(windows))]
        let lease = {
            let f = std::fs::File::open(path)?;
            f.try_lock().map_err(|e| anyhow::anyhow!("cannot exclusively lock MiniCPM checkpoint: {e}"))?;
            f
        };
        available()?.admit(weights, START_FLOOR)?;
        Ok(Self {
            #[cfg(windows)]
            storage: windows::Storage::open(path)?,
            _lease: lease,
        })
    }
    pub(crate) fn check_start(&self, weights: u64) -> Result<()> {
        #[cfg(windows)]
        self.storage.poll()?;
        available()?.admit(weights, START_FLOOR)
    }
    /// Called at safe boundaries, without a timing gate on physical or commit checks.
    pub(crate) fn check(&self, request: u64) -> Result<()> {
        #[cfg(windows)]
        self.storage.poll()?;
        host(request)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_host_limits() {
        let need = RUN_FLOOR + 1024;
        let ok = Available { physical: need, process_commit: need, system_commit: need };
        ok.admit(1024, RUN_FLOOR).unwrap();
        for snapshot in [
            Available { physical: need - 1, ..ok },
            Available { process_commit: need - 1, ..ok },
            Available { system_commit: need - 1, ..ok },
        ] {
            assert!(snapshot.admit(1024, RUN_FLOOR).is_err());
        }
        assert!(ok.admit(u64::MAX, START_FLOOR).is_err());
        assert!(ok.admit(0, START_FLOOR).is_err());
    }
    #[test]
    fn rx580_driver_spellings_share_the_same_ceiling() {
        for name in ["Radeon RX 580 Series", "AMD Radeon (TM) RX580", "radeon rx-580", "RX 580 2048SP"] {
            assert!(is_rx580(0x1002, name));
            assert!(!is_rx580(0x10de, name));
        }
        assert!(!is_rx580(0x1002, "Radeon RX 6800"));
    }
    #[test]
    fn rx580_limits_only_optional_copies() {
        assert_eq!(cache_limit(5400 << 20, true), 3072 << 20);
        assert_eq!(cache_limit(u64::MAX, true), 3072 << 20);
        assert_eq!(cache_limit(0, true), 0);
        assert_eq!(cache_limit(128 << 20, true), 128 << 20);
        assert_eq!(cache_limit(u64::MAX, false), u64::MAX);
    }
}
