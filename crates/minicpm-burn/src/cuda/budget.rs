//! A CUDA allocation is admitted against BOTH the latest free memory and
//! opening free minus everything requested by this session. The latter
//! matters when WSL or an asynchronous allocator reports a stale free count.
use anyhow::{Context, Result, ensure};

pub(super) const SLACK: usize = 128 << 20;
#[derive(Debug)]
pub(super) struct Budget {
    opening_free: usize,
    pub total: usize,
    pub reserve: usize,
    pub committed: usize,
    pub low: usize,
    pub samples: u64,
}

impl Budget {
    pub fn open((free, total): (usize, usize)) -> Result<Self> {
        ensure!(total > 0 && free <= total, "invalid CUDA memory report");
        let mut this =
            Self { opening_free: free, total, reserve: total.div_ceil(10), committed: 0, low: free, samples: 0 };
        this.check((free, total), 0)?;
        Ok(this)
    }

    pub fn check(&mut self, (free, total): (usize, usize), pending: usize) -> Result<()> {
        ensure!(total == self.total && free <= total, "CUDA device memory report changed or invalid");
        self.low = self.low.min(free);
        self.samples += 1;
        let headroom = free.min(self.opening_free.saturating_sub(self.committed));
        let required = pending
            .checked_add(self.reserve)
            .and_then(|v| v.checked_add(SLACK))
            .context("CUDA memory request overflow")?;
        ensure!(
            headroom >= required,
            "CUDA 10% reserve guard stopped session: available={headroom} pending={pending} reserve={} slack={SLACK}",
            self.reserve
        );
        Ok(())
    }

    // Keep additional room for desktop applications on a shared GPU.
    // This affects optional expert placement, never the safety minimum.
    pub fn can_cache(&mut self, report: (usize, usize), bytes: usize) -> Result<bool> {
        self.check(report, 0)?;
        let available = report.0.min(self.opening_free.saturating_sub(self.committed));
        let floor = self.reserve + SLACK;
        let desk = (self.total / 12).min(1536 << 20);
        Ok(available.saturating_sub(floor).saturating_sub(desk) >= bytes)
    }
    pub fn charge(&mut self, report: (usize, usize), bytes: usize) -> Result<()> {
        self.check(report, bytes)?;
        self.committed = self.committed.checked_add(bytes).context("CUDA residency overflow")?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const TOTAL: usize = 16 << 30;
    #[test]
    fn ceiling_and_overflow() {
        let mut b = Budget::open((TOTAL, TOTAL)).unwrap();
        assert_eq!(b.reserve, 1_717_986_919);
        assert!(Budget::open((0, 0)).is_err());
        assert!(Budget::open((TOTAL + 1, TOTAL)).is_err());
        assert!(b.charge((TOTAL, TOTAL), usize::MAX).is_err());
        assert_eq!(b.committed, 0);
        assert!(b.check((TOTAL, TOTAL + 1), 0).is_err());
    }
    #[test]
    fn optional_experts_spill_before_the_guard_and_fail_on_bad_telemetry() {
        let mut b = Budget::open((TOTAL, TOTAL)).unwrap();
        let pending = 90 << 20;
        assert!(b.can_cache((TOTAL, TOTAL), pending).unwrap());
        assert!(!b.can_cache((b.reserve + SLACK + pending, TOTAL), pending).unwrap());
        assert!(b.can_cache((b.reserve, TOTAL), pending).is_err());
        assert!(b.can_cache((0, 0), pending).is_err());
    }
    #[test]
    fn stale_report_cannot_double_spend() {
        let mut b = Budget::open((TOTAL, TOTAL)).unwrap();
        let room = TOTAL - b.reserve - SLACK;
        b.charge((TOTAL, TOTAL), room).unwrap();
        assert!(b.charge((TOTAL, TOTAL), 1).is_err());
        assert_eq!(b.committed, room);
        assert!(b.check((TOTAL - room, TOTAL), 0).is_ok());
    }
    #[test]
    fn pressure_after_upload_stops_even_without_new_allocations() {
        let mut b = Budget::open((TOTAL, TOTAL)).unwrap();
        b.charge((TOTAL, TOTAL), 9 << 30).unwrap();
        let floor = b.reserve + SLACK;
        b.check((floor, TOTAL), 0).unwrap();
        assert!(b.check((floor - 1, TOTAL), 0).is_err());
        assert_eq!(b.low, floor - 1);
    }
}
