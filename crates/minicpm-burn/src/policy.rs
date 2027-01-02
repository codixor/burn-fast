//! Byte budgets for optional GPU copies. All arithmetic is independent of a driver.
use anyhow::{Result, ensure};
use std::time::{Duration, Instant};
pub const MIB: u64 = 1 << 20;
const HIGH: u64 = 608 * MIB;
const LOW: u64 = 576 * MIB;
const QUIET: Duration = Duration::from_millis(650);
#[derive(Clone, Copy, Debug)]
pub struct Heap {
    pub free: u64,
    pub used: u64,
}
impl Heap {
    pub fn read(budget: u64, usage: u64) -> Result<Self> {
        ensure!(budget > 0 && usage <= budget, "Vulkan memory budget is unavailable or overcommitted");
        Ok(Self { free: budget - usage, used: usage })
    }
}
#[derive(Default)]
pub struct Growth {
    last: Option<(u64, u64, u64)>,
    start: Option<Instant>,
    blocked: Option<Instant>,
    samples: u8,
}
impl Growth {
    pub fn pressure(&mut self, t: Instant) {
        self.start = None;
        self.samples = 0;
        self.blocked = Some(t + QUIET);
    }
    pub fn ready(&mut self, t: Instant, h: Heap, room: u64) -> bool {
        let now = (h.free, h.free.saturating_add(h.used), room);
        if let Some(prev) = self.last.replace(now) {
            if now.0 < prev.0 || now.1 < prev.1 || now.2 < prev.2 {
                self.pressure(t);
                return false;
            }
            if now != prev {
                self.start = None;
                self.samples = 0;
            }
        }
        if room <= HIGH {
            self.pressure(t);
            return false;
        }
        self.samples = self.samples.saturating_add(1);
        let begin = *self.start.get_or_insert(t);
        if self.samples >= 4
            && t.saturating_duration_since(begin) >= Duration::from_millis(300)
            && self.blocked.is_none_or(|u| t >= u)
        {
            self.samples = 0;
            self.start = None;
            return true;
        }
        false
    }
}
#[derive(Default, Clone, Copy, Debug)]
pub struct Samples {
    pub checks: u64,
    pub below_reserve: u64,
    pub min_free: u64,
    pub min_margin: i128,
    pub open_free: u64,
    pub opening_floor: u64,
}
pub struct Budget {
    opening: Heap,
    samples: std::cell::Cell<Samples>,
}
impl Budget {
    pub fn new(opening: Heap) -> Self {
        let b = Self {
            opening,
            samples: std::cell::Cell::new(Samples {
                open_free: opening.free,
                opening_floor: opening.free.saturating_add(opening.used).div_ceil(10),
                min_free: u64::MAX,
                min_margin: i128::MAX,
                ..Default::default()
            }),
        };
        b.observe(opening);
        b
    }
    pub fn samples(&self) -> Samples {
        self.samples.get()
    }
    pub fn observe(&self, h: Heap) {
        let mut s = self.samples.get();
        let margin = h.free as i128 - self.floor(h) as i128;
        s.checks += 1;
        s.below_reserve += u64::from(margin < 0);
        s.min_free = s.min_free.min(h.free);
        s.min_margin = s.min_margin.min(margin);
        self.samples.set(s);
    }
    pub fn floor(&self, h: Heap) -> u64 {
        self.opening.free.saturating_add(self.opening.used).max(h.free.saturating_add(h.used)).div_ceil(10)
    }
    pub fn room(&self, h: Heap, held: u64) -> Result<u64> {
        let debit = self
            .opening
            .used
            .checked_add(held)
            .ok_or_else(|| anyhow::anyhow!("VRAM accounting overflow"))?
            .saturating_sub(h.used);
        h.free
            .checked_sub(self.floor(h))
            .and_then(|x| x.checked_sub(debit))
            .ok_or_else(|| anyhow::anyhow!("10% VRAM floor reached"))
    }
    pub fn initial(&self, held: u64, limit: u64) -> Result<u64> {
        let room = self.room(self.opening, held)?;
        ensure!(room >= HIGH, "insufficient workspace beyond VRAM reserve");
        Ok((room - HIGH).min(limit))
    }
    pub fn reclaim(room: u64) -> u64 {
        if room < LOW { HIGH - room } else { 0 }
    }
    pub fn admit(room: u64, cost: u64) -> bool {
        cost > 0 && room.saturating_sub(HIGH) >= cost
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lagging_counters_charge_bytes_once() {
        let a = Heap { free: 1001, used: 200 };
        let p = Budget::new(a);
        assert_eq!(p.floor(a), 121);
        assert_eq!(p.room(a, 800).unwrap(), 80);
        assert_eq!(p.room(Heap { free: 201, used: 1000 }, 800).unwrap(), 80);
        assert!(p.room(Heap { free: 100, used: 1000 }, 800).is_err());
        assert!(Heap::read(800, 801).is_err());
        assert!(Heap::read(0, 0).is_err());
    }
    #[test]
    fn limits_cannot_override_floor() {
        let p = Budget::new(Heap { free: 5000 * MIB, used: 0 });
        assert_eq!(p.initial(1000 * MIB, u64::MAX).unwrap(), 2892 * MIB);
        assert_eq!(p.initial(1000 * MIB, 0).unwrap(), 0);
        assert!(!Budget::admit(HIGH, 1));
        assert_eq!(Budget::reclaim(500 * MIB), 108 * MIB);
    }
    #[test]
    fn telemetry_preserves_worst_case_before_recovery() {
        let b = Budget::new(Heap { free: 1001, used: 10 });
        b.observe(Heap { free: 90, used: 900 });
        b.observe(Heap { free: 1001, used: 10 });
        let r = b.samples();
        assert_eq!((r.checks, r.below_reserve, r.min_free, r.min_margin), (3, 1, 90, -12));
    }
    #[test]
    fn stable_samples_and_cooldown() {
        let t = Instant::now();
        let mut g = Growth::default();
        let mut poll = |ms, free| g.ready(t + Duration::from_millis(ms), Heap { free, used: 0 }, free);
        for i in 0..3 {
            assert!(!poll(i * 100, HIGH + 8));
        }
        assert!(poll(300, HIGH + 8));
        assert!(!poll(350, HIGH + 7));
        for i in 4..10 {
            assert!(!poll(i * 100, HIGH + 7));
        }
        assert!(poll(1000, HIGH + 7));
    }
}
