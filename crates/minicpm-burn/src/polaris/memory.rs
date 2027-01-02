//! Non-local Vulkan heap accounting, separate from VRAM and system commit.
use anyhow::{Context, Result, ensure};
use std::sync::Mutex;

#[derive(Debug, Clone, Copy)]
pub(super) struct Reading {
    pub budget: u64,
    pub usage: u64,
}

#[derive(Debug)]
pub(super) struct MappedHeap {
    pub index: usize,
    opening: Reading,
    retained: Mutex<u64>,
}

/// Share the heap selection rule between the dry plan and live allocator.
pub(super) fn best_heap(
    mem: &ash::vk::PhysicalDeviceMemoryProperties,
    b: &ash::vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>,
) -> Option<(usize, Reading)> {
    use ash::vk::{self, MemoryPropertyFlags as Mem};
    mem.memory_types_as_slice()
        .iter()
        .filter_map(|t| {
            let i = t.heap_index as usize;
            let h = mem.memory_heaps[i];
            let flags = t.property_flags;
            if h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                || flags.intersects(Mem::DEVICE_LOCAL | Mem::PROTECTED | Mem::LAZILY_ALLOCATED)
                || !flags.contains(Mem::HOST_VISIBLE | Mem::HOST_COHERENT)
            {
                return None;
            }
            Some((i, Reading { budget: b.heap_budget[i].min(h.size), usage: b.heap_usage[i] }))
        })
        .max_by_key(|(_, v)| v.budget.saturating_sub(v.usage))
}

pub(crate) fn opening_room(
    mem: &ash::vk::PhysicalDeviceMemoryProperties,
    b: &ash::vk::PhysicalDeviceMemoryBudgetPropertiesEXT<'_>,
) -> Option<u64> {
    let (i, reading) = best_heap(mem, b)?;
    MappedHeap::new(i, reading).ok()?.capacity(reading, 0).ok()
}

impl MappedHeap {
    pub fn new(index: usize, opening: Reading) -> Result<Self> {
        ensure!(opening.budget > opening.usage, "non-local Vulkan heap {index} has no live budget");
        Ok(Self { index, opening, retained: Mutex::new(0) })
    }

    fn capacity(&self, live: Reading, retained: u64) -> Result<u64> {
        // Keep previously observed usage charged even when the driver reports a
        // decrease. Count our own allocations once, including driver padding.
        let base = self.opening.usage;
        let initial = self.opening.budget - base;
        let current = live.budget.checked_sub(base).context("non-local Vulkan budget disappeared")?;
        let floor = initial.max(current).div_ceil(10);
        let debit = retained.max(live.usage.saturating_sub(base));
        current
            .checked_sub(floor)
            .and_then(|v| v.checked_sub(debit))
            .context("non-local Vulkan heap exhausted or below its 10% floor")
    }
    pub fn check(&self, live: Reading, bytes: u64) -> Result<()> {
        let retained = self.retained.lock().map_err(|_| anyhow::anyhow!("mapped accounting poisoned"))?;
        let room = self.capacity(live, *retained)?;
        ensure!(
            bytes <= room,
            "non-local Vulkan heap {} has {room} bytes beyond reserve, {bytes} requested",
            self.index
        );
        Ok(())
    }
    pub fn charge(&self, live: Reading, bytes: u64) -> Result<()> {
        let mut retained = self.retained.lock().map_err(|_| anyhow::anyhow!("mapped accounting poisoned"))?;
        ensure!(bytes != 0 && bytes <= self.capacity(live, *retained)?, "mapped allocation would exceed heap reserve");
        *retained = retained.checked_add(bytes).context("mapped charge overflow")?;
        Ok(())
    }
    pub fn release(&self, bytes: u64) {
        let mut retained = self.retained.lock().unwrap_or_else(|e| e.into_inner());
        // Never grant credit after inconsistent accounting, even during unwinding.
        *retained = retained.checked_sub(bytes).unwrap_or(u64::MAX);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn r(budget: u64, usage: u64) -> Reading {
        Reading { budget, usage }
    }
    #[test]
    fn rejects_unknown_overcommit_and_lag() {
        for v in [r(0, 0), r(7, 7), r(7, 8)] {
            assert!(MappedHeap::new(2, v).is_err());
        }
        let h = MappedHeap::new(2, r(1101, 100)).unwrap();
        h.charge(r(1101, 100), 900).unwrap();
        for v in [r(1101, 100), r(1101, 1000), r(1101, 0)] {
            h.check(v, 0).unwrap();
            assert!(h.charge(v, 1).is_err());
        }
        for v in [r(0, 0), r(1101, 1102), r(1100, 100), r(1101, 1001)] {
            assert!(h.check(v, 0).is_err());
        }
    }
    #[test]
    fn growth_increases_floor_and_failed_admission_preserves_balance() {
        let h = MappedHeap::new(0, r(100, 0)).unwrap();
        h.charge(r(100, 0), 80).unwrap();
        assert!(h.charge(r(200, 0), 101).is_err());
        h.check(r(200, 80), 100).unwrap();
        assert!(h.check(r(98, 80), 9).is_err());
        h.release(80);
        assert!(h.check(r(100, 80), 11).is_err());
        h.check(r(100, 0), 90).unwrap();
    }
    #[test]
    fn inconsistent_release_never_grants_free_space() {
        let h = MappedHeap::new(0, r(u64::MAX, 0)).unwrap();
        h.release(1);
        assert!(h.check(r(u64::MAX, 0), 1).is_err());
    }
}
