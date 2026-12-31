//! Cache entries own complete three-projection experts. Their host backing stays immutable.
//! Route IDs drive transfers. Route weights never leave the device.
use crate::{
    format::{EXPERTS, TOP},
    gpu::Device,
    policy::{Budget, Growth, MIB},
    weights::{Bank, Feed},
};
use anyhow::{Context, Result, ensure};
use burn_fast_residency::{Layer, capacities};
use std::time::Instant;

#[derive(Default, Clone, Debug)]
pub struct Stats {
    pub cache_bytes: u64,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub prefix_tokens: usize,
    pub processed_tokens: u64,
    pub last_free: u64,
    pub last_reserve: u64,
    pub samples: crate::policy::Samples,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
    pub decode_steps: usize,
    pub prefill_tokens: usize,
    pub shrinks: u64,
    pub grows: u64,
}
struct Table {
    policy: Layer,
    contents: Vec<Option<Feed>>,
    bank: Bank,
}
pub(crate) struct Cache {
    layers: Vec<Table>,
    layout: Vec<(usize, usize)>,
    target: u64,
    ceiling: u64,
    base: u64,
    budget: Budget,
    growth: Growth,
    pub stats: Stats,
    admission: u64,
}
fn route_hits(ids: &[u32]) -> Result<[u32; EXPERTS]> {
    ensure!(ids.len() == TOP, "bad route length");
    let mut hits = [0; EXPERTS];
    for &id in ids {
        let h = hits.get_mut(id as usize).context("expert index out of bounds")?;
        ensure!(*h == 0, "duplicate expert ID");
        *h = 1;
    }
    Ok(hits)
}
impl Cache {
    pub fn new(banks: Vec<Bank>, budget: Budget, base: u64, ceiling: u64) -> Result<Self> {
        let layout = banks.iter().map(|b| (b.cost(), EXPERTS)).collect::<Vec<_>>();
        let target = budget.initial(base, ceiling)?;
        let ceiling = ceiling.min(layout.iter().map(|&(s, n)| (s * n) as u64).sum::<u64>());
        let layers =
            banks.into_iter().map(|bank| Table { bank, contents: vec![], policy: Layer::new(EXPERTS, 0) }).collect();
        let mut c = Self {
            layers,
            layout,
            target: 0,
            ceiling,
            base,
            budget,
            growth: Growth::default(),
            stats: Stats::default(),
            admission: 0,
        };
        c.resize(target.min(ceiling))?;
        Ok(c)
    }
    fn resize(&mut self, target: u64) -> Result<()> {
        let caps = capacities(&self.layout, target.try_into()?).context("cache size overflow")?;
        for (t, cap) in self.layers.iter_mut().zip(caps) {
            if cap < t.contents.len() {
                let removed = t.contents[cap..].iter().flatten().count() as u64;
                self.stats.cache_bytes -= removed * t.bank.cost() as u64;
                self.stats.evictions += removed;
            }
            t.policy.resize(cap);
            // Growth publishes no entry until a real staged copy has completed.
            t.policy.cancel();
            t.contents.resize_with(cap, || None);
        }
        if self.target > target {
            self.stats.shrinks += 1;
        }
        if self.target < target && self.stats.samples.checks > 0 {
            self.stats.grows += 1;
        }
        self.target = target;
        Ok(())
    }
    fn held(&self, g: &Device) -> u64 {
        let reserved = g.client.memory_report(cubecl::MemoryScope::Device).usage().bytes_reserved;
        reserved.max(self.base + self.stats.cache_bytes)
    }
    pub(crate) fn check_final(&self, g: &Device) -> Result<()> {
        g.barrier()?;
        let heap = g.heap()?;
        self.budget.observe(heap);
        self.budget.room(heap, self.held(g))?;
        Ok(())
    }
    /// A layer boundary is a safe point. No submitted operation can still refer
    /// to an evicted handle after the barrier. Recheck real driver statistics.
    pub fn boundary(&mut self, g: &Device) -> Result<()> {
        g.barrier()?;
        let mut heap = g.heap()?;
        self.budget.observe(heap);
        let mut room = self.budget.room(heap, self.held(g)).unwrap_or(0);
        let trim = Budget::reclaim(room);
        let now = Instant::now();
        if trim > 0 {
            self.growth.pressure(now);
            let next = self.stats.cache_bytes.saturating_sub(trim + 32 * MIB);
            self.resize(next)?;
            g.trim()?;
            heap = g.heap()?;
            self.budget.observe(heap);
            room = self.budget.room(heap, self.held(g)).unwrap_or(0);
            if Budget::reclaim(room) > 0 {
                self.resize(0)?;
                g.trim()?;
                heap = g.heap()?;
                self.budget.observe(heap);
                room = self.budget.room(heap, self.held(g))?;
                ensure!(Budget::reclaim(room) == 0, "insufficient workspace after releasing the expert cache");
            }
        } else if self.target < self.ceiling && self.growth.ready(now, heap, room) {
            self.resize(self.ceiling.min(self.target + 32 * MIB))?;
        }
        self.stats.samples = self.budget.samples();
        self.stats.last_free = heap.free;
        self.stats.last_reserve = self.budget.floor(heap);
        self.admission = room;
        Ok(())
    }
    pub fn route(
        &mut self,
        g: &Device,
        layer: usize,
        ids: &[u32],
        mut use_one: impl FnMut(usize, &Feed),
    ) -> Result<()> {
        let hits = route_hits(ids)?;
        let t = &mut self.layers[layer];
        let stride = t.bank.cost() as u64;
        let before = ids.iter().filter(|&&id| t.policy.slot(id as usize).is_some()).count() as u64;
        self.stats.hits += before;
        self.stats.misses += TOP as u64 - before;
        let mut moves = 0;
        while moves < TOP && Budget::admit(self.admission, stride) {
            self.admission -= stride;
            moves += 1;
        }
        let transfers = t.policy.prepare(&hits, moves).to_vec();
        if !transfers.is_empty() {
            for tr in transfers {
                let data = t.bank.stage(g, tr.expert, true)?;
                if t.contents[tr.slot].replace(data).is_none() {
                    self.stats.cache_bytes += stride;
                } else {
                    self.stats.evictions += 1;
                }
            }
            g.barrier()?;
            t.policy.publish();
        }
        for (rank, &id) in ids.iter().enumerate() {
            if let Some(slot) = t.policy.slot(id as usize) {
                use_one(rank, t.contents[slot].as_ref().context("cache publication failed")?);
            } else {
                let transient = t.bank.stage(g, id as usize, false)?;
                use_one(rank, &transient);
            }
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_routes_fail_closed() {
        let mut ids = (0..TOP as u32).collect::<Vec<_>>();
        assert_eq!(route_hits(&ids).unwrap().iter().sum::<u32>(), TOP as u32);
        assert!(route_hits(&ids[..TOP - 1]).is_err());
        ids[2] = 0;
        assert!(route_hits(&ids).is_err());
        ids[2] = EXPERTS as u32;
        assert!(route_hits(&ids).is_err());
    }
    #[test]
    fn no_placeholder_is_published_after_growth() {
        let mut t = Layer::new(EXPERTS, 0);
        t.resize(10);
        t.cancel();
        assert!((0..EXPERTS).all(|id| t.slot(id).is_none()));
        let h = route_hits(&(0..TOP as u32).collect::<Vec<_>>()).unwrap();
        assert_eq!(t.prepare(&h, 2).len(), 2);
        t.publish();
        assert_eq!(t.slot(1), Some(1));
        t.resize(1);
        t.cancel();
        assert!(t.slot(1).is_none());
    }
}
