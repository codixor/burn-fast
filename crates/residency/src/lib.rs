//! Persistent expert residency. The caller owns the GPU buffers and fences.
//! Each expert always has a read-only GPU-addressable home in RAM. Displaced
//! experts fall back to that address while a new slot is being copied.
#![forbid(unsafe_code)]

/// Distribute bytes proportionally, then spend whole remaining slots. No
/// allocation is larger than its layer. Sizes include all alignment padding.
pub fn capacities(layers: &[(usize, usize)], budget: usize) -> Option<Vec<usize>> {
    let mut total = 0usize;
    for &(stride, n) in layers {
        if stride == 0 {
            return None;
        }
        total = total.checked_add(stride.checked_mul(n)?)?;
    }
    let mut left = budget.min(total);
    let mut caps = Vec::with_capacity(layers.len());
    for &(stride, n) in layers {
        let count = ((budget.min(total) as u128 * n as u128) / total.max(1) as u128) as usize;
        caps.push(count);
        left -= count * stride;
    }
    // Favor equal coverage even when layers have different quantization.
    for (&(size, n), count) in layers.iter().zip(&mut caps) {
        if left >= size && *count < n {
            *count += 1;
            left -= size;
        }
    }
    for (&(size, n), count) in layers.iter().zip(&mut caps) {
        let add = (left / size).min(n - *count);
        *count += add;
        left -= add * size;
    }
    Some(caps)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Transfer {
    pub expert: usize,
    pub slot: usize,
    pub evicted: Option<usize>,
}

/// Slots undergo prepare -> DMA -> publish. Until publish, neither the
/// incoming nor the outgoing expert references the slot.
pub struct Layer {
    scores: Vec<u64>,
    owner: Vec<Option<usize>>,
    local: Vec<Option<usize>>,
    candidates: Vec<usize>,
    victims: Vec<usize>,
    pending: Vec<Transfer>,
}

impl Layer {
    pub fn new(experts: usize, slots: usize) -> Self {
        assert!(slots <= experts);
        Self {
            scores: vec![0; experts],
            owner: vec![None; slots],
            local: vec![None; experts],
            candidates: Vec::with_capacity(experts),
            victims: Vec::with_capacity(slots),
            pending: Vec::with_capacity(slots),
        }
    }

    pub fn slot(&self, expert: usize) -> Option<usize> {
        self.local[expert]
    }
    pub fn pending(&self) -> &[Transfer] {
        &self.pending
    }
    pub fn slots(&self) -> usize {
        self.owner.len()
    }

    /// Resize a prefix-preserving allocation at a quiescent point. Owners
    /// beyond the new end immediately resolve to their immutable homes.
    /// Newly appended slots get the highest-scoring nonresidents without
    /// aging usage statistics. Publish only after the copies are ordered.
    pub fn resize(&mut self, slots: usize) -> &[Transfer] {
        assert!(slots <= self.local.len());
        assert!(self.pending.is_empty(), "join pending transfers before resizing");
        let old = self.slots();
        if slots < old {
            for expert in self.owner.drain(slots..).flatten() {
                self.local[expert] = None;
            }
        } else if slots > old {
            self.candidates.clear();
            self.candidates.extend((0..self.local.len()).filter(|&e| self.local[e].is_none()));
            self.candidates.sort_unstable_by_key(|&e| (std::cmp::Reverse(self.scores[e]), e));
            self.owner.resize(slots, None);
            for (slot, &expert) in (old..slots).zip(&self.candidates) {
                self.pending.push(Transfer { expert, slot, evicted: None });
            }
        }
        &self.pending
    }

    /// Statistics are supplied by the GPU. The caller limits DMA volume per
    /// update. Count decay and a 25% threshold prevent equal-score churn.
    pub fn prepare(&mut self, hits: &[u32], max_moves: usize) -> &[Transfer] {
        assert_eq!(hits.len(), self.scores.len());
        assert!(self.pending.is_empty(), "publish or cancel pending transfers first");
        self.candidates.clear();
        self.victims.clear();
        for (e, (&n, s)) in hits.iter().zip(&mut self.scores).enumerate() {
            *s = (*s * 3) / 4 + u64::from(n) * 256;
            if self.local[e].is_none() && *s > 0 {
                self.candidates.push(e);
            }
        }
        self.candidates.sort_unstable_by_key(|&e| (std::cmp::Reverse(self.scores[e]), e));
        self.victims.extend(0..self.owner.len());
        self.victims.sort_unstable_by_key(|&i| (self.owner[i].map(|e| self.scores[e]), i));
        for (&expert, &slot) in self.candidates.iter().zip(&self.victims).take(max_moves) {
            let evicted = self.owner[slot];
            if let Some(old) = evicted {
                if self.scores[expert] <= self.scores[old] * 5 / 4 + 128 {
                    break;
                }
                self.local[old] = None;
            }
            self.owner[slot] = None;
            self.pending.push(Transfer { expert, slot, evicted });
        }
        &self.pending
    }
    /// Call only once all pending DMA is ordered before the next dispatch.
    pub fn publish(&mut self) {
        for tr in self.pending.drain(..) {
            self.local[tr.expert] = Some(tr.slot);
            self.owner[tr.slot] = Some(tr.expert);
        }
    }
    /// After a failed DMA, keep both sets of experts at their immutable homes.
    pub fn cancel(&mut self) {
        self.pending.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn budget_and_rounding() {
        let shapes = [(256, 160), (300, 160), (300, 0), (256, 160)];
        for b in (0..150000).step_by(131) {
            let c = capacities(&shapes, b).unwrap();
            assert!(c.iter().zip(shapes).all(|(&x, (_, n))| x <= n));
            let used = c.iter().zip(shapes).map(|(&x, (size, _))| x * size).sum::<usize>();
            assert!(used <= b && (used == 129920 || b - used < 300));
        }
        assert_eq!(capacities(&[(0, 1)], 1), None);
        assert_eq!(capacities(&[(usize::MAX, 2)], 1), None);
    }
    #[test]
    fn no_stale_addresses() {
        let mut l = Layer::new(3, 1);
        assert_eq!(l.prepare(&[2, 0, 1], 1)[0].expert, 0);
        assert_eq!(l.slot(0), None);
        l.publish();
        assert!(l.prepare(&[0, 0, 1], 1).is_empty());
        assert_eq!(l.prepare(&[0, 9, 1], 1)[0].evicted, Some(0));
        assert_eq!((l.slot(0), l.slot(1)), (None, None));
        l.cancel();
        assert_eq!(l.slot(1), None);
        l.prepare(&[0, 1, 0], 1);
        l.publish();
        assert_eq!(l.slot(1), Some(0));
    }
    #[test]
    fn churn_bounded_and_unique() {
        let mut l = Layer::new(160, 83);
        for t in 0..500 {
            let hits: Vec<_> = (0..160).map(|e| ((e * 71 + t * 37) % 159) as u32).collect();
            assert!(l.prepare(&hits, 5).len() <= 5);
            l.publish();
            for (e, slot) in l.local.iter().enumerate() {
                if let Some(i) = slot {
                    assert_eq!(l.owner[*i], Some(e));
                }
            }
        }
    }
    #[test]
    fn resize_preserves_prefix_and_publishes_after_copy() {
        let mut l = Layer::new(5, 3);
        l.prepare(&[5, 10, 7, 1, 0], 3);
        l.publish();
        assert_eq!(l.slot(1), Some(0));
        assert!(l.resize(1).is_empty());
        assert_eq!((l.slot(1), l.slot(2), l.slot(0)), (Some(0), None, None));
        assert_eq!(l.resize(2), &[Transfer { expert: 2, slot: 1, evicted: None }]);
        assert_eq!(l.slot(2), None);
        l.publish();
        assert_eq!(l.slot(2), Some(1));
        l.resize(0);
        assert!(l.local.iter().all(Option::is_none));
        assert_eq!(l.resize(5).len(), 5);
        l.publish();
        for e in 0..5 {
            assert_eq!(l.owner[l.slot(e).unwrap()], Some(e));
        }
    }

    #[test]
    #[should_panic(expected = "join pending")]
    fn resize_forbids_inflight_destinations() {
        let mut l = Layer::new(2, 1);
        l.prepare(&[0, 3], 1);
        l.resize(0);
    }

    #[test]
    fn resize_survives_churn_and_cancel() {
        let mut l = Layer::new(160, 0);
        for i in 0..500 {
            let n = (i * 47) % 161;
            l.resize(n);
            if i % 5 == 0 {
                l.cancel();
            } else {
                l.publish();
            }
            l.prepare(&(0..160).map(|e| ((e + i) % 33) as u32).collect::<Vec<_>>(), 9);
            l.publish();
            assert_eq!(l.slots(), n);
            for (e, s) in l.local.iter().enumerate() {
                if let Some(i) = s {
                    assert_eq!(l.owner[*i], Some(e));
                }
            }
            for (s, e) in l.owner.iter().enumerate() {
                if let Some(e) = e {
                    assert_eq!(l.local[*e], Some(s));
                }
            }
        }
    }

    #[test]
    fn empty_and_full() {
        assert!(Layer::new(2, 0).prepare(&[3, 4], 2).is_empty());
        let mut l = Layer::new(2, 2);
        l.prepare(&[2, 3], 2);
        l.publish();
        assert!(l.prepare(&[9, 1], 2).is_empty());
    }
}
