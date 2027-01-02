//! GPU-visible system-memory homes and stable hot replicas. Only aggregate
//! access counts are used by the scheduler. A dual session also relays the hidden state.
use super::device::{Card, Sample};
use super::engine::{Buf, GgmlType, Mat, Vk};
use anyhow::{Context, Result, ensure};
use burn_fast_minicpm_pack::StreamPack as Pack;
use burn_fast_residency::{Layer, capacities};
pub const N: usize = 160;
pub const K: usize = 16;
pub const L: usize = 27;
pub const E: usize = 512;
pub const H: usize = 2048;
const PREFILL_HEADROOM: usize = 96 << 20;
// The graph captures the address table, never the movable pages. Eight
// experts per page keeps allocations modest and bounds a growth copy.
const PAGE: usize = 8;
// Leave room above the 10% floor for the entire external 512 MiB burst,
// plus 64 MiB of reporting lag and 32 MiB of hysteresis. The initial target
// includes prefill workspace. Admission enforces actual Vulkan allocation sizes.
#[cfg(test)]
const BURST_INTERVAL: usize = 96 << 20;
const LOW: i128 = (576 << 20) as i128;
const TARGET: i128 = LOW + (32 << 20);
const BURST_HEADROOM: usize = TARGET as usize - PREFILL_HEADROOM;
const STEADY: u8 = 4;
use std::time::{Duration, Instant};
const STABLE_TIME: Duration = Duration::from_millis(300);
const COOLDOWN: Duration = Duration::from_millis(650);

#[derive(Default)]
struct Growth {
    last: Option<Sample>,
    since: Option<Instant>,
    blocked_until: Option<Instant>,
    observations: u8,
}

fn falling(old: Sample, new: Sample) -> bool {
    new.free < old.free || new.room < old.room || new.reported < old.reported
}

impl Growth {
    fn clear(&mut self) {
        self.observations = 0;
        self.since = None;
    }
    fn pressure(&mut self, now: Instant) {
        self.clear();
        self.blocked_until = Some(now + COOLDOWN);
    }
    fn ready(&mut self, now: Instant, s: Sample, decode: bool) -> bool {
        let prev = self.last.replace(s);
        if prev.is_some_and(|old| falling(old, s)) {
            self.pressure(now);
            return false;
        }
        if !decode || s.room <= TARGET {
            self.clear();
            return false;
        }
        // A new plateau needs its own observation window, even if the
        // change was upward. Ticks alone are not a measure of elapsed time.
        if prev.is_some_and(|old| falling(s, old)) {
            self.clear();
        }
        let first = *self.since.get_or_insert(now);
        self.observations = self.observations.saturating_add(1);
        self.observations >= STEADY
            && now.saturating_duration_since(first) >= STABLE_TIME
            && self.blocked_until.is_none_or(|deadline| now >= deadline)
    }
}
const PROJ: [&str; 3] = ["gate", "up", "down"];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Prompt,
    Decode,
    Drain,
}
impl Phase {
    // Fill on the first prompt, then limit the copies competing with
    // generation. Each decode update follows 16 generated token rows.
    fn limit(self, round: usize, slots: usize) -> usize {
        match self {
            Self::Drain => 0,
            Self::Prompt if round == 0 => slots,
            Self::Prompt => 16,
            Self::Decode => 2,
        }
    }
}

#[test]
fn bounded_replica_updates() {
    assert_eq!(Phase::Prompt.limit(0, 88), 88);
    assert_eq!(Phase::Prompt.limit(7, 88), 16);
    assert_eq!(Phase::Decode.limit(7, 88), 2);
    assert_eq!(Phase::Drain.limit(0, 88), 0);
}

pub struct Bank {
    pub mats: [Mat; 3],
    pub addresses: Buf,
    home: Buf,
    pages: Vec<Page>,
    stride: usize,
    local: Layer,
}
struct Page {
    first: usize,
    buf: Buf,
}
impl Bank {
    fn location(&self, slot: usize) -> (&Buf, usize) {
        let i = self.pages.partition_point(|p| p.first <= slot);
        let page = &self.pages[i - 1];
        let offset = (slot - page.first) * self.stride;
        debug_assert!(offset + self.stride <= page.buf.len());
        (&page.buf, offset)
    }
    fn update(&self, g: &Vk) -> Result<()> {
        let table: [u64; N] = std::array::from_fn(|i| match self.local.slot(i) {
            Some(s) => {
                let (page, offset) = self.location(s);
                page.addr() + offset as u64
            }
            None => self.home.addr() + (self.stride * i) as u64,
        });
        g.put(&table, &self.addresses, 0)
    }
}
pub struct Residency {
    pub banks: Vec<Bank>,
    first: usize,
    pub histogram: Buf,
    pub identity: Buf,
    pending: bool,
    rounds: usize,
    steps: usize,
    expected: usize,
    pub moves: usize,
    pub routes: u64,
    bytes: usize,
    growth: Growth,
    checks: usize,
    shrinks: usize,
    grows: usize,
    min_free: usize,
    min_room: i128,
    peak_used: usize,
    peak_bp: u128,
    low_samples: usize,
    decode_checks: usize,
}
fn layout(pack: &Pack, layer: usize) -> Result<([Mat; 3], usize)> {
    let mut stride = 0;
    let mut mats = [Mat { ty: GgmlType::F32, rows: 0, cols: 0, off: 0, bytes: 0 }; 3];
    for (i, name) in PROJ.iter().enumerate() {
        let key = format!("blk.{layer}.ffn_{name}_exps.weight");
        let t = pack.weights.get(&key).context("missing expert projection")?;
        let (rows, cols) = if i == 2 { (H, E) } else { (E, H) };
        let ty = GgmlType::from_u32(t.layout.ggml_type)?;
        ensure!(
            matches!(ty, GgmlType::Q4K | GgmlType::Q6K) && t.layout.dims == [cols as u64, rows as u64, N as u64],
            "invalid {key}"
        );
        let bytes = ty.row_bytes(cols as u64) * rows;
        ensure!(t.bytes == bytes * N, "truncated {key}");
        mats[i] = Mat { ty, rows, cols, off: stride, bytes };
        stride = (stride + bytes).next_multiple_of(16);
    }
    Ok((mats, stride))
}
impl Residency {
    pub fn new<F, T>(card: &Card, pack: &Pack, blocks: std::ops::Range<usize>, dense: F) -> Result<(Self, T)>
    where
        F: FnOnce() -> Result<T>,
    {
        let first = blocks.start.max(1);
        ensure!(first < blocks.end && blocks.end <= L + 1, "invalid expert range");
        let layouts = (first..blocks.end).map(|l| layout(pack, l)).collect::<Result<Vec<_>>>()?;
        let layers = layouts.len();
        let specs = layouts.iter().map(|(_, s)| (*s, N)).collect::<Vec<_>>();
        let bytes: usize = specs.iter().map(|(s, n)| s * n).sum();
        let embedding = if blocks.start == 0 {
            pack.weights.get("token_embd.weight").context("missing embedding")?.bytes
        } else {
            0
        };
        let mapped = bytes.checked_add(embedding).context("host weight size overflow")?;
        card.vk().check_host(mapped.try_into()?)?;
        card.vk().check_mapped_capacity(mapped.try_into()?)?;

        let g = card.gpu();
        let dense = dense()?;
        let start = std::time::Instant::now();
        let available = card.check_vram("before-replicas")?;
        let budget = replica_budget(available).min(g.cap);
        eprintln!(
            "Burn VRAM plan: replicas_max={budget} scratch={PREFILL_HEADROOM} burst={BURST_HEADROOM} metadata={} bytes",
            metadata_bytes()
        );
        let caps = capacities(&specs, budget).context("capacity overflow")?;
        ensure!(
            available >= PREFILL_HEADROOM + BURST_HEADROOM + metadata_bytes(),
            "insufficient VRAM even for mapped-only experts"
        );
        let pre_allocated = card.sample()?.allocated;
        let histogram = card.alloc(layers * N * size_of::<u32>())?;
        g.memset(&histogram)?;
        let identity = card.alloc(N * size_of::<i32>())?;
        g.put(&(0..N as i32).collect::<Vec<_>>(), &identity, 0)?;
        let mut banks = Vec::with_capacity(layers);
        // Allocate required metadata before optional cache pages. Charging
        // by VkMemoryRequirements::size includes per-buffer padding.
        let tables = (0..layers).map(|_| card.alloc(N * size_of::<u64>())).collect::<Result<Vec<_>>>()?;
        let initial_metadata = card.sample()?.allocated.checked_sub(pre_allocated).context("metadata accounting")?;
        let mut replicas: usize = 0;
        let mut full = false;
        for (i, (((mats, stride), &slots), addresses)) in layouts.iter().copied().zip(&caps).zip(tables).enumerate() {
            let mut pages = Vec::with_capacity(N.div_ceil(PAGE) + 1);
            let size = stride * N;
            let home = g.load_mapped(size, |dest| {
                for (proj, mat) in PROJ.iter().zip(&mats) {
                    let name = format!("blk.{}.ffn_{proj}_exps.weight", first + i);
                    pack.chunks(&name, |off, src| {
                        card.check_loading()?;
                        scatter(dest, stride, mat.off, mat.bytes, off, src)
                    })?;
                }
                Ok(())
            })?;
            let mut actual = 0;
            for first in (0..slots).step_by(PAGE) {
                if full {
                    break;
                }
                let count = PAGE.min(slots - first);
                let len = stride * count;
                let Some(buf) = card.try_alloc(len, TARGET as usize, None, budget.saturating_sub(replicas))? else {
                    full = true;
                    break;
                };
                replicas = replicas.checked_add(card.vk().device_charge(&buf)?).context("replica size overflow")?;
                g.dtod(&home, first * stride, &buf, 0, len)?;
                pages.push(Page { first, buf });
                actual += count;
            }
            let mut local = Layer::new(N, actual);
            local.prepare(&[1; N], actual);
            local.publish();
            let bank = Bank { mats, home, pages, stride, local, addresses };
            bank.update(g)?;
            banks.push(bank);
            // Complete this bank before allocating or reading the next one.
            g.sync()?;
            g.check_host(0)?;
        }
        g.sync()?;
        card.check_vram("loaded")?;

        eprintln!("Burn allocation charges: metadata={initial_metadata} replicas={replicas}");
        eprintln!("Expert upload after dense {:.3}s with bounded reads", start.elapsed().as_secs_f64());
        eprintln!(
            "Burn split: {} MiB VRAM replicas, {} MiB mapped RAM, {}/{} slots, async queue={}",
            replicas >> 20,
            bytes >> 20,
            banks.iter().map(|b| b.local.slots()).sum::<usize>(),
            layers * N,
            g.copy_beside_overlaps()
        );
        Ok((
            Self {
                banks,
                first,
                histogram,
                identity,
                pending: false,
                rounds: 0,
                steps: 0,
                expected: 0,
                moves: 0,
                routes: 0,
                bytes: replicas,
                growth: Growth::default(),
                checks: 0,
                shrinks: 0,
                grows: 0,
                min_free: usize::MAX,
                min_room: i128::MAX,
                peak_used: 0,
                peak_bp: 0,
                low_samples: 0,
                decode_checks: 0,
            },
            dense,
        ))
    }
    fn join(&mut self, g: &Vk) -> Result<()> {
        if self.pending {
            g.copy_join()?;
            for b in &mut self.banks {
                if !b.local.pending().is_empty() {
                    b.local.publish();
                    b.update(g)?;
                }
            }
            self.pending = false;
        }
        Ok(())
    }
    fn observe(&mut self, s: Sample) {
        self.min_free = self.min_free.min(s.free);
        self.min_room = self.min_room.min(s.room);
        let charge = (s.reported as i128 - s.reserve as i128 - s.room).clamp(0, usize::MAX as i128) as usize;
        self.peak_used = self.peak_used.max(charge);
        let capacity = s.reported.max(1) as u128;
        self.peak_bp = self.peak_bp.max((charge as u128 * 10000).div_ceil(capacity));
        self.low_samples += usize::from(s.room < 0);
    }
    // Called only at graph-safe boundaries. On the normal path this is
    // one coherent heap snapshot and no extra fence or transfer.
    pub fn rebalance(&mut self, card: &Card, step: usize, allow_growth: bool) -> Result<()> {
        card.vk().check_host(0)?;
        let mut s = card.sample()?;
        self.checks += 1;
        self.decode_checks += usize::from(allow_growth);
        self.observe(s);
        let before = self.bytes;
        let initial = s;
        if self.growth.ready(Instant::now(), s, allow_growth) {
            s = self.grow(card, s)?;
            self.observe(s);
            // Charge our own successful growth to the baseline so it cannot
            // masquerade as another client's allocation. Rate limit each page.
            self.growth.clear();
            self.growth.last = Some(s);
        }
        // A second budget cut can land while the GPU finishes the last
        // graph or a copy. Recheck after every fence. Each pass retires at
        // least one page, so this is bounded even on a busy adapter.
        while let Some(need) = reclaim_bytes(s.room, self.bytes) {
            self.shed(card, need)?;
            self.growth.pressure(Instant::now());
            s = card.sample()?;
            self.observe(s);
        }
        self.growth.last = Some(s);
        // Count net changes at the graph boundary, matching the event log.
        self.shrinks += usize::from(self.bytes < before);
        self.grows += usize::from(self.bytes > before);
        if before != self.bytes {
            card.vk().check_host(0)?;
            eprintln!(
                "Burn resize: step={step} before={before} after={} free_before={} free_after={} used={} allocated={} reserve={} slots={}",
                self.bytes,
                initial.free,
                s.free,
                s.used,
                s.allocated,
                s.reserve,
                self.banks.iter().map(|b| b.local.slots()).sum::<usize>()
            );
        }
        s.validate()
    }
    fn shed(&mut self, card: &Card, mut need: usize) -> Result<()> {
        let g = card.gpu();
        self.join(g)?;
        // Do not drop any buffer until *all* affected tables route back to
        // the immutable homes and the fence covers pending DMA and graph use.
        // Fence all readers before taking pages out of the owning banks.
        // A fallible table update must never free a page still in flight.
        g.sync()?;
        g.check_retirement()?;
        let mut retired = Vec::new();
        let mut changed = [false; L];
        while need > 0 {
            let Some((i, b)) = self
                .banks
                .iter_mut()
                .enumerate()
                .filter(|(_, b)| !b.pages.is_empty())
                .max_by_key(|(_, b)| b.local.slots())
            else {
                break;
            };
            let page = b.pages.pop().unwrap();
            b.local.resize(page.first);
            let cost = card.vk().device_charge(&page.buf)?;
            need = need.saturating_sub(cost);
            self.bytes = self.bytes.checked_sub(cost).context("cache charge underflow")?;
            changed[i] = true;
            retired.push(page.buf);
        }
        for (i, b) in self.banks.iter().enumerate() {
            if changed[i] {
                b.update(g)?;
            }
        }
        g.sync()?;
        for buf in retired {
            card.retire(buf)?;
        }
        Ok(())
    }
    fn grow(&mut self, card: &Card, s: Sample) -> Result<Sample> {
        let g = card.gpu();
        let room = ((s.room - TARGET).max(0) as usize).min(g.cap.saturating_sub(self.bytes));
        let Some(index) = self
            .banks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.local.slots() < N && b.stride <= room)
            .min_by_key(|(_, b)| b.local.slots())
            .map(|(i, _)| i)
        else {
            return Ok(s);
        };
        self.join(g)?;
        let b = &mut self.banks[index];
        let first = b.local.slots();
        let count = PAGE.min(N - first).min(room / b.stride);
        let len = count * b.stride;
        let fresh = card.sample()?;
        // A changed budget must reach the outer control loop, even when
        // no allocation was made.
        if falling(s, fresh) || fresh.room < TARGET + len as i128 {
            self.growth.pressure(Instant::now());
            return Ok(fresh);
        }
        let Some(buf) = card.try_alloc(len, TARGET as usize, Some(fresh), g.cap.saturating_sub(self.bytes))? else {
            self.growth.pressure(Instant::now());
            return card.sample();
        };
        self.bytes = self.bytes.checked_add(card.vk().device_charge(&buf)?).context("replica size overflow")?;
        b.pages.push(Page { first, buf });
        let dst = &b.pages.last().unwrap().buf;
        for copy in b.local.resize(first + count) {
            g.dtod(&b.home, copy.expert * b.stride, dst, (copy.slot - first) * b.stride, b.stride)?;
        }
        // This copy is ordered on the compute queue. Fence it before
        // publishing any new address to the persistent table.
        g.sync()?;
        b.local.publish();
        b.update(g)?;
        g.sync()?;
        card.sample()
    }
    pub fn resident(&self) -> usize {
        self.bytes
    }
    pub fn report(&self) {
        eprintln!(
            "Burn live cache: checks={} shrinks={} grows={} bytes={} min_free={} peak_used={} decode_checks={} peak_bp={} below_reserve={} min_room={}",
            self.checks,
            self.shrinks,
            self.grows,
            self.bytes,
            self.min_free,
            self.peak_used,
            self.decode_checks,
            self.peak_bp,
            self.low_samples,
            self.min_room
        );
    }
    // Called after a readback fence. A transfer may overlap the next forward.
    // The address table always points at the home until the copy has joined.
    pub fn finish(&mut self, g: &Vk, tokens: usize, phase: Phase) -> Result<()> {
        self.expected += tokens * K;
        self.join(g)?;
        if phase == Phase::Decode {
            self.steps += 1;
            if self.steps < 16 {
                return Ok(());
            }
        }
        if self.expected == 0 {
            return Ok(());
        }
        self.steps = 0;
        let hits = g.get::<u32>(&self.histogram, 0, self.banks.len() * N)?;
        g.memset(&self.histogram)?;
        let mut moved = 0;
        for (i, (b, h)) in self.banks.iter_mut().zip(hits.as_chunks::<N>().0.iter()).enumerate() {
            let total = h.iter().map(|&x| x as usize).sum::<usize>();
            ensure!(
                total == self.expected,
                "layer {} route count {} expected {}",
                self.first + i,
                total,
                self.expected
            );
            self.routes += total as u64;
            if phase == Phase::Drain {
                continue;
            }
            let limit = phase.limit(self.rounds, b.local.slots());
            let n = b.local.prepare(h, limit).len();
            if n > 0 {
                b.update(g)?;
                moved += n;
            }
        }
        if phase != Phase::Drain {
            eprintln!(
                "Burn split update {}: {} VRAM promotions, {} token rows",
                self.rounds + 1,
                moved,
                self.expected / K
            );
        }
        self.expected = 0;
        self.rounds += 1;
        if moved > 0 {
            g.copy_independent(&mut || {
                for b in &self.banks {
                    for copy in b.local.pending() {
                        let (dst, offset) = b.location(copy.slot);
                        g.prefetch_slot(&b.home, copy.expert * b.stride, dst, offset, b.stride)?;
                    }
                }
                Ok(())
            })?;
            self.moves += moved;
            self.pending = true;
        }
        // Publish the prompt working set before the first replay reads it.
        // Smaller updates during generation can still overlap the next step.
        if phase == Phase::Prompt {
            self.join(g)?;
            g.sync()?;
        }
        Ok(())
    }
}

// A chunk may start/end inside a quantized projection. Keep the original
// expert-major packing without a second bank-sized staging allocation.
fn scatter(dest: &mut [u8], stride: usize, offset: usize, width: usize, mut pos: usize, mut src: &[u8]) -> Result<()> {
    ensure!(
        width > 0 && stride > 0 && offset.checked_add(width).is_some_and(|end| end <= stride),
        "invalid projection"
    );
    let capacity = (dest.len() / stride).checked_mul(width).context("bank overflow")?;
    ensure!(pos <= capacity && src.len() <= capacity - pos, "projection exceeds bank");
    while !src.is_empty() {
        let inner = pos % width;
        let n = src.len().min(width - inner);
        let begin = (pos / width) * stride + offset + inner;
        dest[begin..begin + n].copy_from_slice(&src[..n]);
        pos += n;
        src = &src[n..];
    }
    Ok(())
}

#[test]
fn interleaves_every_expert_including_last_short_chunk() {
    let mut dest = vec![255; N * 10];
    for (offset, width) in [(0, 2), (3, 4), (7, 2)] {
        let src: Vec<u8> = (0..N * width).map(|i| (i % 251) as u8).collect();
        for (j, part) in src.chunks(17).enumerate() {
            scatter(&mut dest, 10, offset, width, j * 17, part).unwrap();
        }
        for (e, row) in dest.as_chunks::<10>().0.iter().enumerate() {
            assert_eq!(&row[offset..offset + width], &src[e * width..(e + 1) * width]);
            assert_eq!([row[2], row[9]], [255; 2]);
        }
    }
    assert!(scatter(&mut dest, 10, 3, 4, N * 4, &[1]).is_err());
    assert!(scatter(&mut dest, 10, usize::MAX, 1, 0, &[]).is_err());
}

// Signed room includes any deficit below the original or current 10%
// floor. Never ask the bank allocator for more than its disposable pages.
fn reclaim_bytes(room: i128, cache: usize) -> Option<usize> {
    if room >= LOW || cache == 0 {
        return None;
    }
    Some((TARGET - room).min(cache as i128) as usize)
}

#[test]
fn rapid_budget_changes_leave_the_reserve_intact() {
    // Replay a lower-bound trace in MiB from the two previously missed
    // boundaries. No credit for spare space from whole-page rounding.
    for debits in [[72, 48, 93, 48], [48, 93, 48, 48], [96, 96, 96, 96]] {
        let mut room = LOW;
        let mut cache = 1024 << 20;
        for debit in debits {
            room -= debit << 20;
            assert!(room >= 0, "lost reserve before the next token");
            if let Some(bytes) = reclaim_bytes(room, cache) {
                cache -= bytes;
                room += bytes as i128;
                assert_eq!(room, TARGET);
            }
        }
    }
}

#[test]
fn archived_pressure_steps_cannot_grow_even_with_a_primed_gate() {
    // Pre-allocation free bytes at steps 39..43 from the saved 6-pressure
    // trace. Free minus floor is an upper bound when the ledger also lags.
    let free = [1_104_248_832usize, 1_090_093_056, 1_075_937_280, 1_059_618_816, 1_004_830_720];
    let floor = 751_307_164;
    let start = Instant::now();
    for (i, value) in free.into_iter().enumerate() {
        let s = Sample {
            reported: value,
            free: value,
            reserve: floor,
            used: 0,
            allocated: 0,
            room: (value - floor) as i128,
        };
        let mut gate = Growth { last: Some(s), since: Some(start), observations: STEADY, blocked_until: None };
        assert!(!gate.ready(start + Duration::from_secs(1), s, true), "step {}", i + 39);
        assert!(reclaim_bytes(s.room, 1 << 30).is_some());
    }
}

#[test]
fn second_cut_during_retirement_rechecks_before_replay() {
    let mut room = LOW - BURST_INTERVAL as i128;
    let first = reclaim_bytes(room, 512 << 20).unwrap();
    room -= BURST_INTERVAL as i128;
    assert!(room >= 0);
    room += first as i128;
    let second = reclaim_bytes(room, (512 << 20) - first).unwrap();
    assert_eq!(room + second as i128, TARGET);
    assert_eq!(reclaim_bytes(LOW, 512 << 20), None);
    assert_eq!(reclaim_bytes(-1, 0), None);
    assert_eq!(reclaim_bytes(-1, 9), Some(9));
    assert_eq!(reclaim_bytes(-1, 512 << 20), Some(512 << 20));
    assert_eq!(reclaim_bytes(-1, 1024 << 20), Some(TARGET as usize + 1));
}

#[test]
fn burst_margin_survives_normal_workspace_growth() {
    let available = 4096 << 20;
    let cache = replica_budget(available);
    let room = available - cache - metadata_bytes() - (24 << 20);
    assert!(room as i128 >= LOW);
    assert_eq!(reclaim_bytes(room as i128, cache), None);
    assert!(reclaim_bytes(room as i128 - (48 << 20), cache).is_some());
}

#[test]
fn growth_requires_stable_headroom() {
    let mut gate = Growth::default();
    let t = Instant::now();
    let sample = |mib: usize| Sample {
        reported: (5 << 30) + (mib << 20),
        free: mib << 20,
        room: ((mib - 716) << 20) as i128,
        used: 5 << 30,
        allocated: 5 << 30,
        reserve: 716 << 20,
    };
    for i in 0..10 {
        assert!(!gate.ready(t + Duration::from_millis(i * 60), sample(1700 - i as usize * 8), true));
    }
    for i in 0..5 {
        assert!(!gate.ready(t + Duration::from_millis(600 + i * 100), sample(1628), true));
    }
    assert!(gate.ready(t + Duration::from_millis(1200), sample(1628), true));
    assert!(!gate.ready(t + Duration::from_millis(1201), sample(1627), true));
    assert!(!gate.ready(t + Duration::from_secs(2), sample(1627), false));
}
#[test]
fn full_external_burst_fits_and_falling_capacity_blocks_growth() {
    const { assert!(LOW - (512 << 20) >= 64 << 20) };
    let s = Sample {
        reported: (5 << 30) + (1700 << 20),
        free: 1700 << 20,
        room: 800 << 20,
        used: 5 << 30,
        allocated: 5 << 30,
        reserve: 716 << 20,
    };
    let mut gate = Growth::default();
    let now = Instant::now();
    for i in 0..=3 {
        let ready = gate.ready(now + Duration::from_millis(i * 100), s, true);
        assert_eq!(ready, i == 3);
    }
    assert!(!gate.ready(
        now + Duration::from_millis(301),
        Sample { reported: s.reported - 1, used: s.used - 1, ..s },
        true
    ));
    assert!(falling(s, Sample { free: s.free - 1, ..s }));
}
fn metadata_bytes() -> usize {
    L * N * (size_of::<u64>() + size_of::<u32>()) + N * size_of::<i32>()
}

pub(super) fn replica_budget(remaining: usize) -> usize {
    remaining.saturating_sub(PREFILL_HEADROOM + BURST_HEADROOM + metadata_bytes())
}

#[test]
fn reserve_includes_metadata_and_prefill() {
    let extra = PREFILL_HEADROOM + BURST_HEADROOM + metadata_bytes();
    assert_eq!(metadata_bytes(), 52480);
    assert_eq!(replica_budget(0), 0);
    assert_eq!(replica_budget(extra), 0);
    assert_eq!(replica_budget(extra + 1), 1);
    assert_eq!(replica_budget(8usize << 30), (8usize << 30) - extra);
}

#[test]
fn replica_sizes_follow_available_memory_and_stop_at_full_model() {
    let specs = [(2 << 20, N); L];
    for gib in [2usize, 4, 6, 8, 12, 16] {
        let free = gib << 30;
        let budget = replica_budget(free - free.div_ceil(10) - (800 << 20));
        let slots = capacities(&specs, budget).unwrap();
        let bytes = slots.iter().sum::<usize>() * (2 << 20);
        assert!(bytes <= budget);
        assert_eq!(bytes, (budget / (2 << 20)).min(L * N) * (2 << 20));
    }
}
