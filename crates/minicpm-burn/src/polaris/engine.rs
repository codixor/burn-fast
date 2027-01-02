//! A small, single-owner Vulkan command encoder for this Burn backend.
//! No tensor evaluation on the host. Host-visible banks are immutable GPU inputs.
use super::device::Sample;
use anyhow::{Context, Result, bail, ensure};
use ash::vk;
use std::{
    collections::HashMap,
    io::Cursor,
    sync::{Arc, Mutex},
};
use vk::{AccessFlags as Access, MemoryPropertyFlags as Mem, PipelineStageFlags as Stage};
include!(concat!(env!("OUT_DIR"), "/registry.rs"));
pub const ATT_SPLITS: usize = 32;
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GgmlType {
    F32 = 0,
    Q4K = 12,
    Q6K = 14,
}
impl GgmlType {
    pub fn from_u32(t: u32) -> Result<Self> {
        match t {
            0 => Ok(Self::F32),
            12 => Ok(Self::Q4K),
            14 => Ok(Self::Q6K),
            _ => bail!("unsupported K-block type {t}"),
        }
    }
    pub fn row_bytes(self, n: u64) -> usize {
        match self {
            Self::F32 => n as usize * 4,
            Self::Q4K => n as usize / 256 * 144,
            Self::Q6K => n as usize / 256 * 210,
        }
    }
}
#[derive(Clone, Copy)]
pub struct Mat {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub off: usize,
    pub bytes: usize,
}
pub struct GpuTensor {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub ptr: u64,
    pub scale: f32,
    buf: Buf,
}
impl GpuTensor {
    pub fn new(ty: GgmlType, rows: usize, cols: usize, buf: Buf) -> Self {
        assert_eq!(ty.row_bytes(cols as u64) * rows, buf.len());
        Self { ty, rows, cols, ptr: buf.addr(), scale: 1., buf }
    }
    pub fn buf(&self) -> &Buf {
        &self.buf
    }
}
pub struct DeviceLimit {
    pub opening_used: usize,
    pub retained: usize,
    pub floor: usize,
    pub extra: usize,
    pub minimum_free: usize,
    pub minimum_capacity: usize,
    pub minimum_room: usize,
    pub max_charge: usize,
}
#[derive(Clone, Copy)]
pub struct Budget {
    pub reported: usize,
    pub used: usize,
}
impl Budget {
    // Keep the original context charged. The driver can lag allocations, or
    // report more usage than its shrunken budget. Never reconstruct the budget
    // from a saturated free-byte count.
    pub fn sample(self, opening_used: usize, floor: usize, allocated: usize) -> Sample {
        let reserve = floor.max(self.reported.div_ceil(10));
        let charged = (self.used as i128).max(opening_used as i128 + allocated as i128);
        Sample {
            reported: self.reported,
            free: self.reported.saturating_sub(self.used),
            used: self.used,
            allocated,
            reserve,
            room: self.reported as i128 - reserve as i128 - charged,
        }
    }
}
impl DeviceLimit {
    fn permits(&self, b: Budget, cost: usize) -> bool {
        let s = b.sample(self.opening_used, self.floor, self.retained);
        let room = s.remaining();
        s.free >= self.minimum_free
            && b.reported >= self.minimum_capacity
            && room >= self.minimum_room
            && cost > 0
            && cost <= self.max_charge
            && cost.checked_add(self.extra).is_some_and(|n| n <= room)
    }
}
#[derive(Debug, Clone, Copy)]
pub struct Monitor {
    pub last_reported: usize,
    pub last_reserve: usize,
    pub checks: u64,
    pub min_free: usize,
    pub min_margin: i128,
    pub below_reserve: u64,
}
use super::memory::{MappedHeap, Reading};
use super::plan::Plan;
use crate::safety::Guard;
use crate::vulkan::Instance;
struct Core {
    inst: Instance,
    dev: ash::Device,
    pd: vk::PhysicalDevice,
    mem: vk::PhysicalDeviceMemoryProperties,
    heap: usize,
    families: [u32; 2],
    plan: Plan,
    rx580: bool,
    max_alloc: u64,
    max_count: u32,
    active: std::sync::atomic::AtomicU32,
    mapped: MappedHeap,
    guard: Arc<Guard>,
}
impl Drop for Core {
    fn drop(&mut self) {
        unsafe { self.dev.destroy_device(None) }
    }
}
impl Core {
    fn open(index: usize, uuid: &str, guard: Arc<Guard>) -> Result<Arc<Self>> {
        // Perform all identity/capability checks before creating a logical device.
        unsafe {
            let inst = Instance::open()?;
            let api = &inst.api;
            let pd = *api.enumerate_physical_devices()?.get(index).context("missing Vulkan adapter")?;
            let crate::vulkan::Probed { card, mem, heap, .. } = crate::vulkan::probe(api, pd, index)?;
            ensure!(card.uuid == uuid, "selected Vulkan device changed, aborting");
            let p = api.get_physical_device_properties(pd);
            let plan = Plan::inspect(api, pd, &p, &mem, heap)?;
            // Do not pool disjoint budgets or fall back to a BAR aperture.
            let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut props = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
            api.get_physical_device_memory_properties2(pd, &mut props);
            let (mapped_index, reading) =
                super::memory::best_heap(&mem, &b).context("no non-local coherent memory type")?;
            let mapped = MappedHeap::new(mapped_index, reading)?;
            let families = plan.families;
            let qs =
                families.map(|i| vk::DeviceQueueCreateInfo::default().queue_family_index(i).queue_priorities(&[1.]));
            let count = if families[0] == families[1] { 1 } else { 2 };
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default().storage_buffer16_bit_access(true);
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
                .shader_int8(true)
                .storage_buffer8_bit_access(true)
                .buffer_device_address(true)
                .vulkan_memory_model(true)
                .vulkan_memory_model_device_scope(true);
            let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
                .shader_integer_dot_product(true)
                .maintenance4(true)
                .subgroup_size_control(plan.force_wave);
            let base =
                vk::PhysicalDeviceFeatures::default().shader_int16(true).shader_int64(true).shader_float64(plan.fp64);
            let extensions = [ash::ext::memory_budget::NAME.as_ptr()];
            let info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&qs[..count])
                .enabled_extension_names(&extensions)
                .enabled_features(&base)
                .push_next(&mut f11)
                .push_next(&mut f12)
                .push_next(&mut f13);
            let dev = api.create_device(pd, &info, None)?;
            eprintln!(
                "Burn Vulkan on {} index={index} heap={heap} queues={families:?} wave{} fp64={}",
                card.name, plan.wave, plan.fp64
            );
            Ok(Arc::new(Self {
                inst,
                dev,
                pd,
                mem,
                heap,
                families,
                plan,
                rx580: card.rx580,
                max_alloc: plan.max_alloc,
                max_count: p.limits.max_memory_allocation_count,
                active: 0.into(),
                mapped,
                guard,
            }))
        }
    }
    fn telemetry(&self) -> Result<(Budget, Reading)> {
        let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut p = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
        unsafe { self.inst.api.get_physical_device_memory_properties2(self.pd, &mut p) };
        let cap = b.heap_budget[self.heap].min(self.mem.memory_heaps[self.heap].size) as usize;
        ensure!(cap > 0, "no live VRAM budget");
        let used = b.heap_usage[self.heap] as usize;
        let i = self.mapped.index;
        Ok((
            Budget { reported: cap, used },
            Reading { budget: b.heap_budget[i].min(self.mem.memory_heaps[i].size), usage: b.heap_usage[i] },
        ))
    }
    fn budget(&self) -> Result<Budget> {
        let (local, mapped) = self.telemetry()?;
        self.mapped.check(mapped, 0)?;
        Ok(local)
    }
    fn alloc(self: &Arc<Self>, bytes: usize, limit: Option<DeviceLimit>) -> Result<Option<Buf>> {
        ensure!(
            bytes != 0
                && bytes as u64 <= self.max_alloc
                && self.active.load(std::sync::atomic::Ordering::Relaxed) < self.max_count.saturating_sub(16),
            "allocation beyond device limits"
        );
        let host = limit.is_none();
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let desc = vk::BufferCreateInfo::default().size(bytes as u64).usage(usage);
        let desc = if self.families[0] == self.families[1] {
            desc.sharing_mode(vk::SharingMode::EXCLUSIVE)
        } else {
            desc.sharing_mode(vk::SharingMode::CONCURRENT).queue_family_indices(&self.families)
        };
        // The allocation guard owns all partially constructed handles on every early return.
        unsafe {
            let buf = self.dev.create_buffer(&desc, None)?;
            self.active.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let mut owner = Storage {
                core: self.clone(),
                buf,
                mem: vk::DeviceMemory::null(),
                mapped: 0,
                charge: 0,
                mapped_charge: 0,
            };
            let req = self.dev.get_buffer_memory_requirements(buf);
            ensure!(
                req.size >= bytes as u64 && req.size <= self.max_alloc && req.size <= isize::MAX as u64,
                "invalid driver allocation size"
            );
            let kind = (0..self.mem.memory_type_count)
                .filter(|i| req.memory_type_bits & (1 << i) != 0)
                .filter(|&i| {
                    let t = self.mem.memory_types[i as usize];
                    let flags = t.property_flags;
                    if flags.intersects(Mem::PROTECTED | Mem::LAZILY_ALLOCATED) {
                        return false;
                    }
                    if host {
                        t.heap_index as usize == self.mapped.index
                            && !flags.contains(Mem::DEVICE_LOCAL)
                            && flags.contains(Mem::HOST_VISIBLE | Mem::HOST_COHERENT)
                    } else {
                        t.heap_index as usize == self.heap && flags.contains(Mem::DEVICE_LOCAL)
                    }
                })
                // Prefer unmapped VRAM as before, but allow a fully visible ReBAR heap.
                .min_by_key(|&i| self.mem.memory_types[i as usize].property_flags.contains(Mem::HOST_VISIBLE))
                .context("no matching dedicated or coherent non-local heap")?;
            if let Some(limit) = limit {
                self.guard.check(0)?;
                if !limit.permits(self.budget()?, req.size as usize) {
                    return Ok(None);
                }
                owner.charge = req.size as usize;
            } else {
                self.guard.check(req.size)?;
                self.mapped.charge(self.telemetry()?.1, req.size)?;
                // Storage rolls this charge back on every early return.
                owner.mapped_charge = req.size;
            }
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let info = vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(kind)
                .push_next(&mut flags);
            owner.mem = self.dev.allocate_memory(&info, None)?;
            self.dev.bind_buffer_memory(buf, owner.mem, 0)?;
            if host {
                owner.mapped = self.dev.map_memory(owner.mem, 0, req.size, vk::MemoryMapFlags::empty())? as usize;
                ensure!(owner.mapped != 0, "null host mapping");
                self.guard.check(0)?;
                self.mapped.check(self.telemetry()?.1, 0)?;
            }
            let addr = self.dev.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf));
            ensure!(addr != 0 && addr.is_multiple_of(16), "unusable GPU address");
            Ok(Some(Buf { owner: Arc::new(owner), addr, bytes }))
        }
    }
}
struct Storage {
    core: Arc<Core>,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    mapped: usize,
    charge: usize,
    mapped_charge: u64,
}
impl Drop for Storage {
    fn drop(&mut self) {
        unsafe {
            let d = &self.core.dev;
            if self.mapped != 0 {
                d.unmap_memory(self.mem);
            }
            d.destroy_buffer(self.buf, None);
            if self.mem != vk::DeviceMemory::null() {
                d.free_memory(self.mem, None);
            }
            if self.mapped_charge > 0 {
                self.core.mapped.release(self.mapped_charge);
            }
            self.core.active.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        }
    }
}
#[derive(Clone)]
pub struct Buf {
    owner: Arc<Storage>,
    addr: u64,
    bytes: usize,
}
impl Buf {
    pub fn new(addr: u64, bytes: usize, mut base: Self) -> Self {
        assert!(
            addr >= base.addr
                && addr - base.addr <= base.bytes as u64
                && bytes <= base.bytes - (addr - base.addr) as usize
        );
        base.addr = addr;
        base.bytes = bytes;
        base
    }
    pub fn addr(&self) -> u64 {
        self.addr
    }
    pub fn len(&self) -> usize {
        self.bytes
    }
    pub fn unique_allocation(&self) -> bool {
        Arc::strong_count(&self.owner) == 1
    }
    fn handle(&self) -> vk::Buffer {
        self.owner.buf
    }
    fn range(&self, off: usize, len: usize) -> Result<()> {
        ensure!(
            len > 0 && (off | len) & 3 == 0 && off.checked_add(len).is_some_and(|n| n <= self.len()),
            "copy outside buffer"
        );
        Ok(())
    }
}

struct Lane {
    core: Arc<Core>,
    pool: vk::CommandPool,
    queue: vk::Queue,
    fence: vk::Fence,
    cb: vk::CommandBuffer,
    recording: bool,
    pending: bool,
}
impl Lane {
    fn new(core: &Arc<Core>, index: usize) -> Result<Self> {
        unsafe {
            let d = &core.dev;
            let family = core.families[index];
            let pool = d.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?;
            let mut lane = Self {
                core: core.clone(),
                pool,
                queue: d.get_device_queue(family, 0),
                fence: vk::Fence::null(),
                cb: vk::CommandBuffer::null(),
                recording: false,
                pending: false,
            };
            lane.fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
            lane.cb = lane.allocate()?;
            Ok(lane)
        }
    }
    fn allocate(&self) -> Result<vk::CommandBuffer> {
        Ok(unsafe {
            self.core.dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(self.pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )?
        }[0])
    }
    fn wait(&mut self) -> Result<()> {
        if self.pending {
            // A timed-out queue must never drop buffers or reuse a command pool.
            if let Err(e) = unsafe { self.core.dev.wait_for_fences(&[self.fence], true, 30_000_000_000) } {
                eprintln!("Fatal Vulkan fence failure {e:?}. Aborting this process without recycling live memory.");
                std::process::abort();
            }
            self.pending = false;
        }
        Ok(())
    }
    fn begin(&mut self) -> Result<vk::CommandBuffer> {
        if !self.recording {
            self.wait()?;
            unsafe {
                self.core.dev.reset_command_buffer(self.cb, vk::CommandBufferResetFlags::empty())?;
                self.core.dev.begin_command_buffer(
                    self.cb,
                    &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
                )?;
            }
            self.recording = true;
        }
        Ok(self.cb)
    }
    fn submit(&mut self, replay: Option<vk::CommandBuffer>, signal: vk::Semaphore, wait: vk::Semaphore) -> Result<()> {
        self.wait()?;
        let mut cmds = vec![];
        let d = &self.core.dev;
        unsafe {
            if self.recording {
                d.end_command_buffer(self.cb)?;
                self.recording = false;
                cmds.push(self.cb);
            }
            if let Some(graph) = replay {
                cmds.push(graph);
            }
            if cmds.is_empty() && wait == vk::Semaphore::null() && signal == vk::Semaphore::null() {
                return Ok(());
            }
            let signals = [signal];
            let waits = [wait];
            let stages = [Stage::ALL_COMMANDS];
            let mut info = vk::SubmitInfo::default().command_buffers(&cmds);
            if signal != vk::Semaphore::null() {
                info = info.signal_semaphores(&signals)
            }
            if wait != vk::Semaphore::null() {
                info = info.wait_semaphores(&waits).wait_dst_stage_mask(&stages)
            }
            d.reset_fences(&[self.fence])?;
            d.queue_submit(self.queue, &[info], self.fence)?;
            self.pending = true;
        }
        Ok(())
    }
}
impl Drop for Lane {
    fn drop(&mut self) {
        let _ = self.wait();
        unsafe {
            self.core.dev.destroy_command_pool(self.pool, None);
            if self.fence != vk::Fence::null() {
                self.core.dev.destroy_fence(self.fence, None)
            }
        }
    }
}
type Key = (&'static str, Vec<u32>);
/// Every flag represents a possible current or pending address user.
/// This pure predicate is tested independently of a Vulkan device.
fn retirement_ready(blockers: [bool; 7]) -> bool {
    !blockers.into_iter().any(|busy| busy)
}

struct State {
    main: Lane,
    transfer: Lane,
    graph: vk::CommandBuffer,
    capturing: bool,
    ready: Option<u64>,
    batch: bool,
    pipes: HashMap<Key, vk::Pipeline>,
    layout: vk::PipelineLayout,
    signal: vk::Semaphore,
    wait_dma: bool,
    transfer_refs: Vec<Buf>,
    refs: Vec<Buf>,
    staging: Buf,
    readback: Buf,
    scratch: Buf,
}
const NONE: vk::Semaphore = vk::Semaphore::null();
impl State {
    fn cb(&mut self) -> Result<vk::CommandBuffer> {
        if self.capturing { Ok(self.graph) } else { self.main.begin() }
    }
    fn submit(&mut self, replay: bool) -> Result<()> {
        ensure!(!self.capturing && !self.batch, "submit inside recording");
        let wait = if self.wait_dma { self.signal } else { NONE };
        self.main.submit(replay.then_some(self.graph), NONE, wait)?;
        self.wait_dma = false;
        self.main.wait()?;
        self.refs.clear();
        Ok(())
    }
    fn shutdown(&mut self) -> Result<()> {
        self.main.wait()?;
        self.transfer.wait()?;
        self.transfer_refs.clear();
        self.refs.clear();
        Ok(())
    }
}
impl Drop for State {
    fn drop(&mut self) {
        let _ = self.shutdown();
        let d = &self.main.core.dev;
        unsafe {
            for p in self.pipes.values() {
                d.destroy_pipeline(*p, None)
            }
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_semaphore(self.signal, None);
        }
    }
}
pub struct Vk {
    core: Arc<Core>,
    state: Mutex<State>,
    pub cap: usize,
    monitor: Mutex<Monitor>,
}
impl Vk {
    pub fn new(index: usize, uuid: &str, cap: usize, guard: Arc<Guard>, readback_bytes: usize) -> Result<Self> {
        let core = Core::open(index, uuid, guard)?;
        let cap = crate::safety::cache_limit(cap as u64, core.rx580) as usize;
        let mapped = |n: usize| core.alloc(n, None)?.context("host buffer");
        let staging = mapped(4 << 20)?;
        let readback = mapped(readback_bytes.max(32 << 10))?;
        let scratch = mapped(16 << 10)?;
        let main = Lane::new(&core, 0)?;
        let transfer = Lane::new(&core, 1)?;
        let graph = main.allocate()?;
        let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).size(128)];
        let layout = unsafe {
            core.dev
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None)?
        };
        let signal = match unsafe { core.dev.create_semaphore(&vk::SemaphoreCreateInfo::default(), None) } {
            Ok(s) => s,
            Err(e) => {
                unsafe { core.dev.destroy_pipeline_layout(layout, None) };
                return Err(e.into());
            }
        };
        let state = State {
            main,
            transfer,
            graph,
            capturing: false,
            ready: None,
            batch: false,
            pipes: HashMap::new(),
            layout,
            signal,
            wait_dma: false,
            transfer_refs: vec![],
            refs: vec![],
            staging,
            readback,
            scratch,
        };
        Ok(Self {
            core,
            state: Mutex::new(state),
            cap,
            monitor: Mutex::new(Monitor {
                last_reported: 0,
                last_reserve: 0,
                checks: 0,
                min_free: usize::MAX,
                min_margin: i128::MAX,
                below_reserve: 0,
            }),
        })
    }
    fn st(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
    pub fn observe(&self, s: Sample) {
        let mut m = self.monitor.lock().unwrap();
        m.last_reported = s.reported;
        m.last_reserve = s.reserve;
        m.checks += 1;
        m.min_free = m.min_free.min(s.free);
        m.min_margin = m.min_margin.min(s.room);
        m.below_reserve += u64::from(s.room < 0);
    }
    pub fn monitor(&self) -> Monitor {
        *self.monitor.lock().unwrap()
    }
    pub fn check_host(&self, bytes: u64) -> Result<()> {
        self.core.guard.check(bytes)
    }
    pub fn check_mapped_capacity(&self, bytes: u64) -> Result<()> {
        self.core.mapped.check(self.core.telemetry()?.1, bytes)
    }
    pub fn device_budget(&self) -> Result<Budget> {
        self.core.budget()
    }
    pub fn alloc_guarded(&self, n: usize, limit: DeviceLimit) -> Result<Option<Buf>> {
        self.core.alloc(n, Some(limit))
    }
    /// Only publish a fully initialized, exclusively filled coherent mapping.
    /// A failed read drops the private buffer and its heap charge together.
    pub fn load_mapped(&self, n: usize, fill: impl FnOnce(&mut [u8]) -> Result<()>) -> Result<Buf> {
        let b = self.core.alloc(n, None)?.context("Vulkan mapped RAM required")?;
        let ptr = b.owner.mapped as *mut u8;
        ensure!(!ptr.is_null() && b.len() == n && n <= isize::MAX as usize, "invalid mapping");
        // SAFETY: Core validated the driver size. No clone or command can refer to
        // this private allocation. Initialize every byte before forming a Rust slice.
        for off in (0..n).step_by(4 << 20) {
            self.check_loading()?;
            unsafe { ptr.add(off).write_bytes(0, (n - off).min(4 << 20)) };
        }
        self.check_loading()?;
        // SAFETY: all bytes are initialized, the callback cannot retain the borrow,
        // and the owner stays live until after it returns.
        fill(unsafe { std::slice::from_raw_parts_mut(ptr, n) })?;
        self.check_loading()?;
        Ok(b)
    }
    fn check_loading(&self) -> Result<()> {
        self.core.guard.check(0)?;
        self.check_mapped_capacity(0)
    }
    pub fn device_charge(&self, b: &Buf) -> Result<usize> {
        ensure!(b.owner.charge > 0 && Arc::ptr_eq(&self.core, &b.owner.core), "untracked VRAM");
        Ok(b.owner.charge)
    }
    pub fn check_retirement(&self) -> Result<()> {
        let s = self.st();
        ensure!(
            retirement_ready([
                s.main.pending,
                s.main.recording,
                s.transfer.pending,
                s.transfer.recording,
                s.wait_dma,
                s.capturing,
                s.batch,
            ]),
            "cannot retire a published page before both queues and table updates are fenced"
        );
        Ok(())
    }
    pub fn finish_session(&self) -> Result<()> {
        self.st().shutdown()
    }
    pub fn sync(&self) -> Result<()> {
        self.st().submit(false)
    }
    pub fn kick(&self) -> Result<()> {
        self.sync()
    }
    fn barrier(&self, cb: vk::CommandBuffer, src: Stage, dst: Stage, w: Access, r: Access) {
        let mem = [vk::MemoryBarrier::default().src_access_mask(w).dst_access_mask(r)];
        unsafe { self.core.dev.cmd_pipeline_barrier(cb, src, dst, vk::DependencyFlags::empty(), &mem, &[], &[]) }
    }
    fn dispatch_barrier(&self, cb: vk::CommandBuffer) {
        self.barrier(
            cb,
            Stage::COMPUTE_SHADER,
            Stage::COMPUTE_SHADER,
            Access::SHADER_WRITE,
            Access::SHADER_READ | Access::SHADER_WRITE,
        );
    }
    fn transfer_start(&self, cb: vk::CommandBuffer) {
        self.barrier(
            cb,
            Stage::ALL_COMMANDS,
            Stage::TRANSFER,
            Access::MEMORY_WRITE,
            Access::TRANSFER_READ | Access::TRANSFER_WRITE,
        )
    }
    fn transfer_end(&self, cb: vk::CommandBuffer) {
        self.barrier(
            cb,
            Stage::TRANSFER,
            Stage::ALL_COMMANDS | Stage::HOST,
            Access::TRANSFER_WRITE,
            Access::MEMORY_READ | Access::MEMORY_WRITE | Access::HOST_READ,
        )
    }
    pub fn dtod(&self, src: &Buf, from: usize, dst: &Buf, to: usize, len: usize) -> Result<()> {
        ensure!(self.owns(src) && self.owns(dst), "cross-device Vulkan buffer copy");
        src.range(from, len)?;
        dst.range(to, len)?;
        let mut s = self.st();
        let cb = s.cb()?;
        if !s.capturing {
            s.refs.extend([src.clone(), dst.clone()]);
        }
        self.transfer_start(cb);
        unsafe {
            self.core.dev.cmd_copy_buffer(
                cb,
                src.handle(),
                dst.handle(),
                &[vk::BufferCopy { src_offset: from as u64, dst_offset: to as u64, size: len as u64 }],
            )
        }
        self.transfer_end(cb);
        Ok(())
    }
    pub fn put<T: bytemuck::Pod>(&self, x: &[T], b: &Buf, off: usize) -> Result<()> {
        self.htod(bytemuck::cast_slice(x), b, off)
    }
    pub(super) fn owns(&self, buf: &Buf) -> bool {
        Arc::ptr_eq(&self.core, &buf.owner.core)
    }
    pub fn htod(&self, bytes: &[u8], b: &Buf, off: usize) -> Result<()> {
        ensure!(self.owns(b), "foreign Vulkan upload buffer");
        b.range(off, bytes.len())?;
        if bytes.len() <= 65536 {
            let mut s = self.st();
            let cb = s.cb()?;
            s.refs.push(b.clone());
            self.transfer_start(cb);
            unsafe { self.core.dev.cmd_update_buffer(cb, b.handle(), off as u64, bytes) }
            self.transfer_end(cb);
            return Ok(());
        }
        let tmp = self.st().staging.clone();
        for (i, chunk) in bytes.chunks(tmp.len()).enumerate() {
            // Staging memory is coherent and each reuse follows completion of its copy.
            unsafe {
                std::ptr::copy_nonoverlapping(chunk.as_ptr(), tmp.owner.mapped as *mut u8, chunk.len());
            }
            self.dtod(&tmp, 0, b, off + i * tmp.len(), chunk.len())?;
            self.sync()?;
        }
        Ok(())
    }
    pub fn memset(&self, b: &Buf) -> Result<()> {
        ensure!(self.owns(b), "foreign Vulkan fill buffer");
        b.range(0, b.len())?;
        let mut s = self.st();
        let cb = s.cb()?;
        s.refs.push(b.clone());
        self.transfer_start(cb);
        unsafe { self.core.dev.cmd_fill_buffer(cb, b.handle(), 0, b.len() as u64, 0) }
        self.transfer_end(cb);
        Ok(())
    }
    pub fn get<T: bytemuck::Pod>(&self, b: &Buf, off: usize, count: usize) -> Result<Vec<T>> {
        let tmp = self.st().readback.clone();
        let n = count.checked_mul(size_of::<T>()).context("readback length")?;
        self.dtod(b, off, &tmp, 0, n)?;
        self.sync()?;
        let mut out = Vec::<T>::new();
        out.try_reserve_exact(count).context("readback allocation")?;
        out.resize(count, T::zeroed());
        unsafe {
            std::ptr::copy_nonoverlapping(tmp.owner.mapped as *const u8, out.as_mut_ptr().cast::<u8>(), n);
        }
        Ok(out)
    }
    pub fn copy_beside_overlaps(&self) -> bool {
        self.core.families[0] != self.core.families[1]
    }
    pub fn copy_independent(&self, record: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        // Evict table entries and fence all readers before re-using a replica's address.
        self.sync()?;
        {
            let s = self.st();
            ensure!(!s.transfer.pending && !s.wait_dma && !s.transfer.recording, "overlapping transfer updates");
        }
        record()?;
        let mut s = self.st();
        let signal = s.signal;
        s.transfer.submit(None, signal, NONE)?;
        Ok(())
    }
    pub fn prefetch_slot(&self, a: &Buf, src: usize, b: &Buf, dst: usize, len: usize) -> Result<()> {
        ensure!(self.owns(a) && self.owns(b), "foreign Vulkan replica buffer");
        a.range(src, len)?;
        b.range(dst, len)?;
        ensure!(a.owner.mapped != 0 && b.owner.charge != 0, "invalid replica source or destination");
        let mut s = self.st();
        let cb = s.transfer.begin()?;
        s.transfer_refs.extend([a.clone(), b.clone()]);
        unsafe {
            self.core.dev.cmd_copy_buffer(
                cb,
                a.handle(),
                b.handle(),
                &[vk::BufferCopy { src_offset: src as u64, dst_offset: dst as u64, size: len as u64 }],
            );
        }
        Ok(())
    }
    pub fn copy_join(&self) -> Result<()> {
        let mut s = self.st();
        ensure!(s.transfer.pending && !s.wait_dma, "no outstanding DMA");
        s.transfer.wait()?;
        s.transfer_refs.clear();
        s.wait_dma = true;
        Ok(())
    }
    pub fn burn_prepare_graph(&self, key: u64, record: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        self.sync()?;
        {
            let mut s = self.st();
            ensure!(!s.capturing && s.ready.is_none(), "already recorded");
            unsafe {
                self.core.dev.begin_command_buffer(s.graph, &vk::CommandBufferBeginInfo::default())?;
            }
            s.capturing = true;
        }
        record()?;
        let mut s = self.st();
        unsafe {
            self.core.dev.end_command_buffer(s.graph)?;
        }
        s.capturing = false;
        s.ready = Some(key);
        Ok(())
    }
    pub fn graph(&self, key: u64) -> Result<()> {
        let mut s = self.st();
        ensure!(s.ready == Some(key), "decode graph missing");
        s.submit(true)
    }
    pub fn batch(&self, record: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        {
            let mut s = self.st();
            ensure!(!s.batch, "nested batch");
            s.batch = true;
        }
        let result = record();
        let mut s = self.st();
        s.batch = false;
        self.dispatch_barrier(s.cb()?);
        result
    }
}

trait Arg {
    fn push(&self, dst: &mut Vec<u8>);
}
macro_rules! scalar{($($t:ty),*)=>{$(impl Arg for $t{fn push(&self,dst:&mut Vec<u8>){
    dst.resize(dst.len().next_multiple_of(size_of::<Self>()),0);
    dst.extend(self.to_le_bytes());
}})*}}
scalar!(i32, u32, f32, u64, f64);
fn constants(args: &[&dyn Arg]) -> Result<Vec<u8>> {
    let mut v = Vec::with_capacity(128);
    for arg in args {
        arg.push(&mut v)
    }
    ensure!(v.len() <= 128, "oversize push constants");
    // Initialize unused paging fields too, including those behind specialization flags.
    v.resize(128, 0);
    Ok(v)
}
impl Vk {
    fn build_pipeline(&self, name: &'static str, spec: &[u32]) -> Result<vk::Pipeline> {
        ensure!(spec.len() <= 12, "reserved specialization slot");
        let words =
            ash::util::read_spv(&mut Cursor::new(bytecode(name, self.core.plan.fp64).context("missing shader")?))?;
        let mut data = spec.to_vec();
        data.extend(self.core.plan.spec());
        let entries = (0..spec.len() as u32)
            .chain(13..=17)
            .enumerate()
            .map(|(i, id)| vk::SpecializationMapEntry { constant_id: id, offset: 4 * i as u32, size: 4 })
            .collect::<Vec<_>>();
        let si = vk::SpecializationInfo::default().map_entries(&entries).data(bytemuck::cast_slice(&data));
        let layout = self.st().layout;
        let d = &self.core.dev;
        unsafe {
            let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
            let mut subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(self.core.plan.wave);
            let mut stage = vk::PipelineShaderStageCreateInfo::default()
                .module(module)
                .stage(vk::ShaderStageFlags::COMPUTE)
                .name(c"main")
                .specialization_info(&si);
            if self.core.plan.force_wave {
                stage = stage.push_next(&mut subgroup);
            }
            let result = d.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().layout(layout).stage(stage)],
                None,
            );
            d.destroy_shader_module(module, None);
            match result {
                Ok(v) => Ok(v[0]),
                Err((v, e)) => {
                    for p in v {
                        if p != vk::Pipeline::null() {
                            d.destroy_pipeline(p, None)
                        }
                    }
                    bail!("pipeline {name}: {e:?}")
                }
            }
        }
    }
    fn pipeline(&self, name: &'static str, spec: &[u32]) -> Result<vk::Pipeline> {
        let key = (name, spec.to_vec());
        if let Some(p) = self.st().pipes.get(&key) {
            return Ok(*p);
        }
        let p = self.build_pipeline(name, spec)?;
        Ok(*self.st().pipes.entry(key).and_modify(|_| unsafe { self.core.dev.destroy_pipeline(p, None) }).or_insert(p))
    }
    fn dispatch(
        &self,
        name: &'static str,
        spec: &[u32],
        groups: [usize; 3],
        indirect: Option<(vk::Buffer, u64)>,
        args: &[&dyn Arg],
    ) -> Result<()> {
        ensure!(groups.iter().all(|&n| (1..=65535).contains(&n)), "dispatch range for {name}");
        let pc = constants(args)?;
        let pipe = self.pipeline(name, spec)?;
        let mut s = self.st();
        let cb = s.cb()?;
        let d = &self.core.dev;
        unsafe {
            d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipe);
            d.cmd_push_constants(cb, s.layout, vk::ShaderStageFlags::COMPUTE, 0, &pc);
            if let Some((buf, offset)) = indirect {
                d.cmd_dispatch_indirect(cb, buf, offset)
            } else {
                let [x, y, z] = groups.map(|v| v as u32);
                d.cmd_dispatch(cb, x, y, z)
            }
        }
        if !s.batch {
            self.dispatch_barrier(cb);
        }
        Ok(())
    }
    fn run(&self, name: &'static str, spec: &[u32], groups: [usize; 3], args: &[&dyn Arg]) -> Result<()> {
        self.dispatch(name, spec, groups, None, args)
    }
    fn run_indirect(
        &self,
        name: &'static str,
        spec: &[u32],
        buf: vk::Buffer,
        off: u64,
        args: &[&dyn Arg],
    ) -> Result<()> {
        self.dispatch(name, spec, [1; 3], Some((buf, off)), args)
    }
    fn wspec(&self, ty: GgmlType) -> [u32; 5] {
        [0, ty as u32, ty.row_bytes(256) as u32, 0, 0]
    }
    fn scratch(&self) -> u64 {
        self.st().scratch.addr()
    }
    pub fn warm(&self) -> Result<()> {
        let mut list = vec![
            ("burn_rope_kv", vec![]),
            ("burn_merge", vec![]),
            ("burn_expert_gate", vec![0, 12, 144]),
            ("attn_decode", vec![0, 4, 1, 0, 0]),
            ("attn_prefill_dp", vec![0, 4]),
            ("minicpm5_route", vec![]),
            ("minicpm5_group", vec![]),
            ("minicpm5_sigmoid_mul", vec![]),
            ("moe_combine_seq", vec![]),
            ("add", vec![]),
            ("kv_store", vec![]),
            ("rope_neox", vec![]),
            ("gemv_f", vec![0, 0, 1024, 0, 0, 1, 32, 1]),
            ("gemm_f_dp", vec![0, 0, 1024, 0, 0]),
            ("quant_xq", vec![0]),
            ("argmax_rows", vec![0, 0]),
            ("argmax_rows", vec![0, 1]),
            ("rms_norm", vec![0, 1, 0, 0]),
            ("rms_norm", vec![0, 0, 0, 0]),
            ("dequant", vec![0, 12, 144, 0, 0]),
        ];
        for ty in [GgmlType::Q4K, GgmlType::Q6K] {
            let w = self.wspec(ty);
            list.push(("burn_tile", w.to_vec()));
            list.push(("burn_project", w[..3].to_vec()));
            list.push(("moe_down_combine", w.to_vec()));
        }
        for (name, s) in list {
            self.core.guard.check(0)?;
            self.pipeline(name, &s)?;
        }
        Ok(())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aligned_args() {
        let pc = constants(&[&7u32, &3u64, &1f32]).unwrap();
        assert_eq!(pc.len(), 128);
        assert_eq!(&pc[8..16], &3u64.to_le_bytes());
        assert_eq!(&pc[4..8], &[0; 4]);
        assert!(constants(&[&0u64 as &dyn Arg; 17]).is_err())
    }
    // Cross-check the pre-allocation gate against an independent 90% integer budget.
    // No Vulkan handles or driver calls are used here.
    #[test]
    fn dynamic_reserve_admission_is_exact_at_the_last_byte() {
        for opening in [1usize, 10, 101, 1000, 7519494144] {
            for free in [0usize, 7, 101, 900, opening, opening + 1234] {
                for usage in [0usize, 9, 10, 153, 900] {
                    for retained in [0usize, 100, 800, 5314854912] {
                        let cap = free + usage;
                        let spendable = (cap * 9 / 10).min(cap.saturating_sub(opening - opening * 9 / 10));
                        let left = spendable.saturating_sub(usage.max(10 + retained));
                        for extra in [0usize, 23, 608 << 20] {
                            let gate = DeviceLimit {
                                opening_used: 10,
                                retained,
                                floor: opening.div_ceil(10),
                                extra,
                                minimum_capacity: 0,
                                minimum_free: 0,
                                minimum_room: 0,
                                max_charge: usize::MAX,
                            };
                            let budget = || Budget { reported: cap, used: usage };
                            let allowed = left.saturating_sub(extra);
                            assert!(!gate.permits(budget(), 0));
                            assert!(!gate.permits(budget(), allowed + 1));
                            if allowed > 0 {
                                assert!(gate.permits(budget(), allowed));
                            }
                        }
                    }
                }
            }
        }
    }
    #[test]
    fn retirement_requires_idle_queues_and_no_recording() {
        for bits in 0..128 {
            let busy = std::array::from_fn(|i| bits & (1 << i) != 0);
            assert_eq!(retirement_ready(busy), bits == 0);
        }
    }
    #[test]
    fn reject_stale_or_falling_budget() {
        let mut gate = DeviceLimit {
            opening_used: 10,
            retained: 790,
            floor: 100,
            extra: 20,
            minimum_capacity: 0,
            minimum_free: 0,
            minimum_room: 0,
            max_charge: usize::MAX,
        };
        let b = || Budget { reported: 1010, used: 110 };
        assert!(gate.permits(b(), 89));
        assert!(!gate.permits(b(), 90));
        gate.max_charge = 88;
        assert!(gate.permits(b(), 88));
        assert!(!gate.permits(b(), 89));
        gate.minimum_free = 901;
        assert!(!gate.permits(b(), 1));
    }
}
#[path = "ops.rs"]
mod ops;
