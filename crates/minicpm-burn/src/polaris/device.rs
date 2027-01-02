//! Burn 0.22 inference backend. Vulkan BDA preserves the checkpoint's K blocks.
//! All handles are private to a single serialized session. The arena retains
//! its high-water mark until the session and all recorded dispatches are gone.
#[cfg(test)]
use super::engine::Budget;
use super::engine::{Buf, DeviceLimit, GgmlType, GpuTensor, Vk};
use anyhow::{Context, Result, ensure};
use burn_backend::{
    Backend, BackendTypes, DType, DTypeUsage, DTypeUsageSet, DeviceId, DeviceOps, ExecutionError, Shape, TensorMetadata,
};
use burn_std::{BoolStore, DeviceSettings, QuantConfig, QuantScheme, QuantStore, device::Device};
use std::fmt::{self, Debug};
use std::sync::{Arc, Mutex};

pub(super) fn pin(index: usize, uuid: &str) -> Result<u16> {
    ensure!(
        uuid.len() == 32 && uuid.bytes().all(|b| b.is_ascii_hexdigit()) && uuid.bytes().any(|b| b != b'0'),
        "supply an explicit, nonzero Vulkan device UUID"
    );
    Ok(index.try_into()?)
}
/// The whole reported process budget defines the reserve, including bytes
/// already in use when the Vulkan session opened.
#[derive(Clone, Copy, Debug)]
struct VramBudget {
    reported: usize,
    used_at_open: usize,
    reserve: usize,
}
impl VramBudget {
    fn capture(reported: Option<usize>, used: Option<usize>) -> Result<Self> {
        let reported = reported.context("live Vulkan VRAM budget unavailable")?;
        let used_at_open = used.context("Vulkan VRAM usage unavailable")?;
        ensure!(reported > used_at_open, "no available VRAM");
        let reserve = reported.div_ceil(10);
        ensure!(reported - used_at_open >= reserve, "opening VRAM already below reserve");
        Ok(Self { reported, used_at_open, reserve })
    }
    fn limit(self) -> usize {
        self.reported - self.used_at_open - self.reserve
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Sample {
    pub reported: usize,
    pub free: usize,
    pub used: usize,
    pub allocated: usize,
    pub reserve: usize,
    pub room: i128,
}
impl Sample {
    pub fn remaining(self) -> usize {
        self.room.max(0) as usize
    }
    pub fn validate(self) -> Result<()> {
        ensure!(
            self.room >= 0,
            "VRAM reserve unavailable even after shedding cache: free={} reserve={} bytes",
            self.free,
            self.reserve
        );
        Ok(())
    }
}

#[test]
fn reserve_rounds_up_and_unknown_budget_fails_closed() {
    assert!(VramBudget::capture(None, Some(0)).is_err());
    assert!(VramBudget::capture(Some(0), Some(0)).is_err());
    assert!(VramBudget::capture(Some(100), None).is_err());
    for free in [1, 9, 10, 11, 1000, 10241, usize::MAX] {
        let b = VramBudget::capture(Some(free), Some(0)).unwrap();
        assert_eq!(b.limit() as u128, free as u128 * 9 / 10);
        assert_eq!(b.limit() + b.reserve, free);
    }
}
#[test]
fn budget_accounts_for_other_app_pressure_and_driver_lag() {
    let b = VramBudget::capture(Some(1060), Some(60)).unwrap();
    assert_eq!(b.limit(), 894);
    let sample = |reported, used, n| Budget { reported, used }.sample(b.used_at_open, b.reserve, n);
    assert_eq!(sample(1060, 60, 200).remaining(), 694);
    assert_eq!(sample(1060, 290, 200).remaining(), 664);
    assert_eq!(sample(780, 260, 200).remaining(), 414);
    assert_eq!(sample(1260, 60, 0).reserve, 126);
    assert_eq!(sample(630, 560, 500).room, -36);
    assert_eq!(sample(630, 560, 500).reserve, 106);
    assert_eq!(sample(400, 560, 500).room, -266);
    assert_eq!(sample(1700, 1000, 0).remaining(), 530);
    assert_eq!(sample(1700, 1000, 1477).remaining(), 0);
    assert_eq!(sample(1060, 20, 0).remaining(), 894);
    assert!(VramBudget::capture(Some(1060), Some(980)).is_err());
}
#[test]
fn large_device_can_exceed_previous_cache_cap() {
    let b = VramBudget::capture(Some(16usize << 30), Some(0)).unwrap();
    assert!(Budget { reported: b.reported, used: 1 << 30 }.sample(0, b.reserve, 0).remaining() > 8usize << 30);
}

#[derive(Clone, Default, Debug)]
pub struct Native;
#[derive(Clone, Default)]
pub struct Card(Option<Arc<Runtime>>, u16);
struct Runtime {
    gpu: Vk,
    budget: VramBudget,
    // Includes the live expert pages. Retiring a page debits it after the fence.
    allocated: Mutex<usize>,
    free: Mutex<Vec<Buf>>,
}
impl PartialEq for Card {
    fn eq(&self, o: &Self) -> bool {
        match (&self.0, &o.0) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => self.1 == o.1,
            _ => false,
        }
    }
}
impl Debug for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "MiniCpmVulkan({})", self.1)
    }
}
impl fmt::Display for Card {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        Debug::fmt(self, f)
    }
}
// 580 is the existing Burn device namespace, independent of vendor or GPU model.
impl Device for Card {
    fn to_id(&self) -> DeviceId {
        DeviceId::new(580, self.1)
    }
    fn from_id(id: DeviceId) -> Self {
        assert_eq!(id.type_id, 580);
        // A Burn device ID alone cannot create a live session or bypass the UUID check.
        Self(None, id.index_id)
    }
}
impl DeviceOps for Card {
    fn defaults(&self) -> DeviceSettings {
        DeviceSettings::new(
            DType::F32,
            DType::I32,
            DType::Bool(BoolStore::Native),
            QuantConfig::new(QuantScheme::default().with_store(QuantStore::Native), Default::default()),
        )
    }
}
// Bucket capacities only. Shader strides always use the exact logical shape.
// This bounds retained scratch as chats exercise different prefill lengths.
fn scratch_bytes(rows: usize, cols: usize) -> Option<usize> {
    let bytes = rows.checked_mul(cols)?.checked_mul(4)?;
    if bytes == 0 {
        return None;
    }
    bytes.checked_next_power_of_two()
}
#[test]
fn scratch_capacity_is_bounded() {
    assert_eq!(scratch_bytes(0, 2048), None);
    assert_eq!(scratch_bytes(usize::MAX, 2), None);
    assert_eq!(scratch_bytes(1, 2048), Some(8192));
    assert_eq!(scratch_bytes(33 * 16, 2048), scratch_bytes(64 * 16, 2048));
    assert_eq!(scratch_bytes(64 * 16, 2048), Some(8 << 20));
}
impl Card {
    pub fn open(
        index: usize,
        uuid: &str,
        cap: usize,
        guard: Arc<crate::safety::Guard>,
        readback: usize,
    ) -> Result<Self> {
        let selector = pin(index, uuid)?;
        let gpu = Vk::new(index, &uuid.to_ascii_lowercase(), cap, guard, readback)?;
        let opening = gpu.device_budget()?;
        let budget = VramBudget::capture(Some(opening.reported), Some(opening.used))?;
        eprintln!(
            "Burn VRAM policy: index={index} process_budget={} opening_usage={} limit={} reserve={} bytes",
            budget.reported,
            budget.used_at_open,
            budget.limit(),
            budget.reserve
        );
        Ok(Self(Some(Arc::new(Runtime { gpu, budget, allocated: Mutex::new(0), free: Mutex::default() })), selector))
    }
    fn rt(&self) -> &Runtime {
        self.0.as_ref().expect("a live session is required")
    }
    pub fn vk(&self) -> &Vk {
        &self.rt().gpu
    }
    pub fn gpu(&self) -> &Vk {
        &self.rt().gpu
    }
    pub fn opening_floor(&self) -> usize {
        self.rt().budget.reserve
    }
    fn snapshot(&self, allocated: usize) -> Result<Sample> {
        let live = self.vk().device_budget()?;
        let b = self.rt().budget;
        let sample = live.sample(b.used_at_open, b.reserve, allocated);
        self.vk().observe(sample);
        Ok(sample)
    }
    pub fn sample(&self) -> Result<Sample> {
        self.snapshot(*self.rt().allocated.lock().unwrap())
    }
    /// Validate both Vulkan heaps and the host without emitting per-chunk logs.
    pub fn check_loading(&self) -> Result<()> {
        self.vk().check_host(0)?;
        self.sample()?.validate()
    }
    pub fn check_vram(&self, stage: &str) -> Result<usize> {
        let s = self.sample()?;
        self.vk().check_host(0)?;
        eprintln!(
            "Burn VRAM {stage}: {self} process_budget={} free={} used={} allocated={} remaining={} bytes reserve={}",
            s.reported,
            s.free,
            s.used,
            s.allocated,
            s.remaining(),
            s.reserve
        );
        s.validate()?;
        Ok(s.remaining())
    }
    // Only the owner thread allocates or retires device buffers. Host
    // mappings are separate. Reusing an arena buffer charges it only once.
    pub fn alloc(&self, bytes: usize) -> Result<Buf> {
        self.try_alloc(bytes, 0, None, usize::MAX)?.context("VRAM request exceeds the live 90% limit")
    }
    pub fn try_alloc(
        &self,
        bytes: usize,
        extra: usize,
        trend: Option<Sample>,
        max_charge: usize,
    ) -> Result<Option<Buf>> {
        ensure!(bytes > 0, "empty allocation");
        let mut allocated = self.rt().allocated.lock().unwrap();
        let b = self.rt().budget;
        let limit = DeviceLimit {
            opening_used: b.used_at_open,
            retained: *allocated,
            floor: b.reserve,
            extra,
            minimum_free: trend.map_or(0, |s| s.free),
            minimum_capacity: trend.map_or(0, |s| s.reported),
            minimum_room: trend.map_or(0, |s| s.remaining()),
            max_charge,
        };
        let Some(buf) = self.vk().alloc_guarded(bytes, limit)? else { return Ok(None) };
        let cost = self.vk().device_charge(&buf)?;
        let next = allocated.checked_add(cost).context("VRAM charge overflow")?;
        // Allocation and budget reporting are not atomic with other clients.
        // Roll back an unpublished page before any copy can address it.
        let after = self.snapshot(next)?;
        if after.room < extra as i128 {
            // No command has received this address. Rollback is independent
            // of pending operations on other, already published pages.
            drop(buf);
            return Ok(None);
        }
        *allocated = next;
        Ok(Some(buf))
    }
    // No retirement credit for a view, live clone, or failed fence.
    pub fn retire(&self, buf: Buf) -> Result<()> {
        ensure!(buf.unique_allocation(), "shared cache allocation");
        self.vk().check_retirement()?;
        let cost = self.vk().device_charge(&buf)?;
        drop(buf);
        let mut allocated = self.rt().allocated.lock().unwrap();
        *allocated = allocated.checked_sub(cost).context("VRAM charge underflow")?;
        Ok(())
    }
    pub fn temp(&self, rows: usize, cols: usize) -> Result<Tensor> {
        let bytes = scratch_bytes(rows, cols).ok_or_else(|| anyhow::anyhow!("bad tensor size"))?;
        let mut free = self.rt().free.lock().unwrap();
        let buf = match free.iter().position(|b| b.len() == bytes) {
            Some(i) => free.swap_remove(i),
            None => self.alloc(bytes)?,
        };
        Ok(Tensor {
            storage: Arc::new(Storage { card: self.clone(), buf, recycle: true }),
            offset: 0,
            rows,
            cols,
            dtype: DType::F32,
        })
    }
    pub fn matrix(&self, w: &GpuTensor) -> Tensor {
        assert!(self.gpu().owns(w.buf()), "foreign router weights");
        assert_eq!(w.ty, GgmlType::F32);
        Tensor {
            storage: Arc::new(Storage { card: self.clone(), buf: w.buf().clone(), recycle: false }),
            offset: 0,
            rows: w.cols,
            cols: w.rows,
            dtype: DType::F32,
        }
    }
}
struct Storage {
    card: Card,
    buf: Buf,
    recycle: bool,
}
impl Drop for Storage {
    fn drop(&mut self) {
        if self.recycle {
            self.card.rt().free.lock().unwrap().push(self.buf.clone());
        }
    }
}
#[derive(Clone)]
pub struct Tensor {
    storage: Arc<Storage>,
    offset: usize,
    pub rows: usize,
    pub cols: usize,
    dtype: DType,
}
impl Tensor {
    pub fn buf(&self) -> &Buf {
        &self.storage.buf
    }
    pub fn ptr(&self) -> u64 {
        self.buf().addr() + self.offset as u64
    }
    pub fn last(mut self) -> Self {
        self.offset += (self.rows - 1) * self.cols * 4;
        self.rows = 1;
        self
    }
    pub fn unique(&self) {
        assert!(self.can_mut(), "attempt to mutate shared storage");
    }
    pub fn card(&self) -> &Card {
        &self.storage.card
    }
}
impl Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}[{},{}]", self.dtype, self.rows, self.cols)
    }
}
impl TensorMetadata for Tensor {
    type Device = Card;
    fn device(&self) -> Card {
        self.card().clone()
    }
    fn dtype(&self) -> DType {
        self.dtype
    }
    fn shape(&self) -> Shape {
        Shape::new([self.rows, self.cols])
    }
    fn can_mut(&self) -> bool {
        self.storage.recycle && Arc::strong_count(&self.storage) == 1
    }
}
fn unavailable() -> ExecutionError {
    ExecutionError::Generic {
        reason: "outside this private Vulkan inference session".into(),
        backtrace: burn_backend::BackTrace::capture(),
    }
}
impl BackendTypes for Native {
    type Device = Card;
    type FloatTensorPrimitive = Tensor;
    type IntTensorPrimitive = Tensor;
    type BoolTensorPrimitive = Tensor;
    type QuantizedTensorPrimitive = Tensor;
    type GraphPrimitive = burn_backend::GraphUnsupported;
}
impl Backend for Native {
    fn name(_: &Card) -> String {
        "burn-fast MiniCPM5 / Vulkan".into()
    }
    fn seed(_: &Card, _: u64) {} // greedy only
    fn flush(d: &Card) -> Result<(), ExecutionError> {
        d.gpu().kick().map_err(|_| unavailable())
    }
    fn sync(d: &Card) -> Result<(), ExecutionError> {
        d.gpu().sync().map_err(|_| unavailable())
    }
    fn dtype_usage(_: &Card, d: DType) -> DTypeUsageSet {
        match d {
            DType::F32 | DType::I32 => DTypeUsage::Storage | DTypeUsage::Arithmetic,
            DType::U8 => DTypeUsage::Storage.into(),
            _ => DTypeUsageSet::empty(),
        }
    }
    fn device_count(id: u16) -> usize {
        usize::from(id == 580)
    }
}
// The infallible Burn op interface terminates on a Vulkan failure. It can
// never select an alternate backend. Custom operations propagate Result.
macro_rules! native_ops {
    () => {
        fn float_matmul(x: Tensor, w: Tensor) -> Tensor {
            assert_eq!(x.card(), w.card());
            assert_eq!(x.cols, w.rows);
            assert!(!w.storage.recycle && w.offset == 0);
            let y = x.card().temp(x.rows, w.cols).expect("projection allocation");
            let m = GpuTensor::new(GgmlType::F32, w.cols, w.rows, w.buf().clone());
            let g = x.card().gpu();
            if x.rows == 1 {
                g.gemvn(&m, x.ptr(), x.cols, y.ptr(), w.cols, 1)
            } else {
                g.gemm_dense(&m, x.rows, x.ptr(), x.cols, y.ptr(), w.cols, 0)
            }
            .expect("router matmul");
            y
        }
        fn float_add(x: Tensor, y: Tensor) -> Tensor {
            assert_eq!(x.card(), y.card());
            assert_eq!(x.shape(), y.shape());
            x.unique();
            x.card().gpu().add(x.ptr(), y.ptr(), x.rows * x.cols).expect("residual add");
            x
        }
        fn float_argmax(x: Tensor, dim: usize, dtype: IntDType) -> Tensor {
            assert_eq!(dim, 1);
            assert_eq!(dtype, IntDType::I32);
            let mut y = x.card().temp(x.rows, 1).expect("argmax allocation");
            x.card().gpu().argmax_rows(x.ptr(), x.cols, x.rows, y.ptr()).expect("argmax");
            y.dtype = DType::I32;
            y
        }
        fn float_reshape(mut x: Tensor, s: Shape) -> Tensor {
            let [rows, cols] = s.dims();
            assert_eq!(rows * cols, x.rows * x.cols);
            x.rows = rows;
            x.cols = cols;
            x
        }
    };
}
#[path = "contract.rs"]
mod contract;

#[test]
fn require_explicit_pin_and_round_trip_device_ids() {
    assert!(pin(1, "").is_err());
    assert!(pin(1, &"0".repeat(32)).is_err());
    assert!(pin(1, &"x".repeat(32)).is_err());
    assert_eq!(pin(1, &"a".repeat(32)).unwrap(), 1);
    assert!(pin(65536, &"a".repeat(32)).is_err());
    for index in [0, 1] {
        let id = DeviceId::new(580, index);
        let descriptor = Card::from_id(id);
        assert_eq!(descriptor.to_id(), id);
        assert!(descriptor.0.is_none());
    }
}
#[test]
#[should_panic]
fn reject_other_device_kind() {
    Card::from_id(DeviceId::new(0, 1));
}

#[test]
fn separate_process_budgets_account_for_desktop_and_pressure() {
    // Decimal GB for the example. Production takes byte counts from Vulkan.
    let reported = 7_400_000_000;
    let secondary = VramBudget::capture(Some(reported), Some(0)).unwrap();
    let main = VramBudget::capture(Some(reported), Some(600_000_000)).unwrap();
    assert_eq!(secondary.reserve, 740_000_000);
    assert_eq!(secondary.limit(), 6_660_000_000);
    assert_eq!(main.limit(), 6_060_000_000);
    // The main adapter loses budget without a change in its usage counter.
    let main_sample =
        Budget { reported: 3_000_000_000, used: 600_000_000 }.sample(main.used_at_open, main.reserve, 2_000_000_000);
    assert_eq!(main_sample.room, -340_000_000);
    assert_eq!(main_sample.remaining(), 0);
    assert!(main_sample.validate().is_err());
    assert_eq!(secondary.limit(), 6_660_000_000);
}
