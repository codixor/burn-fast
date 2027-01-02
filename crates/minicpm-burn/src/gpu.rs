//! Portable Burn WGPU templates. Vulkan HAL queries in this module are read-only.
use crate::policy::Heap;
use anyhow::{Context, Result, ensure};
use ash::vk;
use burn_std::{DType, Shape};
use burn_wgpu::{
    CubeTensor, KernelSource, RuntimeOptions, SourceKernel, SourceTemplate, WgpuBackend, WgpuDevice, wgpu,
};
use cubecl::{
    device::WgpuDeviceKind,
    prelude::{Client, CubeCount, CubeDim, KernelId},
    server::{Handle, KernelArguments},
};
use std::marker::PhantomData;

pub struct Device {
    pub(crate) client: Client,
    selector: cubecl::Device,
    adapter: wgpu::Adapter,
    heap: usize,
    pub name: String,
    pub uuid: [u8; 16],
    // CubeCL command streams are thread-local. Keep one session on its creating thread.
    thread: PhantomData<std::rc::Rc<()>>,
}
impl Device {
    /// Explicit WGPU discrete index and 32 hexadecimal digits. Refuse a mismatched UUID.
    pub fn open(index: usize, identity: &str) -> Result<Self> {
        Self::open_kind(index, identity, false)
    }
    pub(crate) fn open_kind(index: usize, identity: &str, integrated: bool) -> Result<Self> {
        let uuid = parse_uuid(identity)?;
        ensure!(index <= WgpuDeviceKind::MAX_INDEX, "invalid hardware GPU index");
        let kind = if integrated { WgpuDeviceKind::IntegratedGpu(index) } else { WgpuDeviceKind::DiscreteGpu(index) };
        let device = WgpuDevice::new(kind).on(WgpuBackend::Vulkan);
        let options = RuntimeOptions::with_tasks_max(Some(32)).map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let setup = burn_wgpu::try_init_setup::<burn_wgpu::graphics::Vulkan>(&device, options)
            .map_err(|e| anyhow::anyhow!("Vulkan setup failed: {e:?}"))?;
        let info = setup.adapter.get_info();
        let expected = if integrated { wgpu::DeviceType::IntegratedGpu } else { wgpu::DeviceType::DiscreteGpu };
        ensure!(info.backend == wgpu::Backend::Vulkan && info.device_type == expected, "hardware Vulkan GPU required");
        portable_limits(&setup.adapter, &setup.device.limits())?;
        let heap = physical(&setup.adapter, |instance, p| {
            let mut id = vk::PhysicalDeviceIDProperties::default();
            let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
            // SAFETY: WGPU owns the live instance and physical device throughout this query.
            unsafe {
                instance.get_physical_device_properties2(p, &mut props);
            }
            ensure!(id.device_uuid == uuid, "selected Vulkan adapter UUID mismatch");
            let props = unsafe { instance.get_physical_device_properties(p) };
            crate::vulkan::hardware(
                props.device_type,
                props.vendor_id,
                &props.device_name_as_c_str()?.to_string_lossy(),
            )?;
            // SAFETY: these read-only queries use that same borrowed physical device.
            let ext = unsafe { instance.enumerate_device_extension_properties(p) }?;
            ensure!(
                ext.iter().any(|e| e.extension_name_as_c_str().ok() == Some(ash::ext::memory_budget::NAME)),
                "VK_EXT_memory_budget required"
            );
            // SAFETY: same WGPU-owned instance and adapter. No resource is modified.
            let mem = unsafe { instance.get_physical_device_memory_properties(p) };
            primary_heap(mem.memory_heaps_as_slice(), mem.memory_types_as_slice())
        })?;
        let selector = cubecl::Device::Wgpu(device);
        let client = selector.client();
        ensure!(
            client.name() == "wgpu<wgsl>",
            "this crate needs Burn WGPU in WGSL mode. Disable unified SPIR-V features."
        );
        let gpu = Self { client, selector, adapter: setup.adapter, heap, name: info.name, uuid, thread: PhantomData };
        gpu.heap()?;
        Ok(gpu)
    }
    pub(crate) fn rx580(&self) -> bool {
        let info = self.adapter.get_info();
        crate::safety::is_rx580(info.vendor, &info.name)
    }
    pub(crate) fn integrated(&self) -> bool {
        self.adapter.get_info().device_type == wgpu::DeviceType::IntegratedGpu
    }
    pub(crate) fn heap(&self) -> Result<Heap> {
        physical(&self.adapter, |instance, p| {
            let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut m = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
            // SAFETY: the extension was checked at open, and the chain lives through this query.
            unsafe {
                instance.get_physical_device_memory_properties2(p, &mut m);
            }
            let size = m.memory_properties.memory_heaps[self.heap].size;
            Heap::read(budget.heap_budget[self.heap].min(size), budget.heap_usage[self.heap])
        })
    }
    pub(crate) fn barrier(&self) -> Result<()> {
        cubecl::future::block_on(self.client.sync()).map_err(|e| anyhow::anyhow!("Burn queue failed: {e:?}"))
    }
    pub(crate) fn trim(&self) -> Result<()> {
        self.barrier()?;
        self.client.memory_cleanup().map_err(|e| anyhow::anyhow!("Burn cleanup failed: {e:?}"))
    }
    pub(crate) fn tensor(&self, len: usize) -> CubeTensor {
        CubeTensor::new_contiguous(
            self.client.clone(),
            self.selector.clone(),
            Shape::from([1, len]),
            self.client.empty(len * 4),
            DType::F32,
        )
    }
    pub(crate) fn data(&self, bytes: &[u8]) -> Handle {
        self.client.create_from_slice(bytes)
    }
    pub(crate) fn read_ids(&self, handle: Handle, n: usize) -> Result<Vec<u32>> {
        let bytes = self.client.read_one(handle).map_err(|e| anyhow::anyhow!("Burn read failed: {e:?}"))?;
        ensure!(bytes.len() == 4 * n, "bad GPU read length");
        Ok(bytes.as_chunks::<4>().0.iter().copied().map(u32::from_le_bytes).collect())
    }
    pub(crate) fn dispatch(&self, k: Shader, groups: u32, buffers: &[&Handle]) {
        let args = buffers.iter().fold(KernelArguments::new(), |args, h| args.with_buffer((*h).clone().binding()));
        let threads = k.threads;
        self.client.launch(Box::new(SourceKernel::new(k, CubeDim::new_1d(threads))), CubeCount::new_1d(groups), args);
    }
}
fn portable_limits(a: &wgpu::Adapter, limits: &wgpu::Limits) -> Result<()> {
    ensure!(
        a.get_downlevel_capabilities().flags.contains(wgpu::DownlevelFlags::SHADER_F16_IN_F32),
        "K-block unpack2x16float unavailable"
    );
    ensure!(
        limits.max_storage_buffers_per_shader_stage >= 6
            && limits.max_storage_buffer_binding_size >= 32 << 20
            && limits.max_compute_invocations_per_workgroup >= 128
            && limits.max_compute_workgroup_size_x >= 128
            && limits.max_compute_workgroups_per_dimension >= 32768
            && limits.max_compute_workgroup_storage_size >= 8704,
        "insufficient portable compute limits"
    );
    Ok(())
}

// WGPU uses a per-type ordinal. Resolve the Vulkan UUID, never assume that
// the loader, WGPU and the OS agree about enumeration order.
pub(crate) fn ordinal(uuid: &str, integrated: bool) -> Result<usize> {
    let expected = parse_uuid(uuid)?;
    let kind = if integrated { wgpu::DeviceType::IntegratedGpu } else { wgpu::DeviceType::DiscreteGpu };
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = cubecl::future::block_on(instance.enumerate_adapters(wgpu::Backends::VULKAN));
    let mut found = None;
    for (ordinal, adapter) in adapters.iter().filter(|a| a.get_info().device_type == kind).enumerate() {
        let id = physical(adapter, |instance, p| {
            let mut id = vk::PhysicalDeviceIDProperties::default();
            let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
            // SAFETY: instance and physical device are borrowed from the same guarded adapter.
            unsafe {
                instance.get_physical_device_properties2(p, &mut props);
            }
            Ok(id.device_uuid)
        })?;
        if id == expected {
            portable_limits(adapter, &adapter.limits())?;
            ensure!(found.replace(ordinal).is_none(), "ambiguous portable device UUID");
        }
    }
    found.context("Vulkan hardware UUID unavailable in WGPU")
}

fn physical<T>(a: &wgpu::Adapter, query: impl FnOnce(&ash::Instance, vk::PhysicalDevice) -> Result<T>) -> Result<T> {
    // SAFETY: the guard is held through query. The callback only reads properties.
    let guard = unsafe { a.as_hal::<wgpu::hal::api::Vulkan>() }.context("Vulkan HAL unavailable")?;
    query(guard.shared_instance().raw_instance(), guard.raw_physical_device())
}
use crate::vulkan::primary_heap;
fn parse_uuid(s: &str) -> Result<[u8; 16]> {
    ensure!(s.len() == 32 && s.bytes().all(|b| b.is_ascii_hexdigit()), "expected 32 hexadecimal GPU UUID digits");
    let mut id = [0u8; 16];
    for (i, v) in id.iter_mut().enumerate() {
        *v = u8::from_str_radix(&s[2 * i..2 * i + 2], 16)?;
    }
    ensure!(id != [0; 16], "zero device UUID");
    Ok(id)
}
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub(crate) struct Shader {
    pub text: &'static str,
    pub threads: u32,
}
impl Shader {
    pub const fn new(text: &'static str, threads: u32) -> Self {
        Self { text, threads }
    }
}
impl KernelSource for Shader {
    fn source(&self) -> SourceTemplate {
        SourceTemplate::new(self.text)
    }
    fn lang(&self) -> &'static str {
        "wgsl"
    }
    fn id(&self) -> KernelId {
        KernelId::new::<Self>().info(*self)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn polaris_excludes_bar_and_refuses_ambiguous_heaps() {
        let main = vk::MemoryHeap::default().size(7936 << 20).flags(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let bar = vk::MemoryHeap::default().size(256 << 20).flags(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let ram = vk::MemoryHeap::default().size(64 << 30);
        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        let device = vk::MemoryType::default().heap_index(0).property_flags(local);
        let window =
            vk::MemoryType::default().heap_index(2).property_flags(local | vk::MemoryPropertyFlags::HOST_VISIBLE);
        assert_eq!(primary_heap(&[main, ram, bar], &[device, window]).unwrap(), 0);
        assert_eq!(primary_heap(&[bar, ram, main], &[window.heap_index(0), device.heap_index(2)]).unwrap(), 2);
        assert!(primary_heap(&[main, ram, bar], &[device, device.heap_index(2)]).is_err());
        assert!(primary_heap(&[main, ram, main], &[device, window]).is_err());
        assert!(primary_heap(&[main], &[]).is_err());
    }
    #[test]
    fn invalid_ids_fail_before_adapter_setup() {
        for s in ["", "0", "1234567890123456789012345678901x", "00000000000000000000000000000000"] {
            assert!(parse_uuid(s).is_err());
        }
        assert_eq!(parse_uuid("000000000000000000000000000000ab").unwrap()[15], 171);
    }
}
