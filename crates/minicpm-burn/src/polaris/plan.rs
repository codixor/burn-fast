//! Read-only native capability negotiation. No vendor allowlist.
use anyhow::{Context, Result, ensure};
use ash::{Instance, vk};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Plan {
    pub families: [u32; 2],
    pub wave: u32,
    pub force_wave: bool,
    pub fp64: bool,
    pub amd: bool,
    pub polaris: bool,
    pub max_alloc: u64,
}

fn subgroup(default: u32, min: u32, max: u32, selectable: bool, max_groups: u32) -> Result<(u32, bool)> {
    // SPIR-V 1.6 permits varying subgroup sizes. Only rely on a fixed width
    // when the implementation guarantees it, otherwise pin every pipeline.
    if min == max && matches!(default, 32 | 64) && min == default {
        return Ok((default, false));
    }
    ensure!(selectable, "varying subgroup size cannot be pinned");
    for size in [32, 64] {
        if (min..=max).contains(&size) && max_groups >= 256 / size {
            return Ok((size, true));
        }
    }
    anyhow::bail!("no usable 32 or 64 lane compute subgroup")
}

fn queues(q: &[vk::QueueFamilyProperties]) -> Result<[u32; 2]> {
    use vk::QueueFlags as Q;
    let compute = q
        .iter()
        .enumerate()
        .filter(|(_, f)| f.queue_count > 0 && f.queue_flags.contains(Q::COMPUTE))
        .min_by_key(|(_, f)| f.queue_flags.contains(Q::GRAPHICS))
        .map(|(i, _)| i as u32)
        .context("no compute queue")?;
    let dma = q
        .iter()
        .position(|f| {
            f.queue_count > 0
                && f.queue_flags.contains(Q::TRANSFER)
                && !f.queue_flags.intersects(Q::COMPUTE | Q::GRAPHICS)
        })
        .map_or(compute, |i| i as u32);
    Ok([compute, dma])
}

impl Plan {
    pub fn spec(self) -> [u32; 5] {
        // AMD precise reciprocal, wave64 split, FP16 KV, ordered reductions.
        [u32::from(self.amd && self.fp64), u32::from(self.wave == 64), 0, 0, 0]
    }

    pub fn theta(self, value: f64) -> u64 {
        if self.fp64 {
            return value.to_bits();
        }
        // NO_FP64 shaders read a vec2 at the same 8-byte-aligned location.
        let high = value as f32;
        let low = (value - f64::from(high)) as f32;
        u64::from(high.to_bits()) | (u64::from(low.to_bits()) << 32)
    }

    pub(crate) fn inspect(
        api: &Instance,
        pd: vk::PhysicalDevice,
        p: &vk::PhysicalDeviceProperties,
        mem: &vk::PhysicalDeviceMemoryProperties,
        heap: usize,
    ) -> Result<Self> {
        ensure!(p.api_version >= vk::API_VERSION_1_3, "native kernels need Vulkan 1.3");
        ensure!(p.device_type == vk::PhysicalDeviceType::DISCRETE_GPU, "native banks need separate RAM");
        let limits = p.limits;
        ensure!(
            limits.max_push_constants_size >= 128
                && limits.max_compute_shared_memory_size >= 32768
                && limits.max_compute_work_group_invocations >= 256
                && limits.max_compute_work_group_size[0] >= 256,
            "native compute limits"
        );
        let types = mem.memory_types_as_slice();
        use vk::MemoryPropertyFlags as M;
        ensure!(
            types.iter().any(|t| t.heap_index as usize == heap
                && t.property_flags.contains(M::DEVICE_LOCAL)
                && !t.property_flags.intersects(M::LAZILY_ALLOCATED | M::PROTECTED)),
            "missing usable local heap"
        );
        ensure!(
            types.iter().any(|t| !mem.memory_heaps[t.heap_index as usize]
                .flags
                .contains(vk::MemoryHeapFlags::DEVICE_LOCAL)
                && !t.property_flags.intersects(M::DEVICE_LOCAL | M::PROTECTED | M::LAZILY_ALLOCATED)
                && t.property_flags.contains(M::HOST_VISIBLE | M::HOST_COHERENT)),
            "no coherent non-local host heap"
        );

        let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
        let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
        let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut p11).push_next(&mut p13);
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut features =
            vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        // SAFETY: the caller owns this physical device's instance. Query chains
        // are stack-local, version-gated and live until the queries return.
        let q = unsafe {
            api.get_physical_device_properties2(pd, &mut props);
            api.get_physical_device_features2(pd, &mut features);
            api.get_physical_device_queue_family_properties(pd)
        };
        let base = features.features;
        ensure!(
            base.shader_int16 != 0
                && base.shader_int64 != 0
                && f11.storage_buffer16_bit_access != 0
                && f12.shader_int8 != 0
                && f12.storage_buffer8_bit_access != 0
                && f12.buffer_device_address != 0
                && f12.vulkan_memory_model != 0
                && f12.vulkan_memory_model_device_scope != 0
                && f13.shader_integer_dot_product != 0
                && f13.maintenance4 != 0,
            "missing native shader features"
        );
        use vk::SubgroupFeatureFlags as S;
        ensure!(
            p11.subgroup_supported_stages.contains(vk::ShaderStageFlags::COMPUTE)
                && p11.subgroup_supported_operations.contains(S::BASIC | S::ARITHMETIC | S::SHUFFLE),
            "missing subgroup operations"
        );
        let (wave, force_wave) = subgroup(
            p11.subgroup_size,
            p13.min_subgroup_size,
            p13.max_subgroup_size,
            f13.subgroup_size_control != 0 && p13.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE),
            p13.max_compute_workgroup_subgroups,
        )?;
        let max_alloc = p11.max_memory_allocation_size.min(p13.max_buffer_size);
        // A complete routed bank must be directly addressable. The loader
        // subsequently checks every actual request and its padded size.
        ensure!(max_alloc >= 3 * 160 * 512 * 2048 / 256 * 144, "native bank exceeds allocation limit");
        let amd = p.vendor_id == 0x1002;
        let fp64 = base.shader_float64 != 0;
        let polaris = amd && wave == 64 && fp64 && p.device_name_as_c_str()?.to_string_lossy().contains("RX 580");
        Ok(Self { families: queues(&q)?, wave, force_wave, fp64, amd, polaris, max_alloc })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn fixed_and_selectable_waves() {
        assert_eq!(subgroup(64, 64, 64, false, 4).unwrap(), (64, false));
        assert_eq!(subgroup(32, 32, 32, false, 8).unwrap(), (32, false));
        assert_eq!(subgroup(16, 8, 32, true, 8).unwrap(), (32, true));
        assert_eq!(subgroup(64, 32, 64, true, 4).unwrap(), (64, true));
        assert!(subgroup(32, 8, 64, false, 8).is_err());
        assert!(subgroup(16, 8, 16, true, 16).is_err());
    }
    #[test]
    fn transfer_queue_is_optional() {
        use vk::QueueFlags as Q;
        let queue = |flags| vk::QueueFamilyProperties::default().queue_count(1).queue_flags(flags);
        let both = queue(Q::COMPUTE | Q::GRAPHICS);
        let dma = queue(Q::TRANSFER);
        assert_eq!(queues(&[both]).unwrap(), [0, 0]);
        assert_eq!(queues(&[both, dma, queue(Q::COMPUTE)]).unwrap(), [2, 1]);
        assert!(queues(&[dma]).is_err());
    }
    #[test]
    fn preserves_polaris_constants_and_supports_non_fp64_devices() {
        let mut p = Plan {
            families: [0, 1],
            wave: 64,
            force_wave: false,
            fp64: true,
            amd: true,
            polaris: true,
            max_alloc: 1 << 30,
        };
        let value = 5000000_f64.powf(-2.0 / 128.0);
        assert_eq!(p.spec(), [1, 1, 0, 0, 0]);
        assert_eq!(p.theta(value), value.to_bits());
        p.fp64 = false;
        p.wave = 32;
        p.amd = false;
        assert_eq!(p.spec(), [0; 5]);
        let bits = p.theta(value);
        let pair = f64::from(f32::from_bits(bits as u32)) + f64::from(f32::from_bits((bits >> 32) as u32));
        assert!((pair - value).abs() < 1e-14);
    }
}
