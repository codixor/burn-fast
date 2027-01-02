//! Hardware-only Vulkan discovery and automatic MiniCPM5 sessions.
//! The 'vulkan' Cargo feature includes native and portable compute.
//! No model is opened by discovery. Only dual-chat or the dual APIs opt into two GPUs.
use crate::Checkpoint;
use anyhow::{Context, Result, ensure};
use ash::{Entry, vk};

pub(crate) struct Instance {
    pub api: ash::Instance,
    _entry: Entry,
}
impl Instance {
    pub(crate) fn open() -> Result<Self> {
        ensure!(usize::BITS >= 64 && cfg!(target_endian = "little"), "64-bit little-endian host required");
        // SAFETY: keep the loader alive through destruction of this instance.
        unsafe {
            let entry = Entry::load()?;
            let version = entry.try_enumerate_instance_version()?.unwrap_or(vk::API_VERSION_1_0);
            ensure!(version >= vk::API_VERSION_1_1, "Vulkan 1.1 or newer loader required");
            let app = vk::ApplicationInfo::default()
                .application_name(c"Burn MiniCPM")
                .api_version(version.min(vk::API_VERSION_1_3));
            let api = entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
            Ok(Self { api, _entry: entry })
        }
    }
}
impl Drop for Instance {
    fn drop(&mut self) {
        // SAFETY: every device owns its instance until after destroy_device.
        unsafe { self.api.destroy_instance(None) }
    }
}

/// Selected GPU compute path. The same checkpoint, tokenizer and greedy limit apply.
#[derive(Debug, Copy, Clone, Eq, PartialEq)]
pub enum Profile {
    Rx580,
    Native32,
    Native64,
    Portable,
}
#[derive(Debug, Clone)]
pub struct Adapter {
    /// Index in the active Vulkan loader, independent of OS display numbering.
    pub index: usize,
    pub name: String,
    pub uuid: String,
    pub integrated: bool,
    pub profile: Profile,
    pub vendor_id: u32,
    /// Independent of the shader profile, so a different subgroup cannot raise the cap.
    pub rx580: bool,
    /// Live Vulkan process budget for the selected local heap, before usage.
    pub process_budget_bytes: u64,
    pub free_bytes: u64,
    pub opening_reserve_bytes: u64,
    pub subgroup_size: Option<u32>,
    pub shader_fp64: bool,
    /// Native maximum per-buffer bytes, used for the indivisible expert banks.
    pub max_native_buffer: Option<u64>,
    pub dedicated_transfer: bool,
    /// Native-path constraint if portable compute was selected.
    pub portable_reason: Option<String>,
}
#[derive(Debug)]
pub struct Inventory {
    /// Highest priority first. Index values retain their original numbering.
    pub adapters: Vec<Adapter>,
    pub skipped: Vec<(usize, String)>,
}

pub(crate) fn hardware(kind: vk::PhysicalDeviceType, vendor: u32, name: &str) -> Result<()> {
    ensure!(
        matches!(kind, vk::PhysicalDeviceType::DISCRETE_GPU | vk::PhysicalDeviceType::INTEGRATED_GPU),
        "only physical discrete or integrated GPUs are allowed"
    );
    let name = name.to_ascii_lowercase();
    ensure!(
        vendor != 0x10005
            && !["llvmpipe", "lavapipe", "swiftshader", "software rasterizer", "basic render driver", "softpipe"]
                .iter()
                .any(|s| name.contains(s)),
        "software Vulkan adapters are forbidden"
    );
    Ok(())
}

// Never sum a mapped BAR and the main local heap. A single host-visible
// local heap is normal for UMA and some full-size Resizable BAR devices.
pub(crate) fn primary_heap(heaps: &[vk::MemoryHeap], types: &[vk::MemoryType]) -> Result<usize> {
    use vk::MemoryPropertyFlags as M;
    let mut main = None;
    let mut mapped = Vec::new();
    for (i, _) in heaps.iter().enumerate().filter(|(_, h)| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL)) {
        let mut local = types
            .iter()
            .filter(|t| {
                t.heap_index as usize == i
                    && t.property_flags.contains(M::DEVICE_LOCAL)
                    && !t.property_flags.intersects(M::LAZILY_ALLOCATED | M::PROTECTED)
            })
            .peekable();
        if local.peek().is_none() {
            continue;
        }
        if local.any(|t| !t.property_flags.contains(M::HOST_VISIBLE)) {
            ensure!(main.replace(i).is_none(), "ambiguous device-local heaps");
        } else {
            mapped.push(i);
        }
    }
    if let Some(i) = main {
        let window =
            mapped.iter().try_fold(0u64, |n, &k| n.checked_add(heaps[k].size)).context("heap size overflow")?;
        ensure!(heaps[i].size > 0 && window <= heaps[i].size / 4, "ambiguous local aperture");
        return Ok(i);
    }
    ensure!(mapped.len() == 1 && heaps[mapped[0]].size > 0, "no unambiguous budgeted local heap");
    Ok(mapped[0])
}

fn portable_limits(limits: &vk::PhysicalDeviceLimits) -> Result<()> {
    ensure!(
        limits.max_per_stage_descriptor_storage_buffers >= 6
            && limits.max_storage_buffer_range >= 32 << 20
            && limits.max_compute_work_group_invocations >= 128
            && limits.max_compute_work_group_size[0] >= 128
            && limits.max_compute_work_group_count[0] >= 32768
            && limits.max_compute_shared_memory_size >= 8704,
        "insufficient Vulkan compute or storage limits"
    );
    Ok(())
}

pub(crate) struct Probed {
    pub card: Adapter,
    #[cfg(feature = "polaris")]
    pub mem: vk::PhysicalDeviceMemoryProperties,
    #[cfg(feature = "polaris")]
    pub heap: usize,
    #[cfg(feature = "polaris")]
    pub luid: Option<[u8; 8]>,
    #[cfg(feature = "polaris")]
    pub mapped_room: Option<u64>,
}
pub(crate) fn probe(api: &ash::Instance, pd: vk::PhysicalDevice, index: usize) -> Result<Probed> {
    // SAFETY: only queried on a physical device belonging to this live instance.
    let p = unsafe { api.get_physical_device_properties(pd) };
    let name = p.device_name_as_c_str()?.to_string_lossy().into_owned();
    hardware(p.device_type, p.vendor_id, &name)?;
    ensure!(p.api_version >= vk::API_VERSION_1_1, "Vulkan 1.1 hardware required");
    let mut id = vk::PhysicalDeviceIDProperties::default();
    let mut props = vk::PhysicalDeviceProperties2::default().push_next(&mut id);
    let mut b = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut mem = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut b);
    // SAFETY: all chains are valid for this query and remain alive on this stack.
    unsafe {
        api.get_physical_device_properties2(pd, &mut props);
        ensure!(
            api.enumerate_device_extension_properties(pd)?
                .iter()
                .any(|x| x.extension_name_as_c_str().ok() == Some(ash::ext::memory_budget::NAME)),
            "VK_EXT_memory_budget unavailable, cannot enforce live reserve"
        );
        ensure!(
            api.get_physical_device_queue_family_properties(pd)
                .iter()
                .any(|q| q.queue_count > 0 && q.queue_flags.contains(vk::QueueFlags::COMPUTE)),
            "no compute queue"
        );
        api.get_physical_device_memory_properties2(pd, &mut mem);
    }
    let mem = mem.memory_properties;
    let heap = primary_heap(mem.memory_heaps_as_slice(), mem.memory_types_as_slice())?;
    let reported = b.heap_budget[heap].min(mem.memory_heaps[heap].size);
    let free = reported.saturating_sub(b.heap_usage[heap]);
    ensure!(free > reported.div_ceil(10), "no live available GPU memory beyond the process reserve");
    ensure!(id.device_uuid != [0; 16], "device lacks a usable UUID");
    let uuid = id.device_uuid.iter().map(|x| format!("{x:02x}")).collect();
    let mut card = Adapter {
        index,
        vendor_id: p.vendor_id,
        rx580: crate::safety::is_rx580(p.vendor_id, &name),
        name,
        uuid,
        integrated: p.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU,
        profile: Profile::Portable,
        process_budget_bytes: reported,
        free_bytes: free,
        opening_reserve_bytes: reported.div_ceil(10),
        subgroup_size: None,
        shader_fp64: false,
        max_native_buffer: None,
        dedicated_transfer: false,
        portable_reason: None,
    };
    #[cfg(feature = "polaris")]
    match crate::polaris::plan::Plan::inspect(api, pd, &p, &mem, heap) {
        Ok(plan) => {
            card.profile = if plan.polaris {
                Profile::Rx580
            } else if plan.wave == 64 {
                Profile::Native64
            } else {
                Profile::Native32
            };
            card.subgroup_size = Some(plan.wave);
            card.shader_fp64 = plan.fp64;
            card.max_native_buffer = Some(plan.max_alloc);
            card.dedicated_transfer = plan.families[0] != plan.families[1];
        }
        Err(e) => card.portable_reason = Some(e.to_string()),
    }
    #[cfg(not(feature = "polaris"))]
    {
        card.portable_reason = Some("portable-only build".into());
    }
    if card.profile == Profile::Portable {
        ensure!(
            cfg!(feature = "gpu"),
            "{}; build with --features vulkan for the portable path",
            card.portable_reason.as_deref().unwrap_or("native unavailable")
        );
        portable_limits(&p.limits)?;
    }
    Ok(Probed {
        card,
        #[cfg(feature = "polaris")]
        mem,
        #[cfg(feature = "polaris")]
        heap,
        #[cfg(feature = "polaris")]
        luid: (id.device_luid_valid != 0 && id.device_luid != [0; 8]).then_some(id.device_luid),
        #[cfg(feature = "polaris")]
        mapped_room: crate::polaris::memory::opening_room(&mem, &b),
    })
}

impl Inventory {
    fn order(&mut self) {
        // Windows can expose the same non-unique translation-layer UUID for
        // multiple adapters. In that case a secondary API cannot pin by UUID.
        let mut counts = std::collections::HashMap::new();
        for card in &self.adapters {
            *counts.entry(card.uuid.clone()).or_insert(0usize) += 1;
        }
        self.adapters.retain(|a| {
            if counts[&a.uuid] == 1 {
                return true;
            }
            self.skipped.push((a.index, "ambiguous duplicate device UUID".into()));
            false
        });
        self.adapters.sort_by_key(|a| {
            (
                a.profile == Profile::Portable,
                a.integrated,
                std::cmp::Reverse(a.free_bytes.saturating_sub(a.opening_reserve_bytes)),
                a.index,
            )
        });
    }
    pub(crate) fn select(&self, pin: Option<(usize, &str)>) -> Result<&Adapter> {
        if let Some((index, id)) = pin {
            return self
                .adapters
                .iter()
                .find(|a| a.index == index && a.uuid.eq_ignore_ascii_case(id))
                .context("requested Vulkan index and UUID do not identify an eligible GPU");
        }
        self.adapters.first().with_context(|| format!("no compatible Vulkan GPU: {:?}", self.skipped))
    }
}

/// Enumerate without loading a checkpoint or submitting GPU work. The final
/// Vulkan budget is sampled again at session initialization and throughout use.
pub fn adapters() -> Result<Inventory> {
    discover(|_| {})
}

pub(crate) fn discover(mut observe: impl FnMut(&Probed)) -> Result<Inventory> {
    let inst = Instance::open()?;
    let mut inventory = Inventory { adapters: vec![], skipped: vec![] };
    // SAFETY: the instance outlives enumeration and all physical-device queries.
    for (index, pd) in unsafe { inst.api.enumerate_physical_devices()? }.into_iter().enumerate() {
        match probe(&inst.api, pd, index) {
            Ok(probe) => {
                observe(&probe);
                inventory.adapters.push(probe.card);
            }
            Err(e) => inventory.skipped.push((index, e.to_string())),
        }
    }
    inventory.order();
    Ok(inventory)
}

#[cfg(feature = "polaris")]
pub use crate::polaris::split::{DualPlan, PlannedStage};

/// Preview an automatically selected pair without creating logical Vulkan
/// devices, submitting compute, or reading model tensors. The plan is a
/// snapshot only. Opening a session checks the live budgets again.
#[cfg(feature = "polaris")]
pub fn dual_plan(ckpt: Checkpoint, cap: usize) -> Result<DualPlan> {
    let ckpt = ckpt.protect()?;
    Ok(crate::polaris::split::automatic(&ckpt, cap)?.1)
}

enum Runtime {
    #[cfg(feature = "polaris")]
    Native(Box<crate::polaris::Session>),
    #[cfg(feature = "gpu")]
    Portable { model: Box<crate::Model>, history: Vec<(String, String)> },
}

/// One conversation on a pinned GPU or explicit pair. No migration after opening.
pub struct Session {
    adapter: Adapter,
    runtime: Runtime,
}
impl Session {
    /// Use the best eligible GPU. The cap in bytes limits optional expert replicas.
    pub fn auto(checkpoint: Checkpoint, cap: usize) -> Result<Self> {
        Self::open(checkpoint, None, cap)
    }
    /// Pin to an exact loader index and UUID. Never substitute another card.
    pub fn pinned(checkpoint: Checkpoint, index: usize, uuid: &str, cap: usize) -> Result<Self> {
        Self::open(checkpoint, Some((index, uuid)), cap)
    }
    /// Explicit opt-in. Select two compatible native devices or return an
    /// error. Never substitute a single GPU, CPU or a second pair on failure.
    #[cfg(feature = "polaris")]
    pub fn dual_auto(ckpt: Checkpoint, cap: usize) -> Result<Self> {
        let ckpt = ckpt.protect()?;
        let (inventory, plan) = crate::polaris::split::automatic(&ckpt, cap)?;
        let a = &plan.secondary.adapter;
        let b = &plan.main.adapter;
        eprintln!("Burn dual auto selected secondary={} ({}) main={} ({})", a.index, a.name, b.index, b.name);
        Self::open_pair(ckpt, (a.index, &a.uuid), (b.index, &b.uuid), cap, &inventory)
    }

    /// Use two pinned native Vulkan devices. The first adapter runs the
    /// leading stage and is the adapter returned by adapter().
    #[cfg(feature = "polaris")]
    pub fn dual(ckpt: Checkpoint, secondary: (usize, &str), main: (usize, &str), cap: usize) -> Result<Self> {
        crate::polaris::Session::validate_pair(secondary, main)?;
        let ckpt = ckpt.protect()?;
        Self::open_pair(ckpt, secondary, main, cap, &adapters()?)
    }
    #[cfg(feature = "polaris")]
    fn open_pair(
        ckpt: Checkpoint,
        secondary: (usize, &str),
        main: (usize, &str),
        cap: usize,
        inventory: &Inventory,
    ) -> Result<Self> {
        let adapter = inventory.select(Some(secondary))?.clone();
        let session = crate::polaris::Session::dual_with_inventory(ckpt, secondary, main, cap, inventory)?;
        Ok(Self { adapter, runtime: Runtime::Native(Box::new(session)) })
    }
    fn open(ckpt: Checkpoint, pin: Option<(usize, &str)>, cap: usize) -> Result<Self> {
        let ckpt = ckpt.protect()?;
        let mut inventory = adapters()?;
        let host = ckpt.info.expert_bytes + ckpt.pack.weights["token_embd.weight"].bytes as u64;
        // Reserve room for fixed tensors, KV, metadata, prefill and scratch.
        // The actual allocators enforce each admission against fresh telemetry.
        let kv_bytes = (crate::format::LAYERS * 2 * 2048 * crate::format::KV * 4) as u64;
        let mandatory = ckpt.info.weight_bytes - host + kv_bytes + (32 + 608) * (1 << 20);
        inventory.filter_memory(mandatory, host);
        // Q4_K_M can mix Q4_K and Q6_K banks. An individual complete
        // mapped layer must fit the driver's maximum allocation size.
        let largest = (1..crate::format::LAYERS)
            .map(|i| {
                ["gate", "up", "down"]
                    .iter()
                    .map(|proj| ckpt.pack.weights[&format!("blk.{i}.ffn_{proj}_exps.weight")].bytes as u64)
                    .sum::<u64>()
            })
            .chain(ckpt.pack.weights.values().map(|w| w.bytes as u64))
            .max()
            .unwrap_or_default();
        inventory.check_banks(largest);
        #[cfg(feature = "gpu")]
        let (adapter, ordinal) = loop {
            let a = inventory.select(pin)?.clone();
            if a.profile != Profile::Portable {
                break (a, None);
            }
            match crate::gpu::ordinal(&a.uuid, a.integrated) {
                Ok(index) => break (a, Some(index)),
                Err(e) if pin.is_none() => {
                    inventory.skipped.push((a.index, e.to_string()));
                    inventory.adapters.remove(0);
                }
                Err(e) => return Err(e),
            }
        };
        #[cfg(not(feature = "gpu"))]
        let adapter = inventory.select(pin)?.clone();
        eprintln!("Burn Vulkan selected {} index={} profile={:?}", adapter.name, adapter.index, adapter.profile);
        let runtime = match adapter.profile {
            #[cfg(feature = "gpu")]
            Profile::Portable => {
                let index = ordinal.context("missing portable GPU ordinal")?;
                let gpu = crate::Device::open_kind(index, &adapter.uuid, adapter.integrated)?;
                let model = crate::Model::load(gpu, ckpt, crate::Options { cache_limit_bytes: cap as u64 })?;
                Runtime::Portable { model: Box::new(model), history: Vec::new() }
            }
            #[cfg(feature = "polaris")]
            Profile::Rx580 | Profile::Native32 | Profile::Native64 => {
                Runtime::Native(Box::new(crate::polaris::Session::open(ckpt, adapter.index, &adapter.uuid, cap)?))
            }
            #[cfg(not(all(feature = "gpu", feature = "polaris")))]
            _ => anyhow::bail!("selected profile is unavailable in this build"),
        };
        Ok(Self { adapter, runtime })
    }

    pub fn adapter(&self) -> &Adapter {
        &self.adapter
    }
    pub fn reply(&mut self, question: &str) -> Result<String> {
        self.reply_limited(question, 128)
    }
    /// Cap generation before starting GPU work. The normal chat limit is 128.
    pub fn reply_limited(&mut self, question: &str, max_new: usize) -> Result<String> {
        ensure!((1..=128).contains(&max_new), "output limit must be 1..=128");
        match &mut self.runtime {
            #[cfg(feature = "polaris")]
            Runtime::Native(s) => s.reply_limited(question, max_new),
            #[cfg(feature = "gpu")]
            Runtime::Portable { model, history } => {
                let ids = model.tokenizer().prompt(history, question)?;
                let tokens = model.generate(&ids, max_new)?;
                let answer = model.tokenizer().decode(&tokens)?;
                history.push((question.to_owned(), answer.clone()));
                Ok(answer)
            }
        }
    }
    pub fn clear(&mut self) {
        match &mut self.runtime {
            #[cfg(feature = "polaris")]
            Runtime::Native(s) => s.clear(),
            #[cfg(feature = "gpu")]
            Runtime::Portable { model, history } => {
                model.clear();
                history.clear();
            }
        }
    }
    pub fn snapshot(&self) -> String {
        match &self.runtime {
            #[cfg(feature = "polaris")]
            Runtime::Native(s) => s.snapshot(),
            #[cfg(feature = "gpu")]
            Runtime::Portable { model, .. } => format!("{:?}", model.stats()),
        }
    }
    pub fn finish(self) -> Result<()> {
        match self.runtime {
            #[cfg(feature = "polaris")]
            Runtime::Native(s) => s.finish(),
            #[cfg(feature = "gpu")]
            Runtime::Portable { model, .. } => model.finish(),
        }
    }
}

impl Inventory {
    fn check_banks(&mut self, largest: u64) {
        self.adapters.retain_mut(|card| {
            if card.max_native_buffer.is_some_and(|limit| limit < largest) {
                if !cfg!(feature = "gpu") {
                    self.skipped.push((card.index, "native bank exceeds allocation limit".into()));
                    return false;
                }
                card.profile = Profile::Portable;
                card.portable_reason = Some("native bank exceeds allocation limit".into());
                card.subgroup_size = None;
                card.shader_fp64 = false;
                card.dedicated_transfer = false;
            }
            true
        });
        self.order();
    }
    fn filter_memory(&mut self, mandatory: u64, host: u64) {
        self.adapters.retain(|a| {
            let need = mandatory.saturating_add(if a.integrated { host } else { 0 });
            let ok = a.free_bytes.saturating_sub(a.opening_reserve_bytes) >= need;
            if !ok {
                self.skipped.push((a.index, "insufficient budget for fixed storage and reserve".into()));
            }
            ok
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn card(index: usize, profile: Profile, free: u64) -> Adapter {
        Adapter {
            index,
            uuid: format!("{:032x}", index + 1),
            name: "test".into(),
            vendor_id: 0x1002,
            rx580: profile == Profile::Rx580,
            integrated: false,
            profile,
            process_budget_bytes: free,
            free_bytes: free,
            opening_reserve_bytes: free.div_ceil(10),
            subgroup_size: None,
            shader_fp64: false,
            max_native_buffer: None,
            dedicated_transfer: false,
            portable_reason: None,
        }
    }
    fn inventory(cards: Vec<Adapter>) -> Inventory {
        let mut result = Inventory { adapters: cards, skipped: vec![] };
        result.order();
        result
    }

    #[test]
    fn hardware_policy_is_vendor_independent_and_rejects_software() {
        use vk::PhysicalDeviceType as D;
        for vendor in [0x1002, 0x10de, 0x8086, 0x13b5, 0x5143, 0x1234] {
            for kind in [D::DISCRETE_GPU, D::INTEGRATED_GPU] {
                hardware(kind, vendor, "GPU").unwrap();
            }
        }
        for kind in [D::CPU, D::OTHER, D::VIRTUAL_GPU] {
            assert!(hardware(kind, 0, "GPU").is_err());
        }
        for name in ["llvmpipe (LLVM)", "Google SwiftShader", "Microsoft Basic Render Driver", "lavapipe"] {
            assert!(hardware(D::DISCRETE_GPU, 0, name).is_err());
        }
        assert!(hardware(D::INTEGRATED_GPU, 0x10005, "Mesa").is_err());
    }

    #[test]
    fn auto_prefers_native_then_free_memory_and_pin_is_strict() {
        let cards = inventory(vec![
            card(3, Profile::Rx580, 1300),
            card(2, Profile::Portable, 32000),
            card(1, Profile::Native32, 1300),
            card(0, Profile::Native64, 900),
        ]);
        assert_eq!(cards.select(None).unwrap().index, 1);
        assert_eq!(cards.select(Some((2, &card(2, Profile::Portable, 0).uuid))).unwrap().index, 2);
        assert!(cards.select(Some((1, &card(0, Profile::Native32, 0).uuid))).is_err());
        assert!(inventory(vec![]).select(None).is_err());
    }

    #[test]
    fn bank_limit_is_checked_before_model_upload() {
        let mut a = card(0, Profile::Native32, 5 << 30);
        a.max_native_buffer = Some(320 << 20);
        let mut inv = inventory(vec![a]);
        inv.check_banks(320 << 20);
        assert_eq!(inv.adapters[0].profile, Profile::Native32);
        inv.check_banks((320 << 20) + 1);
        if cfg!(feature = "gpu") {
            assert_eq!(inv.adapters[0].profile, Profile::Portable);
        } else {
            assert!(inv.adapters.is_empty());
        }
    }

    #[test]
    fn duplicated_bridge_uuids_are_never_autoselected() {
        let a = card(1, Profile::Portable, 9000);
        let mut b = a.clone();
        b.index = 3;
        let i = inventory(vec![a.clone(), b, card(2, Profile::Portable, 2000)]);
        assert_eq!(i.skipped.len(), 2);
        assert_eq!(i.select(None).unwrap().index, 2);
        assert!(i.select(Some((1, &a.uuid))).is_err());
    }

    #[test]
    fn preflight_accounts_for_shared_banks_and_rounds_the_floor_up() {
        let mut uma = card(0, Profile::Portable, 1001);
        uma.integrated = true;
        let mut i = inventory(vec![uma, card(1, Profile::Native32, 999), card(2, Profile::Portable, 1001)]);
        i.filter_memory(900, 1);
        assert_eq!(i.skipped.len(), 2);
        assert_eq!(i.select(None).unwrap().index, 2);
        assert_eq!(i.adapters[0].opening_reserve_bytes, 101);
    }

    #[test]
    fn unified_memory_and_full_bar_can_use_a_single_host_visible_heap() {
        use vk::MemoryPropertyFlags as M;
        let heap = vk::MemoryHeap::default().size(16 << 30).flags(vk::MemoryHeapFlags::DEVICE_LOCAL);
        let ty = vk::MemoryType::default()
            .heap_index(0)
            .property_flags(M::DEVICE_LOCAL | M::HOST_VISIBLE | M::HOST_COHERENT);
        assert_eq!(primary_heap(&[heap], &[ty]).unwrap(), 0);
        assert!(primary_heap(&[heap, heap], &[ty, ty.heap_index(1)]).is_err());
        assert!(primary_heap(&[heap], &[ty.property_flags(M::DEVICE_LOCAL | M::PROTECTED)]).is_err());
    }
}
