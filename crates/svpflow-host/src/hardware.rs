use core::cmp::Reverse;
use core::ffi::c_void;

use svpflow_core::params::GpuSelection;

use crate::opencl::{
    CL_DEVICE_AVAILABLE, CL_DEVICE_COMPILER_AVAILABLE, CL_DEVICE_EXTENSIONS,
    CL_DEVICE_GLOBAL_MEM_SIZE, CL_DEVICE_HOST_UNIFIED_MEMORY, CL_DEVICE_IMAGE_SUPPORT,
    CL_DEVICE_INTEGRATED_MEMORY_NV, CL_DEVICE_LOCAL_MEM_SIZE, CL_DEVICE_LUID_KHR,
    CL_DEVICE_LUID_VALID_KHR, CL_DEVICE_MAX_COMPUTE_UNITS, CL_DEVICE_MAX_MEM_ALLOC_SIZE,
    CL_DEVICE_MAX_WORK_GROUP_SIZE, CL_DEVICE_NAME, CL_DEVICE_NODE_MASK_KHR,
    CL_DEVICE_PCI_BUS_ID_NV, CL_DEVICE_PCI_BUS_INFO_KHR, CL_DEVICE_PCI_DOMAIN_ID_NV,
    CL_DEVICE_PCI_SLOT_ID_NV, CL_DEVICE_TOPOLOGY_AMD, CL_DEVICE_TYPE_GPU, CL_DEVICE_UUID_KHR,
    CL_DEVICE_VENDOR_ID, CL_DRIVER_VERSION, CL_SUCCESS, ClUint, Handle, OpenCl,
};

use std::sync::{Mutex, Once, PoisonError};

pub struct DevicePlan<T> {
    pub cards: Box<[T]>,
    stripe: usize,
}

impl<T> DevicePlan<T> {
    pub fn new(cards: Vec<T>, stripe: usize) -> Option<Self> {
        if cards.is_empty() {
            return None;
        }
        Some(Self {
            cards: cards.into_boxed_slice(),
            stripe: stripe.max(1),
        })
    }

    pub const fn len(&self) -> usize {
        self.cards.len()
    }

    pub const fn is_empty(&self) -> bool {
        self.cards.is_empty()
    }

    pub const fn stripe(&self) -> usize {
        self.stripe
    }

    pub const fn owner_index(&self, pair: usize) -> usize {
        if self.cards.len() == 1 {
            return 0;
        }
        (pair / self.stripe) % self.cards.len()
    }

    pub fn owner(&self, pair: usize) -> &T {
        &self.cards[self.owner_index(pair)]
    }

    pub const fn local_pair(&self, pair: usize) -> usize {
        if self.cards.len() == 1 {
            return pair;
        }
        let stripe = pair / self.stripe;
        (stripe / self.cards.len()) * self.stripe + pair % self.stripe
    }

    pub fn route(&self, pair: usize) -> (usize, &T, usize) {
        let index = self.owner_index(pair);
        (index, &self.cards[index], self.local_pair(pair))
    }
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub raw_index: usize,
    device: usize,
    pub vendor_id: u32,
    pub vendor: GpuVendor,
    pub name: String,
    pub driver: String,
    pub compute_units: Option<u32>,
    pub global_mem: u64,
    pub unified_memory: Option<bool>,
    pub available: bool,
    pub compiler_available: bool,
    pub image_support: bool,
    pub uuid: Option<[u8; 16]>,
    luid: Option<([u8; 8], u32)>,
    pub pci: Option<[u32; 4]>,
}

impl DeviceInfo {
    pub const fn handle(&self) -> Handle {
        self.device as Handle
    }

    pub const fn usable(&self, require_image: bool) -> bool {
        self.available && self.compiler_available && (!require_image || self.image_support)
    }

    pub fn same_physical(&self, other: &Self) -> bool {
        if self.device == other.device {
            return true;
        }
        if let (Some(a), Some(b)) = (self.uuid, other.uuid) {
            return a == b;
        }
        if let (Some(a), Some(b)) = (self.luid, other.luid) {
            return a == b;
        }
        if let (Some(a), Some(b)) = (self.pci, other.pci) {
            return a == b && self.vendor_id == other.vendor_id;
        }
        false
    }

    const fn cu_class(&self) -> u8 {
        match self.compute_units {
            Some(cu) if cu > 2 => 2,
            None => 1,
            Some(_) => 0,
        }
    }

    const fn memory_class(&self) -> u8 {
        match self.unified_memory {
            Some(false) => 2,
            None => 1,
            Some(true) => 0,
        }
    }

    pub fn rank_key(&self) -> (Reverse<bool>, Reverse<u8>, Reverse<u8>, Reverse<u32>, usize) {
        (
            Reverse(self.image_support),
            Reverse(self.cu_class()),
            Reverse(self.memory_class()),
            Reverse(self.compute_units.unwrap_or(0)),
            self.raw_index,
        )
    }
}

pub fn deduplicated_ranked(devices: &[DeviceInfo]) -> Vec<&DeviceInfo> {
    let mut ranked: Vec<&DeviceInfo> = devices.iter().collect();
    ranked.sort_by_key(|d| (!d.usable(true), !d.usable(false), d.rank_key()));
    let mut unique: Vec<&DeviceInfo> = Vec::with_capacity(ranked.len());
    for dev in ranked {
        if !unique.iter().any(|kept| kept.same_physical(dev)) {
            unique.push(dev);
        }
    }
    unique
}

fn warn_fallback_once(index: usize) {
    static WARNED: Mutex<Vec<usize>> = Mutex::new(Vec::new());
    let mut warned = WARNED.lock().unwrap_or_else(PoisonError::into_inner);
    if !warned.contains(&index) {
        warned.push(index);
        eprintln!(
            "open-svpflow: requested gpuid {index} is unavailable, falling back to ranked GPU"
        );
    }
}

fn warn_mixed_multi_gpu(selected: &[&DeviceInfo]) {
    if selected.len() <= 1 {
        return;
    }
    let first = selected[0];
    let mixed_vendor = selected.iter().any(|d| d.vendor != first.vendor);
    let mixed_model = selected.iter().any(|d| {
        d.vendor != first.vendor
            || d.name != first.name
            || d.compute_units != first.compute_units
            || d.unified_memory != first.unified_memory
    });
    if mixed_vendor {
        static VENDOR_WARN: Once = Once::new();
        VENDOR_WARN.call_once(|| {
            eprintln!(
                "open-svpflow: explicit multi-GPU mixes vendors; output rounding and speed may vary"
            );
        });
    } else if mixed_model {
        static MODEL_WARN: Once = Once::new();
        MODEL_WARN.call_once(|| {
            eprintln!(
                "open-svpflow: explicit multi-GPU mixes different GPUs; throughput may be unbalanced"
            );
        });
    }
}

fn validate_explicit<'a>(
    devices: &'a [DeviceInfo],
    require_image: bool,
    indices: &[usize],
) -> Result<Vec<&'a DeviceInfo>, String> {
    let mut chosen: Vec<&DeviceInfo> = Vec::with_capacity(indices.len());
    for &idx in indices {
        let dev = devices.get(idx).ok_or_else(|| {
            format!(
                "gpuid {idx} is out of range ({} OpenCL GPU(s) found)",
                devices.len()
            )
        })?;
        if !dev.available || !dev.compiler_available {
            return Err(format!("gpuid {idx} ({}) is unavailable", dev.name));
        }
        if require_image && !dev.image_support {
            return Err(format!(
                "gpuid {idx} ({}) does not support OpenCL images",
                dev.name
            ));
        }
        if chosen.iter().any(|prev| prev.same_physical(dev)) {
            return Err(format!(
                "gpuid {idx} ({}) duplicates an already selected physical GPU",
                dev.name
            ));
        }
        chosen.push(dev);
    }
    Ok(chosen)
}

fn matching_physical<'a>(
    devices: &'a [DeviceInfo],
    require_image: bool,
    handles: &[usize],
) -> Vec<&'a DeviceInfo> {
    let targets: Vec<&DeviceInfo> = handles
        .iter()
        .filter_map(|&h| devices.iter().find(|d| d.handle() as usize == h))
        .collect();
    let mut matched: Vec<&DeviceInfo> = devices
        .iter()
        .filter(|d| {
            d.usable(require_image)
                && (handles.contains(&(d.handle() as usize))
                    || targets.iter().any(|t| d.same_physical(t)))
        })
        .collect();
    matched.sort_by_key(|d| (!handles.contains(&(d.handle() as usize)), d.rank_key()));
    matched
}

pub fn open_single<T>(
    devices: &[DeviceInfo],
    require_image: bool,
    selection: &GpuSelection,
    coupled: Option<&crate::context::CoupledPlan>,
    mut open: impl FnMut(&DeviceInfo) -> Option<T>,
) -> Result<Option<T>, String> {
    match selection {
        GpuSelection::Auto | GpuSelection::Prefer(_) => {
            Ok(
                open_plan_tracked(devices, require_image, selection, 1, coupled, open)?
                    .0
                    .and_then(|plan| plan.cards.into_vec().into_iter().next()),
            )
        }
        GpuSelection::Explicit(indices) => {
            if indices.len() > 1 {
                return Err("explicit multi-GPU list is not supported for this filter".into());
            }
            let chosen = validate_explicit(devices, require_image, indices)?;
            let first = chosen[0];
            let opened = open(first).ok_or_else(|| {
                format!(
                    "failed to initialize gpuid {} ({})",
                    first.raw_index, first.name
                )
            })?;
            Ok(Some(opened))
        }
    }
}

pub fn open_plan<T>(
    devices: &[DeviceInfo],
    require_image: bool,
    selection: &GpuSelection,
    stripe: usize,
    coupled: Option<&crate::context::CoupledPlan>,
    open: impl FnMut(&DeviceInfo) -> Option<T>,
) -> Result<Option<DevicePlan<T>>, String> {
    Ok(open_plan_tracked(devices, require_image, selection, stripe, coupled, open)?.0)
}

pub fn open_plan_tracked<T>(
    devices: &[DeviceInfo],
    require_image: bool,
    selection: &GpuSelection,
    stripe: usize,
    coupled: Option<&crate::context::CoupledPlan>,
    mut open: impl FnMut(&DeviceInfo) -> Option<T>,
) -> Result<(Option<DevicePlan<T>>, Vec<Handle>), String> {
    let mut failed = Vec::new();
    match selection {
        GpuSelection::Auto => {
            let candidates = if let Some(coupled) = coupled.filter(|c| !c.active.is_empty()) {
                matching_physical(devices, require_image, &coupled.active)
            } else {
                let mut candidates: Vec<&DeviceInfo> =
                    devices.iter().filter(|d| d.usable(require_image)).collect();
                candidates.sort_by_key(|d| d.rank_key());
                candidates
            };
            for dev in candidates {
                if let Some(opened) = open(dev) {
                    return Ok((DevicePlan::new(vec![opened], stripe), failed));
                }
                failed.push(dev.handle());
            }
            Ok((None, failed))
        }
        GpuSelection::Prefer(preferred) => {
            let pref_dev = devices.get(*preferred).filter(|d| {
                d.usable(require_image)
                    && !coupled.is_some_and(|c| c.failed.contains(&(d.handle() as usize)))
            });
            if let Some(dev) = pref_dev {
                if let Some(opened) = open(dev) {
                    return Ok((DevicePlan::new(vec![opened], stripe), failed));
                }
                failed.push(dev.handle());
            }
            warn_fallback_once(*preferred);
            let candidates = if let Some(coupled) = coupled.filter(|c| !c.active.is_empty()) {
                matching_physical(devices, require_image, &coupled.active)
                    .into_iter()
                    .filter(|d| d.raw_index != *preferred)
                    .collect()
            } else {
                let mut candidates: Vec<&DeviceInfo> = devices
                    .iter()
                    .filter(|d| d.raw_index != *preferred && d.usable(require_image))
                    .collect();
                candidates.sort_by_key(|d| d.rank_key());
                candidates
            };
            for dev in candidates {
                if let Some(opened) = open(dev) {
                    return Ok((DevicePlan::new(vec![opened], stripe), failed));
                }
                failed.push(dev.handle());
            }
            Ok((None, failed))
        }
        GpuSelection::Explicit(indices) => {
            let chosen = validate_explicit(devices, require_image, indices)?;
            warn_mixed_multi_gpu(&chosen);
            let mut cards = Vec::with_capacity(chosen.len());
            for dev in chosen {
                let opened = open(dev).ok_or_else(|| {
                    format!(
                        "failed to initialize gpuid {} ({})",
                        dev.raw_index, dev.name
                    )
                })?;
                cards.push(opened);
            }
            Ok((DevicePlan::new(cards, stripe), failed))
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    Other,
}

#[derive(Clone, Copy, Debug)]
pub struct GpuProfile {
    pub vendor: GpuVendor,
    pub compute_units: usize,
    pub global_mem: usize,
    pub max_alloc: usize,
    pub local_mem: usize,
    pub max_work_group: usize,
    pub unified_memory: bool,
    pub has_fp16: bool,
    pub has_subgroups: bool,
    pub preferred_warp: usize,
}

impl Default for GpuProfile {
    fn default() -> Self {
        Self {
            vendor: GpuVendor::Other,
            compute_units: 8,
            global_mem: 2usize << 30,
            max_alloc: 512usize << 20,
            local_mem: 32usize << 10,
            max_work_group: 256,
            unified_memory: false,
            has_fp16: false,
            has_subgroups: false,
            preferred_warp: 32,
        }
    }
}

impl OpenCl {
    pub unsafe fn gpu_devices(&self) -> Vec<DeviceInfo> {
        let mut count = 0;
        if unsafe { (self.GetPlatformIDs)(0, std::ptr::null_mut(), &raw mut count) } != CL_SUCCESS
            || count == 0
        {
            return Vec::new();
        }
        let mut platforms = vec![std::ptr::null_mut(); count as usize];
        if unsafe { (self.GetPlatformIDs)(count, platforms.as_mut_ptr(), &raw mut count) }
            != CL_SUCCESS
        {
            return Vec::new();
        }
        let mut devices = Vec::new();
        for platform in platforms.into_iter().filter(|p| !p.is_null()) {
            let query = |n, ids, found| unsafe {
                (self.GetDeviceIDs)(platform, CL_DEVICE_TYPE_GPU, n, ids, found)
            };
            if query(0, std::ptr::null_mut(), &raw mut count) != CL_SUCCESS || count == 0 {
                continue;
            }
            let mut ids = vec![std::ptr::null_mut(); count as usize];
            if query(count, ids.as_mut_ptr(), &raw mut count) == CL_SUCCESS {
                for id in ids.into_iter().filter(|id| !id.is_null()) {
                    let raw_index = devices.len();
                    devices.push(unsafe { probe_device_info(self, id, raw_index) });
                }
            }
        }
        devices
    }
}

fn classify_vendor(vendor_id: u32, name: &str) -> GpuVendor {
    match vendor_id {
        0x10DE => GpuVendor::Nvidia,
        0x1002 => GpuVendor::Amd,
        0x8086 => GpuVendor::Intel,
        0x0102_7F00 => GpuVendor::Apple,
        _ if name.contains("Apple") => GpuVendor::Apple,
        _ if name.contains("NVIDIA") || name.contains("GeForce") || name.contains("Quadro") => {
            GpuVendor::Nvidia
        }
        _ if name.contains("AMD") || name.contains("Radeon") => GpuVendor::Amd,
        _ if name.contains("Intel") => GpuVendor::Intel,
        _ => GpuVendor::Other,
    }
}

fn has_ext(extensions: &str, name: &str) -> bool {
    extensions.split_whitespace().any(|e| e == name)
}

unsafe fn query_unified_memory(
    cl: &OpenCl,
    device: Handle,
    vendor: GpuVendor,
    extensions: &str,
) -> Option<bool> {
    if vendor == GpuVendor::Apple {
        return Some(true);
    }
    if has_ext(extensions, "cl_nv_device_attribute_query")
        && let Some(val) = unsafe { device_u32(cl, device, CL_DEVICE_INTEGRATED_MEMORY_NV) }
    {
        return Some(val != 0);
    }
    unsafe { device_u32(cl, device, CL_DEVICE_HOST_UNIFIED_MEMORY) }.map(|val| val != 0)
}

unsafe fn query_pci(cl: &OpenCl, device: Handle, extensions: &str) -> Option<[u32; 4]> {
    if has_ext(extensions, "cl_khr_pci_bus_info")
        && let Some(info) =
            unsafe { device_bytes::<[u32; 4]>(cl, device, CL_DEVICE_PCI_BUS_INFO_KHR) }
    {
        return Some(info);
    }
    if has_ext(extensions, "cl_nv_device_attribute_query")
        && let (Some(bus), Some(slot)) = (
            unsafe { device_u32(cl, device, CL_DEVICE_PCI_BUS_ID_NV) },
            unsafe { device_u32(cl, device, CL_DEVICE_PCI_SLOT_ID_NV) },
        )
    {
        let domain = unsafe { device_u32(cl, device, CL_DEVICE_PCI_DOMAIN_ID_NV) }.unwrap_or(0);
        return Some([domain, bus, slot >> 3, slot & 7]);
    }
    if has_ext(extensions, "cl_amd_device_attribute_query") {
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct AmdTopology {
            kind: u32,
            unused: [u8; 17],
            bus: u8,
            device: u8,
            function: u8,
        }
        if let Some(topo) =
            unsafe { device_bytes::<AmdTopology>(cl, device, CL_DEVICE_TOPOLOGY_AMD) }
            && topo.kind == 1
        {
            return Some([
                0,
                u32::from(topo.bus),
                u32::from(topo.device),
                u32::from(topo.function),
            ]);
        }
    }
    None
}

unsafe fn probe_device_info(cl: &OpenCl, device: Handle, raw_index: usize) -> DeviceInfo {
    let vendor_id = unsafe { device_u32(cl, device, CL_DEVICE_VENDOR_ID) }.unwrap_or(0);
    let name = unsafe { device_string(cl, device, CL_DEVICE_NAME) };
    let driver = unsafe { device_string(cl, device, CL_DRIVER_VERSION) };
    let extensions = unsafe { device_string(cl, device, CL_DEVICE_EXTENSIONS) };
    let vendor = classify_vendor(vendor_id, &name);
    let compute_units = unsafe { device_u32(cl, device, CL_DEVICE_MAX_COMPUTE_UNITS) };
    let global_mem = unsafe { device_u64(cl, device, CL_DEVICE_GLOBAL_MEM_SIZE) }.unwrap_or(0);
    let unified_memory = unsafe { query_unified_memory(cl, device, vendor, &extensions) };
    let available = unsafe { device_u32(cl, device, CL_DEVICE_AVAILABLE) }.is_none_or(|v| v != 0);
    let compiler_available =
        unsafe { device_u32(cl, device, CL_DEVICE_COMPILER_AVAILABLE) }.is_none_or(|v| v != 0);
    let image_support =
        unsafe { device_u32(cl, device, CL_DEVICE_IMAGE_SUPPORT) }.is_some_and(|v| v != 0);
    let uuid = has_ext(&extensions, "cl_khr_device_uuid")
        .then(|| unsafe { device_bytes::<[u8; 16]>(cl, device, CL_DEVICE_UUID_KHR) })
        .flatten()
        .filter(|id| id.iter().any(|&b| b != 0));
    let luid = (has_ext(&extensions, "cl_khr_device_uuid")
        && unsafe { device_u32(cl, device, CL_DEVICE_LUID_VALID_KHR) } == Some(1))
    .then(|| {
        let id = unsafe { device_bytes::<[u8; 8]>(cl, device, CL_DEVICE_LUID_KHR) }?;
        let mask = unsafe { device_u32(cl, device, CL_DEVICE_NODE_MASK_KHR) }?;
        (id.iter().any(|&b| b != 0) && mask != 0).then_some((id, mask))
    })
    .flatten();
    let pci = unsafe { query_pci(cl, device, &extensions) };
    DeviceInfo {
        raw_index,
        device: device as usize,
        vendor_id,
        vendor,
        name,
        driver,
        compute_units,
        global_mem,
        unified_memory,
        available,
        compiler_available,
        image_support,
        uuid,
        luid,
        pci,
    }
}

impl GpuProfile {
    pub unsafe fn probe(cl: &OpenCl, device: Handle) -> Self {
        let vendor_id = unsafe { device_u32(cl, device, CL_DEVICE_VENDOR_ID) }.unwrap_or(0);
        let name = unsafe { device_string(cl, device, CL_DEVICE_NAME) };
        let extensions = unsafe { device_string(cl, device, CL_DEVICE_EXTENSIONS) };
        let vendor = classify_vendor(vendor_id, &name);
        let compute_units = unsafe { device_u32(cl, device, CL_DEVICE_MAX_COMPUTE_UNITS) }
            .map_or(8, |v| (v as usize).max(1));
        let global_mem = unsafe { device_u64(cl, device, CL_DEVICE_GLOBAL_MEM_SIZE) }
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(2usize << 30);
        let max_alloc = unsafe { device_u64(cl, device, CL_DEVICE_MAX_MEM_ALLOC_SIZE) }
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(global_mem / 4);
        let local_mem = unsafe { device_u64(cl, device, CL_DEVICE_LOCAL_MEM_SIZE) }
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(32usize << 10);
        let max_work_group = unsafe { device_usize(cl, device, CL_DEVICE_MAX_WORK_GROUP_SIZE) }
            .unwrap_or(256)
            .max(1);
        let unified_memory =
            unsafe { query_unified_memory(cl, device, vendor, &extensions) }.unwrap_or(false);
        let has_fp16 = extensions.contains("cl_khr_fp16");
        let has_subgroups =
            extensions.contains("cl_khr_subgroups") || extensions.contains("cl_intel_subgroups");
        let preferred_warp = match vendor {
            GpuVendor::Amd => 64,
            GpuVendor::Intel => 16,
            GpuVendor::Nvidia | GpuVendor::Apple | GpuVendor::Other => 32,
        };
        Self {
            vendor,
            compute_units,
            global_mem,
            max_alloc,
            local_mem,
            max_work_group,
            unified_memory,
            has_fp16,
            has_subgroups,
            preferred_warp,
        }
    }

    pub fn render_units(&self, requested: usize, workers: usize) -> usize {
        if requested != 2 {
            return requested.clamp(1, 16);
        }
        if self.compute_units >= 40 && self.global_mem >= (12usize << 30) && workers >= 16 {
            return 4;
        }
        if self.compute_units >= 28 && self.global_mem >= (8usize << 30) && workers >= 12 {
            return 3;
        }
        2
    }

    pub fn upload_queues(&self, workers: usize) -> usize {
        if self.unified_memory {
            workers.clamp(2, 6)
        } else {
            workers.clamp(2, 8)
        }
    }

    pub fn analyse_units(&self, workers: usize) -> usize {
        let vram_gib = self.global_mem >> 30;
        let by_mem = match vram_gib {
            0..=2 => 2,
            3..=5 => 4,
            6..=11 => 6,
            _ => 8,
        };
        let by_cu = (self.compute_units / 4).clamp(2, 8);
        workers.clamp(2, 8).min(by_mem).min(by_cu).max(2)
    }

    pub fn pool_budget_bytes(&self) -> usize {
        (self.global_mem / 16).clamp(32usize << 20, 512usize << 20)
    }

    pub fn use_pinned_staging(&self) -> bool {
        !self.unified_memory
    }

    pub fn workgroup_2d(
        &self,
        width: usize,
        height: usize,
        preferred_multiple: usize,
    ) -> [usize; 2] {
        let warp = if preferred_multiple >= 8 && preferred_multiple.is_power_of_two() {
            preferred_multiple.min(64)
        } else {
            self.preferred_warp
        };
        let (lx, ly) = match (self.vendor, warp) {
            (GpuVendor::Nvidia, _) => (8, 8),
            (GpuVendor::Intel, 8 | 16) => (16, 8),
            _ => (16, 16),
        };
        let mut x = lx.min(width.next_power_of_two().max(1)).max(1);
        let mut y = ly.min(height.next_power_of_two().max(1)).max(1);
        while x * y > self.max_work_group {
            if y > x && y > 1 {
                y /= 2;
            } else if x > 1 {
                x /= 2;
            } else {
                break;
            }
        }
        [x, y]
    }
}

pub fn logical_cores() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

pub fn total_ram_bytes() -> usize {
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn sysconf(name: i32) -> isize;
        }
        const SC_PHYS_PAGES: i32 = 85;
        const SC_PAGE_SIZE: i32 = 30;
        let pages = unsafe { sysconf(SC_PHYS_PAGES) };
        let page = unsafe { sysconf(SC_PAGE_SIZE) };
        if pages > 0 && page > 0 {
            return pages.cast_unsigned().saturating_mul(page.cast_unsigned());
        }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn sysctlbyname(
                name: *const core::ffi::c_char,
                oldp: *mut c_void,
                oldlenp: *mut usize,
                newp: *const c_void,
                newlen: usize,
            ) -> i32;
        }
        let mut bytes = 0u64;
        let mut len = size_of::<u64>();
        let rc = unsafe {
            sysctlbyname(
                c"hw.memsize".as_ptr(),
                (&raw mut bytes).cast(),
                &raw mut len,
                core::ptr::null(),
                0,
            )
        };
        if rc == 0 && bytes > 0 {
            return usize::try_from(bytes).unwrap_or(usize::MAX);
        }
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            length: u32,
            memory_load: u32,
            total_phys: u64,
            avail_phys: u64,
            total_page_file: u64,
            avail_page_file: u64,
            total_virtual: u64,
            avail_virtual: u64,
            avail_extended_virtual: u64,
        }
        unsafe extern "system" {
            fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut status = MemoryStatusEx {
            length: u32::try_from(size_of::<MemoryStatusEx>()).unwrap_or(0),
            memory_load: 0,
            total_phys: 0,
            avail_phys: 0,
            total_page_file: 0,
            avail_page_file: 0,
            total_virtual: 0,
            avail_virtual: 0,
            avail_extended_virtual: 0,
        };
        if unsafe { GlobalMemoryStatusEx(&raw mut status) } != 0 && status.total_phys > 0 {
            return usize::try_from(status.total_phys).unwrap_or(usize::MAX);
        }
    }
    8usize << 30
}

unsafe fn device_bytes<T: Copy + Default>(cl: &OpenCl, device: Handle, param: ClUint) -> Option<T> {
    let mut val = T::default();
    let mut actual = 0usize;
    let rc = unsafe {
        (cl.GetDeviceInfo)(
            device,
            param,
            size_of::<T>(),
            (&raw mut val).cast(),
            &raw mut actual,
        )
    };
    (rc == CL_SUCCESS && actual == size_of::<T>()).then_some(val)
}

unsafe fn device_u32(cl: &OpenCl, device: Handle, param: ClUint) -> Option<u32> {
    let mut val = 0u32;
    let rc = unsafe {
        (cl.GetDeviceInfo)(
            device,
            param,
            size_of::<u32>(),
            (&raw mut val).cast(),
            core::ptr::null_mut(),
        )
    };
    (rc == CL_SUCCESS).then_some(val)
}

unsafe fn device_u64(cl: &OpenCl, device: Handle, param: ClUint) -> Option<u64> {
    let mut val = 0u64;
    let rc = unsafe {
        (cl.GetDeviceInfo)(
            device,
            param,
            size_of::<u64>(),
            (&raw mut val).cast(),
            core::ptr::null_mut(),
        )
    };
    (rc == CL_SUCCESS).then_some(val)
}

unsafe fn device_usize(cl: &OpenCl, device: Handle, param: ClUint) -> Option<usize> {
    let mut val = 0usize;
    let rc = unsafe {
        (cl.GetDeviceInfo)(
            device,
            param,
            size_of::<usize>(),
            (&raw mut val).cast(),
            core::ptr::null_mut(),
        )
    };
    (rc == CL_SUCCESS).then_some(val)
}

unsafe fn device_string(cl: &OpenCl, device: Handle, param: ClUint) -> String {
    let mut len = 0usize;
    if unsafe {
        (cl.GetDeviceInfo)(
            device,
            param,
            0,
            core::ptr::null_mut::<c_void>(),
            &raw mut len,
        )
    } != CL_SUCCESS
        || len == 0
    {
        return String::new();
    }
    let mut buf = vec![0u8; len];
    if unsafe {
        (cl.GetDeviceInfo)(
            device,
            param,
            len,
            buf.as_mut_ptr().cast(),
            core::ptr::null_mut(),
        )
    } != CL_SUCCESS
    {
        return String::new();
    }
    while buf.last() == Some(&0) {
        buf.pop();
    }
    String::from_utf8_lossy(&buf).into_owned()
}
