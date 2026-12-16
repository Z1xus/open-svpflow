#![allow(unsafe_code)]
use core::ffi::{CStr, c_void};
use std::ffi::CString;
use std::sync::{Mutex, OnceLock};

use svpflow_core::params::GpuSelection;
use svpflow_host::context::{
    SharedSource, plane_fingerprint, publish_source, purge_sources, unpublish_mems,
};
use svpflow_host::hardware::{DeviceInfo, DevicePlan, GpuProfile, GpuVendor, open_plan_tracked};
use svpflow_host::opencl::{
    CL_DEVICE_EXTENSIONS, CL_FALSE, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, CL_MAP_READ,
    CL_MEM_ALLOC_HOST_PTR, CL_MEM_READ_WRITE, CL_SUCCESS, CL_TRUE, ClInt, ClUint, FnKernelInfo,
    FnRelease, Handle, OpenCl as CoreCl,
};

type FnFillBuffer = unsafe extern "C" fn(
    Handle,
    Handle,
    *const c_void,
    usize,
    usize,
    usize,
    ClUint,
    *const Handle,
    *mut Handle,
) -> ClInt;

type FnKernelSubGroupInfo = unsafe extern "C" fn(
    Handle,
    Handle,
    ClUint,
    usize,
    *const c_void,
    usize,
    *mut c_void,
    *mut usize,
) -> ClInt;

#[allow(non_snake_case)]
struct OpenCl {
    core: CoreCl,
    GetKernelWorkGroupInfo: FnKernelInfo,
    GetKernelSubGroupInfo: Option<FnKernelSubGroupInfo>,
    EnqueueFillBuffer: FnFillBuffer,
    ReleaseKernel: Option<FnRelease>,
    ReleaseProgram: Option<FnRelease>,
}

impl std::ops::Deref for OpenCl {
    type Target = CoreCl;

    fn deref(&self) -> &CoreCl {
        &self.core
    }
}

impl OpenCl {
    unsafe fn load() -> Result<Self, String> {
        let core = unsafe { CoreCl::load()? };
        Ok(Self {
            GetKernelWorkGroupInfo: unsafe { core.symbol("clGetKernelWorkGroupInfo\0")? },
            GetKernelSubGroupInfo: unsafe { core.symbol("clGetKernelSubGroupInfo\0").ok() },
            EnqueueFillBuffer: unsafe { core.symbol("clEnqueueFillBuffer\0")? },
            ReleaseKernel: unsafe { core.symbol("clReleaseKernel\0").ok() },
            ReleaseProgram: unsafe { core.symbol("clReleaseProgram\0").ok() },
            core,
        })
    }
}

use super::chain::Pyramid;
use super::field::recalc::{CompactPlan, RecalcPlan};
use super::field::{GpuSearchParams, Mv};
use super::params::{FAST_EARLY_EXIT, FAST_NO_CHROMA, FAST_SAD_GATED_SATD, FAST_STRIDE_SAD};

#[path = "gpu_chain.rs"]
mod chain;
use chain::ChainBuffers;

const CL_DEVICE_MAX_WORK_GROUP_SIZE: ClUint = 0x1004;
const CL_DEVICE_LOCAL_MEM_SIZE: ClUint = 0x1023;
const CL_DEVICE_OPENCL_C_VERSION: ClUint = 0x103D;
const CL_KERNEL_COMPILE_WORK_GROUP_SIZE: ClUint = 0x11B1;
const CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE: ClUint = 0x2033;

const SG_KHR: u8 = 1 << 0;
const SG_SHUFFLE: u8 = 1 << 1;
const SG_BALLOT: u8 = 1 << 2;
const SG_INTEL: u8 = 1 << 3;
const SG_INTEL_REQD: u8 = 1 << 4;

#[derive(Clone, Copy)]
struct SearchCaps {
    vendor: GpuVendor,
    flags: u8,
    cl_std: u8,
}

impl SearchCaps {
    fn has(self, flag: u8) -> bool {
        self.flags & flag != 0
    }

    fn subgroups(self) -> bool {
        self.vendor != GpuVendor::Nvidia
            && ((self.vendor == GpuVendor::Intel
                && self.has(SG_INTEL)
                && self.has(SG_INTEL_REQD))
                || (self.has(SG_KHR) && self.has(SG_SHUFFLE)))
    }
}

unsafe fn device_str(cl: &CoreCl, device: Handle, param: ClUint) -> String {
    let mut len = 0usize;
    if unsafe {
        (cl.GetDeviceInfo)(
            device,
            param,
            0,
            std::ptr::null_mut(),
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
            std::ptr::null_mut(),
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

impl SearchCaps {
    unsafe fn probe(cl: &CoreCl, device: Handle, profile: GpuProfile) -> Self {
        let exts = unsafe { device_str(cl, device, CL_DEVICE_EXTENSIONS) };
        let cl_c = unsafe { device_str(cl, device, CL_DEVICE_OPENCL_C_VERSION) };
        let has = |name: &str| exts.split_whitespace().any(|e| e == name);
        let mut flags = 0u8;
        if has("cl_khr_subgroups") {
            flags |= SG_KHR;
        }
        if has("cl_khr_subgroup_shuffle") {
            flags |= SG_SHUFFLE;
        }
        if has("cl_khr_subgroup_ballot") {
            flags |= SG_BALLOT;
        }
        if has("cl_intel_subgroups") {
            flags |= SG_INTEL;
        }
        if has("cl_intel_required_subgroup_size") {
            flags |= SG_INTEL_REQD;
        }
        let cl_std = if cl_c.starts_with("OpenCL C 3.") {
            3
        } else if cl_c.starts_with("OpenCL C 2.") {
            2
        } else {
            1
        };
        Self {
            vendor: profile.vendor,
            flags,
            cl_std,
        }
    }
}
const CHUNK: usize = 16384;
const RECORD: usize = 12;
const RECORD_BYTES: usize = RECORD * size_of::<i32>();
static ZERO: u8 = 0;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Variant {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) satd: bool,
    pub(crate) shift: u32,
    pub(crate) dev: bool,
    pub(crate) fast_flags: u8,
}

impl Variant {
    fn new(width: usize, height: usize, satd: bool) -> Self {
        Self {
            width,
            height,
            satd,
            shift: 1,
            dev: false,
            fast_flags: 0,
        }
    }
}

fn fast_defines(flags: u8, satd: bool) -> String {
    let mut out = String::new();
    if flags & FAST_NO_CHROMA != 0 {
        out.push_str("#define NO_CHROMA 1\n");
    }
    if !satd && flags & FAST_STRIDE_SAD != 0 {
        out.push_str("#define STRIDE_SAD 1\n");
    }
    if flags & FAST_EARLY_EXIT != 0 {
        out.push_str("#define EARLY_EXIT 1\n");
    }
    if satd && flags & FAST_SAD_GATED_SATD != 0 {
        out.push_str("#define SAD_GATED_SATD 1\n");
    }
    out
}

#[derive(Clone, Copy)]
enum Arg {
    Mem(Handle),
    Int(i32),
    V4([i32; 4]),
    V8([i32; 8]),
}

#[derive(Default)]
struct Buffer {
    mem: usize,
    capacity: usize,
    host: usize,
    tag: u64,
}

type SearchKey = (Variant, usize, [i32; 5]);

struct SearchLaunch {
    count: usize,
    res: [Handle; 2],
    dirty: [Handle; 2],
    pass: i32,
    q: Handle,
    kernel: (usize, &'static CStr),
}

struct SearchMems {
    src: [Handle; 3],
    reference: [Handle; 3],
    q: Handle,
    q2: Handle,
    pred: Handle,
    rev: Handle,
    res: [Handle; 2],
    aux: Handle,
    cen: Handle,
    out: Handle,
    dirty: [Handle; 2],
    dirs: usize,
    strides: [i32; 8],
}

struct Kernel {
    program: usize,
    name: &'static CStr,
    handle: usize,
    local: usize,
}

#[derive(Default)]
struct SearchBuffers {
    q: Buffer,
    q2: Buffer,
    pred: Buffer,
    rev: Buffer,
    res: [Buffer; 2],
    aux: Buffer,
    cen: Buffer,
    out: Buffer,
    dirty: [Buffer; 2],
}

const RECALC_PIN: usize = 0;
const SEARCH_PIN: usize = 2;
const CHAIN_PIN: usize = 4;

#[derive(Default)]
struct Unit {
    queue: usize,
    kernels: Vec<Kernel>,
    chain_stale: bool,
    params: [Buffer; 2],
    input: Buffer,
    output: Buffer,
    overrides: Buffer,
    search: [SearchBuffers; 2],
    pinned: [Buffer; 6],
    chain: ChainBuffers,
}

pub(crate) struct RefineGpu {
    cl: std::sync::Arc<OpenCl>,
    context: usize,
    device: usize,
    caps: SearchCaps,
    pool_budget: usize,
    programs: Mutex<Vec<(Variant, usize)>>,
    search_programs: Mutex<Vec<(SearchKey, usize)>>,
    units: Vec<Mutex<Unit>>,
    cache: Mutex<Cache>,
    expand: OnceLock<Option<usize>>,
    chain: OnceLock<Option<usize>>,
    pool: Mutex<Vec<(usize, usize)>>,
    admission: Mutex<Admission>,
    admitted: std::sync::Condvar,
}

struct Admission {
    free: usize,
    waiting: Vec<(i32, u64)>,
    ticket: u64,
}

struct Permit<'g>(&'g RefineGpu);

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        if let Ok(mut admission) = self.0.admission.lock() {
            admission.free += 1;
        }
        self.0.admitted.notify_all();
    }
}

struct Uploaded {
    mems: [usize; 3],
    sizes: [usize; 3],
    frame: Frame,
    event: usize,
    pyramid: Option<Pyramid>,
    coarse: [usize; 3],
    host: Option<std::sync::Arc<[Vec<u8>; 3]>>,
}

#[derive(Default)]
struct Cache {
    recent: std::collections::VecDeque<std::sync::Arc<CachedFrame>>,
    live: Vec<((usize, i32), std::sync::Weak<CachedFrame>)>,
}

impl Cache {
    fn find(&self, key: (usize, i32)) -> Option<std::sync::Arc<CachedFrame>> {
        self.recent
            .iter()
            .find(|e| e.key == key)
            .cloned()
            .or_else(|| {
                self.live
                    .iter()
                    .find_map(|(k, w)| (*k == key).then(|| w.upgrade()).flatten())
            })
    }

    fn remove(&mut self, key: (usize, i32), dropped: &mut Vec<std::sync::Arc<CachedFrame>>) {
        let mut i = 0;
        while i < self.recent.len() {
            if self.recent[i].key == key {
                if let Some(entry) = self.recent.remove(i) {
                    dropped.push(entry);
                }
            } else {
                i += 1;
            }
        }
        self.live.retain(|(k, w)| *k != key && w.strong_count() > 0);
    }
}

struct CachedFrame {
    key: (usize, i32),
    uses: std::sync::atomic::AtomicU32,
    gpu: &'static RefineGpu,
    state: Mutex<Option<Uploaded>>,
}

impl Drop for CachedFrame {
    fn drop(&mut self) {
        let gpu = self.gpu;
        if let Ok(Some(uploaded)) = self.state.get_mut().map(Option::take) {
            let producer_ok = if uploaded.event != 0 {
                unsafe {
                    let status =
                        (gpu.cl.WaitForEvents)(1, (&raw const uploaded.event).cast::<Handle>());
                    (gpu.cl.ReleaseEvent)(uploaded.event as Handle);
                    status == CL_SUCCESS
                }
            } else {
                true
            };
            let unpub_ok = unsafe { unpublish_mems(&gpu.cl.core, uploaded.mems) };
            let reusable = producer_ok && unpub_ok;
            let mut pool = gpu.pool.lock().ok();
            let mut pooled_bytes: usize = pool
                .as_ref()
                .map_or(0, |pool| pool.iter().map(|&(_, s)| s).sum());
            let pooled_cap = 3 * gpu.units.len();
            for (mem, size) in uploaded.mems.into_iter().zip(uploaded.sizes) {
                match pool.as_mut() {
                    Some(pool)
                        if reusable
                            && pool.len() < pooled_cap
                            && pooled_bytes + size <= gpu.pool_budget =>
                    {
                        pool.push((mem, size));
                        pooled_bytes += size;
                    }
                    _ => unsafe {
                        (gpu.cl.ReleaseMemObject)(mem as Handle);
                    },
                }
            }
        }
    }
}

pub(crate) struct Planes<'a> {
    pub(crate) data: [&'a [u8]; 3],
    pub(crate) source_ptr: usize,
    pub(crate) pitch: [usize; 3],
    pub(crate) base: [usize; 3],
    pub(crate) width: [usize; 3],
    pub(crate) height: [i32; 3],
    pub(crate) pel: i32,
    pub(crate) expand: bool,
    pub(crate) tail: [usize; 3],
    pub(crate) pyramid: Option<Pyramid>,
    pub(crate) lean: bool,
    pub(crate) uses: u32,
}

struct DeviceSlot {
    info: DeviceInfo,
    gpu: OnceLock<Option<RefineGpu>>,
}

struct Registry {
    cl: std::sync::Arc<OpenCl>,
    slots: Box<[DeviceSlot]>,
}

static GPU: OnceLock<Option<Registry>> = OnceLock::new();

fn registry() -> Option<&'static Registry> {
    GPU.get_or_init(|| {
        let cl = std::sync::Arc::new(unsafe { OpenCl::load().ok()? });
        let slots = unsafe { cl.core.gpu_devices() }
            .into_iter()
            .map(|info| DeviceSlot {
                info,
                gpu: OnceLock::new(),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Some(Registry { cl, slots })
    })
    .as_ref()
}

pub(crate) fn open_gpu(
    selection: &GpuSelection,
    stripe: usize,
) -> Result<(Option<DevicePlan<&'static RefineGpu>>, Vec<Handle>), String> {
    let Some(reg) = registry() else {
        return if selection.is_explicit() {
            Err("OpenCL is not available".into())
        } else {
            Ok((None, Vec::new()))
        };
    };
    let infos: Vec<DeviceInfo> = reg.slots.iter().map(|s| s.info.clone()).collect();
    open_plan_tracked(&infos, false, selection, stripe, None, |info| {
        reg.slots[info.raw_index]
            .gpu
            .get_or_init(|| unsafe {
                RefineGpu::open_device(std::sync::Arc::clone(&reg.cl), info.handle())
            })
            .as_ref()
    })
}

pub(crate) fn trim() {
    purge_sources();
    let Some(reg) = GPU.get().and_then(Option::as_ref) else {
        return;
    };
    for gpu in reg
        .slots
        .iter()
        .filter_map(|slot| slot.gpu.get().and_then(Option::as_ref))
    {
        let mems: Vec<usize> = match gpu.pool.lock() {
            Ok(mut pool) => pool.drain(..).map(|(mem, _)| mem).collect(),
            Err(_) => continue,
        };
        for mem in mems {
            unsafe { (gpu.cl.ReleaseMemObject)(mem as Handle) };
        }
    }
}

pub(crate) fn purge(id: usize) {
    let Some(reg) = GPU.get().and_then(Option::as_ref) else {
        return;
    };
    for gpu in reg
        .slots
        .iter()
        .filter_map(|slot| slot.gpu.get().and_then(Option::as_ref))
    {
        let mut dropped = Vec::new();
        if let Ok(mut cache) = gpu.cache.lock() {
            let mut i = 0;
            while i < cache.recent.len() {
                if cache.recent[i].key.0 == id {
                    if let Some(entry) = cache.recent.remove(i) {
                        dropped.push(entry);
                    }
                } else {
                    i += 1;
                }
            }
            cache
                .live
                .retain(|(k, w)| k.0 != id && w.strong_count() > 0);
        }
        drop(dropped);
    }
}

impl RefineGpu {
    pub(crate) const fn device_handle(&self) -> Handle {
        self.device as Handle
    }

    fn device_limit(&self, param: ClUint) -> usize {
        let mut value = 0u64;
        let status = unsafe {
            (self.cl.GetDeviceInfo)(
                self.device as Handle,
                param,
                size_of::<u64>(),
                (&raw mut value).cast(),
                std::ptr::null_mut(),
            )
        };
        if status == CL_SUCCESS {
            usize::try_from(value).unwrap_or(usize::MAX)
        } else {
            0
        }
    }

    unsafe fn open_device(cl: std::sync::Arc<OpenCl>, device: Handle) -> Option<Self> {
        let profile = unsafe { GpuProfile::probe(&cl.core, device) };
        let caps = unsafe { SearchCaps::probe(&cl.core, device, profile) };
        let unit_count = profile.analyse_units(svpflow_core::threads::workers());
        let pool_budget = profile.pool_budget_bytes();
        let (context, units) = svpflow_host::context::shared_try(
            device,
            || {
                let mut err = 0;
                let context = unsafe {
                    (cl.CreateContext)(
                        std::ptr::null(),
                        1,
                        &raw const device,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                        &raw mut err,
                    )
                };
                if err == CL_SUCCESS {
                    context
                } else {
                    std::ptr::null_mut()
                }
            },
            |context| {
                unsafe { (cl.core.ReleaseContext)(context) };
            },
            |context| {
                let mut err = 0;
                let mut units = Vec::with_capacity(unit_count);
                for _ in 0..unit_count {
                    let queue =
                        unsafe { (cl.CreateCommandQueue)(context, device, 0, &raw mut err) };
                    if err == CL_SUCCESS && !queue.is_null() {
                        units.push(Mutex::new(Unit {
                            queue: queue as usize,
                            ..Unit::default()
                        }));
                    }
                }
                (!units.is_empty()).then_some((context, units))
            },
        )?;
        Some(Self {
            cl,
            context: context as usize,
            device: device as usize,
            caps,
            pool_budget,
            programs: Mutex::new(Vec::new()),
            search_programs: Mutex::new(Vec::new()),
            cache: Mutex::new(Cache::default()),
            expand: OnceLock::new(),
            chain: OnceLock::new(),
            pool: Mutex::new(Vec::new()),
            admission: Mutex::new(Admission {
                free: units.len(),
                waiting: Vec::new(),
                ticket: 0,
            }),
            admitted: std::sync::Condvar::new(),
            units,
        })
    }

    fn expand_program(&self) -> Option<usize> {
        *self.expand.get_or_init(|| self.build(EXPAND))
    }

    fn program(&self, variant: Variant) -> Option<usize> {
        let mut programs = self.programs.lock().ok()?;
        if let Some(&(_, program)) = programs.iter().find(|(v, _)| *v == variant) {
            return Some(program);
        }
        let kernel = if variant.width == 4 { COMPACT } else { KERNEL };
        let fast = fast_defines(variant.fast_flags, variant.satd);
        let program = self.build(&format!(
            "#define W {}\n#define H {}\n#define SATD {}\n#define S {}\n#define RECORD {RECORD}\n{}{fast}{kernel}",
            variant.width,
            variant.height,
            u8::from(variant.satd),
            variant.shift,
            if variant.dev { "#define DEV 1\n" } else { "" }
        ))?;
        programs.push((variant, program));
        Some(program)
    }

    fn verify_subgroup_size(&self, program: usize, bpw: usize) -> bool {
        let cl = &self.cl;
        let device = self.device as Handle;
        let mut err = 0;
        let kernel =
            unsafe { (cl.CreateKernel)(program as Handle, c"search".as_ptr(), &raw mut err) };
        if err != CL_SUCCESS || kernel.is_null() {
            return false;
        }
        let local_range = [32 * bpw, 1usize, 1usize];
        let mut sg = 0usize;
        let got_sg = cl.GetKernelSubGroupInfo.is_some_and(|f| unsafe {
            f(
                kernel,
                device,
                CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE,
                size_of_val(&local_range),
                local_range.as_ptr().cast(),
                size_of::<usize>(),
                (&raw mut sg).cast(),
                std::ptr::null_mut(),
            ) == CL_SUCCESS
        });
        if !got_sg {
            let ok = unsafe {
                (cl.GetKernelWorkGroupInfo)(
                    kernel,
                    device,
                    CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                    size_of::<usize>(),
                    (&raw mut sg).cast(),
                    std::ptr::null_mut(),
                ) == CL_SUCCESS
            };
            if !ok {
                sg = 0;
            }
        }
        if let Some(rel) = cl.ReleaseKernel {
            unsafe { rel(kernel) };
        }
        sg >= 32 && (bpw == 1 || sg == 32)
    }

    fn search_program(&self, variant: Variant, rmax: usize, spec: [i32; 5]) -> Option<usize> {
        let mut programs = self.search_programs.lock().ok()?;
        if let Some(&(_, program)) = programs.iter().find(|(v, _)| *v == (variant, rmax, spec)) {
            return Some(program);
        }
        let fast = fast_defines(variant.fast_flags, variant.satd);
        let build_opts = |extra: &str, opts: &CStr| {
            self.build_with(
                &format!(
                    "#define W {}\n#define H {}\n#define CS {}\n#define RMAX {}\n{}#define PELV {}\n#define LOGAV {}\n#define DONTV {}\n#define BLURV {}\n#define BORDERV {}\n{fast}{extra}{SEARCH}",
                    variant.width,
                    variant.height,
                    variant.shift,
                    rmax,
                    if variant.satd { "#define SATD 1\n" } else { "" },
                    spec[0],
                    spec[1],
                    spec[2],
                    spec[3],
                    spec[4]
                ),
                opts,
            )
        };
        let base_opts = c"-cl-fp32-correctly-rounded-divide-sqrt";
        let build = |extra: &str| build_opts(extra, base_opts);
        let caps = self.caps;
        let program = if caps.vendor == GpuVendor::Nvidia {
            build("")
                .or_else(|| build("#define NO_REDUX 1\n"))
                .or_else(|| build("#define NO_NV_ASM 1\n"))?
        } else {
            let build_sg = |bpw: usize, vendor_defs: &str| {
                let mut defs = format!("#define USE_SUBGROUPS 1\n#define SUBGROUP_BPW {bpw}\n");
                if caps.has(SG_KHR) {
                    defs.push_str("#define USE_KHR_SUBGROUPS 1\n");
                }
                if caps.has(SG_SHUFFLE) {
                    defs.push_str("#define USE_KHR_SHUFFLE 1\n");
                }
                if caps.has(SG_BALLOT) {
                    defs.push_str("#define USE_SUBGROUP_BALLOT 1\n");
                }
                defs.push_str(vendor_defs);
                let sg_opts = match caps.cl_std {
                    3 => Some(c"-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt"),
                    2 => Some(c"-cl-std=CL2.0 -cl-fp32-correctly-rounded-divide-sqrt"),
                    _ => None,
                };
                let prog = sg_opts
                    .and_then(|o| build_opts(&defs, o))
                    .or_else(|| build_opts(&defs, base_opts))?;
                if self.verify_subgroup_size(prog, bpw) {
                    Some(prog)
                } else {
                    if let Some(rel) = self.cl.ReleaseProgram {
                        unsafe { rel(prog as Handle) };
                    }
                    None
                }
            };
            let subgroups = caps.subgroups();
            if subgroups && caps.vendor == GpuVendor::Amd {
                build_sg(2, "#define AMD_GCN 1\n")
                    .or_else(|| build_sg(1, "#define AMD_GCN 1\n"))
                    .or_else(|| build_sg(2, ""))
                    .or_else(|| build_sg(1, ""))
                    .or_else(|| build("#define AMD_GCN 1\n"))
                    .or_else(|| build(""))?
            } else if subgroups && caps.vendor == GpuVendor::Intel && caps.has(SG_INTEL_REQD) {
                build_sg(2, "#define INTEL_GPU 1\n#define INTEL_REQD_SG32 1\n")
                    .or_else(|| build(""))?
            } else if subgroups {
                build_sg(2, "")
                    .or_else(|| build_sg(1, ""))
                    .or_else(|| build(""))?
            } else if caps.vendor == GpuVendor::Amd {
                build("#define AMD_GCN 1\n").or_else(|| build(""))?
            } else {
                build("")?
            }
        };
        programs.push(((variant, rmax, spec), program));
        Some(program)
    }

    fn search_pair(
        &self,
        variant: Variant,
        rmax: usize,
        q: &[i32; 40],
        border: usize,
    ) -> Option<(usize, usize)> {
        let spec = [q[6], q[31], q[32], q[34], 0];
        let program = self.search_program(variant, rmax, spec)?;
        let border_program = if border > 0 {
            self.search_program(variant, rmax, [spec[0], spec[1], spec[2], spec[3], 1])?
        } else {
            program
        };
        Some((program, border_program))
    }

    fn build(&self, text: &str) -> Option<usize> {
        self.build_with(text, c"")
    }

    fn build_with(&self, text: &str, options: &core::ffi::CStr) -> Option<usize> {
        let source = CString::new(text).ok()?;
        let cl = &self.cl;
        let mut err = 0;
        let pointer = source.as_ptr();
        let program = unsafe {
            (cl.CreateProgramWithSource)(
                self.context as Handle,
                1,
                &raw const pointer,
                std::ptr::null(),
                &raw mut err,
            )
        };
        if err != CL_SUCCESS || program.is_null() {
            return None;
        }
        let device = self.device as Handle;
        let _build = svpflow_core::OPENCL_BUILD.lock();
        let built = unsafe {
            (cl.BuildProgram)(
                program,
                1,
                &raw const device,
                options.as_ptr(),
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        };
        if built != CL_SUCCESS {
            if let Some(rel) = cl.ReleaseProgram {
                unsafe { rel(program) };
            }
            return None;
        }
        Some(program as usize)
    }

    pub(crate) fn session<'p>(&'static self, order: i32) -> Session<'static, 'p> {
        Session {
            gpu: self,
            order,
            unit: Lease(None),
            keep: Vec::new(),
            deferred: [None, None],
            frames: [None, None],
            tickets: Vec::new(),
            pending: Vec::new(),
        }
    }

    fn admit(&self, order: i32) -> (std::sync::MutexGuard<'_, Unit>, Permit<'_>) {
        let mut admission = self
            .admission
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let ticket = (order, admission.ticket);
        admission.ticket += 1;
        admission.waiting.push(ticket);
        let mut admission = self
            .admitted
            .wait_while(admission, |a| {
                a.free == 0 || a.waiting.iter().min() != Some(&ticket)
            })
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        admission.waiting.retain(|t| *t != ticket);
        admission.free -= 1;
        drop(admission);
        self.admitted.notify_all();
        let permit = Permit(self);
        let unit = self
            .units
            .iter()
            .find_map(|unit| unit.try_lock().ok())
            .unwrap_or_else(|| {
                self.units[0]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
            });
        (unit, permit)
    }

    unsafe fn buffer(&self, buffer: &mut Buffer, size: usize) -> Option<Handle> {
        if buffer.capacity < size {
            if buffer.mem != 0 {
                unsafe { (self.cl.ReleaseMemObject)(buffer.mem as Handle) };
                buffer.mem = 0;
            }
            let capacity = size.next_multiple_of(4096);
            let mut err = 0;
            let mem = unsafe {
                (self.cl.CreateBuffer)(
                    self.context as Handle,
                    CL_MEM_READ_WRITE,
                    capacity,
                    std::ptr::null_mut(),
                    &raw mut err,
                )
            };
            if err != CL_SUCCESS || mem.is_null() {
                buffer.capacity = 0;
                return None;
            }
            *buffer = Buffer {
                mem: mem as usize,
                capacity,
                host: 0,
                tag: 0,
            };
        }
        Some(buffer.mem as Handle)
    }

    // pageable reads queue behind the other plugin's copies in a shared context
    unsafe fn pinned(&self, queue: usize, buffer: &mut Buffer, size: usize) -> Option<*mut u8> {
        if buffer.capacity < size {
            let old = std::mem::take(buffer);
            if old.mem != 0 {
                unsafe {
                    (self.cl.EnqueueUnmapMemObject)(
                        queue as Handle,
                        old.mem as Handle,
                        old.host as *mut c_void,
                        0,
                        std::ptr::null(),
                        std::ptr::null_mut(),
                    );
                    (self.cl.ReleaseMemObject)(old.mem as Handle);
                }
            }
            let capacity = size.next_multiple_of(4096);
            let mut err = 0;
            let mem = unsafe {
                (self.cl.CreateBuffer)(
                    self.context as Handle,
                    CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR,
                    capacity,
                    std::ptr::null_mut(),
                    &raw mut err,
                )
            };
            if err != CL_SUCCESS || mem.is_null() {
                return None;
            }
            let host = unsafe {
                (self.cl.EnqueueMapBuffer)(
                    queue as Handle,
                    mem,
                    CL_TRUE,
                    CL_MAP_READ,
                    0,
                    capacity,
                    0,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    &raw mut err,
                )
            };
            if err != CL_SUCCESS || host.is_null() {
                unsafe { (self.cl.ReleaseMemObject)(mem) };
                return None;
            }
            *buffer = Buffer {
                mem: mem as usize,
                capacity,
                host: host as usize,
                tag: 0,
            };
        }
        Some(buffer.host as *mut u8)
    }
}

#[derive(Clone, Copy)]
struct Frame {
    lengths: [i64; 3],
    pitches: [i64; 3],
    bases: [i64; 3],
    heights: [i64; 3],
    pel: i64,
}

struct SessionFrame {
    entry: std::sync::Arc<CachedFrame>,
    mems: [usize; 3],
    frame: Frame,
    event: usize,
}

impl<'p> Session<'_, 'p> {
    pub(crate) fn defer(&mut self, slot: usize, key: (usize, i32), planes: Planes<'p>) {
        self.deferred[slot] = Some((key, planes));
    }
}

struct Lease<'g>(Option<(std::sync::MutexGuard<'g, Unit>, Permit<'g>)>);

impl std::ops::Deref for Lease<'_> {
    type Target = Unit;

    fn deref(&self) -> &Unit {
        &self.0.as_ref().expect("unit held").0
    }
}

impl std::ops::DerefMut for Lease<'_> {
    fn deref_mut(&mut self) -> &mut Unit {
        &mut self.0.as_mut().expect("unit held").0
    }
}

pub(crate) struct Session<'g, 'p> {
    gpu: &'static RefineGpu,
    order: i32,
    unit: Lease<'g>,
    frames: [Option<SessionFrame>; 2],
    tickets: Vec<(usize, usize)>,
    pending: Vec<usize>,
    keep: Vec<Box<[u8]>>,
    deferred: [Option<((usize, i32), Planes<'p>)>; 2],
}

impl Session<'_, '_> {
    unsafe fn transfer(&mut self, mem: Handle, data: &[u8], event: *mut Handle) -> bool {
        unsafe { self.transfer_at(mem, 0, data, event) }
    }

    unsafe fn transfer_at(
        &mut self,
        mem: Handle,
        offset: usize,
        data: &[u8],
        event: *mut Handle,
    ) -> bool {
        let status = unsafe {
            (self.gpu.cl.EnqueueWriteBuffer)(
                self.unit.queue as Handle,
                mem,
                CL_FALSE,
                offset,
                data.len(),
                data.as_ptr().cast_mut().cast(),
                0,
                std::ptr::null(),
                event.cast(),
            )
        };
        status == CL_SUCCESS
    }

    fn upload_events(&self) -> Vec<Handle> {
        let mut events: Vec<Handle> = self
            .frames
            .iter()
            .flatten()
            .map(|f| f.event as Handle)
            .collect();
        events.dedup();
        events
    }

    unsafe fn ckernel(&mut self, program: usize, name: &'static CStr) -> Option<(Handle, usize)> {
        if let Some(&Kernel { handle, local, .. }) = self
            .unit
            .kernels
            .iter()
            .find(|k| k.program == program && k.name == name)
        {
            return Some((handle as Handle, local));
        }
        let cl = &self.gpu.cl;
        let mut err = 0;
        let kernel = unsafe { (cl.CreateKernel)(program as Handle, name.as_ptr(), &raw mut err) };
        if err != CL_SUCCESS || kernel.is_null() {
            return None;
        }
        let mut size = [0usize; 3];
        if unsafe {
            (cl.GetKernelWorkGroupInfo)(
                kernel,
                self.gpu.device as Handle,
                CL_KERNEL_COMPILE_WORK_GROUP_SIZE,
                size_of_val(&size),
                size.as_mut_ptr().cast(),
                std::ptr::null_mut(),
            )
        } != CL_SUCCESS
        {
            size = [0; 3];
        }
        self.unit.kernels.push(Kernel {
            program,
            name,
            handle: kernel as usize,
            local: size[0],
        });
        Some((kernel, size[0]))
    }

    unsafe fn set_args(&self, kernel: Handle, args: &[Arg]) -> bool {
        let cl = &self.gpu.cl;
        args.iter().enumerate().all(|(index, arg)| {
            let (size, value): (usize, *const c_void) = match arg {
                Arg::Mem(v) => (size_of::<Handle>(), (&raw const *v).cast()),
                Arg::Int(v) => (4, (&raw const *v).cast()),
                Arg::V4(v) => (16, v.as_ptr().cast()),
                Arg::V8(v) => (32, v.as_ptr().cast()),
            };
            unsafe { (cl.SetKernelArg)(kernel, index as ClUint, size, value) == CL_SUCCESS }
        })
    }

    unsafe fn launch(
        &mut self,
        (program, name): (usize, &'static CStr),
        args: &[Arg],
        global: usize,
        local: Option<usize>,
        waits: &[Handle],
        event: *mut Handle,
    ) -> Option<()> {
        let (kernel, _) = unsafe { self.ckernel(program, name)? };
        let cl = &self.gpu.cl;
        let queue = self.unit.queue as Handle;
        let set = unsafe { self.set_args(kernel, args) };
        let global = match local {
            Some(local) => global.next_multiple_of(local),
            None => global.max(1),
        };
        if !set
            || unsafe {
                (cl.EnqueueNDRangeKernel)(
                    queue,
                    kernel,
                    1,
                    std::ptr::null(),
                    &raw const global,
                    local.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
                    waits.len() as ClUint,
                    if waits.is_empty() {
                        std::ptr::null()
                    } else {
                        waits.as_ptr().cast()
                    },
                    event.cast(),
                )
            } != CL_SUCCESS
        {
            unsafe { (cl.Finish)(queue) };
            return None;
        }
        Some(())
    }

    unsafe fn launch_2d(
        &mut self,
        (program, name): (usize, &'static CStr),
        args: &[Arg],
        global: [usize; 2],
        waits: &[Handle],
        event: *mut Handle,
    ) -> Option<()> {
        let (kernel, _) = unsafe { self.ckernel(program, name)? };
        let cl = &self.gpu.cl;
        let queue = self.unit.queue as Handle;
        let set = unsafe { self.set_args(kernel, args) };
        let global = [global[0].max(1), global[1].max(1)];
        if !set
            || unsafe {
                (cl.EnqueueNDRangeKernel)(
                    queue,
                    kernel,
                    2,
                    std::ptr::null(),
                    global.as_ptr(),
                    std::ptr::null(),
                    waits.len() as ClUint,
                    if waits.is_empty() {
                        std::ptr::null()
                    } else {
                        waits.as_ptr().cast()
                    },
                    event.cast(),
                )
            } != CL_SUCCESS
        {
            unsafe { (cl.Finish)(queue) };
            return None;
        }
        Some(())
    }

    // writes do not block, so copies live until the session ends
    fn hold<'h>(&mut self, data: &[u8]) -> &'h [u8] {
        self.hold_boxed(data.into())
    }

    fn hold_boxed<'h>(&mut self, copy: Box<[u8]>) -> &'h [u8] {
        let held = unsafe { std::slice::from_raw_parts(copy.as_ptr(), copy.len()) };
        self.keep.push(copy);
        held
    }

    unsafe fn write(
        &mut self,
        buffer: impl FnOnce(&mut Unit) -> &mut Buffer,
        data: &[u8],
    ) -> Option<Handle> {
        let mem = unsafe { self.gpu.buffer(buffer(&mut self.unit), data.len().max(1))? };
        if !data.is_empty() && !unsafe { self.transfer(mem, data, std::ptr::null_mut()) } {
            return None;
        }
        Some(mem)
    }

    fn flush(&mut self) {
        if self.unit.0.is_none() {
            self.unit = Lease(Some(self.gpu.admit(self.order)));
        }
        for slot in 0..2 {
            if let Some((key, planes)) = self.deferred[slot].take() {
                self.upload(slot, key, &planes);
            }
        }
    }

    fn upload(&mut self, slot: usize, key: (usize, i32), planes: &Planes<'_>) -> bool {
        self.frames[slot] = None;
        let gpu = self.gpu;
        let (entry, guard) = {
            let Ok(mut cache) = gpu.cache.lock() else {
                return false;
            };
            if let Some(entry) = cache.find(key) {
                drop(cache);
                let Ok(state) = entry.state.lock() else {
                    return false;
                };
                let Some(uploaded) = state.as_ref() else {
                    return false;
                };
                let found = (uploaded.mems, uploaded.frame, uploaded.event);
                drop(state);
                self.frames[slot] = Some(SessionFrame {
                    entry,
                    mems: found.0,
                    frame: found.1,
                    event: found.2,
                });
                return true;
            }
            let entry = std::sync::Arc::new(CachedFrame {
                key,
                uses: std::sync::atomic::AtomicU32::new(planes.uses),
                gpu,
                state: Mutex::new(None),
            });
            let Ok(guard) = entry.state.lock() else {
                return false;
            };
            let guard: std::sync::MutexGuard<'static, Option<Uploaded>> =
                unsafe { std::mem::transmute(guard) };
            cache.live.retain(|(_, w)| w.strong_count() > 0);
            cache.live.push((key, std::sync::Arc::downgrade(&entry)));
            cache.recent.push_back(entry.clone());
            let evicted = (cache.recent.len() > 2 * gpu.units.len())
                .then(|| cache.recent.pop_front())
                .flatten();
            drop(cache);
            drop(evicted);
            (entry, guard)
        };
        let mut guard = guard;
        let uploaded = unsafe { self.upload_planes(planes) };
        let uploaded = uploaded.and_then(|mut u| match planes.pyramid {
            Some(pyramid) if !unsafe { self.build_levels(&mut u, pyramid) } => {
                unsafe { (self.gpu.cl.Finish)(self.unit.queue as Handle) };
                for m in u.mems {
                    unsafe { (self.gpu.cl.ReleaseMemObject)(m as Handle) };
                }
                if u.event != 0 {
                    unsafe { (self.gpu.cl.ReleaseEvent)(u.event as Handle) };
                }
                None
            }
            _ => Some(u),
        });
        if let Some(ref u) = uploaded {
            unsafe { self.publish_uploaded(planes, u) };
        }
        let result = uploaded.as_ref().map(|u| (u.mems, u.frame, u.event));
        *guard = uploaded;
        drop(guard);
        if let Some((mems, frame, event)) = result {
            self.frames[slot] = Some(SessionFrame {
                entry,
                mems,
                frame,
                event,
            });
            return true;
        }
        let mut dropped = Vec::new();
        if let Ok(mut cache) = gpu.cache.lock() {
            cache.remove(key, &mut dropped);
        }
        drop(dropped);
        false
    }

    unsafe fn publish_uploaded(&self, planes: &Planes<'_>, uploaded: &Uploaded) {
        let expanded = planes.expand && planes.pel == 2;
        if !(planes.lean
            && planes.base == [0, 0, 0]
            && (planes.pel == 1 || expanded)
            && planes.width[0] > 0
            && planes.height[0] > 0
            && planes.width[1] > 0
            && planes.height[1] > 0
            && planes.width[1] == planes.width[2]
            && planes.height[1] == planes.height[2])
        {
            return;
        }
        unsafe { (self.gpu.cl.Flush)(self.unit.queue as Handle) };
        let h0 = planes.height[0] as usize;
        let h1 = planes.height[1] as usize;
        let hash = plane_fingerprint([
            (planes.data[0], planes.pitch[0], planes.width[0], h0),
            (planes.data[1], planes.pitch[1], planes.width[1], h1),
            (planes.data[2], planes.pitch[2], planes.width[2], h1),
        ]);
        unsafe {
            publish_source(
                &self.gpu.cl.core,
                self.gpu.context as Handle,
                hash,
                SharedSource {
                    y_ptr: planes.source_ptr,
                    mems: uploaded.mems.map(|m| m as Handle),
                    pitches: planes.pitch,
                    width: planes.width[0],
                    height: h0,
                    chroma_width: planes.width[1],
                    chroma_height: h1,
                    event: uploaded.event as Handle,
                },
            );
        }
    }

    unsafe fn upload_planes(&mut self, planes: &Planes<'_>) -> Option<Uploaded> {
        let cl = &self.gpu.cl;
        let expand = if planes.expand && planes.pel == 2 {
            Some(self.gpu.expand_program()?)
        } else {
            None
        };
        let pel = planes.pel.max(1) as usize;
        let regions: [usize; 3] =
            std::array::from_fn(|plane| planes.pitch[plane] * planes.height[plane].max(0) as usize);
        let lengths: [usize; 3] = std::array::from_fn(|plane| {
            let end = planes.base[plane] + pel * pel * regions[plane];
            if planes.lean {
                end
            } else {
                end.min(planes.data[plane].len())
            }
        });
        let totals: [usize; 3] = std::array::from_fn(|plane| {
            planes.tail[plane]
                .min(planes.data[plane].len())
                .max(lengths[plane])
        });
        let uploads: [usize; 3] = std::array::from_fn(|plane| {
            if expand.is_some() {
                regions[plane].min(lengths[plane])
            } else {
                lengths[plane]
            }
        });
        let coarse: [usize; 3] =
            std::array::from_fn(|plane| (totals[plane].max(1) + 64).next_multiple_of(256));
        let caps: [usize; 3] = std::array::from_fn(|plane| match planes.pyramid {
            Some(pyramid) => {
                let (luma, chroma) = pyramid.totals();
                coarse[plane] + if plane == 0 { luma } else { chroma } + 64
            }
            None => totals[plane].max(1) + 64,
        });
        let mut mems = [0usize; 3];
        let mut event: Handle = std::ptr::null_mut();
        for (plane, data) in planes.data.iter().enumerate() {
            let size = caps[plane];
            let pooled = self.gpu.pool.lock().ok().and_then(|mut pool| {
                let at = pool.iter().position(|&(_, s)| s == size)?;
                Some(pool.swap_remove(at).0)
            });
            let mem = if let Some(mem) = pooled {
                mem as Handle
            } else {
                let mut err = 0;
                let mem = unsafe {
                    (cl.CreateBuffer)(
                        self.gpu.context as Handle,
                        CL_MEM_READ_WRITE,
                        size,
                        std::ptr::null_mut(),
                        &raw mut err,
                    )
                };
                if err != CL_SUCCESS || mem.is_null() {
                    for &m in mems.iter().filter(|&&m| m != 0) {
                        unsafe { (cl.ReleaseMemObject)(m as Handle) };
                    }
                    return None;
                }
                if planes.lean {
                    let cleared = unsafe {
                        (cl.EnqueueFillBuffer)(
                            self.unit.queue as Handle,
                            mem,
                            (&raw const ZERO).cast(),
                            size_of_val(&ZERO),
                            coarse[plane],
                            size - coarse[plane],
                            0,
                            std::ptr::null(),
                            std::ptr::null_mut(),
                        )
                    };
                    if cleared != CL_SUCCESS {
                        unsafe { (cl.ReleaseMemObject)(mem) };
                        for &m in mems.iter().filter(|&&m| m != 0) {
                            unsafe { (cl.ReleaseMemObject)(m as Handle) };
                        }
                        return None;
                    }
                }
                mem
            };
            mems[plane] = mem as usize;
            let last = plane == 2 && expand.is_none();
            let region = regions[plane];
            let upload = uploads[plane];
            let target = if last {
                &raw mut event
            } else {
                std::ptr::null_mut()
            };
            let mut failed = false;
            if totals[plane] > lengths[plane] {
                failed = !unsafe {
                    self.transfer_at(
                        mem,
                        lengths[plane],
                        &data[lengths[plane]..totals[plane]],
                        std::ptr::null_mut(),
                    )
                };
            }
            failed = failed || !unsafe { self.transfer(mem, &data[..upload], target) };
            if let Some(program) = expand
                && !failed
            {
                failed = region * 4 > lengths[plane]
                    || unsafe {
                        self.launch_2d(
                            (program, c"expand"),
                            &[
                                Arg::Mem(mem),
                                Arg::Int(planes.pitch[plane] as i32),
                                Arg::Int(planes.height[plane]),
                            ],
                            [
                                planes.pitch[plane].div_ceil(4),
                                planes.height[plane].max(0) as usize,
                            ],
                            &[],
                            if plane == 2 {
                                &raw mut event
                            } else {
                                std::ptr::null_mut()
                            },
                        )
                    }
                    .is_none();
            }
            if failed {
                unsafe { (cl.Finish)(self.unit.queue as Handle) };
                for &m in mems.iter().filter(|&&m| m != 0) {
                    unsafe { (cl.ReleaseMemObject)(m as Handle) };
                }
                return None;
            }
        }
        Some(Uploaded {
            mems,
            sizes: caps,
            pyramid: planes.pyramid,
            coarse,
            host: None,
            frame: Frame {
                lengths: lengths.map(|length| length as i64),
                pitches: planes.pitch.map(|p| p as i64),
                bases: planes.base.map(|b| b as i64),
                heights: planes.height.map(i64::from),
                pel: i64::from(planes.pel),
            },
            event: event as usize,
        })
    }

    pub(crate) fn submit(
        &mut self,
        plan: &RecalcPlan,
        src: usize,
        reference: usize,
    ) -> Option<usize> {
        self.flush();
        let (source, target) = (
            self.frames[src].as_ref()?.frame,
            self.frames[reference].as_ref()?.frame,
        );
        let program = self.gpu.program(Variant {
            shift: plan.shift,
            fast_flags: plan.fast_flags,
            ..Variant::new(plan.width, plan.height, plan.satd)
        })?;
        let ticket = unsafe { self.enqueue(plan, src, reference, program, source, target) };
        if ticket.is_none() {
            unsafe { (self.gpu.cl.Finish)(self.unit.queue as Handle) };
        }
        ticket
    }

    pub(crate) fn submit_compact(
        &mut self,
        plan: &CompactPlan,
        src: usize,
        reference: usize,
    ) -> Option<usize> {
        self.flush();
        let (source, target) = (
            self.frames[src].as_ref()?.frame,
            self.frames[reference].as_ref()?.frame,
        );
        let program = self.gpu.program(Variant {
            shift: plan.shift,
            fast_flags: plan.fast_flags,
            ..Variant::new(4, 4, plan.satd)
        })?;
        let ticket = unsafe { self.enqueue_compact(plan, src, reference, program, source, target) };
        if ticket.is_none() {
            unsafe { (self.gpu.cl.Finish)(self.unit.queue as Handle) };
        }
        ticket
    }

    unsafe fn enqueue_compact(
        &mut self,
        plan: &CompactPlan,
        src: usize,
        reference: usize,
        program: usize,
        source: Frame,
        target: Frame,
    ) -> Option<usize> {
        let cl = &self.gpu.cl;
        let blocks = plan.blocks();
        let slot = self.tickets.len() % 2;
        let results = unsafe {
            self.gpu.pinned(
                self.unit.queue,
                &mut self.unit.pinned[RECALC_PIN + slot],
                blocks * 8,
            )?
        };
        let (source_mems, target_mems) = (
            self.frames[src].as_ref()?.mems,
            self.frames[reference].as_ref()?.mems,
        );
        let events: Vec<Handle> = self.upload_events();
        let params = self.hold(bytes(&compact_params(
            &source,
            &target,
            blocks,
            plan.geometry,
        )));
        let overrides = self.hold(bytes(&plan.overrides));
        let seed = self.hold(bytes(&plan.seed));
        let params_mem = unsafe { self.write(|u| &mut u.params[slot], params)? };
        let seed_mem = unsafe { self.gpu.buffer(&mut self.unit.input, seed.len())? };
        let results_mem = unsafe { self.gpu.buffer(&mut self.unit.output, blocks * 8)? };
        let overrides_mem = unsafe { self.write(|u| &mut u.overrides, overrides)? };
        let args = recalc_args(
            source_mems.map(|m| m as Handle),
            target_mems.map(|m| m as Handle),
            &[
                Arg::Mem(params_mem),
                Arg::Mem(seed_mem),
                Arg::Mem(results_mem),
                Arg::Mem(overrides_mem),
            ],
        );
        let queue = self.unit.queue as Handle;
        let mut done: Handle = std::ptr::null_mut();
        if !unsafe { self.transfer(seed_mem, seed, std::ptr::null_mut()) }
            || unsafe {
                self.launch(
                    (program, c"recalc"),
                    &args,
                    blocks,
                    Some(64),
                    &events,
                    std::ptr::null_mut(),
                )
            }
            .is_none()
            || unsafe {
                (cl.EnqueueReadBuffer)(
                    queue,
                    results_mem,
                    CL_FALSE,
                    0,
                    blocks * 8,
                    results.cast(),
                    0,
                    std::ptr::null(),
                    (&raw mut done).cast(),
                )
            } != CL_SUCCESS
        {
            unsafe { (cl.Finish)(queue) };
            return None;
        }
        self.pending.push(done as usize);
        self.tickets.push((RECALC_PIN + slot, blocks));
        Some(self.tickets.len() - 1)
    }

    pub(crate) fn take_into(&mut self, ticket: usize, out: &mut [u32]) {
        let (index, blocks) = self.tickets[ticket];
        let host = self.unit.pinned[index].host as *const u32;
        out[..2 * blocks].copy_from_slice(unsafe { std::slice::from_raw_parts(host, 2 * blocks) });
    }

    unsafe fn enqueue(
        &mut self,
        plan: &RecalcPlan,
        src: usize,
        reference: usize,
        program: usize,
        source: Frame,
        target: Frame,
    ) -> Option<usize> {
        let cl = &self.gpu.cl;
        let blocks = plan.blocks();

        let slot = self.tickets.len() % 2;
        if blocks > 0 {
            let bests = unsafe {
                self.gpu.pinned(
                    self.unit.queue,
                    &mut self.unit.pinned[RECALC_PIN + slot],
                    blocks * 16,
                )?
            };
            let mut params = [0i64; 24];
            params[..16].copy_from_slice(&frame_params(&source, &target));
            params[16..21].copy_from_slice(&[
                target.pel,
                plan.slots as i64,
                blocks as i64,
                i64::from(plan.pnew),
                i64::from(plan.pel),
            ]);
            let (source_mems, target_mems) = (
                self.frames[src].as_ref()?.mems,
                self.frames[reference].as_ref()?.mems,
            );
            let events: Vec<Handle> = self.upload_events();
            let chunk = CHUNK.min(blocks);
            let params = self.hold(bytes(&params));
            let records = self.hold(bytes(&plan.records));
            let params_mem = unsafe { self.write(|u| &mut u.params[slot], params)? };
            let records_mem = unsafe {
                self.gpu
                    .buffer(&mut self.unit.input, chunk * RECORD_BYTES)?
            };
            let bests_mem = unsafe { self.gpu.buffer(&mut self.unit.output, chunk * 16)? };
            let args = recalc_args(
                source_mems.map(|m| m as Handle),
                target_mems.map(|m| m as Handle),
                &[
                    Arg::Mem(params_mem),
                    Arg::Mem(records_mem),
                    Arg::Mem(bests_mem),
                ],
            );
            let queue = self.unit.queue as Handle;
            let mut done: Handle = std::ptr::null_mut();
            let mut start = 0;
            while start < blocks {
                let count = CHUNK.min(blocks - start);
                let last = start + count == blocks;
                let waits: &[Handle] = if start == 0 { &events } else { &[] };
                if !unsafe {
                    self.transfer(
                        records_mem,
                        &records[start * RECORD_BYTES..(start + count) * RECORD_BYTES],
                        std::ptr::null_mut(),
                    )
                } || unsafe {
                    self.launch(
                        (program, c"recalc"),
                        &args,
                        count * 64,
                        Some(64),
                        waits,
                        std::ptr::null_mut(),
                    )
                }
                .is_none()
                    || unsafe {
                        (cl.EnqueueReadBuffer)(
                            queue,
                            bests_mem,
                            CL_FALSE,
                            0,
                            count * 16,
                            bests.add(start * 16).cast(),
                            0,
                            std::ptr::null(),
                            if last {
                                (&raw mut done).cast()
                            } else {
                                std::ptr::null_mut()
                            },
                        )
                    } != CL_SUCCESS
                {
                    unsafe { (cl.Finish)(queue) };
                    return None;
                }
                start += count;
            }
            self.pending.push(done as usize);
        }
        self.tickets.push((RECALC_PIN + slot, blocks));
        Some(self.tickets.len() - 1)
    }

    pub(crate) fn search(
        &mut self,
        params: &GpuSearchParams,
        pred: &[Mv],
        rev: &[Mv],
        src: usize,
        reference: usize,
    ) -> Option<usize> {
        self.flush();
        self.frames[src].as_ref()?;
        self.frames[reference].as_ref()?;
        let programs = self.gpu.search_pair(
            Variant {
                shift: params.shift,
                fast_flags: params.fast_flags,
                ..Variant::new(params.width, params.height, params.satd)
            },
            params.rmax,
            &params.q,
            params.border,
        )?;
        let ticket = unsafe { self.enqueue_search(params, pred, rev, src, reference, programs) };
        if ticket.is_none() {
            unsafe { (self.gpu.cl.Finish)(self.unit.queue as Handle) };
        }
        ticket
    }

    unsafe fn launch_search(
        &mut self,
        m: &SearchMems,
        (blocks, border): (usize, usize),
        passes: usize,
        (program, border_program): (usize, usize),
        eight: bool,
        events: &[Handle],
    ) -> Option<()> {
        let per = if eight { 4 } else { 1 };
        let mut launches = Vec::new();
        for pass in 0..=passes {
            let name = if eight && pass > 0 {
                c"refine"
            } else {
                c"search"
            };
            launches.push(SearchLaunch {
                count: blocks,
                res: [m.res[(pass + 1) % 2], m.res[pass % 2]],
                dirty: [m.dirty[(pass + 1) % 2], m.dirty[pass % 2]],
                pass: pass as i32,
                q: m.q,
                kernel: (program, name),
            });
        }
        if border > 0 {
            launches.push(SearchLaunch {
                count: border,
                res: [m.res[passes % 2], m.res[(passes + 1) % 2]],
                dirty: m.dirty,
                pass: 0,
                q: m.q2,
                kernel: (border_program, c"search"),
            });
        }
        for (index, launch) in launches.into_iter().enumerate() {
            let SearchLaunch {
                count,
                res: [rin, rout],
                dirty: [din, dout],
                pass,
                q,
                kernel,
            } = launch;
            let (_, local) = unsafe { self.ckernel(kernel.0, kernel.1)? };
            if local < 32 {
                return None;
            }
            let groups = count.div_ceil(per * (local / 32));
            let mut strides = m.strides;
            strides[0] = if m.dirs > 1 { groups as i32 } else { i32::MAX };
            let args = [
                Arg::Mem(m.src[0]),
                Arg::Mem(m.src[1]),
                Arg::Mem(m.src[2]),
                Arg::Mem(m.reference[0]),
                Arg::Mem(m.reference[1]),
                Arg::Mem(m.reference[2]),
                Arg::Mem(q),
                Arg::Mem(m.pred),
                Arg::Mem(m.rev),
                Arg::Mem(rin),
                Arg::Mem(rout),
                Arg::Mem(m.cen),
                Arg::Mem(m.aux),
                Arg::Mem(m.out),
                Arg::Mem(din),
                Arg::Mem(dout),
                Arg::Int(pass),
                Arg::V8(strides),
            ];
            let waits: &[Handle] = if index == 0 { events } else { &[] };
            unsafe {
                self.launch(
                    kernel,
                    &args,
                    groups * m.dirs * local,
                    Some(local),
                    waits,
                    std::ptr::null_mut(),
                )?;
            }
        }
        Some(())
    }

    unsafe fn enqueue_search(
        &mut self,
        params: &GpuSearchParams,
        pred: &[Mv],
        rev: &[Mv],
        src: usize,
        reference: usize,
        programs: (usize, usize),
    ) -> Option<usize> {
        let cl = &self.gpu.cl;
        let blocks = pred.len();
        let total = blocks + params.border;
        unsafe {
            self.gpu.pinned(
                self.unit.queue,
                &mut self.unit.pinned[SEARCH_PIN + src],
                total * 16,
            )?
        };
        let (source_mems, target_mems) = (
            self.frames[src].as_ref()?.mems,
            self.frames[reference].as_ref()?.mems,
        );
        let events: Vec<Handle> = self.upload_events();
        let mut border_q = params.q;
        border_q[33] = 1;
        let q = self.hold(bytes(&params.q));
        let q2 = self.hold(bytes(&border_q));
        let q_mem = unsafe { self.write(|u| &mut u.search[src].q, q)? };
        let q2_mem = unsafe { self.write(|u| &mut u.search[src].q2, q2)? };
        let pred = self.hold(bytes(pred));
        let pred_mem = unsafe { self.write(|u| &mut u.search[src].pred, pred)? };
        let mut rev_rank = Vec::with_capacity(size_of_val(rev) + size_of_val(&params.rank[..]));
        rev_rank.extend_from_slice(bytes(rev));
        rev_rank.extend_from_slice(bytes(&params.rank));
        let rev_rank = self.hold_boxed(rev_rank.into());
        let rev_mem = unsafe { self.write(|u| &mut u.search[src].rev, rev_rank)? };
        let buffers = &mut self.unit.search[src];
        let res = [
            unsafe { self.gpu.buffer(&mut buffers.res[0], total * 16)? },
            unsafe { self.gpu.buffer(&mut buffers.res[1], total * 16)? },
        ];
        let aux = unsafe { self.gpu.buffer(&mut buffers.aux, total * 16)? };
        let cen = unsafe { self.gpu.buffer(&mut buffers.cen, total * 16)? };
        let out = unsafe { self.gpu.buffer(&mut buffers.out, total * 16)? };
        let dirty = [
            unsafe { self.gpu.buffer(&mut buffers.dirty[0], total)? },
            unsafe { self.gpu.buffer(&mut buffers.dirty[1], total)? },
        ];
        let mems = SearchMems {
            src: source_mems.map(|m| m as Handle),
            reference: target_mems.map(|m| m as Handle),
            q: q_mem,
            q2: q2_mem,
            pred: pred_mem,
            rev: rev_mem,
            res,
            aux,
            cen,
            out,
            dirty,
            dirs: 1,
            strides: [0; 8],
        };
        let queue = self.unit.queue as Handle;
        let mut done: Handle = std::ptr::null_mut();
        unsafe {
            self.launch_search(
                &mems,
                (blocks, params.border),
                if params.q[32] == 0 { params.sweeps } else { 0 },
                programs,
                params.width == 8 && params.height == 8,
                &events,
            )?;
        }
        let host = self.unit.pinned[SEARCH_PIN + src].host;
        if unsafe {
            (cl.EnqueueReadBuffer)(
                queue,
                out,
                CL_FALSE,
                0,
                total * 16,
                host as *mut c_void,
                0,
                std::ptr::null(),
                (&raw mut done).cast(),
            )
        } != CL_SUCCESS
        {
            unsafe { (cl.Finish)(queue) };
            return None;
        }
        self.pending.push(done as usize);
        self.tickets.push((SEARCH_PIN + src, total));
        Some(self.tickets.len() - 1)
    }

    pub(crate) fn release(&mut self) {
        if self.unit.0.is_some() {
            self.wait();
            unsafe { (self.gpu.cl.Finish)(self.unit.queue as Handle) };
            self.unit = Lease(None);
        }
    }

    pub(crate) fn wait(&mut self) -> bool {
        if self.unit.0.is_none() {
            return true;
        }
        let cl = &self.gpu.cl;
        let queue = self.unit.queue as Handle;
        unsafe { (cl.Flush)(queue) };
        let mut ok = true;
        for event in self.pending.drain(..) {
            let event = event as Handle;
            if ok && !unsafe { cl.wait_event(queue, event) } {
                ok = false;
            }
            unsafe { (cl.ReleaseEvent)(event) };
        }
        if !ok {
            unsafe { (cl.Finish)(self.unit.queue as Handle) };
            self.unit.chain_stale = true;
        }
        ok
    }

    pub(crate) fn take(&mut self, ticket: usize) -> Vec<[i32; 4]> {
        self.view(ticket).to_vec()
    }

    pub(crate) fn view(&self, ticket: usize) -> &[[i32; 4]] {
        let (slot, blocks) = self.tickets[ticket];
        if blocks == 0 {
            return &[];
        }
        let host = self.unit.pinned[slot].host as *const [i32; 4];
        unsafe { std::slice::from_raw_parts(host, blocks) }
    }
}

impl Drop for Session<'_, '_> {
    fn drop(&mut self) {
        if !self.pending.is_empty() {
            self.wait();
        }
        if self.unit.0.is_some() {
            unsafe { (self.gpu.cl.Finish)(self.unit.queue as Handle) };
        }
        let mut dropped = Vec::new();
        if let Ok(mut cache) = self.gpu.cache.lock() {
            for SessionFrame { entry, .. } in self.frames.iter().flatten() {
                let last = entry.uses.fetch_update(
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                    |uses| uses.checked_sub(1),
                );
                if last == Ok(1) {
                    let mut i = 0;
                    while i < cache.recent.len() {
                        if std::sync::Arc::ptr_eq(&cache.recent[i], entry) {
                            if let Some(removed) = cache.recent.remove(i) {
                                dropped.push(removed);
                            }
                        } else {
                            i += 1;
                        }
                    }
                }
            }
        }
        drop(dropped);
    }
}

unsafe impl Send for RefineGpu {}
unsafe impl Sync for RefineGpu {}

fn recalc_args(src: [Handle; 3], reference: [Handle; 3], rest: &[Arg]) -> Vec<Arg> {
    src.into_iter()
        .chain(reference)
        .map(Arg::Mem)
        .chain(rest.iter().copied())
        .collect()
}

fn frame_params(source: &Frame, target: &Frame) -> [i64; 16] {
    let mut head = [0; 16];
    head[0..3].copy_from_slice(&source.lengths);
    head[3..6].copy_from_slice(&source.pitches);
    head[6..9].copy_from_slice(&target.lengths);
    head[9..12].copy_from_slice(&target.pitches);
    head[12..14].copy_from_slice(&target.bases[..2]);
    head[14..16].copy_from_slice(&target.heights[..2]);
    head
}

fn compact_params(source: &Frame, target: &Frame, blocks: usize, geometry: [i32; 20]) -> [i64; 41] {
    let g = geometry.map(i64::from);
    let mut params = [0; 41];
    params[..16].copy_from_slice(&frame_params(source, target));
    params[17] = blocks as i64;
    params[18..30].copy_from_slice(&g[..12]);
    params[30..33].copy_from_slice(&source.bases);
    params[33..].copy_from_slice(&g[12..]);
    params
}

fn bytes<T: Copy>(values: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), size_of_val(values)) }
}

const SEARCH: &str = include_str!("search.cl");

const EXPAND: &str = r"
inline uchar exp_p0(__global const uchar *p0, long size, long j) {
    if (j < size) return p0[j];
    long k = j - size;
    return rhadd(p0[k], p0[k + 1]);
}

__kernel void expand(__global uchar *plane, int pitch, int height) {
    int x = (int)get_global_id(0) * 4;
    int y = (int)get_global_id(1);
    if (x >= pitch || y >= height) return;
    long p = (long)pitch;
    long size = p * (long)height;
    __global const uchar *p0 = plane;
    if (y > 0 && y < height - 1 && x + 4 <= pitch && (y < height - 2 || x + 4 < pitch)) {
        long i = (long)y * p + x;
        uchar4 a0 = vload4(0, p0 + i);
        uchar4 a1 = (uchar4)(a0.yzw, p0[i + 4]);
        uchar4 b0 = vload4(0, p0 + i + p);
        uchar4 b1 = (uchar4)(b0.yzw, p0[i + p + 4]);
        vstore4(rhadd(a0, a1), 0, plane + size + i);
        vstore4(rhadd(a0, b0), 0, plane + 2 * size + i);
        vstore4(rhadd(a0, b1), 0, plane + 3 * size + i);
        return;
    }
    if (y == 0 && height >= 2 && x + 4 <= pitch) {
        uchar4 a0 = vload4(0, p0 + x);
        uchar4 a1 = (uchar4)(a0.yzw, p0[x + 4]);
        vstore4(rhadd(a0, a1), 0, plane + size + x);
        vstore4(a0, 0, plane + 2 * size + x);
        vstore4(a1, 0, plane + 3 * size + x);
        return;
    }
    long row = (long)y * p;
    int end = min(x + 4, pitch);
    for (int cx = x; cx < end; cx++) {
        long i = row + cx;
        uchar c0 = p0[i];
        plane[size + i] = rhadd(c0, exp_p0(p0, size, i + 1));
        plane[2 * size + i] = y == 0 ? p0[cx] : rhadd(c0, exp_p0(p0, size, i + p));
        plane[3 * size + i] = y == 0 ? p0[cx + 1] : rhadd(c0, exp_p0(p0, size, i + p + 1));
    }
}
";

const COMPACT: &str = r"
#define LO(v) (((v) << 16) >> 16)
#define HI(v) ((v) >> 16)
#define CW (4 >> S)
#ifdef DEV
#define SEEDT int4
#define OVT int
#define SEED(i) ((int2)(seed[i].x, seed[i].y))
#else
#define SEEDT int2
#define OVT int2
#define SEED(i) seed[i]
#endif

inline int fetch(__global const uchar *data, long length, long index) {
    return (index >= 0 && index < length) ? (int)data[index] : 0;
}

inline long subpel(long base, long pitch, long height, int pel, int x, int y) {
    if (pel == 1) return base + (long)y * pitch + x;
    int bits = pel == 2 ? 1 : 2;
    int mask = pel == 2 ? 1 : 3;
    long index = (long)((x & mask) | ((y & mask) << bits));
    return base + (long)(y >> bits) * pitch + (x >> bits) + index * pitch * height;
}

inline uint had4_row(int4 v) {
    int a0 = v.x + v.y, a1 = v.z + v.w;
    int b0 = v.x - v.y, b1 = v.z - v.w;
    return (uint)(max(abs(a0), abs(a1)) + max(abs(b0), abs(b1)));
}

inline uint tile_cost4(int4 s0, int4 s1, int4 s2, int4 s3, __global const uchar *data, long length, long offset, long pitch) {
    int4 r0, r1, r2, r3;
    if (offset >= 0 && offset + 3 * pitch + 4 <= length) {
        r0 = s0 - convert_int4(vload4(0, data + offset));
        r1 = s1 - convert_int4(vload4(0, data + offset + pitch));
        r2 = s2 - convert_int4(vload4(0, data + offset + 2 * pitch));
        r3 = s3 - convert_int4(vload4(0, data + offset + 3 * pitch));
    } else {
        long o0 = offset, o1 = offset + pitch, o2 = offset + 2 * pitch, o3 = offset + 3 * pitch;
        r0 = s0 - (int4)(fetch(data, length, o0), fetch(data, length, o0 + 1), fetch(data, length, o0 + 2), fetch(data, length, o0 + 3));
        r1 = s1 - (int4)(fetch(data, length, o1), fetch(data, length, o1 + 1), fetch(data, length, o1 + 2), fetch(data, length, o1 + 3));
        r2 = s2 - (int4)(fetch(data, length, o2), fetch(data, length, o2 + 1), fetch(data, length, o2 + 2), fetch(data, length, o2 + 3));
        r3 = s3 - (int4)(fetch(data, length, o3), fetch(data, length, o3 + 1), fetch(data, length, o3 + 2), fetch(data, length, o3 + 3));
    }
#if SATD
    int4 a0 = r0 + r1, a1 = r2 + r3;
    int4 b0 = r0 - r1, b1 = r2 - r3;
    return had4_row(a0 + a1) + had4_row(a0 - a1) + had4_row(b0 + b1) + had4_row(b0 - b1);
#else
    uint4 t = abs(r0) + abs(r1) + abs(r2) + abs(r3);
    return t.x + t.y + t.z + t.w;
#endif
}

#if SATD && defined(SAD_GATED_SATD)
inline uint tile_sad4_only(int4 s0, int4 s1, int4 s2, int4 s3, __global const uchar *data, long length, long offset, long pitch) {
    int4 r0, r1, r2, r3;
    if (offset >= 0 && offset + 3 * pitch + 4 <= length) {
        r0 = s0 - convert_int4(vload4(0, data + offset));
        r1 = s1 - convert_int4(vload4(0, data + offset + pitch));
        r2 = s2 - convert_int4(vload4(0, data + offset + 2 * pitch));
        r3 = s3 - convert_int4(vload4(0, data + offset + 3 * pitch));
    } else {
        long o0 = offset, o1 = offset + pitch, o2 = offset + 2 * pitch, o3 = offset + 3 * pitch;
        r0 = s0 - (int4)(fetch(data, length, o0), fetch(data, length, o0 + 1), fetch(data, length, o0 + 2), fetch(data, length, o0 + 3));
        r1 = s1 - (int4)(fetch(data, length, o1), fetch(data, length, o1 + 1), fetch(data, length, o1 + 2), fetch(data, length, o1 + 3));
        r2 = s2 - (int4)(fetch(data, length, o2), fetch(data, length, o2 + 1), fetch(data, length, o2 + 2), fetch(data, length, o2 + 3));
        r3 = s3 - (int4)(fetch(data, length, o3), fetch(data, length, o3 + 1), fetch(data, length, o3 + 2), fetch(data, length, o3 + 3));
    }
    uint4 t = abs(r0) + abs(r1) + abs(r2) + abs(r3);
    return t.x + t.y + t.z + t.w;
}

inline uint tile_cost4_gated(int4 s0, int4 s1, int4 s2, int4 s3, __global const uchar *data, long length, long offset, long pitch, uint best_raw, uint *out_raw) {
    int4 r0, r1, r2, r3;
    if (offset >= 0 && offset + 3 * pitch + 4 <= length) {
        r0 = s0 - convert_int4(vload4(0, data + offset));
        r1 = s1 - convert_int4(vload4(0, data + offset + pitch));
        r2 = s2 - convert_int4(vload4(0, data + offset + 2 * pitch));
        r3 = s3 - convert_int4(vload4(0, data + offset + 3 * pitch));
    } else {
        long o0 = offset, o1 = offset + pitch, o2 = offset + 2 * pitch, o3 = offset + 3 * pitch;
        r0 = s0 - (int4)(fetch(data, length, o0), fetch(data, length, o0 + 1), fetch(data, length, o0 + 2), fetch(data, length, o0 + 3));
        r1 = s1 - (int4)(fetch(data, length, o1), fetch(data, length, o1 + 1), fetch(data, length, o1 + 2), fetch(data, length, o1 + 3));
        r2 = s2 - (int4)(fetch(data, length, o2), fetch(data, length, o2 + 1), fetch(data, length, o2 + 2), fetch(data, length, o2 + 3));
        r3 = s3 - (int4)(fetch(data, length, o3), fetch(data, length, o3 + 1), fetch(data, length, o3 + 2), fetch(data, length, o3 + 3));
    }
    uint4 t = abs(r0) + abs(r1) + abs(r2) + abs(r3);
    uint raw = t.x + t.y + t.z + t.w;
    *out_raw = raw;
    if (raw * 4u > best_raw * 5u) return 2147483647u;
    int4 a0 = r0 + r1, a1 = r2 + r3;
    int4 b0 = r0 - r1, b1 = r2 - r3;
    return had4_row(a0 + a1) + had4_row(a0 - a1) + had4_row(b0 + b1) + had4_row(b0 - b1);
}
#endif

inline uint tile_cost(const int *src, __global const uchar *data, long length, long offset, long pitch) {
    return tile_cost4(
        (int4)(src[0], src[1], src[2], src[3]),
        (int4)(src[4], src[5], src[6], src[7]),
        (int4)(src[8], src[9], src[10], src[11]),
        (int4)(src[12], src[13], src[14], src[15]),
        data, length, offset, pitch);
}

#if S
inline uint plane_cost(const int *src, __global const uchar *data, long length, long offset, long pitch) {
    uint total = 0;
    for (int x = 0; x < 2; x++) {
        total += abs(src[x] - fetch(data, length, offset + pitch + x));
        total += abs(src[2 + x] - fetch(data, length, offset + x));
    }
    return total;
}
#else
#define plane_cost tile_cost
#endif

inline int chroma_value(const int *su, const int *sv, __global const uchar *ru,
                        __global const uchar *rv, long lru, long lrv, long pru, long prv, long off) {
    uint u = plane_cost(su, ru, lru, off, pru);
    uint v = plane_cost(sv, rv, lrv, off, prv);
    return (int)((u + v) << (2 * S));
}

inline int outside(int v, int low, int high) {
    return v < low ? v - low : (v >= high ? v - high + 1 : 0);
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void recalc(__global const uchar *sy, __global const uchar *su, __global const uchar *sv,
            __global const uchar *ry, __global const uchar *ru, __global const uchar *rv,
            __constant long *p, __global const SEEDT *seed, __global uint2 *out,
            __global const OVT *overrides
#ifdef DEV
            , int seed_off, int out_off
#endif
            ) {
#ifdef DEV
    seed += seed_off;
    out += out_off;
#endif
    int block = (int)get_global_id(0);
    if (block >= (int)p[17]) return;
    int fw = (int)p[18], fh = (int)p[19], blk_x = (int)p[20], step_x = (int)p[21], step_y = (int)p[22];
    int radius = (int)p[23], bad_sad = (int)p[24], lambda = (int)p[25], diagonal = (int)p[26];
    int pnew = (int)p[27], pel = (int)p[28], count = (int)p[29];
    long lsy = p[0], lsu = p[1], lsv = p[2], psy = p[3], psu = p[4], psv = p[5];
    long lry = p[6], lru = p[7], lrv = p[8], pry = p[9], pru = p[10], prv = p[11];
    int bx = block % blk_x, by = block / blk_x;
    int x0 = bx * step_x, y0 = by * step_y;
    int cx = (int)p[33], cy = (int)p[34], norm = (int)p[35];
    int odd_x = (int)p[36], even_x = (int)p[37], odd_y = (int)p[38], even_y = (int)p[39], flat = (int)p[40];
    int ki = min(bx, 2 * cx - 1), kj = min(by, 2 * cy - 1);
    int off_x = -1 + 2 * (ki & 1), off_y = -1 + 2 * (kj & 1);
    int edge_x = ki == 0 || ki >= 2 * cx - 1, edge_y = kj == 0 || kj >= 2 * cy - 1;
    int near_x = ki / 2 + off_x, near_y = kj / 2 + off_y;
    int2 v1 = SEED(ki / 2 + (kj / 2) * cx), v2 = v1, v3 = v1, v4 = v1;
    if (edge_x && !edge_y) {
        v3 = v4 = SEED(ki / 2 + near_y * cx);
    } else if (!edge_x && edge_y) {
        v3 = v4 = SEED(near_x + (kj / 2) * cx);
    } else if (!edge_x && !edge_y) {
        v2 = SEED(near_x + (kj / 2) * cx);
        v3 = SEED(ki / 2 + near_y * cx);
        v4 = SEED(near_x + near_y * cx);
    }
    int tx, ty, vsad;
    if (flat) {
        tx = 9 * LO(v1.x) + 3 * LO(v2.x) + 3 * LO(v3.x) + LO(v4.x);
        ty = 9 * HI(v1.x) + 3 * HI(v2.x) + 3 * HI(v3.x) + HI(v4.x);
        vsad = 9 * v1.y + 3 * v2.y + 3 * v3.y + v4.y + 8;
    } else {
        int ax1 = off_x > 0 ? odd_x : even_x, ax2 = step_x * 4 - ax1;
        int ay1 = off_y > 0 ? odd_y : even_y, ay2 = step_y * 4 - ay1;
        int a11 = ax1 * ay1, a12 = ax1 * ay2, a21 = ax2 * ay1, a22 = ax2 * ay2;
        int norm_area = step_x * step_y;
        tx = (a11 * LO(v1.x) + a21 * LO(v2.x) + a12 * LO(v3.x) + a22 * LO(v4.x)) / norm_area;
        ty = (a11 * HI(v1.x) + a21 * HI(v2.x) + a12 * HI(v3.x) + a22 * HI(v4.x)) / norm_area;
        vsad = (a11 * v1.y + a21 * v2.y + a12 * v3.y + a22 * v4.y) / norm_area;
    }
    int px = ((int)(short)tx) >> norm, py = ((int)(short)ty) >> norm;
    px = (int)(short)px;
    py = (int)(short)py;
    vsad >>= 6;
    int sum = 0;
    long avg_at = p[30] + (long)y0 * psy + x0;
    if (avg_at >= 0 && avg_at + 3 * psy + 4 <= lsy) {
        int4 a = convert_int4(vload4(0, sy + avg_at))
               + convert_int4(vload4(0, sy + avg_at + psy))
               + convert_int4(vload4(0, sy + avg_at + 2 * psy))
               + convert_int4(vload4(0, sy + avg_at + 3 * psy));
        sum = a.x + a.y + a.z + a.w;
    } else {
        for (int y = 0; y < 4; y++)
            for (int x = 0; x < 4; x++) sum += fetch(sy, lsy, avg_at + (long)y * psy + x);
    }
    int average = sum >> 4;
    int best_x = px, best_y = py, bsad = vsad;
    if (bsad > bad_sad) {
        int min_x0 = -pel * x0, min_y0 = -pel * y0;
        int max_x0 = pel * (fw - x0 - 4), max_y0 = pel * (fh - y0 - 4);
        int dx = outside(px < 0 ? px - 2 : px + 2, min_x0, max_x0);
        int dy = outside(py < 0 ? py - 2 : py + 2, min_y0, max_y0);
        int pos_x = x0, pos_y = y0, cpos_x = x0 >> S, cpos_y = y0 >> S;
        int src_x = x0, src_y = y0, csrc_x = cpos_x, csrc_y = cpos_y;
        int low_x = min_x0, high_x = max_x0, low_y = min_y0, high_y = max_y0;
        if (dx != 0 || dy != 0) {
            pos_x = min(max(x0 - dx, 0), fw - 4);
            pos_y = min(max(y0 - dy, 0), fh - 4);
            dx = x0 - pos_x;
            dy = y0 - pos_y;
            cpos_x = (x0 >> S) - (dx >> S);
            cpos_y = (y0 >> S) - (dy >> S);
            src_x = pos_x; src_y = pos_y; csrc_x = cpos_x; csrc_y = cpos_y;
            low_x = min_x0 - min(dx, 0); high_x = max_x0 - max(dx, 0);
            low_y = min_y0 - min(dy, 0); high_y = max_y0 - max(dy, 0);
        } else if (count > 0) {
#ifdef DEV
            int first = overrides[block];
            if (first >= 0) {
#else
            int lo = 0, hi = count;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (overrides[mid].x < block) lo = mid + 1; else hi = mid;
            }
            if (lo < count && overrides[lo].x == block) {
                int first = overrides[lo].y;
#endif
                src_x = (first % blk_x) * step_x;
                src_y = (first / blk_x) * step_y;
                csrc_x = src_x >> S;
                csrc_y = src_y >> S;
            }
        }
        int4 sy0, sy1, sy2, sy3;
        long luma_at = p[30] + (long)src_y * psy + src_x;
        if (luma_at >= 0 && luma_at + 3 * psy + 4 <= lsy) {
            sy0 = convert_int4(vload4(0, sy + luma_at));
            sy1 = convert_int4(vload4(0, sy + luma_at + psy));
            sy2 = convert_int4(vload4(0, sy + luma_at + 2 * psy));
            sy3 = convert_int4(vload4(0, sy + luma_at + 3 * psy));
        } else {
            sy0 = (int4)(fetch(sy, lsy, luma_at), fetch(sy, lsy, luma_at + 1), fetch(sy, lsy, luma_at + 2), fetch(sy, lsy, luma_at + 3));
            long o1 = luma_at + psy, o2 = luma_at + 2 * psy, o3 = luma_at + 3 * psy;
            sy1 = (int4)(fetch(sy, lsy, o1), fetch(sy, lsy, o1 + 1), fetch(sy, lsy, o1 + 2), fetch(sy, lsy, o1 + 3));
            sy2 = (int4)(fetch(sy, lsy, o2), fetch(sy, lsy, o2 + 1), fetch(sy, lsy, o2 + 2), fetch(sy, lsy, o2 + 3));
            sy3 = (int4)(fetch(sy, lsy, o3), fetch(sy, lsy, o3 + 1), fetch(sy, lsy, o3 + 2), fetch(sy, lsy, o3 + 3));
        }
#ifndef NO_CHROMA
        int src_u[CW * CW], src_v[CW * CW];
        long u_at = p[31] + (long)csrc_y * psu + csrc_x, v_at = p[32] + (long)csrc_y * psv + csrc_x;
        for (int b = 0; b < CW * CW; b++) {
            src_u[b] = fetch(su, lsu, u_at + (long)(b / CW) * psu + b % CW);
            src_v[b] = fetch(sv, lsv, v_at + (long)(b / CW) * psv + b % CW);
        }
#endif
        int ref_x = pos_x * pel, ref_y = pos_y * pel, cref_x = cpos_x * pel, cref_y = cpos_y * pel;
#define LUMA(vx, vy) ((int)tile_cost4(sy0, sy1, sy2, sy3, ry, lry, subpel(p[12], pry, p[14], pel, ref_x + (vx), ref_y + (vy)), pry))
#ifdef NO_CHROMA
#define CHROMA(vx, vy) 0
#else
#define CHROMA(vx, vy) chroma_value(src_u, src_v, ru, rv, lru, lrv, pru, prv, subpel(p[13], pru, p[15], pel, cref_x + ((vx) >> S), cref_y + ((vy) >> S)))
#endif
        bsad = LUMA(px, py) + CHROMA(px, py);
        int min_cost = bsad;
#if SATD && defined(SAD_GATED_SATD)
        uint best_raw = tile_sad4_only(sy0, sy1, sy2, sy3, ry, lry, subpel(p[12], pry, p[14], pel, ref_x + px, ref_y + py), pry);
#endif
        int min_x = max(px - radius, low_x), max_x = min(px + radius, high_x - 1);
        int min_y = max(py - radius, low_y), max_y = min(py + radius, high_y - 1);
#ifdef EARLY_EXIT
        if (bsad > 16 && min_x <= max_x && min_y <= max_y) {
#else
        if (min_x <= max_x && min_y <= max_y) {
#endif
            for (int vy = min_y; vy <= max_y; vy++) {
                int dy = py - vy;
                uint dy2 = (uint)dy * (uint)dy;
                int luma_x = min_x;
                for (int vx = min_x; vx <= max_x; vx++) {
                    int dx = px - vx;
                    int cost = (int)((uint)lambda * ((uint)dx * (uint)dx + dy2)) >> 8;
                    if (cost >= min_cost) continue;
                    int at = pel == 1 ? luma_x : vx;
                    if (pel == 1) luma_x++;
#if SATD && defined(SAD_GATED_SATD)
                    uint cand_raw = 0;
                    uint sad_u = tile_cost4_gated(sy0, sy1, sy2, sy3, ry, lry, subpel(p[12], pry, p[14], pel, ref_x + at, ref_y + vy), pry, best_raw, &cand_raw);
                    if (sad_u == 2147483647u) continue;
                    int sad = (int)sad_u;
#else
                    int sad = LUMA(at, vy);
#endif
                    cost = (int)((uint)cost + (uint)sad + (uint)(((int)((uint)pnew * (uint)sad)) >> 8));
                    if (cost >= min_cost) continue;
                    int uv = CHROMA(vx, vy);
                    cost = (int)((uint)cost + (uint)uv + (uint)(((int)((uint)pnew * (uint)uv)) >> 8));
                    if (cost >= min_cost) continue;
                    best_x = vx;
                    best_y = vy;
                    bsad = sad + uv;
                    min_cost = cost;
#if SATD && defined(SAD_GATED_SATD)
                    best_raw = cand_raw;
#endif
                }
            }
        }
    }
    int mx = (int)(short)best_x, my = (int)(short)best_y;
    int relative = (abs(mx) + abs(my)) * 100 / diagonal;
    int score = bsad;
    if (relative > 50) {
        score = (int)((uint)bsad * 20u);
    } else if (relative > 15) {
        score = (int)((uint)bsad + (uint)((int)((uint)bsad * (uint)(relative - 15)) / 35 * 9));
    }
    out[block] = (uint2)(((uint)mx << 16) + (uint)my, (uint)((score & 0xFFFFFF) + (average << 24)));
}
";

const KERNEL: &str = r"
#define NONE_V (-2147483647 - 1)
#define LO(v) (((v) << 16) >> 16)
#define HI(v) ((v) >> 16)
#define MAX_SLOTS 49

inline int fetch(__global const uchar *data, long length, long index) {
    return (index >= 0 && index < length) ? (int)data[index] : 0;
}

inline long subpel(long base, long pitch, long height, int pel, int x, int y) {
    if (pel == 1) return base + (long)y * pitch + x;
    int bits = pel == 2 ? 1 : 2;
    int mask = pel == 2 ? 1 : 3;
    long index = (long)((x & mask) | ((y & mask) << bits));
    return base + (long)(y >> bits) * pitch + (x >> bits) + index * pitch * height;
}

inline uint had4_row_k(int4 v) {
    int a0 = v.x + v.y, a1 = v.z + v.w;
    int b0 = v.x - v.y, b1 = v.z - v.w;
    return (uint)(max(abs(a0), abs(a1)) + max(abs(b0), abs(b1)));
}

inline uint tile_cost(__local const uchar *src, int spitch, __global const uchar *data, long length,
                      long offset, long pitch) {
    int4 r0, r1, r2, r3;
    int4 s0 = (int4)(src[0], src[1], src[2], src[3]);
    int4 s1 = (int4)(src[spitch], src[spitch + 1], src[spitch + 2], src[spitch + 3]);
    int4 s2 = (int4)(src[2 * spitch], src[2 * spitch + 1], src[2 * spitch + 2], src[2 * spitch + 3]);
    int4 s3 = (int4)(src[3 * spitch], src[3 * spitch + 1], src[3 * spitch + 2], src[3 * spitch + 3]);
    if (offset >= 0 && offset + 3 * pitch + 4 <= length) {
        r0 = s0 - convert_int4(vload4(0, data + offset));
        r1 = s1 - convert_int4(vload4(0, data + offset + pitch));
        r2 = s2 - convert_int4(vload4(0, data + offset + 2 * pitch));
        r3 = s3 - convert_int4(vload4(0, data + offset + 3 * pitch));
    } else {
        long o0 = offset, o1 = offset + pitch, o2 = offset + 2 * pitch, o3 = offset + 3 * pitch;
        r0 = s0 - (int4)(fetch(data, length, o0), fetch(data, length, o0 + 1), fetch(data, length, o0 + 2), fetch(data, length, o0 + 3));
        r1 = s1 - (int4)(fetch(data, length, o1), fetch(data, length, o1 + 1), fetch(data, length, o1 + 2), fetch(data, length, o1 + 3));
        r2 = s2 - (int4)(fetch(data, length, o2), fetch(data, length, o2 + 1), fetch(data, length, o2 + 2), fetch(data, length, o2 + 3));
        r3 = s3 - (int4)(fetch(data, length, o3), fetch(data, length, o3 + 1), fetch(data, length, o3 + 2), fetch(data, length, o3 + 3));
    }
#if SATD
    int4 a0 = r0 + r1, a1 = r2 + r3;
    int4 b0 = r0 - r1, b1 = r2 - r3;
    return had4_row_k(a0 + a1) + had4_row_k(a0 - a1) + had4_row_k(b0 + b1) + had4_row_k(b0 - b1);
#else
    uint4 t = abs(r0) + abs(r1) + abs(r2) + abs(r3);
    return t.x + t.y + t.z + t.w;
#endif
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void recalc(__global const uchar *sy, __global const uchar *su, __global const uchar *sv,
            __global const uchar *ry, __global const uchar *ru, __global const uchar *rv,
            __constant long *p, __global const int *records, __global int4 *bests) {
    __local uchar src_luma[W * H];
    __local uchar src_u[(W >> S) * (H >> S)];
    __local uchar src_v[(W >> S) * (H >> S)];
    __local uint acc_luma[MAX_SLOTS], acc_u[MAX_SLOTS], acc_v[MAX_SLOTS];
    __local int sum_average;
    int block = (int)get_group_id(0);
    int lid = get_local_id(0);
    int slots = (int)p[17];
    int pnew = (int)p[19], pel = (int)p[20];
    long lsy = p[0], lsu = p[1], lsv = p[2], psy = p[3], psu = p[4], psv = p[5];
    long lry = p[6], lru = p[7], lrv = p[8], pry = p[9], pru = p[10], prv = p[11];
    __global const int *r = records + block * RECORD;
    int flags = r[11] & 3;
    int negative = (flags & 2) != 0, bad = (flags & 1) != 0;
    int bw = negative ? W / 2 : W, bh = negative ? H / 2 : H;
    int cw = W >> S, ch = H >> S;
    if (lid == 0) sum_average = 0;
    for (int i = lid; i < MAX_SLOTS; i += 64) {
        acc_luma[i] = 0;
        acc_u[i] = 0;
        acc_v[i] = 0;
    }
    int full = r[0], overlay = r[1], us = r[2], vs = r[3];
    for (int b = lid; b < bw * bh; b += 64) {
        int value = 0;
        if (overlay != NONE_V && b < (W / 2) * (H / 2)) {
            value = fetch(sy, lsy, overlay + (long)(b / (W / 2)) * psy + b % (W / 2));
        } else if (full != NONE_V) {
            value = fetch(sy, lsy, full + (long)(b / W) * psy + b % W);
        }
        src_luma[b] = (uchar)value;
    }
#ifndef NO_CHROMA
    if (!negative) {
        for (int b = lid; b < cw * ch; b += 64) {
            int y = b / cw, x = b % cw;
            src_u[b] = us == NONE_V ? 0 : (uchar)fetch(su, lsu, us + (long)y * psu + x);
            src_v[b] = vs == NONE_V ? 0 : (uchar)fetch(sv, lsv, vs + (long)y * psv + x);
        }
    }
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
    if (r[4] != NONE_V) {
        int part = 0;
        for (int b = lid; b < bw * bh; b += 64)
            part += fetch(sy, lsy, r[4] + (long)(b / bw) * psy + b % bw);
        atomic_add(&sum_average, part);
    }
    int min_x = LO(r[8]), max_x = HI(r[8]), min_y = LO(r[9]), max_y = HI(r[9]);
    int ww = max_x - min_x + 1, wh = max_y - min_y + 1;
    int px = LO(r[7]), py = HI(r[7]);
    int luma_tiles = (bw / 4) * (bh / 4);
#ifdef NO_CHROMA
    int chroma_tiles = 0;
#else
    int chroma_tiles = negative ? 0 : (cw / 4) * (ch / 4);
#endif
    int per_slot = luma_tiles + 2 * chroma_tiles;
    if (bad) {
        for (int task = lid; task < slots * per_slot; task += 64) {
            int slot = task / per_slot, t = task % per_slot;
            int vx, vy;
            if (slot == 0) {
                vx = px;
                vy = py;
            } else {
                int c = slot - 1;
                if (ww <= 0 || wh <= 0 || c >= ww * wh) continue;
                vx = min_x + c % ww;
                vy = min_y + c / ww;
            }
            if (t < luma_tiles) {
                int tx = (t % (bw / 4)) * 4, ty = (t / (bw / 4)) * 4;
                long off = subpel(p[12], pry, p[14], pel, LO(r[5]) + vx, HI(r[5]) + vy);
                uint cost = tile_cost(src_luma + ty * bw + tx, bw, ry, lry,
                                      off + (long)ty * pry + tx, pry);
                atomic_add(&acc_luma[slot], cost);
            } else {
                int k = t - luma_tiles;
                int plane = k / chroma_tiles;
                k %= chroma_tiles;
                int tx = (k % (cw / 4)) * 4, ty = (k / (cw / 4)) * 4;
                long off = subpel(p[13], pru, p[15], pel, LO(r[6]) + (vx >> S), HI(r[6]) + (vy >> S));
                if (plane == 0) {
                    atomic_add(&acc_u[slot], tile_cost(src_u + ty * cw + tx, cw, ru, lru,
                                                       off + (long)ty * pru + tx, pru));
                } else {
                    atomic_add(&acc_v[slot], tile_cost(src_v + ty * cw + tx, cw, rv, lrv,
                                                       off + (long)ty * prv + tx, prv));
                }
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid != 0) return;
    int average = 0;
    if (r[4] != NONE_V && bh >= 4) average = sum_average >> (31 - clz(bw * bh));
    int bx = px, by = py, bsad = r[10];
    if (bad) {
#define LUMA(s) ((int)acc_luma[s])
#define CHROMA(s) ((int)((acc_u[s] + acc_v[s]) << (2 * S)))
        bsad = (int)((uint)LUMA(0) + (uint)CHROMA(0));
        int min_cost = bsad;
        uint lambda = (uint)(r[11] >> 2);
        if (ww > 0 && wh > 0) {
            for (int vy = min_y; vy <= max_y; vy++) {
                int row = 1 + (vy - min_y) * ww;
                int dy = py - vy;
                uint dy2 = (uint)dy * (uint)dy;
                int luma_x = min_x;
                for (int vx = min_x; vx <= max_x; vx++) {
                    int dx = px - vx;
                    int cost = (int)(lambda * ((uint)dx * (uint)dx + dy2)) >> 8;
                    if (cost >= min_cost) continue;
                    int at = pel == 1 ? luma_x : vx;
                    if (pel == 1) luma_x++;
                    int sad = LUMA(row + (at - min_x));
                    cost = (int)((uint)cost + (uint)sad + (uint)(((int)((uint)pnew * (uint)sad)) >> 8));
                    if (cost >= min_cost) continue;
                    int uv = CHROMA(row + (vx - min_x));
                    cost = (int)((uint)cost + (uint)uv + (uint)(((int)((uint)pnew * (uint)uv)) >> 8));
                    if (cost >= min_cost) continue;
                    bx = vx;
                    by = vy;
                    bsad = (int)((uint)sad + (uint)uv);
                    min_cost = cost;
                }
            }
        }
    }
    if (negative) bsad = (int)((uint)bsad * 3u);
    bests[block] = (int4)(bx, by, bsad, average);
}
";
