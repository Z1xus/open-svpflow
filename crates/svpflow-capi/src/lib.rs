#![allow(clippy::missing_safety_doc)]

mod host;

use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use host::{Frame, Host, Map, Need, Node, Pending, Read, Release, Render, Value};
use svpflow_core::params;
use svpflow_host::hardware::{DeviceInfo, deduplicated_ranked};
use svpflow_host::opencl::OpenCl;
use svpflow_host::vs3;

const FORMATS: [i32; 6] = [
    vs3::PF_YUV420P8,
    vs3::PF_YUV444P8,
    vs3::PF_YUV420P10,
    vs3::PF_YUV420P16,
    vs3::PF_YUV444P16,
    vs3::PF_YUV444P10,
];

const GPU_AVAILABLE: u32 = 1 << 0;
const GPU_COMPILER: u32 = 1 << 1;
const GPU_IMAGES: u32 = 1 << 2;
const GPU_UUID: u32 = 1 << 3;
const GPU_PCI: u32 = 1 << 4;

#[repr(C)]
pub struct GpuInfo {
    size: u32,
    index: i32,
    vendor_id: u32,
    compute_units: u32,
    unified_memory: i32,
    flags: u32,
    name: [c_char; 256],
    driver: [c_char; 128],
    uuid: [u8; 16],
    pci: [u32; 4],
}

#[repr(C)]
pub struct VideoInfo {
    format: i32,
    width: i32,
    height: i32,
    fps_num: i64,
    fps_den: i64,
    num_frames: i32,
}

pub struct Context(Arc<Host>);

pub struct Clip {
    node: Arc<Node>,
    ahead: Mutex<(i32, VecDeque<(i32, Pending)>)>,
    end: AtomicI32,
}

thread_local! {
    static ERROR: RefCell<CString> = RefCell::default();
    static CALLBACK: Cell<bool> = const { Cell::new(false) };
}

fn fail<T>(message: impl Into<Vec<u8>>) -> *mut T {
    let message = CString::new(message).unwrap_or_default();
    CALLBACK.set(
        message.as_c_str() == host::SOURCE_FAILED || message.as_c_str() == host::RENDER_FAILED,
    );
    ERROR.with(|error| *error.borrow_mut() = message);
    std::ptr::null_mut()
}

fn clip(node: Arc<Node>) -> *mut Clip {
    let end = AtomicI32::new(node.info().num_frames - 1);
    Box::into_raw(Box::new(Clip {
        node,
        ahead: Mutex::default(),
        end,
    }))
}

unsafe fn text(value: *const c_char) -> CString {
    if value.is_null() {
        return c"{}".to_owned();
    }
    let text = unsafe { CStr::from_ptr(value) };
    if text.to_bytes().is_empty() {
        c"{}".to_owned()
    } else {
        text.to_owned()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn osvp_error() -> *const c_char {
    ERROR.with(|error| error.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn osvp_error_callback() -> i32 {
    i32::from(CALLBACK.get())
}

static CONTEXTS: Mutex<usize> = Mutex::new(0);

#[unsafe(no_mangle)]
pub extern "C" fn osvp_set_threads(count: i32) {
    host::set_threads(usize::try_from(count).unwrap_or(0));
}

fn copy_cstr<const N: usize>(dst: &mut [c_char; N], text: &str) {
    dst.fill(0);
    let limit = N.saturating_sub(1);
    let mut end = text.len().min(limit);
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    for (slot, &byte) in dst.iter_mut().zip(text.as_bytes()[..end].iter()) {
        #[allow(clippy::cast_possible_wrap)]
        {
            *slot = if byte == 0 { b' ' } else { byte } as c_char;
        }
    }
}

fn detected_gpus() -> &'static [DeviceInfo] {
    static GPUS: OnceLock<Vec<DeviceInfo>> = OnceLock::new();
    GPUS.get_or_init(|| {
        let Ok(cl) = (unsafe { OpenCl::load() }) else {
            return Vec::new();
        };
        let all = unsafe { cl.gpu_devices() };
        deduplicated_ranked(&all).into_iter().cloned().collect()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn osvp_cl_context() -> *mut c_void {
    svpflow_host::context::any_shared()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_gpu_info(index: i32, out: *mut GpuInfo) -> i32 {
    let gpus = detected_gpus();
    if out.is_null() {
        return i32::try_from(gpus.len()).unwrap_or(0);
    }
    let expected = u32::try_from(size_of::<GpuInfo>()).unwrap_or(u32::MAX);
    let given = unsafe { (*out).size };
    if given != 0 && given < expected {
        return 0;
    }
    let Some(info) = usize::try_from(index).ok().and_then(|i| gpus.get(i)) else {
        return 0;
    };
    let mut flags = 0;
    if info.available {
        flags |= GPU_AVAILABLE;
    }
    if info.compiler_available {
        flags |= GPU_COMPILER;
    }
    if info.image_support {
        flags |= GPU_IMAGES;
    }
    let uuid = if let Some(uuid) = info.uuid {
        flags |= GPU_UUID;
        uuid
    } else {
        [0; 16]
    };
    let pci = if let Some(pci) = info.pci {
        flags |= GPU_PCI;
        pci
    } else {
        [0; 4]
    };
    let mut result = GpuInfo {
        size: expected,
        index: i32::try_from(info.raw_index).unwrap_or(-1),
        vendor_id: info.vendor_id,
        compute_units: info.compute_units.unwrap_or(0),
        unified_memory: match info.unified_memory {
            Some(false) => 0,
            Some(true) => 1,
            None => -1,
        },
        flags,
        name: [0; 256],
        driver: [0; 128],
        uuid,
        pci,
    };
    copy_cstr(&mut result.name, &info.name);
    copy_cstr(&mut result.driver, &info.driver);
    unsafe { *out = result };
    1
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_create(plugin_dir: *const c_char) -> *mut Context {
    let directory = unsafe { plugin_dir.as_ref() }.map(|directory| {
        unsafe { CStr::from_ptr(directory) }
            .to_string_lossy()
            .into_owned()
    });
    let directory = directory.as_deref().map(std::path::Path::new);
    // counted first, so a destroy cannot stop the host
    *CONTEXTS.lock().unwrap_or_else(PoisonError::into_inner) += 1;
    match Host::new(directory) {
        Ok(host) => Box::into_raw(Box::new(Context(host))),
        Err(error) => {
            release();
            fail(error)
        }
    }
}

// unlocked while a context drops, it waits for the workers
fn release() {
    let mut contexts = CONTEXTS.lock().unwrap_or_else(PoisonError::into_inner);
    *contexts -= 1;
    if *contexts == 0 {
        host::stop();
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_destroy(context: *mut Context) {
    if !context.is_null() {
        drop(unsafe { Box::from_raw(context) });
        release();
    }
}

unsafe fn info(info: *const VideoInfo) -> Result<vs3::VideoInfo, &'static str> {
    let info = unsafe { &*info };
    let format = usize::try_from(info.format)
        .ok()
        .and_then(|format| FORMATS.get(format))
        .and_then(|&id| vs3::preset(id));
    let Some(format) = format else {
        return Err("unknown format");
    };
    if info.width <= 0
        || info.height <= 0
        || info.num_frames <= 0
        || info.fps_num <= 0
        || info.fps_den <= 0
    {
        return Err("the size, the frame rate and the frame count must be positive");
    }
    Ok(vs3::VideoInfo {
        format: vs3::intern(format).cast(),
        fps_num: info.fps_num,
        fps_den: info.fps_den,
        width: info.width,
        height: info.height,
        num_frames: info.num_frames,
        flags: 0,
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_source(
    context: *const Context,
    info: *const VideoInfo,
    read: Read,
    release: Option<Release>,
    user: *mut c_void,
) -> *mut Clip {
    match unsafe { self::info(info) } {
        Ok(info) => clip(unsafe { &*context }.0.source(info, read, release, user)),
        Err(error) => fail(error),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_map(
    context: *const Context,
    info: *const VideoInfo,
    input: *const Clip,
    need: Need,
    render: Render,
    release: Option<Release>,
    user: *mut c_void,
) -> *mut Clip {
    let input = Arc::clone(unsafe { &(*input).node });
    match unsafe { self::info(info) } {
        Ok(info) => clip(
            unsafe { &*context }
                .0
                .map(info, input, need, render, release, user),
        ),
        Err(error) => fail(error),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_map_parallelism(clip: *const Clip, count: i32) {
    if let Ok(limit) = usize::try_from(count)
        && limit > 0
    {
        unsafe { &*clip }.node.map_parallelism(limit);
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_map_pass(
    context: *const Context,
    info: *const VideoInfo,
    input: *const Clip,
    need: Need,
    render: Render,
    release: Option<Release>,
    user: *mut c_void,
) -> *mut Clip {
    unsafe { osvp_map(context, info, input, need, render, release, user) }
}

unsafe extern "C" fn same_index(_: *mut c_void, n: i32, index: *mut i32) -> i32 {
    unsafe { *index = n };
    1
}

unsafe extern "C" fn reduce_depth(
    user: *mut c_void,
    _: i32,
    frames: *const *const Frame,
    _: i32,
    planes: *const *mut u8,
    strides: *const isize,
) -> i32 {
    let source = unsafe { &**frames };
    let info = unsafe { &*user.cast::<Node>() }.info();
    let format = unsafe { &*info.format.cast::<vs3::Format>() };
    for (index, plane) in (0..3).enumerate() {
        let shift_w = if plane == 0 { 0 } else { format.sub_sampling_w };
        let shift_h = if plane == 0 { 0 } else { format.sub_sampling_h };
        let width = usize::try_from(info.width >> shift_w).unwrap_or_default();
        let height = usize::try_from(info.height >> shift_h).unwrap_or_default();
        let src = source.read(plane);
        let pitch = source.stride(plane);
        let dst = unsafe { *planes.add(index) };
        let stride = unsafe { *strides.add(index) }.unsigned_abs();
        let down = format.bits_per_sample - 8;
        for y in 0..height {
            let from = unsafe { std::slice::from_raw_parts(src.add(y * pitch), width * 2) };
            let to = unsafe { std::slice::from_raw_parts_mut(dst.add(y * stride), width) };
            for (d, &v) in to.iter_mut().zip(from.as_chunks::<2>().0) {
                *d = u8::try_from(u16::from_ne_bytes(v) >> down).unwrap_or(u8::MAX);
            }
        }
    }
    0
}

fn motion_source(host: &Arc<Host>, source: &Arc<Node>) -> Arc<Node> {
    let mut info = source.info();
    let format = unsafe { &*info.format.cast::<vs3::Format>() };
    if format.bits_per_sample <= 8 {
        return Arc::clone(source);
    }
    let id = if format.sub_sampling_w == 0 {
        vs3::PF_YUV444P8
    } else {
        vs3::PF_YUV420P8
    };
    info.format = vs3::intern(vs3::preset(id).unwrap()).cast();
    host.map(
        info,
        Arc::clone(source),
        same_index,
        reduce_depth,
        None,
        Arc::as_ptr(source).cast_mut().cast(),
    )
}

fn skip_ws_and_comments(bytes: &[u8], mut pos: usize) -> usize {
    loop {
        while matches!(bytes.get(pos), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            pos += 1;
        }
        if bytes.get(pos..pos + 2) == Some(b"//") {
            pos += 2;
            while !matches!(bytes.get(pos), None | Some(b'\n' | b'\r')) {
                pos += 1;
            }
        } else if bytes.get(pos..pos + 2) == Some(b"/*") {
            pos += 2;
            while bytes.get(pos..pos + 2) != Some(b"*/") {
                if pos >= bytes.len() {
                    return pos;
                }
                pos += 1;
            }
            pos += 2;
        } else {
            return pos;
        }
    }
}

fn inject_fields(text: &CString, fields: &[String]) -> CString {
    if fields.is_empty() {
        return text.clone();
    }
    let bytes = text.as_bytes();
    let open = skip_ws_and_comments(bytes, 0);
    let joined = fields.join(",");
    if bytes.get(open) != Some(&b'{') {
        return CString::new(format!("{{{joined}}}")).unwrap_or_else(|_| text.clone());
    }
    let next = skip_ws_and_comments(bytes, open + 1);
    let empty = bytes.get(next) == Some(&b'}');
    let mut out = Vec::with_capacity(bytes.len() + joined.len() + 1);
    out.extend_from_slice(&bytes[..next]);
    out.extend_from_slice(joined.as_bytes());
    if !empty {
        out.push(b',');
    }
    out.extend_from_slice(&bytes[next..]);
    CString::new(out).unwrap_or_else(|_| text.clone())
}

fn sync_gpu_options(analyse_text: &CString, smooth_text: &CString) -> (CString, CString) {
    let Ok(analyse_val) = params::parse(analyse_text.as_bytes()) else {
        return (analyse_text.clone(), smooth_text.clone());
    };
    let Ok(smooth_val) = params::parse(smooth_text.as_bytes()) else {
        return (analyse_text.clone(), smooth_text.clone());
    };
    let mut to_analyse = Vec::new();
    let mut to_smooth = Vec::new();
    if !analyse_val.has(&["gpuid"])
        && let Ok(sel) = smooth_val.gpu_selection()
        && let Some(field) = sel.format_opt()
    {
        to_analyse.push(field);
    }
    if !smooth_val.has(&["gpuid"])
        && let Ok(sel) = analyse_val.gpu_selection()
        && let Some(field) = sel.format_opt()
    {
        to_smooth.push(field);
    }
    if !analyse_val.has(&["gpu_stripe"])
        && smooth_val.has(&["gpu_stripe"])
        && let Ok(stripe) = smooth_val.gpu_stripe()
    {
        to_analyse.push(format!("gpu_stripe:{stripe}"));
    }
    if !smooth_val.has(&["gpu_stripe"])
        && analyse_val.has(&["gpu_stripe"])
        && let Ok(stripe) = analyse_val.gpu_stripe()
    {
        to_smooth.push(format!("gpu_stripe:{stripe}"));
    }
    (
        inject_fields(analyse_text, &to_analyse),
        inject_fields(smooth_text, &to_smooth),
    )
}

unsafe fn vectors(
    host: &Arc<Host>,
    source: &Arc<Node>,
    super_opt: *const c_char,
    analyse_opt: *const c_char,
    smooth_opt: *const c_char,
    half: bool,
    render: bool,
) -> Result<Map, CString> {
    let missing = || c"the plugin returned no clip".to_owned();
    let call = |name: &CStr, values: Vec<(&CStr, Value)>| {
        let mut input = Map::default();
        for (key, value) in values {
            input.set(key, value);
        }
        host.invoke(name, &input)
    };
    let clip = |node: &Arc<Node>| Value::Node(Arc::clone(node));
    let super_text = unsafe { text(super_opt) };
    let (analyse_text, smooth_text) =
        sync_gpu_options(&unsafe { text(analyse_opt) }, &unsafe { text(smooth_opt) });
    let motion = motion_source(host, source);
    let analysed = if half {
        call(
            c"Halve",
            vec![
                (c"clip", clip(&motion)),
                (c"opt", Value::Data(super_text.clone())),
            ],
        )?
        .node(c"clip")
        .ok_or_else(missing)?
    } else {
        Arc::clone(&motion)
    };
    let options = Value::Data(super_text);
    let mut supers = call(
        c"Super",
        vec![(c"clip", clip(&analysed)), (c"opt", options)],
    )?;
    let sdata = supers.int(c"data").ok_or_else(missing)?;
    let mut found = call(
        c"Analyse",
        vec![
            (c"clip", clip(&supers.node(c"clip").ok_or_else(missing)?)),
            (c"sdata", Value::Int(sdata)),
            (c"src", clip(&analysed)),
            (c"opt", Value::Data(analyse_text)),
        ],
    )?;
    if half {
        found = call(
            c"DoubleVectors",
            vec![
                (c"clip", clip(&found.node(c"clip").ok_or_else(missing)?)),
                (
                    c"vdata",
                    Value::Int(found.int(c"data").ok_or_else(missing)?),
                ),
            ],
        )?;
        if render {
            let gpu = (sdata >> 48) & 0xFF;
            let options = if gpu == 1 {
                c"{pel:1,lean:true,gpu:1}".to_owned()
            } else {
                CString::new(format!("{{pel:1,gpu:{gpu}}}")).unwrap_or_default()
            };
            supers = call(
                c"Super",
                vec![(c"clip", clip(&motion)), (c"opt", Value::Data(options))],
            )?;
        }
    }
    let mut input = Map::default();
    input.set(c"clip", clip(if render { source } else { &motion }));
    if render && !Arc::ptr_eq(&motion, source) {
        input.set(c"src", clip(&motion));
    }
    if render {
        input.set(c"super", clip(&supers.node(c"clip").ok_or_else(missing)?));
        input.set(
            c"sdata",
            Value::Int(supers.int(c"data").ok_or_else(missing)?),
        );
    }
    input.set(c"vectors", clip(&found.node(c"clip").ok_or_else(missing)?));
    input.set(
        c"vdata",
        Value::Int(found.int(c"data").ok_or_else(missing)?),
    );
    input.set(c"opt", Value::Data(smooth_text));
    Ok(input)
}

fn finish(host: &Arc<Host>, name: &CStr, input: Result<Map, CString>) -> *mut Clip {
    let output = input.and_then(|input| host.invoke(name, &input));
    match output.as_ref().map(|output| output.node(c"clip")) {
        Ok(Some(node)) => clip(node),
        Ok(None) => fail("the plugin returned no clip"),
        Err(error) => fail(error.as_bytes()),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_smooth_fps(
    context: *const Context,
    source: *const Clip,
    super_opt: *const c_char,
    analyse_opt: *const c_char,
    smooth_opt: *const c_char,
    half_analysis: i32,
) -> *mut Clip {
    let (host, source) = unsafe { (&(*context).0, &(*source).node) };
    let half = half_analysis != 0;
    let input = unsafe { vectors(host, source, super_opt, analyse_opt, smooth_opt, half, true) };
    finish(host, c"SmoothFps", input)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_smooth_fps_blend(
    context: *const Context,
    source: *const Clip,
    super_opt: *const c_char,
    analyse_opt: *const c_char,
    smooth_opt: *const c_char,
    half_analysis: i32,
    weights: *const f64,
    weight_count: i32,
    fps_num: i64,
    fps_den: i64,
    gamma: f64,
) -> *mut Clip {
    let (host, source) = unsafe { (&(*context).0, &(*source).node) };
    let weights = match usize::try_from(weight_count) {
        Ok(count) if count > 0 && !weights.is_null() => unsafe {
            std::slice::from_raw_parts(weights, count)
        },
        _ => &[],
    };
    let half = half_analysis != 0;
    let input = unsafe { vectors(host, source, super_opt, analyse_opt, smooth_opt, half, true) }
        .map(|mut input| {
            for &weight in weights {
                input.set(c"weights", Value::Float(weight));
            }
            input.set(c"fpsnum", Value::Int(fps_num));
            input.set(c"fpsden", Value::Int(fps_den));
            input.set(c"gamma", Value::Float(gamma));
            input
        });
    finish(host, c"SmoothFpsBlend", input)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_still(
    context: *const Context,
    clip: *const Clip,
    source: *const Clip,
    limit: f64,
    edge: f64,
    tolerance: f64,
) -> *mut Clip {
    let (host, clip, source) = unsafe { (&(*context).0, &(*clip).node, &(*source).node) };
    let mut input = Map::default();
    input.set(c"clip", Value::Node(Arc::clone(clip)));
    input.set(c"source", Value::Node(Arc::clone(source)));
    for (key, value) in [
        (c"limit", limit),
        (c"edge", edge),
        (c"tolerance", tolerance),
    ] {
        if value >= 0.0 {
            input.set(key, Value::Float(value));
        }
    }
    finish(host, c"Still", Ok(input))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_mask_create(pixels: *const u8, width: i32, height: i32) -> i64 {
    match host::mask(pixels, width, height) {
        0 => {
            fail::<()>("the mask could not be made");
            0
        }
        id => id,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn osvp_mask_free(mask: i64) {
    host::unmask(mask);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_hold(
    context: *const Context,
    clip: *const Clip,
    source: *const Clip,
    mask: i64,
) -> *mut Clip {
    let (host, clip, source) = unsafe { (&(*context).0, &(*clip).node, &(*source).node) };
    let mut input = Map::default();
    input.set(c"clip", Value::Node(Arc::clone(clip)));
    input.set(c"source", Value::Node(Arc::clone(source)));
    input.set(c"mask", Value::Int(mask));
    finish(host, c"Still", Ok(input))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_layer(
    context: *const Context,
    source: *const Clip,
    super_opt: *const c_char,
    analyse_opt: *const c_char,
    half_analysis: i32,
    limit: f64,
) -> *mut Clip {
    let (host, source) = unsafe { (&(*context).0, &(*source).node) };
    let half = half_analysis != 0;
    let found = unsafe {
        vectors(
            host,
            source,
            super_opt,
            analyse_opt,
            std::ptr::null(),
            half,
            false,
        )
    };
    let input = found.and_then(|found| {
        let missing = || c"the plugin returned no clip".to_owned();
        let mut input = Map::default();
        input.set(
            c"clip",
            Value::Node(found.node(c"clip").ok_or_else(missing)?),
        );
        input.set(
            c"vectors",
            Value::Node(found.node(c"vectors").ok_or_else(missing)?),
        );
        input.set(
            c"vdata",
            Value::Int(found.int(c"vdata").ok_or_else(missing)?),
        );
        if limit >= 0.0 {
            input.set(c"limit", Value::Float(limit));
        }
        let super_text = unsafe { text(super_opt) };
        let analyse_text = unsafe { text(analyse_opt) };
        let super_gpu = params::parse(super_text.as_bytes())
            .ok()
            .and_then(|v| v.int_at(&["gpu"]))
            .unwrap_or(1);
        let analyse_parsed = params::parse(analyse_text.as_bytes()).ok();
        let use_gpu = analyse_parsed
            .as_ref()
            .and_then(|v| v.int_at(&["gpu"]))
            .unwrap_or(super_gpu)
            != 0;
        let mut fields = Vec::new();
        if !use_gpu {
            fields.push("gpu:0".to_owned());
        } else if let Some(parsed) = analyse_parsed
            && let Ok(sel) = parsed.gpu_selection()
        {
            match sel {
                params::GpuSelection::Explicit(indices) if indices.len() > 1 => {
                    fields.push(format!("gpuid:[{}]", indices[0]));
                }
                other => {
                    if let Some(field) = other.format_opt() {
                        fields.push(field);
                    }
                }
            }
        }
        if !fields.is_empty()
            && let Ok(layer_opt) = CString::new(format!("{{{}}}", fields.join(",")))
        {
            input.set(c"opt", Value::Data(layer_opt));
        }
        Ok(input)
    });
    finish(host, c"Layer", input)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_peel(
    context: *const Context,
    source: *const Clip,
    layer: *const Clip,
) -> *mut Clip {
    let (host, source, layer) = unsafe { (&(*context).0, &(*source).node, &(*layer).node) };
    let mut input = Map::default();
    input.set(c"clip", Value::Node(Arc::clone(source)));
    input.set(c"layer", Value::Node(Arc::clone(layer)));
    finish(host, c"Peel", Ok(input))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_unpeel(
    context: *const Context,
    clip: *const Clip,
    source: *const Clip,
    layer: *const Clip,
) -> *mut Clip {
    let host = unsafe { &(*context).0 };
    let mut input = Map::default();
    for (key, clip) in [(c"clip", clip), (c"source", source), (c"layer", layer)] {
        input.set(key, Value::Node(Arc::clone(unsafe { &(*clip).node })));
    }
    finish(host, c"Unpeel", Ok(input))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_clip_info(clip: *const Clip, info: *mut VideoInfo) {
    let source = unsafe { (*clip).node.info() };
    let id = unsafe { source.format.cast::<vs3::Format>().as_ref() }.map_or(0, |format| format.id);
    let format = FORMATS.iter().position(|&format| format == id);
    unsafe {
        *info = VideoInfo {
            format: format
                .and_then(|format| i32::try_from(format).ok())
                .unwrap_or(-1),
            width: source.width,
            height: source.height,
            fps_num: source.fps_num,
            fps_den: source.fps_den,
            num_frames: source.num_frames,
        };
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_clip_free(clip: *mut Clip) {
    if !clip.is_null() {
        drop(unsafe { Box::from_raw(clip) });
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_clip_set_end(clip: *const Clip, last: i32) {
    let clip = unsafe { &*clip };
    let frames = clip.node.info().num_frames;
    clip.end.store(last.clamp(0, frames - 1), Ordering::Relaxed);
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_get_frame(clip: *const Clip, n: i32) -> *const Frame {
    unsafe { osvp_get_frame_step(clip, n, 1) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_get_frame_step(clip: *const Clip, n: i32, step: i32) -> *const Frame {
    let clip = unsafe { &*clip };
    let last = clip.end.load(Ordering::Relaxed);
    {
        let mut ahead = clip.ahead.lock().unwrap_or_else(PoisonError::into_inner);
        let (stride, pending) = &mut *ahead;
        if *stride != step {
            pending.clear();
            *stride = step;
        }
        while pending.front().is_some_and(|(frame, _)| *frame < n) {
            pending.pop_front();
        }
        if pending.front().is_some_and(|(frame, _)| *frame != n) {
            pending.clear();
        }
        if step > 0 {
            let window = usize::try_from(clip.node.window(step)).unwrap_or(4);
            let mut next = pending.back().map_or(n, |&(frame, _)| frame);
            for _ in 0..2 {
                let Some(frame) = next.checked_add(step) else {
                    break;
                };
                if frame > last || pending.len() >= window || host::busy() {
                    break;
                }
                pending.push_back((frame, clip.node.prepare(frame)));
                next = frame;
            }
        }
    }
    match clip.node.get(n) {
        Ok(frame) => Arc::into_raw(frame),
        Err(error) => fail(error.to_bytes()),
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_frame_data(frame: *const Frame, plane: i32) -> *const u8 {
    unsafe { &*frame }.read(plane)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_frame_stride(frame: *const Frame, plane: i32) -> isize {
    unsafe { &*frame }.stride(plane).cast_signed()
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn osvp_frame_free(frame: *const Frame) {
    if !frame.is_null() {
        drop(unsafe { Arc::from_raw(frame) });
    }
}
