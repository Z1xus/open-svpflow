use std::ffi::CStr;
use std::sync::{Arc, Mutex, OnceLock};

use svpflow_core::layer::{self, Fit, Stats};
use svpflow_core::smooth::{FieldShape, VectorField};
use svpflow_core::smooth_engine as engine;

use crate::core::{drop_frame, get_node, request_node};
use crate::gpu::{GpuContext, KernelParams, LayerPair, UploadPlane};
use crate::{filter, frame, metadata, video_format, vs};

const STATS_CAP: usize = 4;
const FIT_CAP: usize = 4;

struct KeptFrame(vs::ConstRaw);

unsafe impl Send for KeptFrame {}

type Kept<T> = Vec<(i32, Arc<T>)>;
type Vectors<'a> = (&'a [u16], &'a [u16]);

fn find<T>(kept: &Kept<T>, key: i32) -> Option<Arc<T>> {
    let found = kept.iter().find(|(other, _)| *other == key)?;
    Some(Arc::clone(&found.1))
}

fn keep<T>(kept: &mut Kept<T>, key: i32, value: &Arc<T>, cap: usize) {
    kept.retain(|(other, _)| *other != key);
    if kept.len() >= cap {
        kept.remove(0);
    }
    kept.push((key, Arc::clone(value)));
}

fn half_table() -> &'static [f32] {
    static TABLE: OnceLock<Box<[f32]>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = vec![0.0f32; 65536].into_boxed_slice();
        for bits in 0u16..=u16::MAX {
            let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
            let exponent = i32::from((bits >> 10) & 0x1f);
            let fraction = f32::from(bits & 0x3ff) / 1024.0;
            table[usize::from(bits)] = sign
                * match exponent {
                    0 => fraction * 2f32.powi(-14),
                    31 if fraction > 0.0 => f32::NAN,
                    31 => f32::INFINITY,
                    _ => (1.0 + fraction) * 2f32.powi(exponent - 15),
                };
        }
        table
    })
}

unsafe fn uploads(
    api: &frame::PlaneApi,
    frame: vs::ConstRaw,
    (width, height): (usize, usize),
    ratio: usize,
) -> Option<[UploadPlane<'static>; 3]> {
    if frame.is_null() {
        return None;
    }
    let plane = |index: i32, (width, height): (usize, usize)| {
        let (data, stride, len) = unsafe { api.read_plane(frame, index, height) }?;
        Some(UploadPlane {
            data: unsafe { std::slice::from_raw_parts(data, len) },
            stride,
            width,
            height,
        })
    };
    let chroma = (width / ratio, height / ratio);
    Some([
        plane(0, (width, height))?,
        plane(1, chroma)?,
        plane(2, chroma)?,
    ])
}

pub(crate) unsafe fn planes(
    api: &frame::PlaneApi,
    frame: vs::ConstRaw,
    (height, chroma): (usize, usize),
    depth: i32,
) -> Option<[layer::Plane<'static>; 3]> {
    if frame.is_null() {
        return None;
    }
    let plane = |index: i32, rows: usize| {
        let (data, pitch, len) = unsafe { api.read_plane(frame, index, rows) }?;
        let data = unsafe { std::slice::from_raw_parts(data, len) };
        Some(layer::Plane {
            data,
            pitch,
            shift: (depth - 8).max(0) as u32,
        })
    };
    Some([plane(0, height)?, plane(1, chroma)?, plane(2, chroma)?])
}

pub(crate) fn motion<'a>(
    forward: Vectors<'a>,
    backward: Vectors<'a>,
    data: &metadata::VectorData,
) -> layer::Motion<'a> {
    let shape = FieldShape::from_data(data);
    let block = data.effective_block();
    layer::Motion {
        forward,
        backward,
        grid: (
            shape.packed_width() as usize,
            shape.packed_height() as usize,
        ),
        block: (block.width, block.height),
        origin: (shape.overlap_x / 2, shape.overlap_y / 2),
        pel: shape.pel,
    }
}

fn payload<'a>(api: &frame::PlaneApi, frame: vs::ConstRaw) -> Option<&'a [u8]> {
    let (ptr, stride, len) = (!frame.is_null())
        .then(|| unsafe { api.read_plane(frame, 0, 1) })
        .flatten()?;
    Some(unsafe { std::slice::from_raw_parts(ptr, len.max(stride)) })
}

fn decoded(payload: &[u8], data: &metadata::VectorData) -> engine::MotionSet {
    let mut field = VectorField::new(FieldShape::from_data(data));
    field.update(payload);
    let none = |_| None::<Arc<VectorField>>;
    engine::motions(&field, true, true, true, false, (false, false), none, 0)
}

pub(crate) fn frames(
    chunk: i32,
    last: i32,
) -> (std::ops::RangeInclusive<i32>, std::ops::RangeInclusive<i32>) {
    let pairs = layer::pairs(chunk, last);
    (*pairs.start()..=pairs.end() + 1, pairs)
}

pub(crate) struct Chunks<'a> {
    pub(crate) api: &'a frame::PlaneApi,
    pub(crate) get: &'a dyn Fn(vs::Raw, i32) -> vs::ConstRaw,
    pub(crate) source: vs::Raw,
    pub(crate) vectors: vs::Raw,
    pub(crate) data: &'a metadata::VectorData,
    pub(crate) size: (usize, usize),
    pub(crate) last: i32,
    pub(crate) ratio: usize,
    pub(crate) asked: &'a [i32],
}

impl Chunks<'_> {
    pub(crate) fn uploaded(
        &self,
        context: &GpuContext,
        chunk: i64,
        keep: bool,
        motions: &(dyn Fn(i32, &[u8]) -> Option<engine::MotionSet> + Sync),
    ) -> Option<Vec<LayerPair>> {
        let chunk = i32::try_from(chunk)
            .ok()
            .filter(|key| self.asked.contains(key))?;
        let (sources, vectors) = frames(chunk, self.last);
        let full = usize::try_from(*sources.end() - *sources.start() + 1).unwrap_or(0);
        let (start, first) = (*sources.start(), *vectors.start());
        let sources: Vec<_> = sources.map(|k| (self.get)(self.source, k)).collect();
        let vectors: Vec<_> = vectors.map(|k| (self.get)(self.vectors, k)).collect();
        // keep 2 chunks when linear f32 textures are allocated, 3 when packed-only (4k)
        if keep {
            let chunks = if context.is_linear() { 2 } else { 3 };
            context.keep_frames(chunks * full);
        }
        let made = (|| {
            let planes: Vec<_> = sources
                .iter()
                .map(|&frame| unsafe { uploads(self.api, frame, self.size, self.ratio) })
                .collect::<Option<_>>()?;
            let payloads: Vec<_> = vectors
                .iter()
                .map(|&frame| payload(self.api, frame))
                .collect::<Option<_>>()?;
            let shape = FieldShape::from_data(self.data);
            let count = (shape.packed_width() * shape.packed_height()) as usize;
            let mut handles: Vec<_> = planes.iter().map(|_| None).collect();
            let mut packed: Vec<_> = payloads.iter().map(|_| None).collect();
            svpflow_core::threads::scope(|scope| {
                for ((slot, planes), k) in handles.iter_mut().zip(planes).zip(start..) {
                    scope.spawn(move |_| *slot = context.cache_frame(i64::from(k), planes));
                }
                for ((slot, payload), k) in packed.iter_mut().zip(payloads).zip(first..) {
                    scope.spawn(move |_| {
                        *slot = motions(k, payload)
                            .filter(|m| m[..4].iter().all(|field| field.len() >= count))
                            .map(|m| {
                                let mut out = Vec::with_capacity(count * 4);
                                crate::gpu::interleave4_u16(
                                    &mut out, count, &m[2], &m[1], &m[0], &m[3],
                                );
                                out
                            });
                    });
                }
            });
            let handles: Vec<_> = handles.into_iter().collect::<Option<_>>()?;
            packed
                .into_iter()
                .zip(handles.windows(2))
                .map(|(packed, pair)| {
                    Some(LayerPair {
                        first: pair[0].share(),
                        second: pair[1].share(),
                        packed: packed?,
                    })
                })
                .collect::<Option<Vec<_>>>()
        })();
        for frame in sources.into_iter().chain(vectors) {
            unsafe { self.api.free(frame) };
        }
        made
    }

    fn stats(&self, chunk: i32) -> Option<Stats> {
        if !self.asked.contains(&chunk) {
            return None;
        }
        let (sources, vectors) = frames(chunk, self.last);
        let sources: Vec<_> = sources.map(|k| (self.get)(self.source, k)).collect();
        let vectors: Vec<_> = vectors.map(|k| (self.get)(self.vectors, k)).collect();
        let made = (|| {
            let planes: Vec<_> = sources
                .iter()
                .map(|&frame| unsafe {
                    planes(self.api, frame, (self.size.1, self.size.1 / self.ratio), 8)
                })
                .collect::<Option<_>>()?;
            let motions: Vec<_> = vectors
                .iter()
                .map(|&frame| Some(decoded(payload(self.api, frame)?, self.data)))
                .collect::<Option<_>>()?;
            let pairs: Vec<_> = motions
                .iter()
                .zip(planes.windows(2))
                .map(|(fields, planes)| layer::Pair {
                    first: planes[0],
                    second: planes[1],
                    motion: motion(
                        (&fields[0], &fields[1]),
                        (&fields[2], &fields[3]),
                        self.data,
                    ),
                })
                .collect();
            Some(layer::stats(&pairs, self.size, self.ratio))
        })();
        for frame in sources.into_iter().chain(vectors) {
            unsafe { self.api.free(frame) };
        }
        made
    }
}

#[derive(Default)]
pub(crate) struct Layers {
    stats: Kept<Stats>,
    fits: Kept<Fit>,
}

#[derive(Default)]
pub(crate) struct Held {
    stats: Kept<Stats>,
    fits: Kept<Fit>,
}

fn pin<T>(kept: &mut Kept<T>, key: i32, value: Arc<T>) {
    if find(kept, key).is_none() {
        kept.push((key, value));
    }
}

impl Layers {
    pub(crate) fn ready(&self, chunk: i32) -> Option<Arc<Fit>> {
        find(&self.fits, chunk)
    }

    pub(crate) fn hold(&self, chunk: i32, last: i32, held: &mut Held) -> Vec<i32> {
        if let Some(fit) = find(&self.fits, chunk) {
            pin(&mut held.fits, chunk, fit);
            return Vec::new();
        }
        let near = (chunk - 1).max(0)..=(chunk + 1).min(last);
        near.filter(|&key| match find(&self.stats, key) {
            Some(stats) => {
                pin(&mut held.stats, key, stats);
                false
            }
            None => true,
        })
        .collect()
    }

    pub(crate) fn fit(
        &mut self,
        chunks: &Chunks,
        chunk: i32,
        limit: f32,
        proof: f32,
        strict: bool,
        held: &Held,
    ) -> Option<Arc<Fit>> {
        if let Some(fit) = find(&held.fits, chunk).or_else(|| find(&self.fits, chunk)) {
            return Some(fit);
        }
        let mut whole = true;
        let parts = [chunk - 1, chunk, chunk + 1].map(|key| {
            if key < 0 || key > chunks.last / layer::CHUNK {
                return None;
            }
            let stats = find(&held.stats, key)
                .or_else(|| find(&self.stats, key))
                .or_else(|| chunks.stats(key).map(Arc::new));
            whole &= stats.is_some();
            let stats = stats?;
            keep(&mut self.stats, key, &stats, STATS_CAP);
            Some(stats)
        });
        if !whole {
            return None;
        }
        let parts = parts.each_ref().map(Option::as_deref);
        let fit = Arc::new(layer::fit(
            parts,
            chunks.size,
            limit,
            proof,
            strict,
            chunks.ratio,
        )?);
        if whole {
            keep(&mut self.fits, chunk, &fit, FIT_CAP);
        }
        Some(fit)
    }
}

struct Gpu {
    context: GpuContext,
    params: [KernelParams; 3],
    grid: (usize, usize),
}

#[derive(Default)]
pub(crate) struct Holds {
    cpu: Held,
    gpu: crate::gpu::LayerHeld,
    asked: Vec<i32>,
}

enum Kind {
    Layer {
        data: metadata::VectorData,
        limit: f32,
        proof: f32,
        last: i32,
        layers: Mutex<Layers>,
        frames: Mutex<Vec<(i32, KeptFrame)>>,
        gpu: Option<Box<Gpu>>,
    },
    Peel,
    Unpeel {
        step: (i64, i64),
        last: i32,
    },
}

struct State {
    kind: Kind,
    clips: [vs::Raw; 3],
    info: vs::VideoInfo,
    size: (usize, usize),
    ratio: usize,
    _live: svpflow_host::Live,
}

fn ratio(info: &vs::VideoInfo) -> usize {
    video_format::chroma_divisors(info).0 as usize
}

unsafe fn clips<const N: usize>(
    input: vs::ConstRaw,
    vsapi: vs::ConstRaw,
    keys: [&CStr; N],
) -> Option<([vs::Raw; N], [vs::VideoInfo; N])> {
    let get_node = unsafe { vs::table_fn::<vs::PropGetNode>(vsapi, vs::PROP_GET_NODE) }?;
    let get_info = unsafe { vs::table_fn::<vs::GetVideoInfo>(vsapi, vs::GET_VIDEO_INFO) }?;
    let mut error = 0;
    let nodes = keys.map(|key| unsafe { get_node(input, key.as_ptr(), 0, &raw mut error) });
    if nodes.iter().any(|node| node.is_null()) {
        unsafe { vs::free_nodes(nodes, vsapi) };
        return None;
    }
    Some((nodes, nodes.map(|node| unsafe { *get_info(node) })))
}

unsafe fn create(
    state: Result<State, &CStr>,
    name: &CStr,
    input: vs::ConstRaw,
    output: vs::Raw,
    core: vs::Raw,
    vsapi: vs::ConstRaw,
) {
    let create = unsafe { vs::table_fn::<vs::CreateFilter>(vsapi, vs::CREATE_FILTER) };
    match (state, create) {
        (Ok(state), Some(create)) => unsafe {
            create(
                input,
                output,
                name.as_ptr(),
                init_filter,
                get_frame,
                free_filter,
                vs::FM_PARALLEL,
                0,
                Box::into_raw(Box::new(state)).cast(),
                core,
            );
        },
        (Err(message), _) => unsafe { filter::set_error(output, vsapi, message.as_ptr()) },
        _ => {}
    }
}

fn size(info: &vs::VideoInfo) -> (usize, usize) {
    (info.width as usize, info.height as usize)
}

unsafe fn layer_selection(
    input: vs::ConstRaw,
    vsapi: vs::ConstRaw,
) -> Result<(bool, svpflow_core::params::GpuSelection), String> {
    let (Some(get_data), Some(get_size)) = (unsafe {
        (
            vs::table_fn::<vs::PropGetData>(vsapi, vs::PROP_GET_DATA),
            vs::table_fn::<vs::PropGetDataSize>(vsapi, vs::PROP_GET_DATA_SIZE),
        )
    }) else {
        return Ok((true, svpflow_core::params::GpuSelection::Auto));
    };
    let mut error = 0;
    let ptr = unsafe { get_data(input, c"opt".as_ptr(), 0, &raw mut error) };
    if ptr.is_null() || error != 0 {
        return Ok((true, svpflow_core::params::GpuSelection::Auto));
    }
    let size = unsafe { get_size(input, c"opt".as_ptr(), 0, &raw mut error) };
    if size <= 0 || error != 0 {
        return Ok((true, svpflow_core::params::GpuSelection::Auto));
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr.cast::<u8>(), size as usize) };
    let value = crate::params::parse(bytes)?;
    let use_gpu = value.int_at(&["gpu"]).unwrap_or(1) != 0;
    let selection = if use_gpu {
        value.gpu_selection()?
    } else {
        svpflow_core::params::GpuSelection::Auto
    };
    Ok((use_gpu, selection))
}

pub(crate) unsafe extern "system" fn create_layer(
    input: vs::ConstRaw,
    output: vs::Raw,
    _: vs::Raw,
    core: vs::Raw,
    vsapi: vs::ConstRaw,
) -> isize {
    let Some((nodes, [info, _])) = (unsafe { clips(input, vsapi, [c"clip", c"vectors"]) }) else {
        return 0;
    };
    let (use_gpu, selection) = match unsafe { layer_selection(input, vsapi) } {
        Ok(selection) => selection,
        Err(message) => {
            unsafe { vs::free_nodes(nodes, vsapi) };
            let message = std::ffi::CString::new(format!("SVLayer: {message}")).unwrap_or_default();
            unsafe { filter::set_error(output, vsapi, message.as_ptr()) };
            return 0;
        }
    };
    let state: Result<State, String> = (|| {
        let invalid = || {
            "SVLayer: the clip must be YUV420P8 or YUV444P8 with its vectors from SVAnalyse"
                .to_owned()
        };
        let get_int = unsafe { vs::table_fn::<vs::PropGetInt>(vsapi, vs::PROP_GET_INT) }
            .ok_or_else(invalid)?;
        let get_float = unsafe { vs::table_fn::<vs::PropGetFloat>(vsapi, vs::PROP_GET_FLOAT) }
            .ok_or_else(invalid)?;
        let preset = unsafe { vs::table_fn::<vs::GetFormatPreset>(vsapi, vs::GET_FORMAT_PRESET) }
            .ok_or_else(invalid)?;
        let mut error = 0;
        let vdata = unsafe { get_int(input, c"vdata".as_ptr(), 0, &raw mut error) };
        let metadata::VectorRecord::Ready(data) = (unsafe { metadata::vector_data(vdata) }) else {
            return Err(invalid());
        };
        let limit = unsafe { get_float(input, c"limit".as_ptr(), 0, &raw mut error) };
        let id = if ratio(&info) == 1 {
            vs::PF_YUV444P16
        } else {
            vs::PF_YUV420P16
        };
        let format = unsafe { preset(id, core) };
        let even = info.width % 2 == 0 && info.height % 2 == 0;
        let fits = video_format::is_cpu_source(&info) && even && info.num_frames > 1;
        if !fits || format.is_null() {
            return Err(invalid());
        }
        let coupled = (vdata != 0)
            .then(|| svpflow_host::context::lookup_plan(vdata as usize))
            .flatten();
        let gpu = if use_gpu {
            GpuContext::open_single(&selection, coupled.as_ref(), 2, 8, false)
                .map_err(|e| format!("SVLayer: {e}"))?
        } else {
            None
        }
        .map(|context| {
            let mut reference = svpflow_core::smooth_options::Options::for_mode(0).reference();
            reference.cubic = 0;
            let shape = FieldShape::from_data(&data);
            let chroma = video_format::chroma_divisors(&info);
            let size = (info.width, info.height);
            Box::new(Gpu {
                context,
                params: engine::gpu_params(&reference, &data, size, chroma, 13, 256, false, false),
                grid: (
                    shape.packed_width() as usize,
                    shape.packed_height() as usize,
                ),
            })
        });
        Ok(State {
            kind: Kind::Layer {
                data,
                limit: layer::limit((error == 0).then_some(limit)),
                proof: layer::proof((info.fps_num, info.fps_den)),
                last: info.num_frames - 2,
                layers: Mutex::default(),
                frames: Mutex::default(),
                gpu,
            },
            clips: [nodes[0], nodes[1], std::ptr::null_mut()],
            info: vs::VideoInfo {
                format: format.cast(),
                height: info.height * 2,
                ..info
            },
            size: size(&info),
            ratio: ratio(&info),
            _live: svpflow_host::Live::new(crate::abi::osvp_plugin_stop),
        })
    })();
    match state {
        Ok(state) => unsafe { create(Ok(state), c"SVLayer", input, output, core, vsapi) },
        Err(message) => {
            unsafe { vs::free_nodes(nodes, vsapi) };
            let message = std::ffi::CString::new(message).unwrap_or_default();
            unsafe { filter::set_error(output, vsapi, message.as_ptr()) };
        }
    }
    0
}

pub(crate) unsafe extern "system" fn create_peel(
    input: vs::ConstRaw,
    output: vs::Raw,
    _: vs::Raw,
    core: vs::Raw,
    vsapi: vs::ConstRaw,
) -> isize {
    let Some((nodes, [info, fit])) = (unsafe { clips(input, vsapi, [c"clip", c"layer"]) }) else {
        return 0;
    };
    let fits = video_format::is_yuv_source(&info)
        && (fit.width, fit.height) == (info.width, info.height * 2);
    if !fits {
        unsafe { vs::free_nodes(nodes, vsapi) };
    }
    let state = fits.then(|| State {
        kind: Kind::Peel,
        clips: [nodes[0], nodes[1], std::ptr::null_mut()],
        info,
        size: size(&info),
        ratio: ratio(&info),
        _live: svpflow_host::Live::new(crate::abi::osvp_plugin_stop),
    });
    let state = state
        .ok_or(c"SVPeel: the clip must be planar YUV 4:2:0 or 4:4:4 with its layer from SVLayer");
    unsafe { create(state, c"SVPeel", input, output, core, vsapi) };
    0
}

pub(crate) unsafe extern "system" fn create_unpeel(
    input: vs::ConstRaw,
    output: vs::Raw,
    _: vs::Raw,
    core: vs::Raw,
    vsapi: vs::ConstRaw,
) -> isize {
    let keys = [c"clip", c"source", c"layer"];
    let Some((nodes, [info, source, fit])) = (unsafe { clips(input, vsapi, keys) }) else {
        return 0;
    };
    let step = (source.fps_num * info.fps_den, source.fps_den * info.fps_num);
    let fits = video_format::is_yuv_source(&info)
        && info.format == source.format
        && (info.width, info.height) == (source.width, source.height)
        && (fit.width, fit.height) == (info.width, info.height * 2)
        && step.0 > 0
        && step.1 > 0;
    if !fits {
        unsafe { vs::free_nodes(nodes, vsapi) };
    }
    let state = fits.then(|| State {
        kind: Kind::Unpeel {
            step,
            last: source.num_frames - 1,
        },
        clips: nodes,
        info,
        size: size(&info),
        ratio: ratio(&info),
        _live: svpflow_host::Live::new(crate::abi::osvp_plugin_stop),
    });
    let state = state.ok_or(
        c"SVUnpeel: both clips must be planar YUV 4:2:0 or 4:4:4 of one size with frame rates and the layer of the source",
    );
    unsafe { create(state, c"SVUnpeel", input, output, core, vsapi) };
    0
}

#[allow(clippy::cast_ptr_alignment)]
unsafe fn fit<'a>(
    api: &frame::PlaneApi,
    frame: vs::ConstRaw,
    size: (usize, usize),
    ratio: usize,
) -> Option<layer::Layer<'a>> {
    if frame.is_null() {
        return None;
    }
    let plane = |index: i32, rows: usize| {
        let (data, pitch, len) = unsafe { api.read_plane(frame, index, rows) }?;
        let data = data.cast::<i16>();
        data.is_aligned().then(|| {
            (
                unsafe { std::slice::from_raw_parts(data, len / 2) },
                pitch / 2,
            )
        })
    };
    let (luma, pitch) = plane(0, size.1 * 2)?;
    let (first, chroma) = plane(1, size.1 * 2 / ratio)?;
    let (second, _) = plane(2, size.1 * 2 / ratio)?;
    Some(layer::Layer {
        luma,
        chroma: [first, second],
        pitch: (pitch, chroma),
        size,
        ratio,
    })
}

impl State {
    unsafe fn fit_gpu(
        &self,
        gpu: &Gpu,
        chunks: &Chunks,
        chunk: i32,
        limit: f32,
        proof: f32,
        held: &crate::gpu::LayerHeld,
    ) -> Option<Fit> {
        let context = &gpu.context;
        let data = chunks.data;
        let mut pairs = |key: i64| {
            chunks.uploaded(context, key, false, &|_, payload| {
                Some(decoded(payload, data))
            })
        };
        let (made, model) = loop {
            let mark = context.mark();
            let chunks_last = i64::from(chunks.last / layer::CHUNK);
            let params = &gpu.params;
            match context.layer_fit(
                i64::from(chunk),
                chunks_last,
                params,
                gpu.grid,
                limit,
                proof,
                true,
                held,
                &mut pairs,
            ) {
                Ok(Some(made)) => {
                    if let Some(model) = context.layer_take(i64::from(chunk), &made, self.size) {
                        break (made, model);
                    }
                    if !context.recover(mark) {
                        return None;
                    }
                }
                _ if context.recover(mark) => {}
                _ => return None,
            }
        };
        let table = half_table();
        let model = |at: usize| {
            let m = &model[at * 4..at * 4 + 4];
            (
                table[usize::from(m[0])],
                table[usize::from(m[1])],
                [table[usize::from(m[2])], table[usize::from(m[3])]],
            )
        };
        Some(layer::assemble(self.size, self.ratio, model, made.gaps()))
    }

    unsafe fn layer_cached(
        api: &frame::PlaneApi,
        frames: &Mutex<Vec<(i32, KeptFrame)>>,
        chunk: i32,
        core: vs::Raw,
    ) -> Option<vs::ConstRaw> {
        let kept = frames.lock().ok()?;
        let found = kept.iter().find(|(key, _)| *key == chunk)?;
        unsafe { api.copy(found.1.0, core) }.map(vs::Raw::cast_const)
    }

    unsafe fn layer_store(
        api: &frame::PlaneApi,
        frames: &Mutex<Vec<(i32, KeptFrame)>>,
        chunk: i32,
        frame: vs::ConstRaw,
        core: vs::Raw,
    ) -> vs::ConstRaw {
        let Some(clone) = (unsafe { api.copy(frame, core) }) else {
            return frame;
        };
        let mut evicted = None;
        if let Ok(mut kept) = frames.lock() {
            if let Some(pos) = kept.iter().position(|(key, _)| *key == chunk) {
                evicted = Some(kept.remove(pos).1);
            } else if kept.len() >= FIT_CAP {
                evicted = Some(kept.remove(0).1);
            }
            kept.push((chunk, KeptFrame(frame)));
        } else {
            unsafe { api.free(clone.cast_const()) };
            return frame;
        }
        if let Some(old) = evicted {
            unsafe { api.free(old.0) };
        }
        clone.cast_const()
    }

    unsafe fn layer(
        &self,
        api: &frame::PlaneApi,
        fit: &Fit,
        core: vs::Raw,
    ) -> Option<vs::ConstRaw> {
        let vs::VideoInfo {
            format,
            width,
            height,
            ..
        } = self.info;
        let output = unsafe { api.new_frame(format, width, height, std::ptr::null(), core) }?;
        let half = self.size.0 / self.ratio;
        let planes = [
            (&fit.luma, self.size.0),
            (&fit.chroma[0], half),
            (&fit.chroma[1], half),
        ];
        for (index, (values, width)) in (0..).zip(planes) {
            let rows = values.len() / width;
            let Some((data, pitch, len)) = (unsafe { api.write_plane(output, index, rows) }) else {
                unsafe { api.free(output) };
                return None;
            };
            let bytes = unsafe { std::slice::from_raw_parts_mut(data, len) };
            let (head, target, _) = unsafe { bytes.align_to_mut::<i16>() };
            if !head.is_empty() {
                unsafe { api.free(output) };
                return None;
            }
            for (row, values) in target.chunks_mut(pitch / 2).zip(values.chunks_exact(width)) {
                row[..width].copy_from_slice(values);
            }
        }
        Some(output.cast_const())
    }

    unsafe fn changed(
        &self,
        api: &frame::PlaneApi,
        frame: vs::ConstRaw,
        core: vs::Raw,
        mut change: impl FnMut(usize, &mut [u8], usize),
    ) -> Option<vs::ConstRaw> {
        let output = unsafe { api.copy(frame, core) }?;
        for plane in 0..3 {
            let rows = if plane == 0 {
                self.size.1
            } else {
                self.size.1 / self.ratio
            };
            let Some((data, pitch, len)) = (unsafe { api.write_plane(output, plane, rows) }) else {
                unsafe { api.free(output) };
                return None;
            };
            let target = unsafe { std::slice::from_raw_parts_mut(data, len) };
            change(plane as usize, target, pitch);
        }
        Some(output.cast_const())
    }

    #[allow(clippy::cast_precision_loss)]
    fn position(step: (i64, i64), n: i32) -> (i32, f32) {
        let at = i64::from(n) * step.0;
        ((at / step.1) as i32, (at % step.1) as f32 / step.1 as f32)
    }
}

unsafe extern "system" fn init_filter(
    _: vs::ConstRaw,
    _: vs::Raw,
    instance_data: *mut vs::Raw,
    node: vs::Raw,
    _: vs::Raw,
    vsapi: vs::ConstRaw,
) {
    let state = unsafe { &*(*instance_data).cast::<State>() };
    if let Some(set_video_info) =
        unsafe { vs::table_fn::<vs::SetVideoInfo>(vsapi, vs::SET_VIDEO_INFO) }
    {
        unsafe { set_video_info(&raw const state.info, 1, node) };
    }
}

unsafe extern "system" fn free_filter(instance_data: vs::Raw, _: vs::Raw, vsapi: vs::ConstRaw) {
    let state = unsafe { Box::from_raw(instance_data.cast::<State>()) };
    if let Kind::Layer { frames, .. } = &state.kind
        && let Some(free) = unsafe { vs::table_fn::<vs::FreeFrame>(vsapi, vs::FREE_FRAME) }
        && let Ok(mut kept) = frames.lock()
    {
        for (_, frame) in kept.drain(..) {
            unsafe { free(frame.0) };
        }
    }
    unsafe { vs::free_nodes(state.clips, vsapi) };
}

unsafe extern "system" fn get_frame(
    n: i32,
    activation_reason: i32,
    instance_data: *mut vs::Raw,
    frame_data: *mut vs::Raw,
    frame_ctx: vs::Raw,
    core: vs::Raw,
    vsapi: vs::ConstRaw,
) -> vs::ConstRaw {
    let state = unsafe { &*(*instance_data).cast::<State>() };
    let held = unsafe { std::mem::replace(&mut *frame_data, std::ptr::null_mut()) };
    let held = (!held.is_null()).then(|| unsafe { Box::from_raw(held.cast::<Holds>()) });
    let ready = match activation_reason {
        vs::AR_INITIAL => false,
        vs::AR_ALL_FRAMES_READY => true,
        _ => return std::ptr::null(),
    };
    let waiting = std::cell::Cell::new(false);
    let made = (|| {
        let api = unsafe { frame::PlaneApi::load(vsapi) }?;
        let request =
            unsafe { vs::table_fn::<vs::RequestFrameFilter>(vsapi, vs::REQUEST_FRAME_FILTER) }?;
        let get = unsafe { vs::table_fn::<vs::GetFrameFilter>(vsapi, vs::GET_FRAME_FILTER) }?;
        let free = unsafe { vs::table_fn::<vs::FreeFrame>(vsapi, vs::FREE_FRAME) };
        let [first, second, third] = state.clips;
        match &state.kind {
            Kind::Layer {
                data,
                limit,
                proof,
                last,
                layers,
                frames: cached_frames,
                gpu,
            } => {
                let chunk = n.min(*last) / layer::CHUNK;
                let mut held = held.unwrap_or_default();
                let gpu = gpu.as_ref();
                if !ready {
                    if let Some(frame) =
                        unsafe { State::layer_cached(&api, cached_frames, chunk, core) }
                    {
                        return Some(frame);
                    }
                    if let Some(fit) = layers.lock().ok()?.ready(chunk) {
                        let built = unsafe { state.layer(&api, &fit, core) }?;
                        return Some(unsafe {
                            State::layer_store(&api, cached_frames, chunk, built, core)
                        });
                    }
                    let chunks = last / layer::CHUNK;
                    let active_gpu = gpu.filter(|gpu| !gpu.context.cpu_render());
                    let mut missing = match active_gpu {
                        Some(gpu) => gpu.context.layer_hold(chunk, chunks, &mut held.gpu),
                        None => layers.lock().ok()?.hold(chunk, chunks, &mut held.cpu),
                    };
                    missing.sort_unstable();
                    missing.dedup();
                    if !missing.is_empty() {
                        for &chunk in &missing {
                            let (sources, vectors) = frames(chunk, *last);
                            sources.for_each(|k| request_node(request, first, k, frame_ctx));
                            vectors.for_each(|k| request_node(request, second, k, frame_ctx));
                        }
                        held.asked = missing;
                        unsafe { *frame_data = Box::into_raw(held).cast() };
                        waiting.set(true);
                        return None;
                    }
                }
                let mut layers = layers.lock().ok()?;
                if let Some(frame) =
                    unsafe { State::layer_cached(&api, cached_frames, chunk, core) }
                {
                    return Some(frame);
                }
                let chunks = Chunks {
                    api: &api,
                    get: &|node, k| get_node(get, node, k, frame_ctx),
                    source: first,
                    vectors: second,
                    data,
                    size: state.size,
                    last: *last,
                    ratio: state.ratio,
                    asked: &held.asked,
                };
                if let Some(gpu) = gpu {
                    gpu.context.retry();
                }
                let built = if let Some(fit) =
                    gpu.filter(|gpu| !gpu.context.cpu_render())
                        .and_then(|gpu| unsafe {
                            state.fit_gpu(gpu, &chunks, chunk, *limit, *proof, &held.gpu)
                        }) {
                    unsafe { state.layer(&api, &fit, core) }?
                } else {
                    let fit = layers.fit(&chunks, chunk, *limit, *proof, true, &held.cpu)?;
                    unsafe { state.layer(&api, &fit, core) }?
                };
                Some(unsafe { State::layer_store(&api, cached_frames, chunk, built, core) })
            }
            Kind::Peel => {
                let wanted = [(first, n), (second, n / layer::CHUNK * layer::CHUNK)];
                if !ready {
                    for (node, k) in wanted {
                        request_node(request, node, k, frame_ctx);
                    }
                    waiting.set(true);
                    return None;
                }
                let frames = wanted.map(|(node, k)| get_node(get, node, k, frame_ctx));
                let made = (|| {
                    let raw = unsafe {
                        planes(
                            &api,
                            frames[0],
                            (state.size.1, state.size.1 / state.ratio),
                            video_format::source_depth(&state.info),
                        )
                    }?;
                    let fit = unsafe { fit(&api, frames[1], state.size, state.ratio) }?;
                    if fit.empty() {
                        return unsafe { api.copy(frames[0], core) }.map(vs::Raw::cast_const);
                    }
                    unsafe {
                        state.changed(&api, frames[0], core, |plane, target, pitch| {
                            fit.peel(plane, target, pitch, raw[plane]);
                        })
                    }
                })();
                for frame in frames {
                    drop_frame(frame, free);
                }
                made
            }
            Kind::Unpeel { step, last } => {
                let (index, time) = State::position(*step, n);
                let (index, next) = (index.min(*last), index.saturating_add(1).min(*last));
                if time == 0.0 {
                    if !ready {
                        request_node(request, second, index, frame_ctx);
                        waiting.set(true);
                        return None;
                    }
                    let source = get_node(get, second, index, frame_ctx);
                    if source.is_null() {
                        return None;
                    }
                    let output = unsafe { api.copy(source, core) };
                    drop_frame(source, free);
                    let output = output?;
                    unsafe { api.set_duration(output, state.info.fps_den, state.info.fps_num) };
                    return Some(output.cast_const());
                }
                let chunk = index / layer::CHUNK * layer::CHUNK;
                let wanted = [(first, n), (second, index), (second, next), (third, chunk)];
                if !ready {
                    for (node, k) in wanted {
                        request_node(request, node, k, frame_ctx);
                    }
                    waiting.set(true);
                    return None;
                }
                let frames = wanted.map(|(node, k)| get_node(get, node, k, frame_ctx));
                let made = (|| {
                    let fit = unsafe { fit(&api, frames[3], state.size, state.ratio) }?;
                    if frames[0].is_null() {
                        return None;
                    }
                    if fit.empty() {
                        return unsafe { api.copy(frames[0], core) }.map(vs::Raw::cast_const);
                    }
                    let sources = layer::Frames {
                        first: unsafe {
                            planes(
                                &api,
                                frames[1],
                                (state.size.1, state.size.1 / state.ratio),
                                video_format::source_depth(&state.info),
                            )
                        }?,
                        second: unsafe {
                            planes(
                                &api,
                                frames[2],
                                (state.size.1, state.size.1 / state.ratio),
                                video_format::source_depth(&state.info),
                            )
                        }?,
                        time,
                    };
                    unsafe {
                        state.changed(&api, frames[0], core, |plane, target, pitch| {
                            fit.unpeel(plane, target, pitch, &sources);
                        })
                    }
                })();
                for frame in frames {
                    drop_frame(frame, free);
                }
                made
            }
        }
    })();
    if made.is_none()
        && !waiting.get()
        && let Some(set_error) =
            unsafe { vs::table_fn::<vs::SetFilterError>(vsapi, vs::SET_FILTER_ERROR) }
    {
        let message = match state.kind {
            Kind::Layer { .. } => c"SVLayer: fit failed",
            Kind::Peel => c"SVPeel: peel failed",
            Kind::Unpeel { .. } => c"SVUnpeel: unpeel failed",
        };
        unsafe { set_error(message.as_ptr(), frame_ctx) };
    }
    made.unwrap_or(std::ptr::null())
}
