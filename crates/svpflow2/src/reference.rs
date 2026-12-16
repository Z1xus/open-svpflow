#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

use std::slice;

use svpflow_core::layer;
use svpflow_core::smooth::{
    Algo, BlockVector, FieldShape, Frame, FrameMut, PackedVectors, Plane, PlaneMut, RenderShape,
    Renderer, SceneLimits, VectorField,
};
use svpflow_core::smooth_engine::{self as engine, Rates};

use crate::core::{
    FilterState, Mode, Pooled, SuperExpand, drop_frame, get_node, request_node, super_frame_planes,
};
use crate::vs::Source as _;
use crate::{frame, metadata, options::ReferenceParams, vs};

fn cache_cap(bytes: usize) -> usize {
    // frames in flight share the entries, so a few per thread are enough
    ((96 << 20) / bytes.max(1)).clamp(4, 2 * svpflow_core::threads::workers() + 2)
}

// longer runs are still pictures
const RUN: i32 = 3;

#[derive(Default)]
pub(crate) struct Held {
    pinned: Option<usize>,
    cpu: crate::peel::Held,
    gpu: Vec<(usize, crate::gpu::LayerHeld)>,
    asked: Vec<i32>,
    pub(crate) more: bool,
}

impl Held {
    pub(crate) fn pin(&mut self, state: &FilterState, pair: i32) {
        if let Some(gpus) = state.gpu.as_ref() {
            let pair = usize::try_from(pair).unwrap_or(0);
            self.pinned = Some(gpus.owner_index(pair));
        }
    }

    pub(crate) fn route<'a>(
        &self,
        state: &'a FilterState,
        pair: i32,
    ) -> Option<(usize, &'a crate::gpu::GpuContext, usize)> {
        let gpus = state.gpu.as_ref()?;
        let pair = usize::try_from(pair).unwrap_or(0);
        if let Some(index) = self.pinned.filter(|&i| i < gpus.len()) {
            Some((index, &gpus.cards[index], gpus.local_pair(pair)))
        } else {
            Some(gpus.route(pair))
        }
    }

    pub(crate) fn pinned_device<'a>(
        &self,
        state: &'a FilterState,
    ) -> Option<&'a crate::gpu::GpuContext> {
        let gpus = state.gpu.as_ref()?;
        let index = self.pinned.filter(|&i| i < gpus.len()).unwrap_or(0);
        Some(&gpus.cards[index])
    }

    fn gpu_layer_mut(&mut self, device: usize) -> &mut crate::gpu::LayerHeld {
        if let Some(pos) = self.gpu.iter().position(|(id, _)| *id == device) {
            return &mut self.gpu[pos].1;
        }
        self.gpu.push((device, crate::gpu::LayerHeld::default()));
        &mut self.gpu.last_mut().expect("pushed").1
    }

    fn gpu_layer(&self, device: usize) -> Option<&crate::gpu::LayerHeld> {
        self.gpu
            .iter()
            .find_map(|(id, held)| (*id == device).then_some(held))
    }
}

struct Fetch {
    get_frame: vs::GetFrameFilter,
    free_frame: Option<vs::FreeFrame>,
    frame_ctx: vs::Raw,
}

impl Fetch {
    fn get(&self, node: vs::Raw, n: i32) -> vs::ConstRaw {
        get_node(self.get_frame, node, n, self.frame_ctx)
    }

    fn drop(&self, frame: vs::ConstRaw) {
        drop_frame(frame, self.free_frame);
    }
}

struct Merged<T: Pooled> {
    _keep: Option<std::sync::Arc<SuperExpand<T>>>,
    y: &'static [T],
    u: &'static [T],
    v: &'static [T],
    y_pitch: usize,
    uv_pitch: usize,
    slack: usize,
}

impl<T: Pooled> Merged<T> {
    fn frame(&self) -> Frame<'_, T> {
        Frame {
            y: Plane {
                data: self.y,
                pitch: self.y_pitch,
                slack: self.slack,
            },
            u: Plane {
                data: self.u,
                pitch: self.uv_pitch,
                slack: self.slack,
            },
            v: Plane {
                data: self.v,
                pitch: self.uv_pitch,
                slack: self.slack,
            },
        }
    }
}

impl FilterState {
    fn chroma(&self) -> (i32, i32) {
        crate::video_format::chroma_divisors(&self.video_info)
    }

    unsafe fn hold(
        &self,
        api: &frame::PlaneApi,
        output: vs::Raw,
        held: vs::ConstRaw,
    ) -> Option<()> {
        let mask = self.image.as_ref()?;
        let w = usize::try_from(self.video_info.width).ok()?;
        let h = usize::try_from(self.video_info.height).ok()?;
        let (cx, cy) = self.chroma();
        let (pad_x, pad_y) = self.options.padding(&self.video_info.source());
        for plane in 0..3 {
            let (dx, dy) = if plane == 0 {
                (1, 1)
            } else {
                (cx as usize, cy as usize)
            };
            let (width, height) = (w / dx, h / dy);
            let (px, py) = (
                usize::try_from(pad_x).ok()? / dx,
                usize::try_from(pad_y).ok()? / dy,
            );
            let (data, pitch, len) = unsafe { api.read_plane(held, plane, height) }?;
            let source = unsafe { slice::from_raw_parts(data, len) };
            let (data, stride, len) = unsafe { api.write_plane(output, plane, height + 2 * py) }?;
            let deep = crate::video_format::needs_8bit_vec_src(&self.video_info);
            let start = py * stride + if deep { 2 * px } else { px };
            let target =
                unsafe { slice::from_raw_parts_mut(data.add(start), len.checked_sub(start)?) };
            let mask_width = mask.width as usize;
            if deep {
                let ([], target, []) = (unsafe { target.align_to_mut::<u16>() }) else {
                    return None;
                };
                let ([], source, []) = (unsafe { source.align_to::<u16>() }) else {
                    return None;
                };
                svpflow_core::still::hold(
                    target,
                    stride / 2,
                    source,
                    pitch / 2,
                    width,
                    height,
                    &mask.pixels,
                    mask_width,
                );
                continue;
            }
            svpflow_core::still::hold(
                target,
                stride,
                source,
                pitch,
                width,
                height,
                &mask.pixels,
                mask_width,
            );
        }
        Some(())
    }

    pub(crate) fn reference_enabled(&self) -> bool {
        (matches!(self.mode, Mode::SmoothFps) || self.nvof.is_some())
            && (self.render_mode == 1 || (self.render_mode == 2 && self.gpu.is_some()))
            && (!self.source_8bit_mode || self.nvof.is_some())
            && !(self.render_mode == 2 && self.options.block_enabled())
            && self.options.reference_supported()
            && matches!(self.vector_data(), metadata::VectorRecord::Ready(_))
    }

    fn cached_field(
        &self,
        fetch: &Fetch,
        api: &frame::PlaneApi,
        (k, n): (i32, i32),
        shape: FieldShape,
    ) -> Option<std::sync::Arc<VectorField>> {
        let decode = || {
            let mut field = VectorField::new(shape);
            self.with_vectors(fetch, api, (k, n), |payload| field.update(payload))
                .map(|_| std::sync::Arc::new(field))
        };
        if self.nvof.is_some() {
            return decode();
        }
        let cap = self.field_cap(shape);
        crate::core::cache_cell(&self.field_cache, i64::from(k), cap)?
            .get_or_init(decode)
            .clone()
    }

    fn uploads(
        &self,
        api: &frame::PlaneApi,
        raw: vs::ConstRaw,
    ) -> Option<[crate::gpu::UploadPlane<'static>; 3]> {
        let w = usize::try_from(self.video_info.width).ok()?;
        let h = usize::try_from(self.video_info.height).ok()?;
        let (cx, cy) = (self.chroma().0 as usize, self.chroma().1 as usize);
        let plane = |p: i32, pw: usize, ph: usize| -> Option<crate::gpu::UploadPlane<'static>> {
            let (ptr, stride, len) = unsafe { api.read_plane(raw, p, ph) }?;
            Some(crate::gpu::UploadPlane {
                data: unsafe { slice::from_raw_parts(ptr, len) },
                stride,
                width: pw,
                height: ph,
            })
        };
        Some([
            plane(0, w, h)?,
            plane(1, w / cx, h / cy)?,
            plane(2, w / cx, h / cy)?,
        ])
    }

    fn field_cap(&self, shape: FieldShape) -> usize {
        let cap = cache_cap(shape.blocks() * std::mem::size_of::<BlockVector>() * 2);
        if self.options.mask_peel().is_some() {
            cap.max(3 * layer::CHUNK as usize + 16)
        } else {
            cap
        }
    }

    fn layer_plan(&self) -> Option<(i32, f32, f32)> {
        let limit = self.options.mask_peel()?;
        let info = &self.video_info;
        let proof = layer::proof((info.fps_num, info.fps_den));
        let last = self.video_info.num_frames - 2;
        let chroma = self.chroma();
        let even = chroma == (2, 2) || chroma == (1, 1);
        (self.nvof.is_none() && last >= 0 && even).then_some((last, limit, proof))
    }

    fn layer_wanted(&self, wanted: &mut Vec<(vs::Raw, i32)>, n: i32, held: &mut Held) {
        let Some((last, ..)) = self.layer_plan() else {
            return;
        };
        let chunks = last / layer::CHUNK;
        let route = held.route(self, n);
        let gpu_active =
            self.render_mode == 2 && route.is_some_and(|(_, gpu, _)| !gpu.cpu_render());
        let mut missing = if gpu_active {
            let chunk = n / layer::CHUNK;
            route
                .map(|(device, gpu, _)| gpu.layer_hold(chunk, chunks, held.gpu_layer_mut(device)))
                .unwrap_or_default()
        } else if crate::video_format::is_cpu_source(&self.video_info)
            && let Ok(layers) = self.layers.lock()
        {
            layers.hold(n / layer::CHUNK, chunks, &mut held.cpu)
        } else {
            Vec::new()
        };
        missing.sort_unstable();
        missing.dedup();
        held.asked.extend(&missing);
        for c in missing {
            let (sources, vectors) = crate::peel::frames(c, last);
            wanted.extend(sources.map(|k| (self.clips.source, k)));
            wanted.extend(vectors.map(|k| (self.clips.vectors, k)));
        }
    }

    fn layer_cpu(
        &self,
        api: &frame::PlaneApi,
        fetch: &Fetch,
        n: i32,
        data: &metadata::VectorData,
        held: &Held,
    ) -> Option<std::sync::Arc<layer::Fit>> {
        let (last, limit, proof) = self.layer_plan()?;
        if !crate::video_format::is_cpu_source(&self.video_info) {
            return None;
        }
        let get = |node, k| fetch.get(node, k);
        let chunks = self.chunks(api, &get, data, last, &held.asked);
        let mut layers = self.layers.lock().ok()?;
        layers.fit(&chunks, n / layer::CHUNK, limit, proof, false, &held.cpu)
    }

    fn chunks<'a>(
        &self,
        api: &'a frame::PlaneApi,
        get: &'a dyn Fn(vs::Raw, i32) -> vs::ConstRaw,
        data: &'a metadata::VectorData,
        last: i32,
        asked: &'a [i32],
    ) -> crate::peel::Chunks<'a> {
        crate::peel::Chunks {
            api,
            get,
            source: self.clips.source,
            vectors: self.clips.vectors,
            data,
            size: (
                self.video_info.width as usize,
                self.video_info.height as usize,
            ),
            last,
            ratio: self.chroma().0 as usize,
            asked,
        }
    }

    unsafe fn identical(
        &self,
        api: &frame::PlaneApi,
        source: vs::ConstRaw,
        next: vs::ConstRaw,
    ) -> bool {
        let bytes = if crate::video_format::source_depth(&self.video_info) > 8 {
            2
        } else {
            1
        };
        (0..3).all(|plane| {
            let (x, y) = if plane == 0 { (1, 1) } else { self.chroma() };
            let width = (self.video_info.width / x) as usize * bytes;
            let height = (self.video_info.height / y) as usize;
            let read = |frame| unsafe { api.read_plane(frame, plane, height) };
            let (Some((a, sa, la)), Some((b, sb, lb))) = (read(source), read(next)) else {
                return false;
            };
            svpflow_core::frame_math::same_pixels(
                (unsafe { slice::from_raw_parts(a, la) }, sa),
                (unsafe { slice::from_raw_parts(b, lb) }, sb),
                width,
                height,
            )
        })
    }

    fn repeat(&self, fetch: &Fetch, api: &frame::PlaneApi, k: i32, threshold: f64) -> bool {
        if k < 1 || k >= self.video_info.num_frames {
            return false;
        }
        let slot = (k as usize) & 511;
        if let Ok(cache) = self.repeat_cache.lock()
            && cache[slot].0 == k
        {
            return cache[slot].1;
        }
        let frames = [k - 1, k].map(|k| fetch.get(self.clips.source, k));
        let same = (|| {
            let height = usize::try_from(self.video_info.height).ok()?;
            let width = usize::try_from(self.video_info.width).ok()?;
            let plane = |frame: vs::ConstRaw| {
                let (ptr, stride, len) = (!frame.is_null())
                    .then(|| unsafe { api.read_plane(frame, 0, height) })
                    .flatten()?;
                Some((unsafe { slice::from_raw_parts(ptr, len) }, stride))
            };
            let ((first, stride), (second, pitch)) = (plane(frames[0])?, plane(frames[1])?);
            let depth = crate::video_format::source_depth(&self.video_info);
            if depth > 8 {
                let mut total = 0u64;
                let count = width.div_ceil(4) * height.div_ceil(4);
                let limit = threshold * count as f64 * f64::from(1 << (depth - 8));
                for y in (0..height).step_by(4) {
                    let a = first
                        .get(y * stride..)?
                        .get(..width * 2)?
                        .as_chunks::<2>()
                        .0;
                    let b = second
                        .get(y * pitch..)?
                        .get(..width * 2)?
                        .as_chunks::<2>()
                        .0;
                    for x in (0..width).step_by(4) {
                        total +=
                            u64::from(u16::from_ne_bytes(a[x]).abs_diff(u16::from_ne_bytes(b[x])));
                    }
                    if total as f64 >= limit {
                        return Some(false);
                    }
                }
                return Some(true);
            }
            let (total, count) = abs_diff_step4(first, second, stride, width, height)?;
            Some((total as f64) < threshold * count as f64)
        })();
        for frame in frames {
            fetch.drop(frame);
        }
        let Some(same) = same else {
            return false;
        };
        if let Ok(mut cache) = self.repeat_cache.lock() {
            cache[slot] = (k, same);
        }
        same
    }

    fn dedup(&self, fetch: &Fetch, api: &frame::PlaneApi, n: i32, raw: f64) -> (i32, f64) {
        let Some(threshold) = self.dedup_limit() else {
            return (n, raw);
        };
        let repeat = |k: i32| self.repeat(fetch, api, k, threshold);
        let start = (n - RUN..=n).rev().find(|&k| !repeat(k));
        let end = (n + 1..=n + 1 + RUN).find(|&k| !repeat(k));
        let end = end.filter(|&end| end < self.video_info.num_frames);
        match (start, end) {
            (Some(start), Some(end)) if end - start > 1 => {
                let position = f64::from(n - start) * 256.0 + raw;
                (end - 1, position / f64::from(end - start))
            }
            _ => (n, raw),
        }
    }

    fn dedup_limit(&self) -> Option<f64> {
        self.options.dedup().filter(|_| self.nvof.is_none())
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn layer(
        &self,
        api: &frame::PlaneApi,
        fetch: &Fetch,
        device: usize,
        gpu: &crate::gpu::GpuContext,
        n: i32,
        params: &ReferenceParams,
        vector_data: &metadata::VectorData,
        field: &VectorField,
        held: &Held,
    ) -> Result<Option<std::sync::Arc<crate::gpu::Layer>>, crate::gpu::Failed> {
        let Some((last, limit, proof)) = self.layer_plan() else {
            return Ok(None);
        };
        let shape = *field.shape();
        let (width, height) = (self.video_info.width, self.video_info.height);
        let (Ok(cells_x), Ok(cells_y)) = (
            usize::try_from(shape.packed_width()),
            usize::try_from(shape.packed_height()),
        ) else {
            return Err(crate::gpu::Failed);
        };
        let cells = (cells_x, cells_y);
        let motion = |k: i32, field: &VectorField| {
            let none = |_| None::<std::sync::Arc<VectorField>>;
            engine::motions(field, true, true, true, false, (false, false), none, k)
        };
        let kernel = engine::gpu_params(
            params,
            vector_data,
            (width, height),
            self.chroma(),
            13,
            256,
            false,
            false,
        );
        let cap = self.field_cap(shape);
        let get = |node, k| fetch.get(node, k);
        let chunks = self.chunks(api, &get, vector_data, last, &held.asked);
        let fields = &self.field_cache;
        let motions = |k: i32, payload: &[u8]| {
            let cell = crate::core::cache_cell(fields, i64::from(k), cap)?;
            let field = cell.get_or_init(|| {
                let mut field = VectorField::new(shape);
                field.update(payload);
                Some(std::sync::Arc::new(field))
            });
            Some(motion(k, field.as_ref()?))
        };
        let pairs = |chunk: i64| chunks.uploaded(gpu, chunk, true, &motions);
        let empty = crate::gpu::LayerHeld::default();
        let gpu_held = held.gpu_layer(device).unwrap_or(&empty);
        gpu.layer_fit(
            i64::from(n / layer::CHUNK),
            i64::from(last / layer::CHUNK),
            &kernel,
            cells,
            limit,
            proof,
            false,
            gpu_held,
            pairs,
        )
    }

    fn cached_quality(&self, frame: i32, luma: &mut [u8]) -> Option<i32> {
        let cache = self.quality_cache.lock().ok()?;
        let (_, class, cached) = cache.iter().find(|(k, _, _)| *k == frame)?;
        luma.copy_from_slice(cached);
        Some(*class)
    }

    fn store_quality(&self, frame: i32, class: i32, luma: &[u8]) {
        if let Ok(mut cache) = self.quality_cache.lock() {
            if cache.iter().any(|(k, _, _)| *k == frame) {
                return;
            }
            if cache.len() >= 64 {
                cache.remove(0);
            }
            cache.push((frame, class, luma.to_vec()));
        }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn reference_gpu(
        &self,
        api: &frame::PlaneApi,
        gpu: &crate::gpu::GpuContext,
        source: vs::ConstRaw,
        next_source: vs::ConstRaw,
        n: i32,
        frame: i32,
        params: [crate::gpu::KernelParams; 3],
        linear: bool,
        width: i32,
        height: i32,
        motions: [(&[u16], &[u16]); 4],
        coverage: (&[u8], &[u8]),
        area: Option<(&[u8], &[u8])>,
        local_pair: usize,
        motion_key: i64,
        blend: Option<&crate::gpu::BlendJob>,
        layer: Option<&std::sync::Arc<crate::gpu::Layer>>,
        cover: Option<&crate::gpu::Cover<'_>>,
        core: vs::Raw,
    ) -> vs::ConstRaw {
        let w = usize::try_from(self.video_info.width).unwrap_or(0);
        let h = usize::try_from(self.video_info.height).unwrap_or(0);
        let (Some(current), Some(next)) =
            (self.uploads(api, source), self.uploads(api, next_source))
        else {
            return std::ptr::null();
        };
        let (Some(current), Some(next)) = (
            gpu.cache_frame(i64::from(n), current),
            gpu.cache_frame(i64::from(n) + 1, next),
        ) else {
            return std::ptr::null();
        };
        let still = self
            .options
            .mask_still()
            .and_then(|limits| gpu.still_mask(&current, &next, limits))
            .or_else(|| gpu.hold());
        if let Some(job) = blend {
            gpu.blend_render(
                job,
                &current,
                &next,
                linear,
                params,
                motion_key,
                usize::try_from(width).unwrap_or(0),
                usize::try_from(height).unwrap_or(0),
                motions,
                coverage,
                area,
                still,
                layer,
                cover,
            );
            return std::ptr::null();
        }
        let output_info = self.output_info();
        let Some(output) = (unsafe {
            api.new_frame(
                self.video_info.format,
                output_info.width,
                output_info.height,
                source,
                core,
            )
        }) else {
            return std::ptr::null();
        };
        let (pad_x, pad_y) = self.options.padding(&self.video_info.source());
        let bytes = if crate::video_format::source_depth(&self.video_info) > 8 {
            2
        } else {
            1
        };
        let (cx, cy) = (self.chroma().0 as usize, self.chroma().1 as usize);
        let plane = |p: i32, rows: usize| -> Option<(&'static mut [u8], i32)> {
            let (dx, dy) = if p == 0 { (1, 1) } else { (cx, cy) };
            let (px, py) = (
                usize::try_from(pad_x).ok()? / dx,
                usize::try_from(pad_y).ok()? / dy,
            );
            let (ptr, pitch, len) = unsafe { api.write_plane(output, p, rows + 2 * py) }?;
            let start = py * pitch + px * bytes;
            let span = (rows.checked_sub(1)?) * pitch + (w / dx) * bytes;
            if start + span > len {
                return None;
            }
            Some((
                unsafe { slice::from_raw_parts_mut(ptr.add(start), span) },
                i32::try_from(pitch).ok()?,
            ))
        };
        let (Some((y, sy)), Some((u, su)), Some((v, sv))) =
            (plane(0, h), plane(1, h / cy), plane(2, h / cy))
        else {
            unsafe { api.free(output.cast_const()) };
            return std::ptr::null();
        };
        let key = motion_key;
        let done = gpu.render_frame(
            current.sources(linear),
            next.sources(linear),
            y,
            sy,
            params[0],
            u,
            su,
            params[1],
            v,
            sv,
            params[2],
            local_pair,
            key,
            usize::try_from(width).unwrap_or(0),
            usize::try_from(height).unwrap_or(0),
            motions,
            coverage,
            area,
            still,
            layer.map(|layer| &**layer),
            cover,
            (self.options.fast(), self.options.fast_gpu()),
        );
        if done.is_none() {
            unsafe { api.free(output.cast_const()) };
            return std::ptr::null();
        }
        let timing = self.options.timing(&self.video_info.source());
        let ratio = crate::core::f64_i64(timing.frame_num) / crate::core::f64_i64(timing.frame_den);
        let raw_phase = timing.raw_phase_256(frame, n);
        unsafe { api.copy_interpolated_timing(source, next_source, output, raw_phase, ratio) };
        output.cast_const()
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn reference_overlays(
        &self,
        api: &frame::PlaneApi,
        output: vs::Raw,
        frame: i32,
        class: i32,
        field: &VectorField,
        (luma, limits): (&[u8], &SceneLimits),
    ) {
        if !crate::video_format::is_cpu_source(&self.video_info) {
            return;
        }
        let phase = self
            .options
            .timing(&self.video_info.source())
            .output_phase_256(frame);
        let backward = phase > 127;
        let shape = *field.shape();
        let (pw, ph) = (shape.packed_width(), shape.packed_height());
        let count = usize::try_from(pw * ph).unwrap_or(0);
        let w = self.video_info.width;
        let h = self.video_info.height;
        let (cx, cy) = self.chroma();
        let shift = (cx.trailing_zeros(), cy.trailing_zeros());
        let planes = || -> Option<[(&'static mut [u8], usize); 3]> {
            let hu = usize::try_from(h).ok()?;
            let plane = |p: i32, rows: usize| -> Option<(&'static mut [u8], usize)> {
                let (ptr, pitch, len) = unsafe { api.write_plane(output, p, rows) }?;
                Some((unsafe { slice::from_raw_parts_mut(ptr, len) }, pitch))
            };
            let ch = hu / cy as usize;
            Some([plane(0, hu)?, plane(1, ch)?, plane(2, ch)?])
        };
        let step_x = shape.block_w - shape.overlap_x;
        let step_y = shape.block_h - shape.overlap_y;
        if self.options.debug_qmap()
            && let Some([(y, yp), (u, up), (v, _)]) = planes()
        {
            let mut map = vec![3u8; shape.blocks()];
            field.quality_map(backward, limits, luma, &mut map);
            draw_quality_map(
                &map,
                &shape,
                (step_x, step_y),
                (w, h),
                (y, yp),
                (u, v, up, shift),
            );
        }
        if self.options.debug_vectors()
            && let Some([(y, yp), (u, up), (v, _)]) = planes()
        {
            let (mut xs, mut ys, mut sad) =
                (vec![0u16; count], vec![0u16; count], vec![0u8; count]);
            field.pack(backward, &mut xs, &mut ys, pw, ph);
            field.sad_mask(
                backward,
                &mut sad,
                self.options.mask_area_scale(),
                self.options.mask_area_sharp(),
                pw,
                ph,
            );
            let zero = (self.options.debug_zerox(), self.options.debug_zeroy());
            draw_vectors(
                (&xs, &ys, &sad),
                &shape,
                (w, h),
                zero,
                (y, yp),
                (u, v, up, shift),
            );
        }
        if self.options.debug_qmode() {
            unsafe { self.apply_qmode_overlay(api, output, class) };
        }
    }

    fn rates(&self, params: &ReferenceParams) -> Rates {
        Rates::new(params, &self.video_info.source())
    }

    pub(crate) fn reference_request(
        &self,
        request_frame: vs::RequestFrameFilter,
        frame: i32,
        frame_ctx: vs::Raw,
        held: &mut Held,
    ) {
        let params = self.options.reference();
        let rates = self.rates(&params);
        let engine::Step { n, phase, .. } = rates.step(&params, frame);
        let dedup = self.dedup_limit().is_some();
        let mut wanted = Vec::new();
        let sources = if dedup {
            (n - RUN - 1).max(0)..=n + RUN + 1
        } else {
            n..=n + 1
        };
        wanted.extend(sources.map(|k| (self.clips.source, k)));
        if engine::needs_vectors(phase) || dedup && !self.later {
            let last = if dedup { n + RUN } else { n };
            self.vectors_wanted(&mut wanted, n..=last, engine::vector_reach(&params), held);
        }
        request_all(request_frame, wanted, frame_ctx);
    }

    fn vectors_wanted(
        &self,
        wanted: &mut Vec<(vs::Raw, i32)>,
        pairs: std::ops::RangeInclusive<i32>,
        reach: i32,
        held: &mut Held,
    ) {
        let (n, last) = (*pairs.start(), *pairs.end());
        if self.request_super {
            wanted.extend((n..=last + 1).map(|k| (self.clips.super_clip, k)));
        }
        if self.nvof.is_some() {
            let extra = nvof_extra(&self.options.reference());
            wanted.extend((n..=n + 1 + extra).map(|k| (self.clips.vec_src, k)));
        } else {
            wanted.extend(((n - reach).max(0)..=last + reach).map(|k| (self.clips.vectors, k)));
            for base in n..=last {
                self.layer_wanted(wanted, base, held);
            }
        }
    }

    pub(crate) unsafe fn reference_more(
        &self,
        frames: &[i32],
        frame_ctx: vs::Raw,
        vsapi: vs::ConstRaw,
        held: &mut Held,
    ) -> bool {
        if !self.later || self.dedup_limit().is_none() || !self.reference_enabled() {
            return false;
        }
        let (Some(get_frame), Some(request_frame), Some(api)) = (unsafe {
            (
                vs::table_fn::<vs::GetFrameFilter>(vsapi, vs::GET_FRAME_FILTER),
                vs::table_fn::<vs::RequestFrameFilter>(vsapi, vs::REQUEST_FRAME_FILTER),
                frame::PlaneApi::load(vsapi),
            )
        }) else {
            return false;
        };
        let fetch = Fetch {
            get_frame,
            free_frame: unsafe { vs::table_fn::<vs::FreeFrame>(vsapi, vs::FREE_FRAME) },
            frame_ctx,
        };
        let params = self.options.reference();
        let rates = self.rates(&params);
        let mut wanted = Vec::new();
        for &frame in frames {
            let engine::Step { n, raw, phase } = rates.step(&params, frame);
            let moved = self.dedup(&fetch, &api, n, raw);
            if !engine::needs_vectors(phase) && moved != (n, raw) {
                let moved_phase = rates.phase(&params, moved.1);
                if engine::needs_vectors(moved_phase) {
                    self.vectors_wanted(&mut wanted, moved.0..=moved.0, 0, held);
                }
            }
        }
        if wanted.is_empty() {
            return false;
        }
        request_all(request_frame, wanted, frame_ctx);
        true
    }

    pub(crate) unsafe fn pure_sources(
        &self,
        entries: &[(i32, f32)],
        frame_ctx: vs::Raw,
        vsapi: vs::ConstRaw,
    ) -> Option<Vec<(i32, f32)>> {
        if !self.reference_enabled()
            || !crate::video_format::is_cpu_source(&self.video_info)
            || crate::video_format::source_depth(&self.video_info) > 8
            || self.options.debug_qmap()
            || self.options.debug_vectors()
            || self.options.debug_qmode()
            || self.options.debug_tt()
            || self.options.padding(&self.video_info.source()) != (0, 0)
        {
            return None;
        }
        let get_frame = unsafe { vs::table_fn::<vs::GetFrameFilter>(vsapi, vs::GET_FRAME_FILTER) }?;
        let api = unsafe { frame::PlaneApi::load(vsapi) }?;
        let fetch = Fetch {
            get_frame,
            free_frame: unsafe { vs::table_fn::<vs::FreeFrame>(vsapi, vs::FREE_FRAME) },
            frame_ctx,
        };
        let params = self.options.reference();
        let rates = self.rates(&params);
        let dedup = self.dedup_limit().is_some();
        let last = (self.video_info.num_frames - 1).max(0);
        let mut out = Vec::with_capacity(entries.len());
        for &(frame, weight) in entries {
            let engine::Step {
                mut n,
                mut raw,
                mut phase,
            } = rates.step(&params, frame);
            if dedup {
                let moved = self.dedup(&fetch, &api, n, raw);
                if moved != (n, raw) {
                    (n, raw) = moved;
                    phase = rates.phase(&params, raw);
                }
            }
            if engine::needs_vectors(phase) {
                return None;
            }
            let use_next = phase == 256;
            if use_next && self.image.is_some() {
                return None;
            }
            let idx = if use_next { n.saturating_add(1) } else { n }.clamp(0, last);
            out.push((idx, weight));
        }
        Some(out)
    }

    fn with_vectors<R>(
        &self,
        fetch: &Fetch,
        api: &frame::PlaneApi,
        (k, n): (i32, i32),
        f: impl FnOnce(&[u8]) -> R,
    ) -> Option<R> {
        if let Some(nvof) = self.nvof.as_ref() {
            let payload = match nvof.cached(k) {
                Some(payload) => payload,
                None if k < n || k > n + nvof_extra(&self.options.reference()) => return None,
                None => {
                    let metadata::VectorRecord::Ready(data) = self.vector_data() else {
                        return None;
                    };
                    let (w, h) = nvof.dimensions();
                    let down = nvof.downscale();
                    let current = fetch.get(self.clips.vec_src, k);
                    let next = fetch.get(self.clips.vec_src, k + 1);
                    let result = nvof
                        .generate_lazy(
                            k,
                            || unsafe { crate::core::pack_nv12_frame(api, current, w, h, down) },
                            || unsafe { crate::core::pack_nv12_frame(api, next, w, h, down) },
                            data,
                        )
                        .ok();
                    fetch.drop(current);
                    fetch.drop(next);
                    result?
                }
            };
            return Some(f(&payload));
        }
        let vectors = fetch.get(self.clips.vectors, k);
        if vectors.is_null() {
            return None;
        }
        let result = unsafe { api.read_plane(vectors, 0, 1) }
            .map(|(ptr, stride, len)| f(unsafe { slice::from_raw_parts(ptr, len.max(stride)) }));
        fetch.drop(vectors);
        result
    }

    #[allow(clippy::too_many_lines)]
    pub(crate) unsafe fn reference_get(
        &self,
        frame: i32,
        blend: Option<&crate::gpu::BlendJob>,
        frame_ctx: vs::Raw,
        core: vs::Raw,
        vsapi: vs::ConstRaw,
        held: &Held,
    ) -> vs::ConstRaw {
        let Some(get_frame) =
            (unsafe { vs::table_fn::<vs::GetFrameFilter>(vsapi, vs::GET_FRAME_FILTER) })
        else {
            return std::ptr::null();
        };
        let fetch = Fetch {
            get_frame,
            free_frame: unsafe { vs::table_fn::<vs::FreeFrame>(vsapi, vs::FREE_FRAME) },
            frame_ctx,
        };
        let Some(api) = (unsafe { frame::PlaneApi::load(vsapi) }) else {
            return std::ptr::null();
        };
        let metadata::VectorRecord::Ready(vector_data) = self.vector_data() else {
            return std::ptr::null();
        };
        let params = self.options.reference();
        let rates = self.rates(&params);
        let engine::Step {
            mut n,
            mut raw,
            mut phase,
        } = rates.step(&params, frame);
        let moved = self.dedup(&fetch, &api, n, raw);
        let narrow = self.later && moved != (n, raw) && !engine::needs_vectors(phase);
        if moved != (n, raw) {
            (n, raw) = moved;
            phase = rates.phase(&params, raw);
        }
        let shape = FieldShape::from_data(&vector_data);
        let mut luma = vec![0u8; shape.blocks()];
        let mut luma_table = None;
        let limits = engine::limits(&params);
        let load = |k: i32| self.cached_field(&fetch, &api, (k, n), shape);
        let mut quality = |k: i32| -> i32 {
            if narrow && k != n {
                return 3;
            }
            if self.nvof.is_none()
                && let Some(cell) = crate::core::cache_cell(&self.quality_cells, i64::from(k), 64)
            {
                let mut fresh = false;
                let value = cell.get_or_init(|| {
                    let field = load(k)?;
                    fresh = true;
                    let (class, cached) =
                        engine::quality(&field, &params, &limits, &mut luma_table, &mut luma);
                    Some(std::sync::Arc::new((class, cached)))
                });
                return value.as_ref().map_or(3, |value| {
                    if !fresh {
                        luma.copy_from_slice(&value.1);
                    }
                    value.0
                });
            }
            if let Some(class) = self.cached_quality(k, &mut luma) {
                return class;
            }
            let Some(field) = load(k) else {
                return 3;
            };
            let (class, cached) =
                engine::quality(&field, &params, &limits, &mut luma_table, &mut luma);
            self.store_quality(k, class, &cached);
            class
        };
        let (class, neighbors_ok) = engine::classify(&params, n, phase, &mut quality);
        let field = || load(n).unwrap_or_else(|| std::sync::Arc::new(VectorField::new(shape)));
        phase = engine::adapt_phase(&params, &rates, raw, class, phase);
        let source = fetch.get(self.clips.source, n);
        let next_source = fetch.get(self.clips.source, n + 1);
        if source.is_null() || next_source.is_null() {
            fetch.drop(source);
            fetch.drop(next_source);
            return std::ptr::null();
        }
        let copy = engine::copy_choice(&params, phase, class, self.options.debug_vectors());
        let copy = copy.or_else(|| {
            (params.fast >= 1
                && blend.is_none()
                && self.image.is_none()
                && self.options.mask_still().is_none()
                && self.options.mask_peel().is_none()
                && !self.options.debug_qmap()
                && !self.options.debug_qmode()
                && !self.options.debug_tt()
                && unsafe { self.identical(&api, source, next_source) })
            .then_some(phase > 127)
        });
        if let Some(use_next) = copy {
            let (selected, other) = if use_next {
                (next_source, source)
            } else {
                (source, next_source)
            };
            let output = unsafe {
                self.padded_output(
                    selected,
                    source,
                    next_source,
                    frame,
                    n,
                    std::ptr::null(),
                    core,
                    vsapi,
                )
            };
            if use_next && !output.is_null() && output != selected {
                unsafe { self.hold(&api, output.cast_mut(), source) };
            }
            fetch.drop(other);
            if !output.is_null() && engine::needs_vectors(phase) {
                let field = field();
                unsafe {
                    self.reference_overlays(
                        &api,
                        output.cast_mut(),
                        frame,
                        class,
                        &field,
                        (&luma, &limits),
                    );
                };
                if self.options.debug_tt() {
                    unsafe { self.apply_timing_bar(&api, output.cast_mut(), frame) };
                }
            }
            return output;
        }
        let (use_fwd, use_bwd, force13) = engine::directions(&params, phase, class);
        let field = field();
        let gpu_failed = std::cell::Cell::new(false);
        let route = held.route(self, n);
        let calculate = |cpu| unsafe {
            self.reference_calculate(
                &api,
                &fetch,
                &field,
                source,
                next_source,
                n,
                frame,
                phase,
                use_fwd,
                use_bwd,
                neighbors_ok,
                force13,
                class,
                (&luma, &limits),
                &params,
                &vector_data,
                blend,
                held,
                route,
                core,
                cpu,
                &gpu_failed,
            )
        };
        let fits_cpu = self.cpu_fits();
        let output = if let Some((_, gpu, _)) = route {
            if blend.is_none() {
                gpu.retry();
            }
            let mut output;
            let mut mark;
            loop {
                mark = gpu.mark();
                let admitted = blend.is_none().then(|| gpu.admit());
                output = calculate(gpu.cpu_render() && fits_cpu);
                drop(admitted);
                if !output.is_null() || blend.is_some() || !gpu.recover(mark) {
                    break;
                }
            }
            let retry = output.is_null()
                && fits_cpu
                && gpu_failed.get()
                && !gpu.cpu_render()
                && blend.is_none_or(|job| !job.taken() && !gpu.exhausted_since(mark));
            if retry {
                self.fallback_notice.call_once(|| {
                    eprintln!("open-svpflow: GPU render failed, using the CPU render");
                });
                output = calculate(true);
            }
            output
        } else {
            calculate(false)
        };
        fetch.drop(source);
        fetch.drop(next_source);
        output
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::fn_params_excessive_bools
    )]
    unsafe fn reference_calculate(
        &self,
        api: &frame::PlaneApi,
        fetch: &Fetch,
        field: &VectorField,
        source: vs::ConstRaw,
        next_source: vs::ConstRaw,
        n: i32,
        frame: i32,
        phase: i32,
        use_fwd: bool,
        use_bwd: bool,
        neighbors_ok: bool,
        force13: bool,
        class: i32,
        (luma, limits): (&[u8], &SceneLimits),
        params: &ReferenceParams,
        vector_data: &metadata::VectorData,
        blend: Option<&crate::gpu::BlendJob>,
        held: &Held,
        route: Option<(usize, &crate::gpu::GpuContext, usize)>,
        core: vs::Raw,
        cpu: bool,
        gpu_failed: &std::cell::Cell<bool>,
    ) -> vs::ConstRaw {
        let shape = *field.shape();
        let width = shape.packed_width();
        let height = shape.packed_height();
        let time = engine::render_time(phase, use_fwd, use_bwd);
        let neither = !use_fwd && !use_bwd;
        let neighbors = neighbors_ok && params.algo == 23 && !neither;
        let selected = engine::select(params.algo, use_fwd, use_bwd, neighbors, force13);
        let adaptive_blend = blend.is_some_and(crate::gpu::BlendJob::is_adaptive);
        let gpu_cover = !cpu
            && !adaptive_blend
            && self.render_mode == 2
            && route.is_some_and(|(_, gpu, _)| blend.is_none() || gpu.supports_blend_cover())
            && selected >= 21
            && params.sad.is_none();
        let engine::Masks {
            cover_bwd,
            cover_fwd,
            sad: sad_masks,
        } = engine::masks(
            field,
            params,
            time,
            neither,
            selected >= 21 && !gpu_cover && !adaptive_blend,
        );
        let want_extended = selected == 23;
        let (zerox, zeroy) = (self.options.debug_zerox(), self.options.debug_zeroy());
        let motion_key = engine::motion_key(n, use_fwd, use_bwd, want_extended, (zerox, zeroy));
        let compute = || {
            std::sync::Arc::new(engine::motions(
                field,
                self.render_mode == 2 && !cpu,
                use_fwd,
                use_bwd,
                want_extended,
                (zerox, zeroy),
                |k| self.cached_field(fetch, api, (k, n), shape),
                n,
            ))
        };
        let cap = cache_cap(usize::try_from(width * height).unwrap_or(0) * 16);
        let motions = if cpu || self.options.debug_qmap() || self.options.debug_vectors() {
            compute()
        } else if let Some(cell) = crate::core::cache_cell(&self.motion_cache, motion_key, cap) {
            cell.get_or_init(|| Some(compute()))
                .clone()
                .unwrap_or_else(compute)
        } else {
            compute()
        };
        let overlay = (neighbors && self.options.debug_qmap())
            .then(|| {
                let load = |k| self.cached_field(fetch, api, (k, n), shape);
                load(n + 1).or_else(|| load(n - 1))
            })
            .flatten();
        let field = overlay.as_deref().unwrap_or(field);
        let [fwd_x, fwd_y, bwd_x, bwd_y, next_x, next_y, prev_x, prev_y] =
            motions.each_ref().map(Vec::as_slice);
        let interp = !neither && !params.block;
        let sad = engine::merged_sad(selected, sad_masks.as_ref());
        let kind = engine::kind(selected, sad.is_some());
        let chroma = self.chroma();
        let mut renderer = Renderer::new(RenderShape {
            depth: crate::video_format::source_depth(&self.video_info)
                .max(8)
                .unsigned_abs(),
            ..engine::render_shape(
                vector_data,
                self.video_info.width,
                self.video_info.height,
                params.area_blend,
                chroma,
            )
        });
        renderer.set_time(time);
        renderer.set_fast(params.fast, params.fast_cpu());
        if self.render_mode == 2
            && !cpu
            && let Some((device, gpu, local_pair)) = route
        {
            let linear = engine::gpu_linear(params, self.video_info.width);
            let kernel_params = engine::gpu_params(
                params,
                vector_data,
                (self.video_info.width, self.video_info.height),
                chroma,
                selected,
                time,
                sad_masks.is_some(),
                self.options.dither(),
            );
            let layout = gpu_cover.then(|| field.cover_layout(params.cover));
            let vectors = |out: &mut Vec<i16>| field.cover_vectors(out);
            let cover = layout.as_ref().map(|layout| crate::gpu::Cover {
                key: i64::from(n),
                vectors: &vectors,
                layout,
                times: [256 - time, time],
            });
            let Ok(layer) = (unsafe {
                self.layer(api, fetch, device, gpu, n, params, vector_data, field, held)
            }) else {
                gpu_failed.set(true);
                return std::ptr::null();
            };
            let output = unsafe {
                self.reference_gpu(
                    api,
                    gpu,
                    source,
                    next_source,
                    n,
                    frame,
                    kernel_params,
                    linear,
                    width,
                    height,
                    [
                        (bwd_x, bwd_y),
                        (fwd_x, fwd_y),
                        (prev_x, prev_y),
                        (next_x, next_y),
                    ],
                    (&cover_fwd, &cover_bwd),
                    sad_masks
                        .as_ref()
                        .map(|(first, second)| (&second[..], &first[..])),
                    local_pair,
                    motion_key,
                    blend,
                    layer.as_ref(),
                    cover.as_ref(),
                    core,
                )
            };
            gpu_failed.set(output.is_null());
            if !output.is_null() {
                unsafe {
                    self.reference_overlays(
                        api,
                        output.cast_mut(),
                        frame,
                        class,
                        field,
                        (luma, limits),
                    );
                };
                unsafe { self.apply_light_border(api, output.cast_mut(), frame) };
                if self.options.debug_tt() {
                    unsafe { self.apply_timing_bar(api, output.cast_mut(), frame) };
                }
            }
            return output;
        }
        let vectors = PackedVectors {
            fwd_x,
            fwd_y,
            bwd_x,
            bwd_y,
            next_fwd_x: next_x,
            next_fwd_y: next_y,
            prev_bwd_x: prev_x,
            prev_bwd_y: prev_y,
            cover_bwd: &cover_bwd,
            cover_fwd: &cover_fwd,
            sad: sad.as_deref().unwrap_or(&[]),
        };
        let draw = (kind, interp, &renderer, &vectors);
        let frames = (source, next_source, n, shape.pel);
        let drawn = if crate::video_format::source_depth(&self.video_info) > 8 {
            let expand = |k: i32, planes| self.cached_lean_expand::<u16>(i64::from(k), planes);
            unsafe { self.draw(api, frames, draw, expand, core) }.map(|(output, _)| (output, None))
        } else {
            let expand = |k: i32, planes| {
                let super_data = metadata::super_data(self.sdata);
                if super_data.lean() || super_data.luma_only() {
                    return self.cached_lean_expand(i64::from(k), planes);
                }
                let sup = fetch.get(self.clips.super_clip, k);
                let planes = unsafe {
                    super_frame_planes(
                        api,
                        sup,
                        &self.video_info,
                        self.super_info.as_ref(),
                        self.sdata,
                    )
                };
                let expand = planes.and_then(|planes| self.cached_expand(i64::from(k), &planes));
                fetch.drop(sup);
                expand
            };
            unsafe { self.draw(api, frames, draw, expand, core) }
                .map(|(output, dst)| (output, Some(dst)))
        };
        let Some((output, dst)) = drawn else {
            return std::ptr::null();
        };
        let h = usize::try_from(self.video_info.height).unwrap_or(0);
        let w = usize::try_from(self.video_info.width).unwrap_or(0);
        let (cx, cy) = (chroma.0 as usize, chroma.1 as usize);
        if let Some(mut dst) = dst {
            let raw = unsafe {
                (
                    crate::peel::planes(api, source, (h, h / cy), 8),
                    crate::peel::planes(api, next_source, (h, h / cy), 8),
                )
            };
            let phase = if selected == 1 { 256 - time } else { time };
            let phase = phase as f32 / 256.0;
            if let (Some(limits), (Some(first), Some(second))) = (self.options.mask_still(), raw) {
                let mask =
                    crate::core::cache_cell(&self.still_cache, n.into(), 8).and_then(|cell| {
                        let (a, b) = (first[0], second[0]);
                        let mask =
                            || svpflow_core::still::mask(a.data, b.data, a.pitch, w, h, limits);
                        cell.get_or_init(|| Some(std::sync::Arc::new(mask())))
                            .clone()
                    });
                if let Some(mask) = mask {
                    for (plane, target) in
                        [&mut dst.y, &mut dst.u, &mut dst.v].into_iter().enumerate()
                    {
                        let (a, b) = (first[plane], second[plane]);
                        let (w, h) = if plane == 0 { (w, h) } else { (w / cx, h / cy) };
                        let (data, pitch) = (&mut *target.data, target.pitch);
                        let size = self.video_info.width as usize;
                        svpflow_core::still::apply(
                            data, pitch, a.data, b.data, a.pitch, w, h, &mask, size, phase,
                        );
                    }
                }
            }
            let fit = self.layer_cpu(api, fetch, n, vector_data, held);
            // a gpu failure can leave this chunk without cpu frames
            if fit.is_none()
                && self.layer_plan().is_some()
                && crate::video_format::is_cpu_source(&self.video_info)
            {
                unsafe { api.free(output.cast_const()) };
                return std::ptr::null();
            }
            if let (Some(fit), (Some(first), Some(second))) = (fit, raw) {
                let fit = fit.layer((w, h), cx);
                let frames = layer::Frames {
                    first,
                    second,
                    time: phase,
                };
                let motion = crate::peel::motion((fwd_x, fwd_y), (bwd_x, bwd_y), vector_data);
                if !fit.empty() {
                    for (plane, target) in
                        [&mut dst.y, &mut dst.u, &mut dst.v].into_iter().enumerate()
                    {
                        fit.render(plane, target.data, target.pitch, &frames, &motion, selected);
                    }
                }
            }
        }
        unsafe { self.hold(api, output, source) };
        unsafe { self.reference_overlays(api, output, frame, class, field, (luma, limits)) };
        unsafe { self.apply_light_border(api, output, frame) };
        if self.options.debug_tt() {
            unsafe { self.apply_timing_bar(api, output, frame) };
        }
        let timing = self.options.timing(&self.video_info.source());
        let ratio = crate::core::f64_i64(timing.frame_num) / crate::core::f64_i64(timing.frame_den);
        let raw_phase = timing.raw_phase_256(frame, n);
        unsafe { api.copy_interpolated_timing(source, next_source, output, raw_phase, ratio) };
        output.cast_const()
    }

    #[allow(clippy::type_complexity)]
    unsafe fn draw<T: Pooled>(
        &self,
        api: &frame::PlaneApi,
        (source, next_source, n, pel): (vs::ConstRaw, vs::ConstRaw, i32, i32),
        (kind, interp, renderer, vectors): (Algo, bool, &Renderer, &PackedVectors<'_>),
        expand: impl Fn(i32, [(&'static [T], usize); 3]) -> Option<std::sync::Arc<SuperExpand<T>>>,
        core: vs::Raw,
    ) -> Option<(vs::Raw, FrameMut<'static, T>)> {
        let size = size_of::<T>();
        let h = usize::try_from(self.video_info.height).ok()?;
        let w = usize::try_from(self.video_info.width).ok()?;
        let (cx, cy) = self.chroma();
        let (cx, cy) = (cx as usize, cy as usize);
        let merged = |k: i32, raw: vs::ConstRaw| -> Option<Merged<T>> {
            let plane = |p: i32, rows: usize| -> Option<(&'static [T], usize)> {
                let (ptr, pitch, len) = unsafe { api.read_plane(raw, p, rows) }?;
                let data = unsafe { slice::from_raw_parts(ptr.cast::<T>(), len / size) };
                Some((data, pitch / size))
            };
            let planes = [plane(0, h)?, plane(1, h / cy)?, plane(2, h / cy)?];
            if pel <= 1 || !self.request_super {
                let [(y, y_pitch), (u, uv_pitch), (v, _)] = planes;
                return Some(Merged {
                    _keep: None,
                    y,
                    u,
                    v,
                    y_pitch,
                    uv_pitch,
                    slack: 0,
                });
            }
            let expand = expand(k, planes)?;
            let (y, u, v, y_pitch, uv_pitch) = expand.parts();
            let (y, u, v) = unsafe {
                (
                    slice::from_raw_parts(y.as_ptr(), y.len()),
                    slice::from_raw_parts(u.as_ptr(), u.len()),
                    slice::from_raw_parts(v.as_ptr(), v.len()),
                )
            };
            Some(Merged {
                _keep: Some(expand),
                y,
                u,
                v,
                y_pitch,
                uv_pitch,
                slack: crate::core::EXPAND_SLACK,
            })
        };
        let cur = merged(n, source)?;
        let nxt = merged(n + 1, next_source)?;
        let output_info = self.output_info();
        let output = unsafe {
            api.new_frame(
                self.video_info.format,
                output_info.width,
                output_info.height,
                source,
                core,
            )
        }?;
        let (pad_x, pad_y) = self.options.padding(&self.video_info.source());
        let plane_mut = |p: i32, rows: usize| -> Option<PlaneMut<'static, T>> {
            let (dx, dy) = if p == 0 { (1, 1) } else { (cx, cy) };
            let (px, py) = (
                usize::try_from(pad_x).ok()? / dx,
                usize::try_from(pad_y).ok()? / dy,
            );
            let (ptr, pitch, len) = unsafe { api.write_plane(output, p, rows + 2 * py) }?;
            let pitch = pitch / size;
            let start = py * pitch + px;
            let span = (rows.checked_sub(1)?) * pitch + w / dx;
            if start + span > len / size {
                return None;
            }
            let data = unsafe { slice::from_raw_parts_mut(ptr.cast::<T>().add(start), span) };
            Some(PlaneMut { data, pitch })
        };
        let (Some(y), Some(u), Some(v)) =
            (plane_mut(0, h), plane_mut(1, h / cy), plane_mut(2, h / cy))
        else {
            unsafe { api.free(output.cast_const()) };
            return None;
        };
        let mut dst = FrameMut { y, u, v };
        renderer.render(kind, interp, &mut dst, nxt.frame(), cur.frame(), vectors);
        Some((output, dst))
    }
}

fn draw_quality_map(
    map: &[u8],
    shape: &FieldShape,
    (step_x, step_y): (i32, i32),
    (w, h): (i32, i32),
    (y, yp): (&mut [u8], usize),
    (u, v, up, (sx, sy)): (&mut [u8], &mut [u8], usize, (u32, u32)),
) {
    let mut color = [0u8; 3];
    for by in 0..shape.grid_h {
        for bx in 0..shape.grid_w {
            color = match map[(bx + shape.grid_w * by) as usize] {
                0 => [29, 255, 107],
                1 => [149, 43, 21],
                2 => [255, 0, 148],
                3 => [76, 84, 255],
                0xFF => continue,
                _ => color,
            };
            for py in by * step_y..(by + 1) * step_y {
                if py < 0 || py >= h {
                    continue;
                }
                for px in bx * step_x..(bx + 1) * step_x {
                    if px < 0 || px >= w {
                        continue;
                    }
                    let (py, px) = (py as usize, px as usize);
                    let blend = |dst: &mut u8, c: u8| {
                        *dst = ((20 * u16::from(c) + 235 * u16::from(*dst)) >> 8) as u8;
                    };
                    blend(&mut y[py * yp + px], color[0]);
                    let c = (py >> sy) * up + (px >> sx);
                    blend(&mut u[c], color[1]);
                    blend(&mut v[c], color[2]);
                }
            }
        }
    }
}

#[allow(clippy::too_many_lines)]
fn draw_vectors(
    (xs, ys, sad): (&[u16], &[u16], &[u8]),
    shape: &FieldShape,
    (w, h): (i32, i32),
    (zero_x, zero_y): (bool, bool),
    (y, yp): (&mut [u8], usize),
    (u, v, up, (sx, sy)): (&mut [u8], &mut [u8], usize, (u32, u32)),
) {
    let step_x = shape.block_w - shape.overlap_x;
    let step_y = shape.block_h - shape.overlap_y;
    let packed = shape.packed_width();
    let mut put = |px: i32, py: i32, c: [i32; 3], blend: bool| {
        let (x, yy) = (px as usize, py as usize);
        let mix = |dst: &mut u8, c: i32| {
            *dst = if blend {
                ((140 * u16::from(c as u8) + 115 * u16::from(*dst)) >> 8) as u8
            } else {
                c as u8
            };
        };
        mix(&mut y[yy * yp + x], c[0]);
        let ci = (yy >> sy) * up + (x >> sx);
        mix(&mut u[ci], c[1]);
        mix(&mut v[ci], c[2]);
    };
    for by in 0..shape.grid_h {
        for bx in 0..shape.grid_w {
            let cx = bx * step_x + shape.block_w / 2;
            let cy = by * step_y + shape.block_h / 2;
            let index = (bx + packed * by) as usize;
            let m = i32::from(sad[index]);
            let color = [
                (76 * m + 255 * (255 - m)) >> 8,
                (((255 - m) << 7) + 84 * m) >> 8,
                (255 * m + ((255 - m) << 7)) >> 8,
            ];
            let (mut x0, mut y0) = (cx - 1, cy - 1);
            let inside = |x: i32, yv: i32| x >= 0 && x < w && yv >= 0 && yv < h;
            if y0 < h && y0 >= 0 {
                for px in [x0, cx - 2, cx] {
                    if px < w && px >= 0 {
                        put(px, y0, color, true);
                    }
                }
            }
            if inside(x0, cy - 2) {
                put(x0, cy - 2, color, true);
            }
            if inside(x0, cy) {
                put(x0, cy, color, true);
            }
            let (vy, ay) = if zero_y {
                if zero_x {
                    continue;
                }
                (0, 0)
            } else {
                let vy = i32::from(ys[index]) - 1024;
                (vy, vy.abs())
            };
            let (x1, ax, sx) = if zero_x {
                if ay <= 1 {
                    continue;
                }
                (x0, 0, -1)
            } else {
                let vx = i32::from(xs[index]) - 1024;
                let (x1, ax) = (x0 + vx, vx.abs());
                if ay <= 1 && ax <= 1 {
                    continue;
                }
                (x1, ax, if x0 < x1 { 1 } else { -1 })
            };
            let y1 = y0 + vy;
            let sy = if y0 < y1 { 1 } else { -1 };
            let mut err = ax - ay;
            let mut state = 0;
            loop {
                match state {
                    0 => {
                        if y0 >= 0 && inside(x0, y0) {
                            put(x0, y0, color, false);
                        }
                        state = 1;
                    }
                    1 => state = if y0 == y1 { 2 } else { 3 },
                    2 => {
                        if x0 == x1 {
                            break;
                        }
                        state = 3;
                    }
                    _ => {
                        let e2 = 2 * err;
                        if e2 > -ay {
                            x0 += sx;
                            err -= ay;
                        }
                        if ax <= e2 {
                            state = 0;
                            continue;
                        }
                        y0 += sy;
                        err += ax;
                        if y0 >= 0 {
                            if inside(x0, y0) {
                                put(x0, y0, color, false);
                            }
                            state = 1;
                        } else {
                            state = if y0 == y1 { 2 } else { 3 };
                        }
                    }
                }
            }
        }
    }
}

fn nvof_extra(params: &ReferenceParams) -> i32 {
    i32::from(params.level != 0 || params.algo == 23 || params.algo > 89)
}

fn request_all(
    request_frame: vs::RequestFrameFilter,
    mut wanted: Vec<(vs::Raw, i32)>,
    frame_ctx: vs::Raw,
) {
    wanted.sort_unstable_by_key(|&(node, k)| (node as usize, k));
    wanted.dedup();
    for (node, k) in wanted {
        request_node(request_frame, node, k, frame_ctx);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn abs_diff_row_step4_avx2(a: &[u8], b: &[u8]) -> (u64, u64) {
    use std::arch::x86_64::{
        _mm256_add_epi64, _mm256_and_si256, _mm256_extract_epi64, _mm256_loadu_si256,
        _mm256_sad_epu8, _mm256_set1_epi32, _mm256_setzero_si256,
    };
    let len = a.len().min(b.len());
    let mask = _mm256_set1_epi32(0x0000_00FF);
    let mut acc = _mm256_setzero_si256();
    let mut x = 0usize;
    let mut count = 0u64;
    while x + 32 <= len {
        unsafe {
            let va = _mm256_and_si256(_mm256_loadu_si256(a.as_ptr().add(x).cast()), mask);
            let vb = _mm256_and_si256(_mm256_loadu_si256(b.as_ptr().add(x).cast()), mask);
            acc = _mm256_add_epi64(acc, _mm256_sad_epu8(va, vb));
        }
        x += 32;
        count += 8;
    }
    let mut total = (_mm256_extract_epi64::<0>(acc) as u64)
        + (_mm256_extract_epi64::<1>(acc) as u64)
        + (_mm256_extract_epi64::<2>(acc) as u64)
        + (_mm256_extract_epi64::<3>(acc) as u64);
    while x < len {
        total += u64::from(a[x].abs_diff(b[x]));
        count += 1;
        x += 4;
    }
    (total, count)
}

#[cfg(target_arch = "aarch64")]
fn abs_diff_row_step4_neon(a: &[u8], b: &[u8]) -> (u64, u64) {
    use std::arch::aarch64::{
        vabdq_u8, vaddlvq_u32, vandq_u8, vdupq_n_u32, vld1q_u8, vpadalq_u16, vpaddlq_u8,
        vreinterpretq_u8_u32,
    };
    let len = a.len().min(b.len());
    let mask = unsafe { vreinterpretq_u8_u32(vdupq_n_u32(0x0000_00FF)) };
    let mut acc = unsafe { vdupq_n_u32(0) };
    let mut x = 0usize;
    let mut count = 0u64;
    while x + 16 <= len {
        unsafe {
            let va = vld1q_u8(a.as_ptr().add(x));
            let vb = vld1q_u8(b.as_ptr().add(x));
            let diff = vandq_u8(vabdq_u8(va, vb), mask);
            acc = vpadalq_u16(acc, vpaddlq_u8(diff));
        }
        x += 16;
        count += 4;
    }
    let mut total = unsafe { vaddlvq_u32(acc) };
    while x < len {
        total += u64::from(a[x].abs_diff(b[x]));
        count += 1;
        x += 4;
    }
    (total, count)
}

fn abs_diff_step4(
    first: &[u8],
    second: &[u8],
    stride: usize,
    width: usize,
    height: usize,
) -> Option<(u64, u64)> {
    #[cfg(target_arch = "x86_64")]
    let avx2 = std::arch::is_x86_feature_detected!("avx2");
    let mut total = 0u64;
    let mut count = 0u64;
    for y in (0..height).step_by(4) {
        let range = y * stride..y * stride + width;
        let a = first.get(range.clone())?;
        let b = second.get(range)?;
        #[cfg(target_arch = "x86_64")]
        let (rt, rc) = if avx2 {
            unsafe { abs_diff_row_step4_avx2(a, b) }
        } else {
            let mut t = 0u64;
            let mut c = 0u64;
            for (&x, &y) in a.iter().zip(b).step_by(4) {
                t += u64::from(x.abs_diff(y));
                c += 1;
            }
            (t, c)
        };
        #[cfg(target_arch = "aarch64")]
        let (rt, rc) = abs_diff_row_step4_neon(a, b);
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        let (rt, rc) = {
            let mut t = 0u64;
            let mut c = 0u64;
            for (&x, &y) in a.iter().zip(b).step_by(4) {
                t += u64::from(x.abs_diff(y));
                c += 1;
            }
            (t, c)
        };
        total += rt;
        count += rc;
    }
    Some((total, count))
}
