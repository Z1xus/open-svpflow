use super::{
    Arg, Buffer, CHAIN_PIN, CL_DEVICE_LOCAL_MEM_SIZE, CL_DEVICE_MAX_WORK_GROUP_SIZE, CL_FALSE,
    CL_SUCCESS, Frame, Handle, RefineGpu, SearchMems, Session, Uploaded, Variant, bytes,
    compact_params, recalc_args,
};
use crate::analyse::chain::{ChainPlan, LevelPlan, Pyramid, RANK_BLOCKS, RefinePlan};
use std::ptr::null_mut;

pub(super) const CHAIN: &str = include_str!("chain.cl");

const FREQ: usize = 16384;
const SORT_SCRATCH: usize = 2 * RANK_BLOCKS as usize;
const SORT_GROUP: usize = 256;
const SORT_LOCAL_BYTES: usize = 2 * RANK_BLOCKS as usize + 2 * SORT_GROUP * 16 + 4 * SORT_GROUP;
fn slab(bytes: usize) -> usize {
    bytes.next_multiple_of(256)
}

#[derive(Clone, Copy)]
struct Slabs {
    out: usize,
    pred: usize,
    min: usize,
    rev: usize,
    q: usize,
    dirty: usize,
}

impl Slabs {
    fn new(lp: &LevelPlan) -> Self {
        let nb = (lp.blk_x * lp.blk_y) as usize;
        let total = nb + lp.border;
        Self {
            out: slab(total * 16),
            pred: slab(nb * 8),
            min: slab(nb * 4),
            rev: slab(nb * 12),
            q: slab(160),
            dirty: slab(total),
        }
    }

    fn stride(&self) -> [i32; 8] {
        [
            (self.out / 16) as i32,
            (self.pred / 8) as i32,
            (self.min / 4) as i32,
            (self.rev / 8) as i32,
            0,
            0,
            0,
            0,
        ]
    }
}

struct Shared {
    pred: usize,
    res: usize,
    dirty: usize,
    min: usize,
    out: [usize; 2],
}

#[derive(Default)]
struct LevelBuffers {
    q: Buffer,
    q2: Buffer,
    rev: Buffer,
}

#[derive(Default)]
pub(super) struct ChainBuffers {
    levels: Vec<LevelBuffers>,
    pred: Buffer,
    res: [Buffer; 2],
    aux: Buffer,
    cen: Buffer,
    out: [Buffer; 2],
    dirty: [Buffer; 2],
    minsad: Buffer,
    minidx: Buffer,
    hist: Buffer,
    gest: Buffer,
    sort: Buffer,
    flags: Buffer,
    overrides: Buffer,
    counter: Buffer,
    params: Buffer,
    words: Buffer,
}

#[derive(Clone, Copy)]
struct LevelMems {
    q: Handle,
    q2: Handle,
    pred: Handle,
    rev: Handle,
    res: [Handle; 2],
    aux: Handle,
    cen: Handle,
    out: Handle,
    dirty: [Handle; 2],
    minsad: Handle,
    minidx: Handle,
    slabs: Slabs,
}

impl RefineGpu {
    pub(crate) fn chain_ready(&self) -> bool {
        self.chain_program().is_some()
    }

    fn chain_program(&self) -> Option<usize> {
        *self.chain.get_or_init(|| {
            if self.device_limit(CL_DEVICE_MAX_WORK_GROUP_SIZE) < SORT_GROUP
                || self.device_limit(CL_DEVICE_LOCAL_MEM_SIZE) < SORT_LOCAL_BYTES
            {
                return None;
            }
            self.build(&format!(
                "#define FREQ {FREQ}\n#define SR_MAX {RANK_BLOCKS}\n#define SR_WG {SORT_GROUP}\n{CHAIN}"
            ))
        })
    }
}

impl Session<'_, '_> {
    unsafe fn chain_buf(
        &mut self,
        buffer: impl FnOnce(&mut ChainBuffers) -> &mut Buffer,
        size: usize,
    ) -> Option<(Handle, bool)> {
        let buffer = buffer(&mut self.unit.chain);
        let fresh = buffer.capacity < size.max(16);
        let mem = unsafe { self.gpu.buffer(buffer, size.max(16))? };
        Some((mem, fresh))
    }

    pub(super) unsafe fn build_levels(&mut self, up: &mut Uploaded, pyramid: Pyramid) -> bool {
        let Frame { pitches, .. } = up.frame;
        if pitches[1] != pitches[2] || up.frame.bases != [0; 3] {
            return false;
        }
        let Some(chain) = self.gpu.chain_program() else {
            return false;
        };
        let mems = up.mems.map(|m| m as Handle);
        let mut last: Handle = null_mut();
        for level in 1..pyramid.levels {
            let (g, p) = (pyramid.geom(level), pyramid.geom(level - 1));
            let (so_y, so_c, sp_y, sp_c) = if level == 1 {
                (0, 0, pitches[0] as i32, pitches[1] as i32)
            } else {
                let (y, c) = pyramid.offsets(level - 1);
                (
                    (up.coarse[0] + y) as i32,
                    (up.coarse[1] + c) as i32,
                    p.pitch as i32,
                    p.chroma_pitch as i32,
                )
            };
            let (d_y, d_c) = pyramid.offsets(level);
            let tiles = |w: i32, h: i32| (w.max(0) as usize).div_ceil(16) * (h.max(0) as usize).div_ceil(16);
            let n = (tiles(g.width, g.height) + 2 * tiles(g.chroma_width, g.chroma_height)).max(1) * 256;
            let args = [
                Arg::Mem(mems[0]),
                Arg::Mem(mems[1]),
                Arg::Mem(mems[2]),
                Arg::Mem(mems[0]),
                Arg::Mem(mems[1]),
                Arg::Mem(mems[2]),
                Arg::V4([sp_y, sp_c, g.pitch as i32, g.chroma_pitch as i32]),
                Arg::V4([g.width, g.height, g.chroma_width, g.chroma_height]),
                Arg::V4([
                    so_y,
                    so_c,
                    (up.coarse[0] + d_y) as i32,
                    (up.coarse[1] + d_c) as i32,
                ]),
            ];
            let launched = unsafe {
                self.launch(
                    (chain, c"reduce"),
                    &args,
                    n,
                    Some(256),
                    &[],
                    if level + 1 == pyramid.levels {
                        &raw mut last
                    } else {
                        null_mut()
                    },
                )
            };
            if launched.is_none() {
                return false;
            }
        }
        if !last.is_null() {
            unsafe {
                (self.gpu.cl.ReleaseEvent)(up.event as Handle);
                (self.gpu.cl.Flush)(self.unit.queue as Handle);
            }
            up.event = last as usize;
        }
        true
    }

    unsafe fn level_bufs(
        &mut self,
        lp: &LevelPlan,
        slabs: Slabs,
        shared: &Shared,
        dirs: usize,
    ) -> Option<LevelMems> {
        let level = lp.level as usize;
        let parity = level % 2;
        Some(unsafe {
            LevelMems {
                q: self
                    .chain_buf(|c| &mut c.levels[level].q, slabs.q * dirs)?
                    .0,
                q2: self
                    .chain_buf(|c| &mut c.levels[level].q2, slabs.q * dirs)?
                    .0,
                pred: self.chain_buf(|c| &mut c.pred, shared.pred)?.0,
                rev: self
                    .chain_buf(|c| &mut c.levels[level].rev, slabs.rev * dirs)?
                    .0,
                res: [
                    self.chain_buf(|c| &mut c.res[0], shared.res)?.0,
                    self.chain_buf(|c| &mut c.res[1], shared.res)?.0,
                ],
                aux: self.chain_buf(|c| &mut c.aux, shared.res)?.0,
                cen: self.chain_buf(|c| &mut c.cen, shared.res)?.0,
                out: self
                    .chain_buf(|c| &mut c.out[parity], shared.out[parity])?
                    .0,
                dirty: [
                    self.chain_buf(|c| &mut c.dirty[0], shared.dirty)?.0,
                    self.chain_buf(|c| &mut c.dirty[1], shared.dirty)?.0,
                ],
                minsad: self.chain_buf(|c| &mut c.minsad, shared.min)?.0,
                minidx: self.chain_buf(|c| &mut c.minidx, shared.min)?.0,
                slabs,
            }
        })
    }

    pub(crate) fn chain(
        &mut self,
        plan: &ChainPlan,
        top_out: &[Vec<[i32; 4]>],
    ) -> Option<Vec<usize>> {
        let tickets = self.enqueue_chain(plan, top_out);
        // work that went out before a failure still uses the buffers
        if tickets.is_none() {
            unsafe { (self.gpu.cl.Finish)(self.unit.queue as Handle) };
        }
        tickets
    }

    fn enqueue_chain(&mut self, plan: &ChainPlan, top_out: &[Vec<[i32; 4]>]) -> Option<Vec<usize>> {
        self.flush();
        let chain = self.gpu.chain_program()?;
        let out_dirs = 1 + usize::from(plan.both);
        let dirs = if plan.mirror { 1 } else { out_dirs };
        let top = plan.top();
        let min_level = plan.start_level.min(top);
        let blocks = plan.output_blocks();
        let mut infos = Vec::new();
        for slot in 0..2 {
            let frame = self.frames[slot].as_ref()?;
            let state = frame.entry.state.lock().ok()?;
            let up = state.as_ref()?;
            if up.pyramid != Some(plan.pyramid) {
                return None;
            }
            infos.push((frame.mems.map(|m| m as Handle), up.coarse));
        }
        if infos[0].1 != infos[1].1 || infos[0].1[1] != infos[0].1[2] {
            return None;
        }
        let events: Vec<Handle> = self.upload_events();
        let queue = self.unit.queue as Handle;
        let stale = std::mem::replace(&mut self.unit.chain_stale, true);
        let all: Vec<Slabs> = plan.levels.iter().map(Slabs::new).collect();
        let most = |size: fn(&Slabs) -> usize| all.iter().map(size).max().unwrap_or(0) * dirs;
        let parity = |p: usize| {
            all.iter()
                .skip(p)
                .step_by(2)
                .map(|s| s.out)
                .max()
                .unwrap_or(0)
                * out_dirs
        };
        let min_bytes = most(|s| s.min).max(if plan.mirror { slab(blocks * 4) } else { 0 });
        let shared = Shared {
            pred: most(|s| s.pred),
            res: most(|s| s.out),
            dirty: most(|s| s.dirty),
            min: min_bytes,
            out: [parity(0), parity(1)],
        };
        if self.unit.chain.levels.len() < plan.levels.len() {
            self.unit
                .chain
                .levels
                .resize_with(plan.levels.len(), LevelBuffers::default);
        }
        let mut bufs: Vec<LevelMems> = Vec::new();
        for (lp, slabs) in plan.levels.iter().zip(&all) {
            bufs.push(unsafe { self.level_bufs(lp, *slabs, &shared, dirs)? });
        }
        let ready = &mut self.unit.chain.minsad.tag;
        let need = shared.min / 4;
        if stale || (*ready as usize) < need {
            *ready = need as u64;
            unsafe {
                self.launch(
                    (chain, c"pinit"),
                    &[
                        Arg::Mem(bufs[0].minsad),
                        Arg::Mem(bufs[0].minidx),
                        Arg::Int(need as i32),
                        Arg::Int(need as i32),
                        Arg::Int(1),
                    ],
                    need,
                    Some(64),
                    &[],
                    null_mut(),
                )?;
            }
        }
        for (level, lp) in plan.levels.iter().enumerate() {
            if level < min_level {
                continue;
            }
            let b = bufs[level];
            let nb = (lp.blk_x * lp.blk_y) as usize;
            for d in 0..dirs {
                let mut q = lp.q;
                if level > 0 {
                    let (y, c) = plan.pyramid.offsets(level as i32);
                    let coarse = infos[0].1;
                    q[10] = (coarse[0] + y) as i32;
                    q[11] = (coarse[1] + c) as i32;
                    q[15] = q[10];
                    q[16] = q[11];
                }
                let mut q2 = q;
                q2[33] = 1;
                let (q, q2) = (self.hold(bytes(&q)), self.hold(bytes(&q2)));
                let at = d * b.slabs.q;
                for (mem, data) in [(b.q, q), (b.q2, q2)] {
                    if !unsafe { self.transfer_at(mem, at, data, std::ptr::null_mut()) } {
                        return None;
                    }
                }
                if level == top {
                    let out = self.hold(bytes(top_out.get(d)?));
                    if out.len() != (nb + lp.border) * 16
                        || !unsafe {
                            self.transfer_at(b.out, d * b.slabs.out, out, std::ptr::null_mut())
                        }
                    {
                        return None;
                    }
                }
            }
        }
        let mut waits: &[Handle] = &events;
        let both = i32::from(dirs > 1);
        for level in (min_level..top).rev() {
            let lp = &plan.levels[level];
            let (b, c) = (bufs[level], bufs[level + 1]);
            let nb = (lp.blk_x * lp.blk_y) as i32;
            let coarse = &plan.levels[level + 1];
            let cnb = (coarse.blk_x * coarse.blk_y) as i32;
            let (hist, _) = unsafe { self.chain_buf(|c| &mut c.hist, 2 * FREQ * 4)? };
            let (res, _) = unsafe { self.chain_buf(|c| &mut c.gest, 16)? };
            unsafe {
                self.launch(
                    (chain, c"gest"),
                    &[
                        Arg::Mem(c.out),
                        Arg::Int((c.slabs.out / 16) as i32),
                        Arg::Mem(hist),
                        Arg::Mem(res),
                        Arg::Int(cnb),
                    ],
                    256 * dirs,
                    Some(256),
                    waits,
                    null_mut(),
                )?;
                waits = &[];
                self.launch(
                    (chain, c"gfin"),
                    &[
                        Arg::Mem(res),
                        Arg::Mem(b.q),
                        Arg::Mem(b.q2),
                        Arg::Int((b.slabs.q / 4) as i32),
                        Arg::Int(lp.pel),
                        Arg::Int(both),
                    ],
                    1,
                    None,
                    &[],
                    null_mut(),
                )?;
            }
            let norm = 3 - lp.pel.ilog2() as i32;
            let geo = [
                lp.blk_x,
                lp.blk_y,
                coarse.blk_x,
                coarse.blk_y,
                lp.step_x,
                lp.step_y,
                lp.width as i32,
                lp.height as i32,
            ];
            let blend = [i32::from(lp.flat), norm, lp.step_x * lp.step_y, 0];
            let mut st = b.slabs.stride();
            st[4] = both;
            let mut st_coarse = st;
            st_coarse[0] = (c.slabs.out / 16) as i32;
            let global = nb as usize * dirs;
            unsafe {
                self.launch(
                    (chain, c"pred1"),
                    &[
                        Arg::Mem(c.out),
                        Arg::Mem(b.pred),
                        Arg::Mem(b.minsad),
                        Arg::V8(geo),
                        Arg::V4(blend),
                        Arg::V8(st_coarse),
                    ],
                    global,
                    Some(64),
                    &[],
                    null_mut(),
                )?;
                self.launch(
                    (chain, c"pred2"),
                    &[
                        Arg::Mem(b.pred),
                        Arg::Mem(b.minsad),
                        Arg::Mem(b.minidx),
                        Arg::V8(geo),
                        Arg::V8(st),
                    ],
                    global,
                    Some(64),
                    &[],
                    null_mut(),
                )?;
                self.launch(
                    (chain, c"pred3"),
                    &[
                        Arg::Mem(b.pred),
                        Arg::Mem(b.minsad),
                        Arg::Mem(b.minidx),
                        Arg::Mem(b.rev),
                        Arg::Int(nb),
                        Arg::V8(st),
                    ],
                    global,
                    Some(64),
                    &[],
                    null_mut(),
                )?;
            }
            if lp.rmax > 0 {
                if lp.sorted {
                    let (scratch, _) =
                        unsafe { self.chain_buf(|c| &mut c.sort, SORT_SCRATCH * 4 * dirs)? };
                    let mut st_sort = st;
                    st_sort[0] = (c.slabs.out / 16) as i32;
                    unsafe {
                        self.launch(
                            (chain, c"srank"),
                            &[
                                Arg::Mem(c.out),
                                Arg::Mem(b.rev),
                                Arg::Mem(scratch),
                                Arg::V8([
                                    lp.blk_x,
                                    lp.blk_y,
                                    coarse.blk_x,
                                    coarse.blk_y,
                                    0,
                                    0,
                                    0,
                                    0,
                                ]),
                                Arg::V4([plan.sort_shift, plan.sort_buckets, 0, 0]),
                                Arg::V8(st_sort),
                            ],
                            SORT_GROUP * dirs,
                            Some(SORT_GROUP),
                            &[],
                            null_mut(),
                        )?;
                    }
                    self.unit.chain.levels[level].rev.tag = 0;
                } else {
                    let tag = (u64::from(lp.blk_x as u32) << 32)
                        | u64::from(lp.blk_y as u32)
                        | (dirs as u64) << 62;
                    if self.unit.chain.levels[level].rev.tag != tag {
                        unsafe {
                            self.launch(
                                (chain, c"rank_serp"),
                                &[
                                    Arg::Mem(b.rev),
                                    Arg::Int(nb),
                                    Arg::Int(lp.blk_x),
                                    Arg::Int(lp.blk_y),
                                    Arg::V8(st),
                                ],
                                global,
                                Some(64),
                                &[],
                                null_mut(),
                            )?;
                        }
                        self.unit.chain.levels[level].rev.tag = tag;
                    }
                }
            }
            let mems = SearchMems {
                src: infos[0].0,
                reference: infos[1].0,
                q: b.q,
                q2: b.q2,
                pred: b.pred,
                rev: b.rev,
                res: b.res,
                aux: b.aux,
                cen: b.cen,
                out: b.out,
                dirty: b.dirty,
                dirs,
                strides: [
                    0,
                    (b.slabs.q / 4) as i32,
                    (b.slabs.pred / 8) as i32,
                    (b.slabs.rev / 8) as i32,
                    (b.slabs.out / 16) as i32,
                    b.slabs.dirty as i32,
                    0,
                    0,
                ],
            };
            unsafe { self.chain_search(lp, &mems)? };
        }
        let words_slab = slab(blocks * 8);
        let (words, _) = unsafe { self.chain_buf(|c| &mut c.words, words_slab * out_dirs)? };
        if min_level >= 1 {
            let l1 = &plan.levels[min_level];
            let b1 = bufs[min_level];
            let nb1 = (l1.blk_x * l1.blk_y) as usize;
            if plan.mirror {
                let g1 = plan.pyramid.geom(min_level as i32);
                let (off_y, _) = plan.pyramid.offsets(min_level as i32);
                let base_y = (infos[0].1[0] + off_y) as i32;
                let diag1 = f64::from(g1.width * g1.width + g1.height * g1.height).sqrt() as i32;
                let step_row = if l1.height >= 8 { plan.step_row } else { 1 };
                let mg = [l1.blk_x, l1.blk_y, l1.step_x, l1.step_y, 0, 0, 0, 0];
                unsafe {
                    self.launch(
                        (chain, c"mirror_l1_splat1"),
                        &[Arg::Mem(b1.out), Arg::Mem(b1.minsad), Arg::V8(mg)],
                        nb1,
                        Some(64),
                        waits,
                        null_mut(),
                    )?;
                    waits = &[];
                    self.launch(
                        (chain, c"mirror_l1_splat2"),
                        &[
                            Arg::Mem(b1.out),
                            Arg::Mem(b1.minsad),
                            Arg::Mem(b1.minidx),
                            Arg::V8(mg),
                        ],
                        nb1,
                        Some(64),
                        &[],
                        null_mut(),
                    )?;
                    self.launch(
                        (chain, c"mirror_l1_verify"),
                        &[
                            Arg::Mem(b1.out),
                            Arg::Mem(b1.minsad),
                            Arg::Mem(b1.minidx),
                            Arg::Mem(infos[1].0[0]),
                            Arg::Mem(infos[0].0[0]),
                            Arg::V8([
                                l1.blk_x,
                                l1.blk_y,
                                l1.step_x,
                                l1.step_y,
                                l1.width as i32,
                                l1.height as i32,
                                (b1.slabs.out / 16) as i32,
                                step_row,
                            ]),
                            Arg::V8([
                                g1.width,
                                g1.height,
                                g1.pitch as i32,
                                g1.pitch as i32,
                                diag1.max(1),
                                base_y,
                                0,
                                0,
                            ]),
                        ],
                        nb1,
                        Some(64),
                        &[],
                        null_mut(),
                    )?;
                }
            }
            let fw = plan.pyramid.width;
            let fh = plan.pyramid.height;
            let pitch = plan.pyramid.pitch as i32;
            let diag0 = (plan.out_pel * f64::from(fw * fw + fh * fh).sqrt() as i32).max(1);
            unsafe {
                self.launch(
                    (chain, c"upsample_bilateral"),
                    &[
                        Arg::Mem(b1.out),
                        Arg::Mem(infos[0].0[0]),
                        Arg::Mem(infos[1].0[0]),
                        Arg::Mem(words),
                        Arg::V8([
                            plan.out_grid[0],
                            plan.out_grid[1],
                            plan.out_grid[2],
                            plan.out_grid[3],
                            plan.out_grid[4],
                            plan.out_grid[5],
                            fw,
                            fh,
                        ]),
                        Arg::V8([
                            l1.blk_x,
                            l1.blk_y,
                            l1.width as i32,
                            l1.height as i32,
                            l1.step_x,
                            l1.step_y,
                            pitch,
                            pitch,
                        ]),
                        Arg::V8([
                            plan.out_pel,
                            diag0,
                            (b1.slabs.out / 16) as i32,
                            (words_slab / 8) as i32,
                            out_dirs as i32,
                            0,
                            0,
                            0,
                        ]),
                    ],
                    blocks * out_dirs,
                    Some(64),
                    waits,
                    null_mut(),
                )?;
            }
        } else {
            let out0 = bufs[0];
            let mut st = out0.slabs.stride();
            st[4] = both;
            st[5] = (words_slab / 8) as i32;
            match &plan.refine {
                None => unsafe {
                    self.launch(
                        (chain, c"packout"),
                        &[
                            Arg::Mem(out0.out),
                            Arg::Mem(words),
                            Arg::Int(blocks as i32),
                            Arg::V8(st),
                        ],
                        blocks * dirs,
                        Some(64),
                        &[],
                        null_mut(),
                    )?;
                },
                Some(refine) => {
                    for d in 0..dirs {
                        let (src_slot, ref_slot) = if d == 0 { (0, 1) } else { (1, 0) };
                        let offsets = (
                            (d * out0.slabs.out / 16) as i32,
                            (d * words_slab / 8) as i32,
                        );
                        unsafe {
                            self.chain_refine(
                                refine,
                                (out0.out, words),
                                offsets,
                                (infos[src_slot].0, infos[ref_slot].0),
                                (src_slot, ref_slot),
                                stale,
                            )?;
                        }
                    }
                }
            }
            if plan.mirror {
                let fw = plan.pyramid.width;
                let fh = plan.pyramid.height;
                let pitch = plan.pyramid.pitch as i32;
                let diag = (plan.out_pel * f64::from(fw * fw + fh * fh).sqrt() as i32).max(1);
                let step_row = if plan.out_grid[3] >= 8 {
                    plan.step_row
                } else {
                    1
                };
                let mg = [
                    plan.out_grid[0],
                    plan.out_grid[1],
                    plan.out_grid[4],
                    plan.out_grid[5],
                    plan.out_pel,
                    0,
                    0,
                    0,
                ];
                unsafe {
                    self.launch(
                        (chain, c"mirror_splat1"),
                        &[Arg::Mem(words), Arg::Mem(out0.minsad), Arg::V8(mg)],
                        blocks,
                        Some(64),
                        &[],
                        null_mut(),
                    )?;
                    self.launch(
                        (chain, c"mirror_splat2"),
                        &[
                            Arg::Mem(words),
                            Arg::Mem(out0.minsad),
                            Arg::Mem(out0.minidx),
                            Arg::V8(mg),
                        ],
                        blocks,
                        Some(64),
                        &[],
                        null_mut(),
                    )?;
                    self.launch(
                        (chain, c"mirror_verify"),
                        &[
                            Arg::Mem(words),
                            Arg::Mem(out0.minsad),
                            Arg::Mem(out0.minidx),
                            Arg::Mem(infos[1].0[0]),
                            Arg::Mem(infos[0].0[0]),
                            Arg::V8([
                                plan.out_grid[0],
                                plan.out_grid[1],
                                plan.out_grid[4],
                                plan.out_grid[5],
                                plan.out_grid[2],
                                plan.out_grid[3],
                                plan.out_pel,
                                (words_slab / 8) as i32,
                            ]),
                            Arg::V8([fw, fh, pitch, pitch, diag, step_row, 0, 0]),
                        ],
                        blocks,
                        Some(64),
                        &[],
                        null_mut(),
                    )?;
                }
            }
        }
        let mut tickets = Vec::new();
        for d in 0..out_dirs {
            let host = unsafe {
                self.gpu.pinned(
                    self.unit.queue,
                    &mut self.unit.pinned[CHAIN_PIN + d],
                    blocks * 8,
                )?
            };
            let mut done: Handle = std::ptr::null_mut();
            if unsafe {
                (self.gpu.cl.EnqueueReadBuffer)(
                    queue,
                    words,
                    CL_FALSE,
                    d * words_slab,
                    blocks * 8,
                    host.cast(),
                    0,
                    std::ptr::null(),
                    (&raw mut done).cast(),
                )
            } != CL_SUCCESS
            {
                return None;
            }
            if d + 1 == out_dirs {
                self.pending.push(done as usize);
            } else {
                unsafe { (self.gpu.cl.ReleaseEvent)(done) };
            }
            self.tickets.push((CHAIN_PIN + d, blocks));
            tickets.push(self.tickets.len() - 1);
        }
        if plan.mirror {
            self.unit.chain.minsad.tag = 0;
        }
        self.unit.chain_stale = false;
        Some(tickets)
    }

    unsafe fn chain_search(&mut self, lp: &LevelPlan, mems: &SearchMems) -> Option<()> {
        let programs = self.gpu.search_pair(
            Variant {
                shift: lp.shift,
                fast_flags: lp.fast_flags,
                ..Variant::new(lp.width, lp.height, lp.satd)
            },
            lp.rmax,
            &lp.q,
            lp.border,
        )?;
        let nb = (lp.blk_x * lp.blk_y) as usize;
        unsafe {
            self.launch_search(
                mems,
                (nb, lp.border),
                if lp.q[32] == 0 { lp.sweeps } else { 0 },
                programs,
                lp.width == 8 && lp.height == 8,
                &[],
            )
        }
    }

    unsafe fn chain_refine(
        &mut self,
        refine: &RefinePlan,
        (seed, words): (Handle, Handle),
        (seed_off, words_off): (i32, i32),
        (src, reference): ([Handle; 3], [Handle; 3]),
        (src_slot, ref_slot): (usize, usize),
        stale: bool,
    ) -> Option<()> {
        let chain = self.gpu.chain_program()?;
        let blocks = (refine.blk_x * refine.blk_y) as usize;
        let (flags, _) = unsafe { self.chain_buf(|c| &mut c.flags, blocks)? };
        let (ovr, _) = unsafe { self.chain_buf(|c| &mut c.overrides, blocks * 4)? };
        let (counter, fresh) = unsafe { self.chain_buf(|c| &mut c.counter, 4)? };
        if fresh || stale {
            let zero = self.hold(&[0u8; 4]);
            if !unsafe { self.transfer(counter, zero, null_mut()) } {
                return None;
            }
        }
        let r = refine;
        let (coarse_x, coarse_y) = (r.geometry[12], r.geometry[13]);
        unsafe {
            self.launch(
                (chain, c"ovf"),
                &[
                    Arg::Mem(seed),
                    Arg::Mem(flags),
                    Arg::Mem(ovr),
                    Arg::Mem(counter),
                    Arg::V8([
                        r.blk_x,
                        r.blk_y,
                        r.step_x,
                        r.step_y,
                        coarse_x,
                        coarse_y,
                        i32::from(r.flat),
                        r.norm,
                    ]),
                    Arg::V8([
                        r.odd_even[0],
                        r.odd_even[1],
                        r.odd_even[2],
                        r.odd_even[3],
                        r.bad_sad,
                        r.frame.0,
                        r.frame.1,
                        r.pel,
                    ]),
                    Arg::V4([r.norm_area, seed_off, 0, 0]),
                ],
                blocks,
                Some(64),
                &[],
                null_mut(),
            )?;
            self.launch(
                (chain, c"ovs"),
                &[
                    Arg::Mem(flags),
                    Arg::Mem(ovr),
                    Arg::Mem(counter),
                    Arg::Int(r.blk_x),
                    Arg::Int(r.blk_y),
                ],
                256,
                Some(256),
                &[],
                null_mut(),
            )?;
        }
        let (source, target) = (
            self.frames[src_slot].as_ref()?.frame,
            self.frames[ref_slot].as_ref()?.frame,
        );
        let program = self.gpu.program(Variant {
            shift: r.shift,
            dev: true,
            fast_flags: r.fast_flags,
            ..Variant::new(4, 4, r.satd)
        })?;
        let mut geometry = r.geometry;
        geometry[11] = 1;
        let params = self.hold(bytes(&compact_params(&source, &target, blocks, geometry)));
        let (params_mem, _) = unsafe { self.chain_buf(|c| &mut c.params, params.len())? };
        if !unsafe { self.transfer(params_mem, params, null_mut()) } {
            return None;
        }
        let args = recalc_args(
            src,
            reference,
            &[
                Arg::Mem(params_mem),
                Arg::Mem(seed),
                Arg::Mem(words),
                Arg::Mem(ovr),
                Arg::Int(seed_off),
                Arg::Int(words_off),
            ],
        );
        unsafe {
            self.launch(
                (program, c"recalc"),
                &args,
                blocks,
                Some(64),
                &[],
                null_mut(),
            )
        }
    }

    pub(crate) fn host_levels(
        &mut self,
        slot: usize,
        plan: &ChainPlan,
    ) -> Option<std::sync::Arc<[Vec<u8>; 3]>> {
        self.flush();
        let frame = self.frames[slot].as_ref()?;
        let mut state = frame.entry.state.lock().ok()?;
        let up = state.as_mut()?;
        if up.pyramid != Some(plan.pyramid) {
            return None;
        }
        if let Some(host) = &up.host {
            return Some(host.clone());
        }
        let first = plan.host_first();
        let queue = self.unit.queue as Handle;
        let wait = up.event as Handle;
        let mut host: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        let mut ranges: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (plane, data) in host.iter_mut().enumerate() {
            let mut total = 0usize;
            for level in first..plan.pyramid.levels {
                let g = plan.pyramid.geom(level);
                let (y, c) = plan.pyramid.offsets(level);
                let (rows, pitch, offset) = if plane == 0 {
                    (g.height, g.pitch, y)
                } else {
                    (g.chroma_height, g.chroma_pitch, c)
                };
                let bytes = rows.max(0) as usize * pitch;
                if bytes > 0 {
                    ranges.push((plane, total, up.coarse[plane] + offset, bytes));
                    total += bytes;
                }
            }
            data.resize(
                total + plan.pyramid.slack(plan.pyramid.levels - 1, plane == 0),
                0,
            );
        }
        let mut done: Handle = std::ptr::null_mut();
        let total_reads = ranges.len();
        for (idx, (plane, at, src_off, bytes)) in ranges.into_iter().enumerate() {
            let is_first = idx == 0 && !wait.is_null();
            let is_last = idx + 1 == total_reads;
            let status = unsafe {
                (self.gpu.cl.EnqueueReadBuffer)(
                    queue,
                    up.mems[plane] as Handle,
                    CL_FALSE,
                    src_off,
                    bytes,
                    host[plane][at..].as_mut_ptr().cast(),
                    u32::from(is_first),
                    if is_first {
                        (&raw const wait).cast()
                    } else {
                        std::ptr::null()
                    },
                    if is_last {
                        (&raw mut done).cast()
                    } else {
                        std::ptr::null_mut()
                    },
                )
            };
            if status != CL_SUCCESS {
                unsafe { (self.gpu.cl.Finish)(queue) };
                if !done.is_null() {
                    unsafe { (self.gpu.cl.ReleaseEvent)(done) };
                }
                return None;
            }
        }
        if !done.is_null() {
            unsafe { (self.gpu.cl.Flush)(queue) };
            let ok = unsafe { self.gpu.cl.core.wait_event(queue, done) };
            unsafe { (self.gpu.cl.ReleaseEvent)(done) };
            if !ok {
                unsafe { (self.gpu.cl.Finish)(queue) };
                return None;
            }
        }
        let host = std::sync::Arc::new(host);
        up.host = Some(host.clone());
        Some(host)
    }
}
