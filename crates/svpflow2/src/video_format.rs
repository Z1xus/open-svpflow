use crate::vs;

const FORMAT_ID: usize = 32;
const SUBSAMPLING_W: usize = 52;
const SUBSAMPLING_H: usize = 56;
const YUV420P8_ALT: i32 = 1_000_010;
const YUV420P8: i32 = 3_000_010;
const YUV444P8: i32 = 3_000_012;
const YUV420P10: i32 = 3_000_019;
const YUV444P10: i32 = 3_000_021;
const YUV420P16: i32 = 3_000_022;
const YUV444P16: i32 = 3_000_024;

pub(crate) fn is_cpu_source(info: &vs::VideoInfo) -> bool {
    matches!(unsafe { format_id(info) }, YUV420P8 | YUV444P8)
}

pub(crate) fn is_yuv_source(info: &vs::VideoInfo) -> bool {
    matches!(
        unsafe { format_id(info) },
        YUV420P8_ALT | YUV420P8 | YUV444P8 | YUV420P10 | YUV420P16 | YUV444P10 | YUV444P16
    )
}

pub(crate) fn is_yuv420p8(info: &vs::VideoInfo) -> bool {
    unsafe { format_id(info) == YUV420P8 }
}

pub(crate) fn needs_8bit_vec_src(info: &vs::VideoInfo) -> bool {
    matches!(
        unsafe { format_id(info) },
        YUV420P10 | YUV420P16 | YUV444P10 | YUV444P16
    )
}

pub(crate) fn source_unmodified_depth(info: &vs::VideoInfo) -> i32 {
    match unsafe { format_id(info) } {
        YUV420P10 | YUV444P10 => 10,
        YUV420P16 | YUV444P16 => 16,
        _ => 0,
    }
}

pub(crate) fn source_depth(info: &vs::VideoInfo) -> i32 {
    source_unmodified_depth(info)
}

pub(crate) fn chroma_divisors(info: &vs::VideoInfo) -> (i32, i32) {
    let shift = |offset| unsafe { format_field(info, offset) }.clamp(0, 1);
    (1 << shift(SUBSAMPLING_W), 1 << shift(SUBSAMPLING_H))
}

unsafe fn format_id(info: &vs::VideoInfo) -> i32 {
    unsafe { format_field(info, FORMAT_ID) }
}

unsafe fn format_field(info: &vs::VideoInfo, offset: usize) -> i32 {
    if info.format.is_null() {
        return 0;
    }
    unsafe {
        info.format
            .cast::<u8>()
            .add(offset)
            .cast::<i32>()
            .read_unaligned()
    }
}
