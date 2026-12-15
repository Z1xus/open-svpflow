#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn limits(limit: Option<f64>, edge: Option<f64>, tolerance: Option<f64>) -> [f32; 3] {
    [
        (limit.unwrap_or(4.5) / 255.0) as f32,
        (edge.unwrap_or(5.0) / 255.0) as f32,
        (tolerance.unwrap_or(30.0) / 100.0) as f32,
    ]
}

#[must_use]
pub fn mask<T: crate::smooth::Sample + Into<f32>>(
    first: &[T],
    second: &[T],
    pitch: usize,
    width: usize,
    height: usize,
    [limit, edge, tolerance]: [f32; 3],
) -> Vec<u8> {
    let at = |v: T| -> f32 { v.into() };
    let detail = |plane: &[T], x: usize, y: usize| {
        let (right, below) = ((x + 1).min(width - 1), (y + 1).min(height - 1));
        let sum = at(plane[y * pitch + x])
            + at(plane[y * pitch + right])
            + at(plane[below * pitch + x])
            + at(plane[below * pitch + right]);
        (at(plane[y * pitch + x]) - sum / 4.0) / 255.0
    };
    let mut same = vec![false; width * height];
    for (y, row) in same.chunks_exact_mut(width).enumerate() {
        for (x, same) in row.iter_mut().enumerate() {
            let change = (at(first[y * pitch + x]) - at(second[y * pitch + x])).abs() / 255.0;
            let (a, b) = (detail(first, x, y), detail(second, x, y));
            let strength = a.abs().max(b.abs());
            *same = change <= limit || (strength > edge && (a - b).abs() <= tolerance * strength);
        }
    }
    let full = |x: usize, y: usize| {
        let (left, above) = (x.saturating_sub(1), y.saturating_sub(1));
        let (x, y) = (x.min(width - 1), y.min(height - 1));
        same[above * width + left]
            && same[above * width + x]
            && same[y * width + left]
            && same[y * width + x]
    };
    let mut still = vec![0; width * height];
    for (y, row) in still.chunks_exact_mut(width).enumerate() {
        for (x, still) in row.iter_mut().enumerate() {
            *still = u8::from(full(x, y) || full(x + 1, y) || full(x, y + 1) || full(x + 1, y + 1));
        }
    }
    still
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_arguments
)]
pub fn apply<T: crate::smooth::Sample + Into<f32>>(
    output: &mut [T],
    output_pitch: usize,
    first: &[T],
    second: &[T],
    pitch: usize,
    width: usize,
    height: usize,
    still: &[u8],
    still_width: usize,
    time: f32,
) {
    let (step_x, step_y) = (still_width / width, still.len() / still_width / height);
    let cells = (step_x * step_y) as u32;
    for y in 0..height {
        for x in 0..width {
            let kept: u32 = (0..step_y)
                .flat_map(|dy| (0..step_x).map(move |dx| (dx, dy)))
                .map(|(dx, dy)| u32::from(still[(y * step_y + dy) * still_width + x * step_x + dx]))
                .sum();
            if kept * 10 > cells * 4 {
                let at = y * pitch + x;
                let (a, b): (f32, f32) = (first[at].into(), second[at].into());
                output[y * output_pitch + x] = T::new((a + (b - a) * time).round() as i32);
            }
        }
    }
}

#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
pub fn hold<T: crate::smooth::Sample>(
    output: &mut [T],
    output_pitch: usize,
    held: &[T],
    pitch: usize,
    width: usize,
    height: usize,
    mask: &[u8],
    mask_width: usize,
) {
    if width == 0 || height == 0 {
        return;
    }
    let (step_x, step_y) = (mask_width / width, mask.len() / mask_width / height);
    let full = 255 * (step_x * step_y) as u32;
    for y in 0..height {
        for x in 0..width {
            let weight: u32 = (0..step_y)
                .flat_map(|dy| (0..step_x).map(move |dx| (dx, dy)))
                .map(|(dx, dy)| u32::from(mask[(y * step_y + dy) * mask_width + x * step_x + dx]))
                .sum();
            if weight < full {
                let at = y * output_pitch + x;
                let (kept, made): (u32, u32) = (held[y * pitch + x].into(), output[at].into());
                output[at] = T::new(
                    i32::try_from((kept * (full - weight) + made * weight + full / 2) / full)
                        .unwrap_or(i32::MAX),
                );
            }
        }
    }
}
