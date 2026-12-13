//! The aspect-ratio lock of the downscale test: given one side, the other that keeps the content's
//! aspect ratio. Pure, so the rounding is unit-tested.

use crate::candidates::Size;

/// Axis indices of a [`Size`]: width, then height.
pub(crate) const WIDTH: usize = 0;
pub(crate) const HEIGHT: usize = 1;
const SMALLEST_SIDE: usize = 1;

/// The length of `size` along `axis`.
pub(crate) fn side(size: Size, axis: usize) -> usize {
    if axis == WIDTH { size.0 } else { size.1 }
}

/// The size with `value` along `axis` and `other` along the other axis.
pub(crate) fn paired(axis: usize, value: usize, other: usize) -> Size {
    if axis == WIDTH {
        (value, other)
    } else {
        (other, value)
    }
}

/// The size with `value` along `axis` and the other side rounded to keep the aspect ratio of
/// `content`; `None` when `content` has no ratio.
pub(crate) fn locked_size(content: Size, axis: usize, value: usize) -> Option<Size> {
    let (edited, other) = (side(content, axis), side(content, 1 - axis));
    if edited == 0 || other == 0 {
        return None;
    }
    let follows =
        ((value as f64 * other as f64 / edited as f64).round() as usize).max(SMALLEST_SIDE);
    Some(paired(axis, value, follows))
}

#[cfg(test)]
mod tests {
    use super::*;

    const FULL_HD: Size = (1920, 1080);

    #[test]
    fn the_other_side_follows_the_edited_one() {
        assert_eq!(locked_size(FULL_HD, WIDTH, 1280), Some((1280, 720)));
        assert_eq!(locked_size(FULL_HD, HEIGHT, 720), Some((1280, 720)));
        assert_eq!(locked_size((1080, 1920), WIDTH, 540), Some((540, 960)));
    }

    #[test]
    fn the_other_side_rounds_to_nearest_and_never_reaches_zero() {
        assert_eq!(locked_size(FULL_HD, WIDTH, 1281), Some((1281, 721)));
        assert_eq!(locked_size(FULL_HD, HEIGHT, 721), Some((1282, 721)));
        assert_eq!(locked_size(FULL_HD, WIDTH, 1), Some((1, 1)));
    }

    #[test]
    fn the_typed_side_is_kept_exactly() {
        assert_eq!(
            locked_size(FULL_HD, WIDTH, 1283).map(|size| size.0),
            Some(1283)
        );
        assert_eq!(
            locked_size(FULL_HD, HEIGHT, 721).map(|size| size.1),
            Some(721)
        );
    }

    #[test]
    fn content_without_a_ratio_has_no_lock() {
        assert_eq!(locked_size((0, 0), WIDTH, 100), None);
        assert_eq!(locked_size((1920, 0), HEIGHT, 100), None);
    }
}
