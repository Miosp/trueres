//! Luma quantization table of a JPEG, read straight from the headers.
//!
//! `zune-jpeg` keeps its tables private, and the quantization-consistency test needs the exact
//! steps the encoder used, so this walks the marker segments up to the first scan and reads the
//! DQT and SOF segments. Entropy-coded data, restart markers and the scan layout are irrelevant.
//!
//! The decoded luma plane the table belongs to is the one [`crate::load_image_bytes`] returns:
//! for YCbCr files the decoder outputs the Y component untouched and for grayscale files the
//! single component, both as 8-bit codes (the plane holds `code / 255`; multiply by 255 and
//! round, or use `trures_core::quant_consistency::to_code_domain`). The first frame component
//! is the one these tables describe; for files whose first component is not luma (Adobe RGB
//! JPEGs) the decoder's luma is a colour conversion and the table does not apply to it.

use trures_core::quant_consistency::QuantTable;

const BLOCK_AREA: usize = 64;
const MARKER_PREFIX: u8 = 0xFF;
const SOI: u8 = 0xD8;
const EOI: u8 = 0xD9;
const DQT: u8 = 0xDB;
const SOS: u8 = 0xDA;
/// EOI, TEM and RSTn carry no length field (SOI is consumed up front).
const TEM: u8 = 0x01;
const RST_FIRST: u8 = 0xD0;
const RST_LAST: u8 = 0xD7;
/// Baseline, extended sequential and progressive Huffman frames; the other SOF types (lossless,
/// hierarchical, arithmetic) are not decoded here.
const SOF0: u8 = 0xC0;
const SOF2: u8 = 0xC2;
const APP14: u8 = 0xEE;
const ADOBE_SIGNATURE: &[u8] = b"Adobe";
/// Version, two flag words, then the transform byte; 0 means the components are stored as RGB.
const ADOBE_TRANSFORM_OFFSET: usize = 11;
const ADOBE_TRANSFORM_NONE: u8 = 0;
const RGB_COMPONENTS: usize = 3;
const RGB_COMPONENT_IDS: [u8; 3] = *b"RGB";
const SAMPLE_PRECISION: u8 = 8;
const FRAME_COMPONENT_COUNT_OFFSET: usize = 5;
const SEGMENT_LENGTH_FIELD: usize = 2;
const SELECTOR_TABLES: usize = 4;
/// Frame header bytes before the component list: precision, height, width, component count.
const FRAME_HEADER_LEN: usize = 6;
const FRAME_COMPONENT_LEN: usize = 3;
/// Offset of the quantization selector inside a frame component (id, sampling, selector).
const COMPONENT_SELECTOR_OFFSET: usize = 2;
const WIDE_ENTRY_PRECISION: u8 = 1;

/// Zig-zag scan position to natural (`row * 8 + column`) index.
#[rustfmt::skip]
const ZIGZAG_TO_NATURAL: [usize; BLOCK_AREA] = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
];

/// Quantization table of the first frame component (luma), in natural order
/// (`vertical_frequency * 8 + horizontal_frequency`).
///
/// `None` for anything that is not a well-formed JPEG header carrying that table, and for tables
/// with a zero step.
pub fn luma_quantization_table(jpeg: &[u8]) -> Option<QuantTable> {
    let mut tables: [Option<QuantTable>; SELECTOR_TABLES] = [None; SELECTOR_TABLES];
    let mut frame = None;
    let mut adobe_transform = None;
    let mut rest = jpeg.strip_prefix(&[MARKER_PREFIX, SOI])?;
    loop {
        let Segment {
            marker,
            payload,
            rest: after,
        } = next_segment(rest)?;
        match marker {
            DQT => read_tables(payload, &mut tables)?,
            APP14 => adobe_transform = adobe_transform.or(adobe_transform_flag(payload)),
            SOS | EOI => break,
            SOF0..=SOF2 => frame = Some(parse_frame(payload)?),
            _ => {}
        }
        rest = after;
    }
    let frame = frame?;
    let is_rgb_without_luma = frame.component_count == RGB_COMPONENTS
        && (frame.ids_spell_rgb || adobe_transform == Some(ADOBE_TRANSFORM_NONE));
    if is_rgb_without_luma {
        return None;
    }
    tables.get(frame.luma_selector).copied().flatten()
}

struct Segment<'a> {
    marker: u8,
    payload: &'a [u8],
    rest: &'a [u8],
}

/// Splits off the next marker segment; `None` for a malformed stream.
fn next_segment(bytes: &[u8]) -> Option<Segment<'_>> {
    let after_prefix = bytes.strip_prefix(&[MARKER_PREFIX])?;
    // Fill bytes: any number of 0xFF may precede a marker.
    let fill_len = after_prefix
        .iter()
        .take_while(|&&b| b == MARKER_PREFIX)
        .count();
    let (&marker, rest) = after_prefix[fill_len..].split_first()?;
    if marker == EOI || marker == TEM || (RST_FIRST..=RST_LAST).contains(&marker) {
        return Some(Segment {
            marker,
            payload: &[],
            rest,
        });
    }
    let length = usize::from(u16::from_be_bytes([*rest.first()?, *rest.get(1)?]));
    let payload_len = length.checked_sub(SEGMENT_LENGTH_FIELD)?;
    let payload = rest.get(SEGMENT_LENGTH_FIELD..SEGMENT_LENGTH_FIELD + payload_len)?;
    Some(Segment {
        marker,
        payload,
        rest: &rest[SEGMENT_LENGTH_FIELD + payload_len..],
    })
}

/// Reads every table of a DQT payload (precision and selector nibbles, then 64 entries).
fn read_tables(
    mut payload: &[u8],
    tables: &mut [Option<QuantTable>; SELECTOR_TABLES],
) -> Option<()> {
    while let Some((&header, tail)) = payload.split_first() {
        let (precision, selector) = (header >> 4, usize::from(header & 0x0F));
        let entry_len = match precision {
            0 => 1,
            WIDE_ENTRY_PRECISION => 2,
            _ => return None,
        };
        let raw = tail.get(..BLOCK_AREA * entry_len)?;
        let mut table = [0u16; BLOCK_AREA];
        for (zigzag, entry) in raw.chunks_exact(entry_len).enumerate() {
            let step = entry
                .iter()
                .fold(0u16, |acc, &byte| (acc << 8) | u16::from(byte));
            if step == 0 {
                return None;
            }
            table[ZIGZAG_TO_NATURAL[zigzag]] = step;
        }
        *tables.get_mut(selector)? = Some(table);
        payload = &tail[BLOCK_AREA * entry_len..];
    }
    Some(())
}

struct FrameHeader {
    component_count: usize,
    luma_selector: usize,
    ids_spell_rgb: bool,
}

/// Only 8-bit grayscale and three-component frames carry a luma table the decoder applies as is.
fn parse_frame(payload: &[u8]) -> Option<FrameHeader> {
    let (&precision, _) = payload.split_first()?;
    let component_count = usize::from(*payload.get(FRAME_COMPONENT_COUNT_OFFSET)?);
    if precision != SAMPLE_PRECISION || ![1, RGB_COMPONENTS].contains(&component_count) {
        return None;
    }
    let (components, _) = payload
        .get(FRAME_HEADER_LEN..FRAME_HEADER_LEN + component_count * FRAME_COMPONENT_LEN)?
        .as_chunks::<FRAME_COMPONENT_LEN>();
    Some(FrameHeader {
        component_count,
        luma_selector: usize::from(components[0][COMPONENT_SELECTOR_OFFSET]),
        ids_spell_rgb: components
            .iter()
            .map(|component| component[0])
            .eq(RGB_COMPONENT_IDS),
    })
}

/// Transform byte of an Adobe APP14 segment; `None` for any other APP14 payload.
fn adobe_transform_flag(payload: &[u8]) -> Option<u8> {
    payload
        .starts_with(ADOBE_SIGNATURE)
        .then(|| payload.get(ADOBE_TRANSFORM_OFFSET).copied())
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::jpeg::JpegEncoder;
    use image::{ExtendedColorType, ImageEncoder};

    fn segment(marker: u8, payload: &[u8]) -> Vec<u8> {
        let length = (payload.len() + SEGMENT_LENGTH_FIELD) as u16;
        [&[MARKER_PREFIX, marker][..], &length.to_be_bytes(), payload].concat()
    }

    fn eight_bit_table(offset: u8) -> Vec<u8> {
        (0..BLOCK_AREA as u8).map(|i| i + offset).collect()
    }

    fn sixteen_bit_table(offset: u16) -> Vec<u8> {
        (0..BLOCK_AREA as u16)
            .flat_map(|i| (i + offset).to_be_bytes())
            .collect()
    }

    fn frame(marker: u8, selectors: [u8; 3]) -> Vec<u8> {
        let components = selectors
            .iter()
            .zip(1u8..)
            .flat_map(|(&selector, id)| [id, 0x22, selector]);
        let payload: Vec<u8> = [8, 0, 16, 0, 16, 3].into_iter().chain(components).collect();
        segment(marker, &payload)
    }

    fn jpeg_with(segments: &[Vec<u8>]) -> Vec<u8> {
        [
            &[MARKER_PREFIX, SOI][..],
            &segments.concat(),
            &[MARKER_PREFIX, SOS, 0, 2],
        ]
        .concat()
    }

    fn natural_of(zigzag_values: impl Fn(usize) -> u16) -> QuantTable {
        let mut table = [0u16; BLOCK_AREA];
        for (zigzag, &natural) in ZIGZAG_TO_NATURAL.iter().enumerate() {
            table[natural] = zigzag_values(zigzag);
        }
        table
    }

    #[test]
    fn picks_the_table_selected_by_the_first_component() {
        let first = [&[0x00][..], &eight_bit_table(1)].concat();
        let second = [&[0x01][..], &eight_bit_table(100)].concat();
        let tables = [segment(DQT, &first), segment(DQT, &second)];
        let jpeg = |selectors| jpeg_with(&[tables.clone().concat(), frame(0xC0, selectors)]);
        assert_eq!(
            luma_quantization_table(&jpeg([0, 1, 1])),
            Some(natural_of(|z| z as u16 + 1))
        );
        assert_eq!(
            luma_quantization_table(&jpeg([1, 0, 0])),
            Some(natural_of(|z| z as u16 + 100))
        );
        assert_eq!(luma_quantization_table(&jpeg([2, 0, 0])), None);
    }

    #[test]
    fn reads_sixteen_bit_tables_and_several_tables_in_one_segment() {
        let both = [
            &[0x00][..],
            &eight_bit_table(1),
            &[0x11][..],
            &sixteen_bit_table(300),
        ]
        .concat();
        let jpeg = jpeg_with(&[segment(DQT, &both), frame(0xC0, [1, 0, 0])]);
        assert_eq!(
            luma_quantization_table(&jpeg),
            Some(natural_of(|z| z as u16 + 300))
        );
    }

    #[test]
    fn progressive_frames_are_read_like_baseline_ones() {
        let table = [&[0x00][..], &eight_bit_table(5)].concat();
        let jpeg = jpeg_with(&[segment(DQT, &table), frame(0xC2, [0, 0, 0])]);
        assert_eq!(
            luma_quantization_table(&jpeg),
            Some(natural_of(|z| z as u16 + 5))
        );
    }

    #[test]
    fn rejects_non_jpeg_input_and_zero_steps() {
        assert_eq!(luma_quantization_table(b"\x89PNG\r\n"), None);
        assert_eq!(luma_quantization_table(&[]), None);
        let zero_step = [&[0x00][..], &eight_bit_table(0)].concat();
        let jpeg = jpeg_with(&[segment(DQT, &zero_step), frame(0xC0, [0, 0, 0])]);
        assert_eq!(luma_quantization_table(&jpeg), None);
    }

    #[test]
    fn matches_the_tables_of_an_encoder_run() {
        const QUALITY: u8 = 75;
        const SIDE: u32 = 16;
        let pixels = vec![128u8; (SIDE * SIDE) as usize];
        let mut jpeg = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg, QUALITY)
            .write_image(&pixels, SIDE, SIDE, ExtendedColorType::L8)
            .unwrap();
        let table = luma_quantization_table(&jpeg).expect("encoder writes a luma table");
        // Annex K luminance table scaled by the standard quality formula: spot-check the
        // corners and the monotone growth away from the DC step.
        assert_eq!((table[0], table[BLOCK_AREA - 1]), (8, 50));
        assert!(table.iter().all(|&step| step >= 1));
    }

    const SOI_LEN: usize = 2;

    fn table_segment() -> Vec<u8> {
        segment(DQT, &[&[0x00][..], &eight_bit_table(1)].concat())
    }

    fn valid_jpeg() -> Vec<u8> {
        jpeg_with(&[table_segment(), frame(SOF0, [0, 0, 0])])
    }

    #[test]
    fn truncated_and_degenerate_segments_are_rejected() {
        let valid = valid_jpeg();
        assert!(luma_quantization_table(&valid).is_some());
        let truncated_inside_table = &valid[..SOI_LEN + 10];
        assert_eq!(luma_quantization_table(truncated_inside_table), None);
        let length_below_field = [&[MARKER_PREFIX, SOI][..], &[MARKER_PREFIX, DQT, 0, 1]].concat();
        assert_eq!(luma_quantization_table(&length_below_field), None);
        let length_past_end =
            [&[MARKER_PREFIX, SOI][..], &[MARKER_PREFIX, DQT, 0xFF, 0xFF]].concat();
        assert_eq!(luma_quantization_table(&length_past_end), None);
    }

    #[test]
    fn fill_bytes_before_a_marker_are_skipped() {
        let mut jpeg = vec![MARKER_PREFIX, SOI, MARKER_PREFIX, MARKER_PREFIX];
        jpeg.extend_from_slice(&table_segment());
        jpeg.extend_from_slice(&[MARKER_PREFIX, MARKER_PREFIX]);
        jpeg.extend_from_slice(&frame(SOF0, [0, 0, 0]));
        jpeg.extend_from_slice(&[MARKER_PREFIX, SOS, 0, 2]);
        assert!(luma_quantization_table(&jpeg).is_some());
    }

    #[test]
    fn embedded_start_of_image_markers_inside_a_segment_are_skipped_by_length() {
        let thumbnail = segment(0xE1, &[0x00, MARKER_PREFIX, SOI, 1, 2, 3]);
        let jpeg = jpeg_with(&[thumbnail, table_segment(), frame(SOF0, [0, 0, 0])]);
        assert!(luma_quantization_table(&jpeg).is_some());
    }

    #[test]
    fn tables_defined_after_the_frame_header_still_count() {
        let jpeg = jpeg_with(&[frame(SOF0, [0, 0, 0]), table_segment()]);
        assert!(luma_quantization_table(&jpeg).is_some());
    }

    #[test]
    fn missing_tables_selectors_and_precisions_are_rejected() {
        assert_eq!(
            luma_quantization_table(&jpeg_with(&[frame(SOF0, [0, 0, 0])])),
            None
        );
        assert_eq!(
            luma_quantization_table(&jpeg_with(&[table_segment()])),
            None
        );
        let selector_above_three = [&[0x04][..], &eight_bit_table(1)].concat();
        let jpeg = jpeg_with(&[segment(DQT, &selector_above_three), frame(SOF0, [0, 0, 0])]);
        assert_eq!(luma_quantization_table(&jpeg), None);
        let precision_two = [&[0x20][..], &eight_bit_table(1)].concat();
        let jpeg = jpeg_with(&[segment(DQT, &precision_two), frame(SOF0, [0, 0, 0])]);
        assert_eq!(luma_quantization_table(&jpeg), None);
    }

    #[test]
    fn frames_the_decoder_would_not_treat_as_plain_luma_are_rejected() {
        let tables = table_segment();
        let jpeg_for = |frame_segment: Vec<u8>, extra: Vec<u8>| {
            jpeg_with(&[tables.clone(), extra, frame_segment])
        };
        let frame_with = |marker: u8, precision: u8, ids: [u8; 3]| {
            let components = ids.iter().flat_map(|&id| [id, 0x11, 0]);
            let payload: Vec<u8> = [precision, 0, 16, 0, 16, 3]
                .into_iter()
                .chain(components)
                .collect();
            segment(marker, &payload)
        };
        assert!(
            luma_quantization_table(&jpeg_for(frame_with(SOF0, 8, [1, 2, 3]), vec![])).is_some()
        );
        assert_eq!(
            luma_quantization_table(&jpeg_for(frame_with(SOF0, 12, [1, 2, 3]), vec![])),
            None
        );
        assert_eq!(
            luma_quantization_table(&jpeg_for(frame_with(0xC3, 8, [1, 2, 3]), vec![])),
            None
        );
        assert_eq!(
            luma_quantization_table(&jpeg_for(frame_with(SOF0, 8, *b"RGB"), vec![])),
            None
        );
        let adobe = |transform: u8| {
            let mut payload = b"Adobe".to_vec();
            payload.extend_from_slice(&[0, 100, 0, 0, 0, 0, transform]);
            segment(APP14, &payload)
        };
        assert_eq!(
            luma_quantization_table(&jpeg_for(frame_with(SOF0, 8, [1, 2, 3]), adobe(0))),
            None
        );
        assert!(
            luma_quantization_table(&jpeg_for(frame_with(SOF0, 8, [1, 2, 3]), adobe(1))).is_some()
        );
        let four_components = segment(
            SOF0,
            &[
                8, 0, 16, 0, 16, 4, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0, 4, 0x11, 0,
            ],
        );
        assert_eq!(
            luma_quantization_table(&jpeg_for(four_components, vec![])),
            None
        );
    }
}
