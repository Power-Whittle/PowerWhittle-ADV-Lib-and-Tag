//! Getting pictures and words into the shape the model reads.

use image::{DynamicImage, imageops::FilterType};

/// How many tokens the text half reads: SigLIP 2 was trained on 64, padded.
pub const TOKENS: usize = 64;
/// The token that pads a short text.
pub const PAD: u32 = 0;
/// The token that ends a text.
pub const END: u32 = 1;

/// A picture as the model reads it: `size` square, red then green then blue planes, each
/// value scaled from 0..255 to -1..1.
pub fn pixels(picture: &DynamicImage, size: u32) -> Vec<f32> {
    let rgb = picture
        .resize_exact(size, size, FilterType::Triangle)
        .to_rgb8();
    let plane = (size * size) as usize;
    let mut out = vec![0.0; plane * 3];
    for (i, p) in rgb.pixels().enumerate() {
        for c in 0..3 {
            out[c * plane + i] = f32::from(p[c]) / 127.5 - 1.0;
        }
    }
    out
}

/// A text's tokens fitted to [`TOKENS`]: cut short keeping the end token last, or padded.
pub fn fitted(mut ids: Vec<u32>) -> Vec<u32> {
    if ids.len() > TOKENS {
        ids.truncate(TOKENS - 1);
        ids.push(END);
    }
    ids.resize(TOKENS, PAD);
    ids
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};

    #[test]
    fn pixels_come_in_colour_planes_from_minus_one_to_one() {
        let mut picture = RgbImage::from_pixel(4, 4, Rgb([0, 255, 0]));
        picture.put_pixel(0, 0, Rgb([255, 0, 0]));
        let out = pixels(&DynamicImage::ImageRgb8(picture), 2);
        assert_eq!(out.len(), 12);
        // green everywhere but the corner, which is shrunk in with it
        assert!(out[4..8].iter().all(|g| *g > 0.0));
        assert!(out[8..12].iter().all(|b| (*b + 1.0).abs() < 1e-6));
        assert!(out[0] > out[3]);
    }

    #[test]
    fn grey_pictures_are_read_as_colour() {
        let grey = DynamicImage::ImageLuma8(image::GrayImage::from_pixel(8, 8, image::Luma([255])));
        assert!(pixels(&grey, 4).iter().all(|v| (*v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn tokens_are_padded_or_cut_keeping_the_end() {
        let short = fitted(vec![9, 8, END]);
        assert_eq!(short.len(), TOKENS);
        assert_eq!(&short[..4], &[9, 8, END, PAD]);
        let long = fitted((10..100).collect());
        assert_eq!(long.len(), TOKENS);
        assert_eq!(long[TOKENS - 1], END);
        assert_eq!(long[0], 10);
    }
}
