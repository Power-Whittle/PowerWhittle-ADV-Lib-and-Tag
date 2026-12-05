//! Turning the model's vectors into suggested tags. Pure arithmetic, so it is tested without
//! the model.

use crate::words::{Pick, Word};

/// Scales `v` to length 1 (left alone when it is all zeros).
pub fn normalise(v: &mut [f32]) {
    let length = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if length > 0.0 {
        v.iter_mut().for_each(|x| *x /= length);
    }
}

/// The average of several vectors, normalised: one vector for a word from all its prompts.
pub fn mean(vectors: &[Vec<f32>]) -> Vec<f32> {
    let mut sum = vec![0.0; vectors.first().map_or(0, Vec::len)];
    for v in vectors {
        sum.iter_mut().zip(v).for_each(|(s, x)| *s += x);
    }
    normalise(&mut sum);
    sum
}

/// How alike two normalised vectors are: from -1 to 1.
pub fn closeness(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The model's own reading of a closeness: how likely (0 to 1) the text describes the
/// picture. `scale` and `bias` come with the model.
pub fn likelihood(closeness: f32, scale: f32, bias: f32) -> f32 {
    1.0 / (1.0 + (-(closeness * scale + bias)).exp())
}

/// The tags for a picture: the likeliest subjects above the threshold, at most `pick.most`.
/// When a catch-all (such as a blank panel) is the likeliest of all, nothing is suggested.
pub fn suggest(
    picture: &[f32],
    words: &[Word],
    vectors: &[Vec<f32>],
    scale: f32,
    bias: f32,
    pick: Pick,
) -> Vec<(String, f32)> {
    let mut scored: Vec<(&Word, f32)> = words
        .iter()
        .zip(vectors)
        .map(|(w, v)| (w, likelihood(closeness(picture, v), scale, bias)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1));
    if scored.first().is_some_and(|(w, _)| !w.suggest) {
        return Vec::new();
    }
    scored
        .into_iter()
        .take_while(|(_, p)| *p >= pick.threshold)
        .filter(|(w, _)| w.suggest)
        .take(pick.most)
        .map(|(w, p)| (w.tag.clone(), p))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::words::read_words;

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-5
    }

    #[test]
    fn vectors_normalise_and_average() {
        let mut v = vec![3.0, 4.0];
        normalise(&mut v);
        assert!(close(v[0], 0.6) && close(v[1], 0.8));
        let mut zero = vec![0.0, 0.0];
        normalise(&mut zero);
        assert_eq!(zero, [0.0, 0.0]);
        let m = mean(&[vec![1.0, 0.0], vec![0.0, 1.0]]);
        assert!(close(m[0], m[1]) && close(closeness(&m, &m), 1.0));
    }

    #[test]
    fn likelihood_follows_the_model_scale_and_bias() {
        assert!(close(likelihood(0.0, 10.0, 0.0), 0.5));
        assert!(likelihood(0.2, 117.0, -12.9) > 0.99);
        assert!(likelihood(0.0, 117.0, -12.9) < 0.01);
    }

    /// Three subjects on axes: the picture leans toward eagle, a little toward owl.
    fn three() -> (Vec<crate::words::Word>, Vec<Vec<f32>>) {
        let words = read_words("eagle\nowl\n~blank\n").unwrap();
        let vectors = vec![
            vec![1.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        (words, vectors)
    }

    #[test]
    fn the_likeliest_subjects_above_the_threshold_are_suggested_in_order() {
        let (words, vectors) = three();
        let picture = [0.9, 0.4, 0.0];
        let pick = Pick {
            threshold: 0.05,
            most: 5,
        };
        let tags = suggest(&picture, &words, &vectors, 10.0, -5.0, pick);
        let names: Vec<&str> = tags.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(names, ["eagle", "owl"]);
        let fewer = suggest(
            &picture,
            &words,
            &vectors,
            10.0,
            -5.0,
            Pick { most: 1, ..pick },
        );
        assert_eq!(fewer.len(), 1);
        let stricter = Pick {
            threshold: 0.9,
            ..pick
        };
        assert!(
            suggest(&picture, &words, &vectors, 10.0, -5.0, stricter)
                .iter()
                .all(|(t, _)| t == "eagle")
        );
    }

    #[test]
    fn a_catch_all_on_top_means_no_suggestions() {
        let (words, vectors) = three();
        let blank = [0.1, 0.1, 0.99];
        assert!(suggest(&blank, &words, &vectors, 10.0, -5.0, Pick::default()).is_empty());
    }
}
