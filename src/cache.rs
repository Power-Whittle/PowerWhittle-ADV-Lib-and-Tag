//! The word vectors, kept between runs: working them out reads every phrasing of every
//! subject through the model, which takes a while, and they only change when the word list,
//! the phrasings or the model do.

use std::path::Path;

/// A short fingerprint of everything the word vectors depend on (64-bit FNV-1a).
pub fn key(parts: &[&[u8]]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for part in parts {
        for byte in *part {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        // so ["ab", "c"] and ["a", "bc"] differ
        hash ^= 0xff;
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// The kept vectors, if the file is there and was made for `key` with `count` vectors.
pub fn read(file: &Path, key: u64, count: usize) -> Option<Vec<Vec<f32>>> {
    let bytes = std::fs::read(file).ok()?;
    let (head, body) = bytes.split_at_checked(16)?;
    let stored = u64::from_le_bytes(head[..8].try_into().ok()?);
    let length = u64::from_le_bytes(head[8..].try_into().ok()?) as usize;
    if stored != key || length == 0 || body.len() != count * length * 4 {
        return None;
    }
    let floats: Vec<f32> = body
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    Some(floats.chunks_exact(length).map(<[f32]>::to_vec).collect())
}

/// Keeps `vectors` for next time. A failure only means working them out again next run.
pub fn write(file: &Path, key: u64, vectors: &[Vec<f32>]) {
    let length = vectors.first().map_or(0, Vec::len);
    let mut bytes = Vec::with_capacity(16 + vectors.len() * length * 4);
    bytes.extend(key.to_le_bytes());
    bytes.extend((length as u64).to_le_bytes());
    for x in vectors.iter().flatten() {
        bytes.extend(x.to_le_bytes());
    }
    let part = file.with_extension("part");
    if std::fs::write(&part, bytes).is_ok() && std::fs::rename(&part, file).is_err() {
        let _ = std::fs::remove_file(&part);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_change_with_any_part_and_with_where_parts_split() {
        assert_eq!(key(&[b"words", b"model"]), key(&[b"words", b"model"]));
        assert_ne!(key(&[b"words", b"model"]), key(&[b"words!", b"model"]));
        assert_ne!(key(&[b"ab", b"c"]), key(&[b"a", b"bc"]));
    }

    #[test]
    fn vectors_come_back_only_for_the_same_key_and_count() {
        let dir = std::env::temp_dir().join(format!("adv-lib-tag-cache-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("words.cache");
        let vectors = vec![vec![1.0, 2.0], vec![-0.5, 0.25]];
        write(&file, 42, &vectors);
        assert_eq!(read(&file, 42, 2), Some(vectors));
        assert_eq!(read(&file, 43, 2), None);
        assert_eq!(read(&file, 42, 3), None);
        std::fs::write(&file, b"short").unwrap();
        assert_eq!(read(&file, 42, 2), None);
        assert_eq!(read(&dir.join("none"), 42, 2), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
