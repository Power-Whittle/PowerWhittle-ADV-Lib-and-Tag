//! How PowerWhittle and the program talk while it runs (`serve`): one request a line on
//! standard input, one JSON answer a line on standard output.
//!
//! ```text
//! picture <path>   {"vector":[...],"tags":[{"tag":"eagle","score":0.41}]}
//! text <words>     {"vector":[...]}
//! quit             (ends the program)
//! ```
//!
//! The first line out is `{"ready":true,...}` once the model is loaded (see [`ready`]).
//! A request that fails
//! answers `{"error":"..."}`, in words for the person, and the program carries on.

use serde_json::{Value, json};

/// One request from PowerWhittle.
#[derive(Debug, PartialEq, Eq)]
pub enum Request<'a> {
    Picture(&'a str),
    Text(&'a str),
    Quit,
}

/// Reads one request line.
pub fn request(line: &str) -> Result<Request<'_>, String> {
    let line = line.trim_end_matches(['\r', '\n']);
    let (verb, rest) = line.split_once(' ').unwrap_or((line, ""));
    match (verb, rest.trim()) {
        ("quit", _) => Ok(Request::Quit),
        ("picture", "") | ("text", "") => Err(format!("\"{verb}\" needs something after it")),
        ("picture", path) => Ok(Request::Picture(path)),
        ("text", words) => Ok(Request::Text(words)),
        _ => Err(format!("unknown request \"{verb}\"")),
    }
}

/// A vector rounded to five places: plenty for closeness, a third the size.
fn rounded(vector: &[f32]) -> Vec<Value> {
    vector
        .iter()
        .map(|x| json!((f64::from(*x) * 1e5).round() / 1e5))
        .collect()
}

/// The answer to `picture`.
pub fn picture_answer(vector: &[f32], tags: &[(String, f32)]) -> String {
    let tags: Vec<Value> = tags
        .iter()
        .map(|(t, s)| json!({"tag": t, "score": (f64::from(*s) * 1e3).round() / 1e3}))
        .collect();
    json!({"vector": rounded(vector), "tags": tags}).to_string()
}

/// The answer to `text`.
pub fn text_answer(vector: &[f32]) -> String {
    json!({"vector": rounded(vector)}).to_string()
}

/// The first line: the model is loaded and requests may come. `scale` and `bias` turn a
/// closeness between a picture's and a text's vectors into how likely (0 to 1) the text
/// describes the picture: `1 / (1 + e^-(closeness * scale + bias))`; `threshold` is how
/// likely a match must be, as the word list's settings say.
pub fn ready(size: usize, length: usize, scale: f32, bias: f32, threshold: f32) -> String {
    json!({
        "ready": true,
        "picture_size": size,
        "vector_length": length,
        "scale": scale,
        "bias": bias,
        "threshold": threshold,
    })
    .to_string()
}

/// A request that failed.
pub fn error(message: &str) -> String {
    json!({ "error": message }).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_read_with_paths_that_hold_spaces() {
        assert_eq!(
            request("picture /home/m/My Library/0330. Bull.png\n"),
            Ok(Request::Picture("/home/m/My Library/0330. Bull.png"))
        );
        assert_eq!(request("text bald eagle"), Ok(Request::Text("bald eagle")));
        assert_eq!(request("quit"), Ok(Request::Quit));
        assert!(request("picture").is_err());
        assert!(request("text   ").is_err());
        assert!(request("dance now").unwrap_err().contains("dance"));
    }

    #[test]
    fn answers_are_one_line_of_json() {
        let a = picture_answer(&[0.123_456_7, -1.0], &[("eagle".into(), 0.412_34)]);
        assert!(!a.contains('\n'));
        let v: Value = serde_json::from_str(&a).unwrap();
        assert_eq!(v["vector"][0], json!(0.12346));
        assert_eq!(v["tags"][0]["tag"], "eagle");
        assert_eq!(v["tags"][0]["score"], json!(0.412));
        let t: Value = serde_json::from_str(&text_answer(&[0.5])).unwrap();
        assert_eq!(t["vector"][0], json!(0.5));
        let r: Value = serde_json::from_str(&ready(384, 768, 117.0, -12.5, 0.05)).unwrap();
        assert_eq!(r["ready"], true);
        assert_eq!(r["bias"], json!(-12.5));
        let e: Value = serde_json::from_str(&error("could not read")).unwrap();
        assert_eq!(e["error"], "could not read");
    }
}
