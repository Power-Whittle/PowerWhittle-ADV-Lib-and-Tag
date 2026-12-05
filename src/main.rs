//! `powerwhittle-adv-lib-tag`: PowerWhittle's Library runs it behind Auto Tag, Retag and
//! search by meaning.
//!
//! ```text
//! powerwhittle-adv-lib-tag serve            requests on standard input (see talk.rs)
//! powerwhittle-adv-lib-tag tag PICTURE...   each picture's suggested tags, for checking by hand
//! powerwhittle-adv-lib-tag convert IN OUT   a half-precision copy of the model (releases)
//! ```
//!
//! The model and word lists are read from the program's own folder. The word vectors are kept
//! in `POWERWHITTLE_ADV_LIB_TAG_CACHE` when it is set, else in that folder. What went wrong
//! goes to standard error, in words for the person.

use powerwhittle_adv_lib_tag::model::{Ops, convert};
use powerwhittle_adv_lib_tag::talk::{self, Request};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage: powerwhittle-adv-lib-tag serve\n       \
                     powerwhittle-adv-lib-tag tag PICTURE...\n       \
                     powerwhittle-adv-lib-tag convert IN OUT";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let done = match args.as_slice() {
        ["serve"] => folders().and_then(|(dir, cache)| serve(&dir, &cache)),
        ["tag", pictures @ ..] if !pictures.is_empty() => {
            folders().and_then(|(dir, cache)| tag(&dir, &cache, pictures))
        }
        ["convert", from, to] => convert(Path::new(from), Path::new(to)),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

/// The program's own folder (model and word lists) and where word vectors are kept.
fn folders() -> Result<(PathBuf, PathBuf), String> {
    let exe = std::env::current_exe().map_err(|e| format!("could not find the program: {e}"))?;
    let dir = exe
        .parent()
        .ok_or("the program has no folder")?
        .to_path_buf();
    let cache = std::env::var_os("POWERWHITTLE_ADV_LIB_TAG_CACHE")
        .map_or_else(|| dir.clone(), PathBuf::from);
    Ok((dir, cache))
}

fn serve(dir: &Path, cache: &Path) -> Result<(), String> {
    let ops = Ops::load(dir, cache)?;
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let mut say = |line: String| -> Result<(), String> {
        writeln!(out, "{line}")
            .and_then(|()| out.flush())
            .map_err(|e| format!("PowerWhittle stopped listening: {e}"))
    };
    let (scale, bias, threshold) = ops.reading();
    say(talk::ready(
        ops.size(),
        ops.length(),
        scale,
        bias,
        threshold,
    ))?;
    for line in std::io::stdin().lock().lines() {
        let line = line.map_err(|e| format!("could not read a request: {e}"))?;
        let answer = match talk::request(&line) {
            Ok(Request::Quit) => break,
            Ok(Request::Picture(path)) => ops
                .picture(Path::new(path))
                .map(|(v, tags)| talk::picture_answer(&v, &tags)),
            Ok(Request::Text(words)) => ops.text(words).map(|v| talk::text_answer(&v)),
            Err(e) => Err(e),
        };
        say(answer.unwrap_or_else(|e| talk::error(&e)))?;
    }
    Ok(())
}

fn tag(dir: &Path, cache: &Path, pictures: &[&str]) -> Result<(), String> {
    let ops = Ops::load(dir, cache)?;
    for p in pictures {
        let (_, tags) = ops.picture(Path::new(p))?;
        let tags: Vec<String> = tags.iter().map(|(t, s)| format!("{t} {s:.3}")).collect();
        println!("{p}\t{}", tags.join(", "));
    }
    Ok(())
}
