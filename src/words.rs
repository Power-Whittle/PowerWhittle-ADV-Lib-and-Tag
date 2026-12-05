//! The plain files that say what the picture model may suggest: the word list, the phrasings
//! and the picking settings. All three ship beside the program and can be edited without a
//! new build.

/// One subject the model can suggest.
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    /// What is suggested, such as `eagle`.
    pub tag: String,
    /// What the model is shown, each inside every phrasing.
    pub phrases: Vec<String>,
    /// False for a catch-all (`~` in the list): scored, never suggested.
    pub suggest: bool,
}

/// How tags are picked from the scores.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick {
    /// How sure (0 to 1) the model must be.
    pub threshold: f32,
    /// The most tags for one picture.
    pub most: usize,
}

impl Default for Pick {
    fn default() -> Self {
        Self {
            threshold: 0.05,
            most: 5,
        }
    }
}

/// The lines that say something: comments (`#`) and blank lines dropped, with their numbers.
fn lines(text: &str) -> impl Iterator<Item = (usize, &str)> {
    text.lines()
        .enumerate()
        .map(|(n, l)| (n + 1, l.trim()))
        .filter(|(_, l)| !l.is_empty() && !l.starts_with('#'))
}

/// Reads the word list: `tag = phrase | phrase`, or a bare `tag`; `~tag` is a catch-all.
pub fn read_words(text: &str) -> Result<Vec<Word>, String> {
    let mut words: Vec<Word> = Vec::new();
    for (n, line) in lines(text) {
        let (suggest, line) = match line.strip_prefix('~') {
            Some(rest) => (false, rest.trim()),
            None => (true, line),
        };
        let (tag, phrases) = match line.split_once('=') {
            Some((tag, phrases)) => (tag.trim(), phrases),
            None => (line, line),
        };
        let phrases: Vec<String> = phrases
            .split('|')
            .map(|p| p.trim().to_lowercase())
            .filter(|p| !p.is_empty())
            .collect();
        if tag.is_empty() || phrases.is_empty() {
            return Err(format!(
                "words.txt line {n}: a subject needs a name and a phrase"
            ));
        }
        let tag = tag.to_lowercase();
        if words.iter().any(|w| w.tag == tag) {
            return Err(format!("words.txt line {n}: \"{tag}\" is listed twice"));
        }
        words.push(Word {
            tag,
            phrases,
            suggest,
        });
    }
    if words.is_empty() {
        return Err("words.txt lists no subjects".into());
    }
    Ok(words)
}

/// Reads the phrasings: each must hold one `{}`.
pub fn read_templates(text: &str) -> Result<Vec<String>, String> {
    let templates: Vec<String> = lines(text).map(|(_, l)| l.to_string()).collect();
    if let Some(bad) = templates.iter().find(|t| t.matches("{}").count() != 1) {
        return Err(format!("templates.txt: \"{bad}\" needs exactly one {{}}"));
    }
    if templates.is_empty() {
        return Err("templates.txt has no phrasings".into());
    }
    Ok(templates)
}

/// Reads the picking settings; anything missing keeps its default.
pub fn read_pick(text: &str) -> Result<Pick, String> {
    let mut pick = Pick::default();
    for (n, line) in lines(text) {
        let Some((name, value)) = line.split_once('=') else {
            return Err(format!("settings.txt line {n}: expected name = value"));
        };
        let value = value.trim();
        let bad = || format!("settings.txt line {n}: \"{value}\" is not a number");
        match name.trim() {
            "threshold" => {
                pick.threshold = value.parse().map_err(|_| bad())?;
                if !(0.0..=1.0).contains(&pick.threshold) {
                    return Err(format!("settings.txt line {n}: threshold is from 0 to 1"));
                }
            }
            "most" => pick.most = value.parse().map_err(|_| bad())?,
            other => {
                return Err(format!(
                    "settings.txt line {n}: unknown setting \"{other}\""
                ));
            }
        }
    }
    Ok(pick)
}

/// Every text the model is shown for `word`: each phrase inside each phrasing, lower case.
pub fn prompts(word: &Word, templates: &[String]) -> Vec<String> {
    word.phrases
        .iter()
        .flat_map(|p| {
            templates
                .iter()
                .map(move |t| t.replace("{}", p).to_lowercase())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_list_reads_tags_phrases_and_catch_alls() {
        let words = read_words(
            "# subjects\n\nEagle = an eagle | a bald eagle\nowl\n~blank = an empty panel\n",
        )
        .unwrap();
        assert_eq!(
            words,
            [
                Word {
                    tag: "eagle".into(),
                    phrases: vec!["an eagle".into(), "a bald eagle".into()],
                    suggest: true,
                },
                Word {
                    tag: "owl".into(),
                    phrases: vec!["owl".into()],
                    suggest: true,
                },
                Word {
                    tag: "blank".into(),
                    phrases: vec!["an empty panel".into()],
                    suggest: false,
                },
            ]
        );
    }

    #[test]
    fn a_broken_word_list_says_which_line() {
        assert!(
            read_words("eagle\n = an owl\n")
                .unwrap_err()
                .contains("line 2")
        );
        assert!(read_words("eagle\neagle\n").unwrap_err().contains("twice"));
        assert!(read_words("# nothing\n").is_err());
    }

    #[test]
    fn templates_need_one_place_for_the_word() {
        assert_eq!(
            read_templates("# x\na relief of {}.\n").unwrap(),
            ["a relief of {}."]
        );
        assert!(read_templates("no place\n").is_err());
        assert!(read_templates("{} and {}\n").is_err());
    }

    #[test]
    fn settings_keep_defaults_and_refuse_nonsense() {
        assert_eq!(read_pick("").unwrap(), Pick::default());
        let pick = read_pick("threshold = 0.2\nmost = 3\n").unwrap();
        assert!((pick.threshold - 0.2).abs() < 1e-6);
        assert_eq!(pick.most, 3);
        assert!(read_pick("threshold = 2").is_err());
        assert!(read_pick("colour = red").is_err());
        assert!(read_pick("most = lots").is_err());
    }

    #[test]
    fn prompts_put_each_phrase_in_each_phrasing() {
        let word = &read_words("eagle = an eagle | a bald eagle").unwrap()[0];
        let templates = read_templates("A relief of {}.\nan image depicting {}.").unwrap();
        assert_eq!(
            prompts(word, &templates),
            [
                "a relief of an eagle.",
                "an image depicting an eagle.",
                "a relief of a bald eagle.",
                "an image depicting a bald eagle.",
            ]
        );
    }

    /// The word list that ships reads, and holds no material or finish words as tags.
    #[test]
    fn the_shipped_files_read_and_tags_name_subjects_only() {
        let words = read_words(include_str!("../data/words.txt")).unwrap();
        read_templates(include_str!("../data/templates.txt")).unwrap();
        read_pick(include_str!("../data/settings.txt")).unwrap();
        assert!(words.len() > 150);
        for banned in [
            "relief", "carving", "carved", "wood", "wooden", "plaster", "3d",
        ] {
            assert!(
                !words.iter().any(|w| w.tag.split(' ').any(|t| t == banned)),
                "{banned}"
            );
        }
    }
}
