//! The picture model (SigLIP 2 base, 384 px, Apache 2.0) run with candle on the CPU, and the
//! operations PowerWhittle asks of it.

use crate::score::{mean, normalise, suggest};
use crate::words::{Pick, Word, prompts, read_pick, read_templates, read_words};
use crate::{cache, prep};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::siglip;
use std::path::Path;
use tokenizers::Tokenizer;

/// The model's files, beside the program.
pub const CONFIG: &str = "siglip2-config.json";
pub const WEIGHTS: &str = "siglip2-base-384.safetensors";
pub const TOKENIZER: &str = "siglip2-tokenizer.json";
/// The plain files that say what may be suggested.
pub const WORDS: &str = "words.txt";
pub const TEMPLATES: &str = "templates.txt";
pub const SETTINGS: &str = "settings.txt";
/// Where the word vectors are kept between runs.
pub const WORD_CACHE: &str = "words.cache";

/// Suggested tags, likeliest first, each with how likely it is (0 to 1).
pub type Tags = Vec<(String, f32)>;

/// How many texts go through the model at once.
const BATCH: usize = 16;

fn read_text(dir: &Path, name: &str) -> Result<String, String> {
    std::fs::read_to_string(dir.join(name)).map_err(|e| {
        format!(
            "The add-on's file {name} could not be read ({e}). Remove ADV-Lib and Tag in \
             Gadgets > Add-ons and install it again."
        )
    })
}

/// The loaded model.
pub struct Recogniser {
    model: siglip::Model,
    tokenizer: Tokenizer,
    /// The model's own scale and bias for turning closeness into likelihood.
    scale: f32,
    bias: f32,
    size: usize,
    device: Device,
}

impl Recogniser {
    /// Loads the model from `dir`.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let config: siglip::Config = serde_json::from_str(&read_text(dir, CONFIG)?)
            .map_err(|e| format!("{CONFIG} is not a model description: {e}"))?;
        let weights = dir.join(WEIGHTS);
        if !weights.is_file() {
            return Err(format!(
                "The picture model ({WEIGHTS}) is missing. Remove ADV-Lib and Tag in \
                 Gadgets > Add-ons and install it again."
            ));
        }
        let device = Device::Cpu;
        // half-precision weights on disk, read as full precision for the CPU
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[&weights], DType::F32, &device) }
            .map_err(|e| format!("The picture model could not be read: {e}"))?;
        let one = |name: &str| -> Result<f32, String> {
            vb.get(1, name)
                .and_then(|t| t.to_vec1::<f32>())
                .map(|v| v[0])
                .map_err(|e| format!("The picture model is incomplete ({name}): {e}"))
        };
        let scale = one("logit_scale")?.exp();
        let bias = one("logit_bias")?;
        let model = siglip::Model::new(&config, vb)
            .map_err(|e| format!("The picture model could not be set up: {e}"))?;
        let tokenizer = Tokenizer::from_file(dir.join(TOKENIZER))
            .map_err(|e| format!("The model's word list ({TOKENIZER}) could not be read: {e}"))?;
        Ok(Self {
            model,
            tokenizer,
            scale,
            bias,
            size: config.vision_config.image_size,
            device,
        })
    }

    /// The picture size the model reads.
    pub fn size(&self) -> usize {
        self.size
    }

    /// A picture's vector, normalised.
    pub fn picture(&self, picture: &image::DynamicImage) -> Result<Vec<f32>, String> {
        let side = self.size as u32;
        let pixels = prep::pixels(picture, side);
        let input = Tensor::from_vec(pixels, (1, 3, self.size, self.size), &self.device)
            .map_err(|e| e.to_string())?;
        let mut v = self
            .model
            .get_image_features(&input)
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(|e| format!("The picture model failed on this picture: {e}"))?;
        normalise(&mut v);
        Ok(v)
    }

    /// Each text's vector, normalised.
    pub fn texts(&self, texts: &[String]) -> Result<Vec<Vec<f32>>, String> {
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(BATCH) {
            let mut ids = Vec::with_capacity(batch.len() * prep::TOKENS);
            for t in batch {
                let encoding = self
                    .tokenizer
                    .encode(t.to_lowercase(), true)
                    .map_err(|e| format!("could not read the words \"{t}\": {e}"))?;
                ids.extend(prep::fitted(encoding.get_ids().to_vec()));
            }
            let input = Tensor::from_vec(ids, (batch.len(), prep::TOKENS), &self.device)
                .map_err(|e| e.to_string())?;
            let rows = self
                .model
                .get_text_features(&input)
                .and_then(|t| t.to_vec2::<f32>())
                .map_err(|e| format!("The picture model failed on words: {e}"))?;
            for mut row in rows {
                normalise(&mut row);
                out.push(row);
            }
        }
        Ok(out)
    }
}

/// Everything PowerWhittle's Library asks for: the model, the subjects it may suggest and
/// their vectors.
pub struct Ops {
    recogniser: Recogniser,
    words: Vec<Word>,
    templates: Vec<String>,
    vectors: Vec<Vec<f32>>,
    pick: Pick,
}

impl Ops {
    /// Loads the model and the word list from `dir`, working out the word vectors (or reading
    /// them from `cache_dir`, where they are kept for next time).
    pub fn load(dir: &Path, cache_dir: &Path) -> Result<Self, String> {
        let words_text = read_text(dir, WORDS)?;
        let templates_text = read_text(dir, TEMPLATES)?;
        let words = read_words(&words_text)?;
        let templates = read_templates(&templates_text)?;
        let pick = read_pick(&read_text(dir, SETTINGS)?)?;
        let recogniser = Recogniser::load(dir)?;
        let model_size = std::fs::metadata(dir.join(WEIGHTS))
            .map(|m| m.len())
            .unwrap_or(0);
        let key = cache::key(&[
            words_text.as_bytes(),
            templates_text.as_bytes(),
            &model_size.to_le_bytes(),
        ]);
        let cache_file = cache_dir.join(WORD_CACHE);
        let vectors = match cache::read(&cache_file, key, words.len()) {
            Some(v) => v,
            None => {
                let mut vectors = Vec::with_capacity(words.len());
                for w in &words {
                    vectors.push(mean(&recogniser.texts(&prompts(w, &templates))?));
                }
                cache::write(&cache_file, key, &vectors);
                vectors
            }
        };
        Ok(Self {
            recogniser,
            words,
            templates,
            vectors,
            pick,
        })
    }

    /// The picture size the model reads.
    pub fn size(&self) -> usize {
        self.recogniser.size()
    }

    /// The model's scale and bias (see [`crate::talk::ready`]), and the threshold set.
    pub fn reading(&self) -> (f32, f32, f32) {
        (
            self.recogniser.scale,
            self.recogniser.bias,
            self.pick.threshold,
        )
    }

    /// How many numbers a vector holds.
    pub fn length(&self) -> usize {
        self.vectors.first().map_or(0, Vec::len)
    }

    /// A picture file's vector and suggested tags.
    pub fn picture(&self, path: &Path) -> Result<(Vec<f32>, Tags), String> {
        let picture = image::open(path)
            .map_err(|e| format!("could not open the picture {}: {e}", path.display()))?;
        let vector = self.recogniser.picture(&picture)?;
        let tags = suggest(
            &vector,
            &self.words,
            &self.vectors,
            self.recogniser.scale,
            self.recogniser.bias,
            self.pick,
        );
        Ok((vector, tags))
    }

    /// Typed search words as a vector, phrased the way the subjects are.
    pub fn text(&self, words: &str) -> Result<Vec<f32>, String> {
        let typed = Word {
            tag: words.to_lowercase(),
            phrases: vec![words.to_lowercase()],
            suggest: true,
        };
        Ok(mean(
            &self.recogniser.texts(&prompts(&typed, &self.templates))?,
        ))
    }
}

/// Writes a half-precision copy of a model's weights: half the download, the same answers
/// to the precision that matters here.
pub fn convert(from: &Path, to: &Path) -> Result<(), String> {
    let tensors = candle_core::safetensors::load(from, &Device::Cpu)
        .map_err(|e| format!("could not read {}: {e}", from.display()))?;
    let mut half = std::collections::HashMap::new();
    for (name, t) in tensors {
        let t = if t.dtype() == DType::F32 {
            t.to_dtype(DType::F16).map_err(|e| e.to_string())?
        } else {
            t
        };
        half.insert(name, t);
    }
    candle_core::safetensors::save(&half, to)
        .map_err(|e| format!("could not write {}: {e}", to.display()))
}
