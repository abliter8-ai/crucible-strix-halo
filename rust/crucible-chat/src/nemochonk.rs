//! Nano Preview text protocol. The v15 tokenizer puts controls before the byte ranks.
//! Never scan content for delimiters: `[THINK]` in a document is not token 34.
mod output;
mod prompt;

pub use output::{Delta, Parser};
pub use prompt::{prompt, render, Segment};

use crate::tiktoken::Tiktoken;
use crate::{Error, Result};
use base64::Engine as _;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;

pub const VOCAB: u32 = 262_144;
pub const SPECIALS: u32 = 1000;
pub const EOS: u32 = 2;
pub const TOOL_CALLS: u32 = 9;
pub const IMAGE: u32 = 10;
pub const IMAGE_BREAK: u32 = 12;
pub const IMAGE_END: u32 = 13;
pub const ARGS: u32 = 32;
pub const THINK: u32 = 34;
pub const END_THINK: u32 = 35;

fn control(id: u32) -> Option<&'static str> {
    Some(match id {
        1 => "<s>",
        EOS => "</s>",
        3 => "[INST]",
        4 => "[/INST]",
        5 => "[AVAILABLE_TOOLS]",
        6 => "[/AVAILABLE_TOOLS]",
        7 => "[TOOL_RESULTS]",
        8 => "[/TOOL_RESULTS]",
        TOOL_CALLS => "[TOOL_CALLS]",
        IMAGE => "[IMG]",
        IMAGE_BREAK => "[IMG_BREAK]",
        IMAGE_END => "[IMG_END]",
        17 => "[SYSTEM_PROMPT]",
        18 => "[/SYSTEM_PROMPT]",
        ARGS => "[ARGS]",
        THINK => "[THINK]",
        END_THINK => "[/THINK]",
        36 => "[MODEL_SETTINGS]",
        37 => "[/MODEL_SETTINGS]",
        _ => return None,
    })
}

/// Discovery is cheap. Full layout and tokenizer validation happen before serving.
pub fn is_fitq2_nano(root: &Path) -> bool {
    if !root.join("tekken.json").is_file() {
        return false;
    }
    let mut has_fitq2 = root.join("fitq_manifest.json").is_file();
    if !has_fitq2 {
        if let Ok(mut idx) = std::fs::File::open(root.join("model.safetensors.index.json")) {
            let mut buf = vec![0u8; 65536];
            if let Ok(n) = idx.read(&mut buf) {
                let s = std::str::from_utf8(&buf[..n]).unwrap_or_default();
                has_fitq2 = s.contains(".fitq\"") || s.contains(".fitq_srow\"");
            }
        }
    }
    if !has_fitq2 {
        return false;
    }
    if let Ok(f) = std::fs::File::open(root.join("config.json")) {
        if let Ok(c) = serde_json::from_reader::<_, serde_json::Value>(f.take(1 << 20)) {
            let tc = c.get("text_config").unwrap_or(&c);
            let arch_ok = tc["vocab_size"] == VOCAB
                && (tc["hidden_size"] == 3072 || tc["dim"] == 3072)
                && (tc["num_experts"] == 512 || tc["moe"]["num_experts"] == 512
                    || c["quantization_config"]["codebook"] == "fitq");
            if arch_ok {
                return true;
            }
        }
    }
    if let Ok(f) = std::fs::File::open(root.join("params.json")) {
        if let Ok(p) = serde_json::from_reader::<_, serde_json::Value>(f.take(1 << 20)) {
            return p["dim"] == 3072 && p["n_layers"] == 72 && p["vocab_size"] == VOCAB && p["moe"]["num_experts"] == 512;
        }
    }
    false
}

pub fn is_nano(root: &Path) -> bool {
    if !root.join("tekken.json").is_file() {
        return false;
    }
    if let Ok(f) = std::fs::File::open(root.join("params.json")) {
        if let Ok(p) = serde_json::from_reader::<_, serde_json::Value>(f.take(1 << 20)) {
            if p["dim"] == 3072
                && p["n_layers"] == 72
                && p["vocab_size"] == VOCAB
                && p["gdp"]["num_householder"] == 3
                && p["moe"]["num_experts"] == 512
                && p["converted"]["PackMxfp4RoutedExperts"] == true
            {
                return true;
            }
        }
    }
    is_fitq2_nano(root)
}

#[derive(Deserialize)]
struct Merge<'a> {
    rank: u32,
    token_bytes: &'a str,
}

#[derive(Deserialize)]
struct Special {
    rank: u32,
    token_str: String,
    is_control: bool,
}

#[derive(Deserialize)]
struct File<'a> {
    config: serde_json::Value,
    model_settings_builder: serde_json::Value,
    #[serde(borrow)]
    vocab: Vec<Merge<'a>>,
    special_tokens: Vec<Special>,
}

pub struct Tekken {
    bpe: Tiktoken,
    specials: Vec<String>,
}

impl Tekken {
    pub fn load(root: &Path) -> Result<Self> {
        let path = root.join("tekken.json");
        let mut bytes = Vec::new();
        std::fs::File::open(&path)
            .and_then(|f| f.take((64 << 20) + 1).read_to_end(&mut bytes))
            .map_err(|e| Error::io(&path, e))?;
        if bytes.len() > 64 << 20 {
            return Err(Error::Tokenizer("tekken.json exceeds 64 MiB".into()));
        }
        let data: File = serde_json::from_slice(&bytes).map_err(|e| Error::Tokenizer(format!("tekken.json: {e}")))?;
        let cfg = &data.config;
        let effort = &data.model_settings_builder["reasoning_effort"];
        let pattern = cfg["pattern"].as_str().unwrap_or_default();
        // Only compile the n4-v6 regex. A foreign pattern could skip bytes or match an empty piece.
        if cfg["version"] != "v15"
            || cfg["default_vocab_size"] != VOCAB
            || cfg["num_vocab_tokens"] != VOCAB
            || cfg["default_num_special_tokens"] != SPECIALS
            || data.vocab.len() != (VOCAB - SPECIALS) as usize
            || data.special_tokens.len() != SPECIALS as usize
            || effort["default"] != "high"
            || effort["values"] != serde_json::json!(["low", "high", "max"])
            || format!("{:x}", Sha256::digest(pattern.as_bytes()))
                != "0305512d98da83b06fc2e2373d1608122f5ffcd4dd22a97ba3230fc6905cdee9"
        {
            return Err(Error::Tokenizer("expected Nano Preview tekken.json v15 (n4-v6)".into()));
        }
        let mut specials = Vec::with_capacity(SPECIALS as usize);
        for token in data.special_tokens {
            let id = specials.len() as u32;
            // Both reasoning delimiters have is_control=false but still occupy special ranks.
            let expected_control = !matches!(id, THINK | END_THINK);
            if token.rank != id
                || token.is_control != expected_control
                || control(id).is_some_and(|s| s != token.token_str)
            {
                return Err(Error::Tokenizer(format!("tekken.json: invalid control at {id}")));
            }
            specials.push(token.token_str);
        }
        let mut encoder = HashMap::with_capacity(data.vocab.len());
        for entry in data.vocab {
            let rank = encoder.len() as u32;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(entry.token_bytes)
                .map_err(|e| Error::Tokenizer(format!("tekken.json: rank {rank}: {e}")))?;
            if entry.rank != rank
                || bytes.is_empty()
                || (rank < 256 && bytes != [rank as u8])
                || encoder.insert(bytes, rank + SPECIALS).is_some()
            {
                return Err(Error::Tokenizer(format!("tekken.json: invalid byte rank {rank}")));
            }
        }
        // Match a whole numeric run once. The encoder splits it from the right in linear time.
        let pattern = pattern.replace(r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}", r"\p{N}+");
        let bpe = Tiktoken::new(encoder, HashMap::new(), &pattern).map_err(|e| Error::Tokenizer(e.to_string()))?;
        Ok(Self { bpe, specials })
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        if crate::surrogates::has_surrogate(text) {
            return Err(Error::Value("Invalid Unicode in prompt.".into()));
        }
        let mut ids = Vec::new();
        self.bpe.encode_ordinary(text, &mut ids, true).map_err(|e| Error::Tokenizer(e.to_string()))?;
        Ok(ids)
    }

    pub fn encode_chat(&self, segments: &[Segment]) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        for segment in segments {
            match segment {
                Segment::Control(id) if control(*id).is_some() => ids.push(*id),
                Segment::Control(_) => return Err(Error::Tokenizer("unknown prompt control".into())),
                Segment::Text(s) => ids.extend(self.encode(s)?),
            }
        }
        Ok(ids)
    }

    pub fn token_bytes(&self, id: u32) -> Result<Vec<u8>> {
        if let Some(s) = self.specials.get(id as usize) {
            return Ok(s.as_bytes().to_vec());
        }
        self.bpe.token_bytes(id).ok_or_else(|| Error::Tokenizer(format!("invalid Tekken ID: {id}")))
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            bytes.extend(self.token_bytes(id)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

pub fn fitq2_unique_shard_bytes(root: &Path) -> std::result::Result<u64, String> {
    let tekken = root.join("tekken.json");
    let tmeta = std::fs::metadata(&tekken).map_err(|_| "NemoChonk FITQ2: missing tekken.json".to_string())?;
    if !tmeta.is_file() || tmeta.len() == 0 || tmeta.len() > (64 << 20) {
        return Err("NemoChonk FITQ2: invalid tekken.json".into());
    }
    let idx_path = root.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let raw = std::fs::read(&idx_path).map_err(|_| "NemoChonk FITQ2: cannot read index".to_string())?;
        let parsed: serde_json::Value = serde_json::from_slice(&raw)
            .map_err(|_| "NemoChonk FITQ2: invalid index json".to_string())?;
        let wm = parsed["weight_map"].as_object()
            .ok_or_else(|| "NemoChonk FITQ2: missing weight_map".to_string())?;
        let mut uniq = std::collections::BTreeSet::<String>::new();
        for v in wm.values() {
            let name = v.as_str().ok_or_else(|| "NemoChonk FITQ2: invalid shard name".to_string())?;
            if name.is_empty() || name == "." || name == ".." || name.contains('/') || name.contains('\\') {
                return Err("NemoChonk FITQ2: unsafe shard path in index".into());
            }
            uniq.insert(name.to_string());
        }
        let mut total = 0u64;
        for shard in uniq {
            let sm = std::fs::metadata(root.join(&shard))
                .map_err(|_| format!("NemoChonk FITQ2: missing shard {shard}"))?;
            if !sm.is_file() || sm.len() < 8 {
                return Err(format!("NemoChonk FITQ2: incomplete shard {shard}"));
            }
            total = total.checked_add(sm.len()).ok_or("NemoChonk FITQ2: size overflow")?;
        }
        return Ok(total);
    }
    let single = root.join("model.safetensors");
    let sm = std::fs::metadata(&single).map_err(|_| "NemoChonk FITQ2: missing shard".to_string())?;
    Ok(sm.len())
}

pub fn fitq2_has_vision_tensors(root: &Path) -> bool {
    let idx = root.join("model.safetensors.index.json");
    if let Ok(raw) = std::fs::read(&idx) {
        if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&raw) {
            if let Some(wm) = v["weight_map"].as_object() {
                return wm.keys().any(|k| k.contains("vision_encoder.patch_conv"));
            }
        }
    }
    false
}

