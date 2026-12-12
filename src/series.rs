//! A series = a folder with its story memory (synopsis, characters, glossary)
//! and one JSON file per episode.

use crate::config::data_dir;
use crate::subs::Cue;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Character {
    pub name: String,
    pub description: String,
    pub speech_style: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Term {
    pub term: String,
    pub meaning: String,
    pub example: String,
    /// slang | idiom | proverb | filler | pronunciation | interjection | word
    pub kind: String,
    /// Result of the online check (None until checked).
    pub info: Option<TermInfo>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Example {
    pub es: String,
    pub fa: String,
    pub source: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct TermInfo {
    pub kind: String,
    pub standard: String,
    /// common | understood | rare | not_used
    pub spain: String,
    pub spain_note: String,
    pub spain_equiv: String,
    pub countries: Vec<String>,
    pub register: String,
    pub level: String,
    pub dele_tip: String,
    pub wiktionary: Vec<String>,
    pub wiktionary_regions: Vec<String>,
    pub freq_rank: u32,
    pub seen: usize,
    pub examples: Vec<Example>,
    pub checked: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Memory {
    pub title: String,
    /// Free notes the user writes (genre, setting, era…). Always sent to the AI.
    pub user_notes: String,
    pub synopsis: String,
    pub characters: Vec<Character>,
    pub glossary: Vec<Term>,
    /// (episode name, summary)
    pub episode_summaries: Vec<(String, String)>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Episode {
    pub id: String,
    pub name: String,
    pub source: String,
    pub audio: String,
    pub cues: Vec<Cue>,
    pub translated_upto: usize,
    pub in_memory: bool,
    /// Transcription progress (ms of audio done), so a stopped job can resume.
    pub asr_done_ms: i64,
    pub asr_complete: bool,
}

impl Episode {
    /// Transcription stopped part-way and can continue.
    pub fn transcribed_fully(&self) -> bool {
        self.asr_complete || (self.asr_done_ms == 0 && !self.cues.is_empty())
    }
    pub fn resumable(&self) -> bool {
        !self.asr_complete && self.asr_done_ms > 0
    }
}

pub fn slug(s: &str) -> String {
    let mut out: String = s
        .chars()
        .map(|c| if c.is_alphanumeric() { c.to_ascii_lowercase() } else { '-' })
        .collect();
    while out.contains("--") {
        out = out.replace("--", "-");
    }
    let out = out.trim_matches('-').to_string();
    if out.is_empty() { "untitled".into() } else { out }
}

pub fn series_root() -> PathBuf {
    let d = data_dir().join("series");
    let _ = std::fs::create_dir_all(&d);
    d
}

pub fn list_series() -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(series_root())
        .map(|rd| rd.filter_map(|e| e.ok()).filter(|e| e.path().is_dir()).map(|e| e.file_name().to_string_lossy().to_string()).collect())
        .unwrap_or_default();
    v.sort();
    v
}

pub struct Series {
    pub id: String,
    pub memory: Memory,
}

impl Series {
    pub fn dir(&self) -> PathBuf {
        series_root().join(&self.id)
    }
    pub fn episodes_dir(&self) -> PathBuf {
        let d = self.dir().join("episodes");
        let _ = std::fs::create_dir_all(&d);
        d
    }
    pub fn audio_dir(&self) -> PathBuf {
        let d = self.dir().join("audio");
        let _ = std::fs::create_dir_all(&d);
        d
    }
    pub fn create(title: &str) -> Self {
        let mut id = slug(title);
        let mut n = 2;
        while series_root().join(&id).exists() {
            id = format!("{}-{n}", slug(title));
            n += 1;
        }
        let s = Series { id, memory: Memory { title: title.to_string(), ..Default::default() } };
        s.save_memory();
        s
    }
    pub fn open(id: &str) -> Option<Self> {
        let p = series_root().join(id).join("memory.json");
        let memory = std::fs::read_to_string(p).ok().and_then(|s| serde_json::from_str(&s).ok())?;
        Some(Series { id: id.to_string(), memory })
    }
    pub fn save_memory(&self) {
        let _ = std::fs::create_dir_all(self.dir());
        if let Ok(s) = serde_json::to_string_pretty(&self.memory) {
            let _ = std::fs::write(self.dir().join("memory.json"), s);
        }
    }
    pub fn list_episodes(&self) -> Vec<Episode> {
        let mut v: Vec<Episode> = std::fs::read_dir(self.episodes_dir())
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter_map(|e| std::fs::read_to_string(e.path()).ok())
                    .filter_map(|s| serde_json::from_str(&s).ok())
                    .collect()
            })
            .unwrap_or_default();
        v.sort_by(|a: &Episode, b| natural_key(&a.name).cmp(&natural_key(&b.name)));
        v
    }
    pub fn save_episode(&self, e: &Episode) {
        if let Ok(s) = serde_json::to_string(e) {
            let _ = std::fs::write(self.episodes_dir().join(format!("{}.json", e.id)), s);
        }
    }
    pub fn delete_episode(&self, e: &Episode) {
        let _ = std::fs::remove_file(self.episodes_dir().join(format!("{}.json", e.id)));
    }

    /// Bias Whisper toward the series' names and slang.
    pub fn asr_prompt(&self) -> String {
        let mut p = String::from("Conversación en español de Chile, con modismos chilenos: po, cachai, weón, al tiro, fome, bacán, pololo.");
        let names: Vec<&str> = self.memory.characters.iter().map(|c| c.name.as_str()).filter(|n| !n.is_empty()).take(20).collect();
        if !names.is_empty() {
            p.push_str(&format!(" Personajes: {}.", names.join(", ")));
        }
        let terms: Vec<&str> = self.memory.glossary.iter().map(|t| t.term.as_str()).take(25).collect();
        if !terms.is_empty() {
            p.push_str(&format!(" {}.", terms.join(", ")));
        }
        p.chars().take(800).collect()
    }

    /// Memory as compact text for prompts.
    pub fn memory_text(&self, max_summaries: usize) -> String {
        let m = &self.memory;
        let mut s = format!("SERIES: {}\n", m.title);
        if !m.user_notes.trim().is_empty() {
            s.push_str(&format!("NOTES: {}\n", m.user_notes.trim()));
        }
        if !m.synopsis.trim().is_empty() {
            s.push_str(&format!("STORY SO FAR: {}\n", m.synopsis.trim()));
        }
        if !m.characters.is_empty() {
            s.push_str("CHARACTERS:\n");
            for c in &m.characters {
                s.push_str(&format!("- {}: {} | speech: {}\n", c.name, c.description, c.speech_style));
            }
        }
        if !m.glossary.is_empty() {
            s.push_str("GLOSSARY (keep consistent):\n");
            for t in &m.glossary {
                s.push_str(&format!("- {} = {}\n", t.term, t.meaning));
            }
        }
        let n = m.episode_summaries.len();
        if n > 0 {
            s.push_str("RECENT EPISODES:\n");
            for (name, sum) in m.episode_summaries.iter().skip(n.saturating_sub(max_summaries)) {
                s.push_str(&format!("- {name}: {sum}\n"));
            }
        }
        s
    }
}

/// "Episode 10" sorts after "Episode 9".
fn natural_key(s: &str) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    let mut txt = String::new();
    let mut num = String::new();
    for c in s.chars() {
        if c.is_ascii_digit() {
            num.push(c);
        } else {
            if !num.is_empty() {
                out.push((std::mem::take(&mut txt), num.parse().unwrap_or(0)));
                num.clear();
            }
            txt.push(c.to_ascii_lowercase());
        }
    }
    out.push((txt, num.parse().unwrap_or(0)));
    out
}
