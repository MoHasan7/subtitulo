//! Settings persisted as JSON in the user's app-data folder.

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProviderKind {
    /// Any OpenAI-compatible endpoint: OpenAI, OpenRouter, DeepSeek, Groq,
    /// Together, Mistral, xAI, local Ollama / LM Studio, third-party proxies…
    OpenAiCompatible,
    Gemini,
    Anthropic,
}

impl ProviderKind {
    pub fn label(&self) -> &'static str {
        match self {
            ProviderKind::OpenAiCompatible => "OpenAI-compatible",
            ProviderKind::Gemini => "Google Gemini",
            ProviderKind::Anthropic => "Anthropic Claude",
        }
    }
    pub fn default_base_url(&self) -> &'static str {
        match self {
            ProviderKind::OpenAiCompatible => "https://api.openai.com/v1",
            ProviderKind::Gemini => "https://generativelanguage.googleapis.com/v1beta",
            ProviderKind::Anthropic => "https://api.anthropic.com/v1",
        }
    }
    pub fn default_model(&self) -> &'static str {
        match self {
            ProviderKind::OpenAiCompatible => "gpt-4o-mini",
            ProviderKind::Gemini => "gemini-4-hydrogen",
            ProviderKind::Anthropic => "claude-sonnet-4-5",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Provider {
    pub name: String,
    pub kind: ProviderKind,
    pub base_url: String,
    pub model: String,
    /// One key per line. Each key is its own slot in the rotation.
    pub keys: String,
    pub enabled: bool,
    /// Send `response_format: json_object` (OpenAI-compatible only; some proxies reject it).
    pub json_mode: bool,
    /// Model names the server listed last time ("Get models"). Kept between runs.
    #[serde(default)]
    pub models_cache: Vec<String>,
    /// Gemini thinking level: low (fast, Google's advice for high-throughput work), medium, high, default.
    #[serde(default = "default_thinking")]
    pub thinking: String,
}

fn default_thinking() -> String {
    "low".into()
}

impl Provider {
    pub fn new(kind: ProviderKind) -> Self {
        Self {
            name: kind.label().to_string(),
            kind,
            base_url: kind.default_base_url().to_string(),
            model: kind.default_model().to_string(),
            keys: String::new(),
            enabled: true,
            json_mode: false,
            models_cache: vec![],
            thinking: default_thinking(),
        }
    }
    pub fn key_list(&self) -> Vec<String> {
        self.keys
            .lines()
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Rotation {
    /// Stay on one provider/key until it fails (quota, rate limit, auth), then move on.
    Failover,
    /// Use the next provider/key on every request, skipping ones that failed.
    RoundRobin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProxyKind {
    Http,
    Socks5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Engine {
    /// NVIDIA Parakeet TDT 0.6B v3 (int8, sherpa-onnx). Fast on CPU, light on RAM.
    Parakeet,
    /// whisper.cpp. Slower on CPU; can use the series prompt (names, slang).
    Whisper,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Profile {
    /// Coolest and quietest: few threads, rests between chunks, low priority, no GPU.
    Eco,
    Balanced,
    Fast,
    Custom,
}

impl Profile {
    pub fn label(&self) -> &'static str {
        match self {
            Profile::Eco => "Eco (coolest, recommended)",
            Profile::Balanced => "Balanced",
            Profile::Fast => "Fast (hot)",
            Profile::Custom => "Custom",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub engine: Engine,
    pub profile: Profile,
    /// Rest this % of the work time after every chunk (keeps CPU temperature down).
    pub rest_pct: u32,
    pub low_priority: bool,
    /// Parakeet: beam search (keeps several guesses, fewer dropped words in fast speech).
    pub beam: bool,
    /// Parakeet: penalty on "no word here"; higher = fewer skipped words (0 = off).
    pub blank_penalty: f32,
    pub first_run_done: bool,
    /// Folder with encoder/decoder/joiner/tokens of Parakeet v3.
    pub parakeet_dir: String,
    /// sherpa-onnx Silero VAD (cuts audio into sentences for Parakeet).
    pub silero_onnx: String,

    /// Offline translation (Hy-MT3 GGUF + llama-server.exe), used when no online key is left.
    pub local_mt_enabled: bool,
    pub local_mt_model: String,
    pub llama_server: String,
    pub local_mt_threads: i32,

    /// Measured speed (seconds of audio per second of work) on this PC, for time estimates.
    pub speed_parakeet: f32,
    pub speed_whisper: f32,
    /// Pause automatically when the laptop runs on battery below 25%.
    pub battery_guard: bool,

    pub whisper_model: String,
    pub use_gpu: bool,
    pub threads: i32,
    pub beam_size: i32,
    pub use_vad: bool,
    pub vad_model: String,
    pub max_line_chars: i32,

    pub diarize: bool,
    pub seg_model: String,
    pub emb_model: String,
    /// 0 = automatic (uses threshold)
    pub num_speakers: i32,
    pub diar_threshold: f32,

    pub ffmpeg_path: String,
    pub opus_kbps: u32,

    pub target_lang: String,
    pub providers: Vec<Provider>,
    pub rotation: Rotation,
    pub chunk_lines: usize,
    pub context_lines: usize,
    pub explain_idioms: bool,

    pub last_series: Option<String>,

    /// Built-in proxy for this app only (like Telegram's), so the whole PC needn't be tunnelled.
    pub proxy_enabled: bool,
    pub proxy_kind: ProxyKind,
    pub proxy_host: String,
    pub proxy_port: u16,
    pub proxy_user: String,
    pub proxy_pass: String,
    /// Also send model downloads through the proxy.
    pub proxy_downloads: bool,
}

impl Default for Settings {
    fn default() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get() as i32)
            .unwrap_or(4)
            .clamp(1, 8);
        Self {
            engine: Engine::Parakeet,
            profile: Profile::Eco,
            rest_pct: 40,
            low_priority: true,
            beam: false,
            blank_penalty: 0.5,
            first_run_done: false,
            parakeet_dir: String::new(),
            silero_onnx: String::new(),
            local_mt_enabled: true,
            local_mt_model: String::new(),
            llama_server: String::new(),
            local_mt_threads: 2,
            speed_parakeet: 0.0,
            speed_whisper: 0.0,
            battery_guard: true,
            whisper_model: String::new(),
            use_gpu: false,
            threads,
            beam_size: 1,
            use_vad: true,
            vad_model: String::new(),
            max_line_chars: 80,
            diarize: true,
            seg_model: String::new(),
            emb_model: String::new(),
            num_speakers: 0,
            diar_threshold: 0.6,
            ffmpeg_path: String::new(),
            opus_kbps: 24,
            target_lang: "Persian (فارسی)".into(),
            providers: vec![],
            rotation: Rotation::Failover,
            chunk_lines: 30,
            context_lines: 12,
            explain_idioms: true,
            last_series: None,
            proxy_enabled: false,
            proxy_kind: ProxyKind::Socks5,
            proxy_host: "127.0.0.1".into(),
            proxy_port: 10808,
            proxy_user: String::new(),
            proxy_pass: String::new(),
            proxy_downloads: true,
        }
    }
}

impl Settings {
    /// Threads / rest / priority / GPU for a profile on this machine.
    pub fn apply_profile(&mut self, p: Profile, hw: &crate::hw::Hardware) {
        self.profile = p;
        let n = hw.logical_cores.max(1) as i32;
        match p {
            Profile::Eco => {
                self.threads = (n / 4).clamp(2, 3);
                self.rest_pct = 40;
                self.low_priority = true;
                self.use_gpu = false;
                self.beam_size = 1;
                self.local_mt_threads = 2;
            }
            Profile::Balanced => {
                self.threads = (n / 2).clamp(2, 6);
                self.rest_pct = 10;
                self.low_priority = true;
                self.use_gpu = false;
                self.local_mt_threads = (n / 2).clamp(2, 4);
            }
            Profile::Fast => {
                self.threads = (n - 1).clamp(2, 12);
                self.rest_pct = 0;
                self.low_priority = false;
                self.local_mt_threads = (n - 1).clamp(2, 8);
            }
            Profile::Custom => {}
        }
    }

    /// First start: pick settings that fit this PC. Weak or mid laptops get Eco.
    pub fn first_run(&mut self, hw: &crate::hw::Hardware) {
        if self.first_run_done {
            return;
        }
        self.first_run_done = true;
        self.engine = Engine::Parakeet;
        let p = if hw.logical_cores >= 12 && hw.ram_gb >= 15.0 { Profile::Balanced } else { Profile::Eco };
        self.apply_profile(p, hw);
        if hw.ram_gb < 6.0 {
            self.local_mt_threads = 1;
        }
    }
}

/// Folder that holds Subtitulo.exe.
pub fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok().and_then(|e| e.parent().map(|p| p.to_path_buf()))
}

/// Small text file next to the exe that says where the data lives (set from Settings → Storage).
pub fn location_file() -> Option<PathBuf> {
    exe_dir().map(|d| d.join("data-location.txt"))
}

fn writable(dir: &std::path::Path) -> bool {
    if std::fs::create_dir_all(dir).is_err() {
        return false;
    }
    let probe = dir.join(".write-test");
    let ok = std::fs::write(&probe, b"ok").is_ok();
    let _ = std::fs::remove_file(probe);
    ok
}

fn appdata_dir() -> PathBuf {
    directories::ProjectDirs::from("", "", "Subtitulo")
        .map(|p| p.data_dir().to_path_buf())
        .unwrap_or_else(|| PathBuf::from("subtitulo-data"))
}

/// Where models, audio, episodes and settings live. Portable by default:
/// 1. the folder written in data-location.txt next to the exe,
/// 2. an existing AppData folder from an older version,
/// 3. a "data" folder next to the exe (so unzip on D:\ = everything on D:\),
/// 4. AppData as a last resort (exe folder not writable).
pub fn data_dir() -> PathBuf {
    static DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    let d = DIR
        .get_or_init(|| {
            if let Some(f) = location_file() {
                if let Ok(s) = std::fs::read_to_string(&f) {
                    let p = PathBuf::from(s.trim());
                    if !s.trim().is_empty() && writable(&p) {
                        return p;
                    }
                }
            }
            let old = appdata_dir();
            if old.join("settings.json").exists() {
                return old;
            }
            if let Some(exe) = exe_dir() {
                let p = exe.join("data");
                if writable(&p) {
                    return p;
                }
            }
            old
        })
        .clone();
    let _ = std::fs::create_dir_all(&d);
    d
}

/// Scratch space inside the data folder (never on C: unless the data is there).
pub fn tmp_dir() -> PathBuf {
    let d = data_dir().join("tmp");
    let _ = std::fs::create_dir_all(&d);
    d
}

pub fn models_dir() -> PathBuf {
    let d = data_dir().join("models");
    let _ = std::fs::create_dir_all(&d);
    d
}

fn settings_path() -> PathBuf {
    data_dir().join("settings.json")
}

impl Settings {
    pub fn load() -> Self {
        std::fs::read_to_string(settings_path())
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }
    pub fn save(&self) {
        if let Ok(s) = serde_json::to_string_pretty(self) {
            let _ = std::fs::write(settings_path(), s);
        }
    }
}
