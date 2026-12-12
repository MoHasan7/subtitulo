//! The window.

use crate::config::{models_dir, Engine, Profile, Provider, ProviderKind, ProxyKind, Rotation, Settings};
use crate::rtl;
use crate::series::{list_series, slug, Character, Episode, Memory, Series, Term};
use crate::stats::{self, SpeakerStats};
use crate::subs::{fmt_short, write_srt, SrtKind};
use crate::worker::{self, Ctx, Event};
use crossbeam_channel::{unbounded, Receiver, Sender};
use eframe::egui::{self, Align, Color32, Layout, RichText, Sense};
use egui_extras::{Column, TableBuilder};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const ACCENT: Color32 = Color32::from_rgb(56, 189, 248);
const MUTED: Color32 = Color32::from_rgb(140, 150, 165);
const OK: Color32 = Color32::from_rgb(74, 222, 128);
const WARN: Color32 = Color32::from_rgb(251, 191, 36);
const ERR: Color32 = Color32::from_rgb(248, 113, 113);
const TEAL: Color32 = Color32::from_rgb(45, 212, 191);

struct ModelDef {
    label: &'static str,
    file: &'static str,
    url: &'static str,
    size: &'static str,
    hint: &'static str,
}

const WHISPER_MODELS: &[ModelDef] = &[
    ModelDef { label: "Large v3 Turbo (Q5)", file: "ggml-large-v3-turbo-q5_0.bin", url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin", size: "574 MB", hint: "Best accuracy/speed. Recommended if you have ≥8 GB RAM." },
    ModelDef { label: "Medium (Q5)", file: "ggml-medium-q5_0.bin", url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-medium-q5_0.bin", size: "539 MB", hint: "Slower than Turbo, similar size. Use only if Turbo struggles." },
    ModelDef { label: "Small (Q5)", file: "ggml-small-q5_1.bin", url: "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-small-q5_1.bin", size: "190 MB", hint: "For very weak laptops. Noticeably more mistakes on fast speech." },
];
const VAD_MODEL: ModelDef = ModelDef { label: "Silero VAD", file: "ggml-silero-v5.1.2.bin", url: "https://huggingface.co/ggml-org/whisper-vad/resolve/main/ggml-silero-v5.1.2.bin", size: "0.9 MB", hint: "Skips silence & music: faster, fewer hallucinations." };
const SEG_MODEL: ModelDef = ModelDef { label: "Pyannote segmentation 3.0", file: "pyannote-segmentation-3.0.onnx", url: "https://huggingface.co/csukuangfj/sherpa-onnx-pyannote-segmentation-3-0/resolve/main/model.onnx", size: "6 MB", hint: "Finds where each voice speaks." };
const SILERO_ONNX: ModelDef = ModelDef { label: "Silero VAD (ONNX)", file: "silero_vad.onnx", url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx", size: "0.6 MB", hint: "Cuts the audio into sentences for Parakeet." };
const HYMT_MODEL: ModelDef = ModelDef { label: "Hy-MT3 1.8B (Q4)", file: "Hy-MT3-1.8B-Q4_K_M.gguf", url: "https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/resolve/main/Hy-MT3-1.8B-Q4_K_M.gguf", size: "≈1.2 GB", hint: "Offline translator, needs ~2.5 GB free RAM while translating." };
const PARAKEET_DIR: &str = "parakeet-tdt-0.6b-v3-int8";
const PARAKEET_LABEL: &str = "Parakeet TDT 0.6B v3";
/// (file, url, MB) — individual files of the sherpa-onnx export on Hugging Face.
const PARAKEET_FILES: &[(&str, &str, u64)] = &[
    ("encoder.int8.onnx", "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/encoder.int8.onnx", 652),
    ("decoder.int8.onnx", "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/decoder.int8.onnx", 12),
    ("joiner.int8.onnx", "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/joiner.int8.onnx", 6),
    ("tokens.txt", "https://huggingface.co/csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8/resolve/main/tokens.txt", 1),
];
const EMB_MODEL: ModelDef = ModelDef { label: "3D-Speaker ERes2Net", file: "3dspeaker_eres2net_base_16k.onnx", url: "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx", size: "40 MB", hint: "Tells voices apart." };

#[derive(PartialEq, Clone, Copy)]
enum Tab {
    Episode,
    Speakers,
    Memory,
    Stats,
    Settings,
}

pub struct App {
    s: Settings,
    series_ids: Vec<String>,
    series: Option<Series>,
    episodes: Vec<Episode>,
    sel_ep: Option<usize>,
    sel_cue: Option<usize>,
    tab: Tab,

    busy: bool,
    progress: f32,
    status: String,
    status_color: Color32,
    cancel: Arc<AtomicBool>,
    pause: Arc<AtomicBool>,
    hw: crate::hw::Hardware,
    snap: Option<crate::hw::Snapshot>,
    ep_minutes: HashMap<String, f32>,
    checking: bool,
    last_check: Option<std::time::Instant>,
    moving: Option<f32>,
    moved_to: Option<PathBuf>,
    tx: Sender<Event>,
    rx: Receiver<Event>,
    ctx: egui::Context,

    downloads: HashMap<String, f32>,
    provider_tests: HashMap<usize, Result<String, String>>,
    /// Providers whose keys are shown in clear text.
    show_keys: HashSet<usize>,
    /// "Get models" running / last error per provider.
    fetching: HashSet<usize>,
    fetch_err: HashMap<usize, String>,
    model_filter: HashMap<usize, String>,
    proxy_test: Option<Result<String, String>>,
    /// Current job: when it started and the progress it started from (for elapsed / time left).
    job_start: Option<std::time::Instant>,
    /// Last card deleted in Story memory, for Undo.
    mem_undo: Option<MemUndo>,
    gloss_filter: String,
    kind_filter: String,
    term_busy: HashSet<String>,
    term_open: HashSet<String>,
    kinds_busy: bool,
    job_p0: Option<f32>,
    proxy_testing: bool,
    new_series: String,
    filter: String,
    rename: HashMap<String, String>,
    stats_all: bool,
    stats: Option<Vec<SpeakerStats>>,
    stats_sel: usize,
    queue: Vec<usize>,
}

impl App {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let (tx, rx) = unbounded();
        let mut s = Settings::load();
        let hw = crate::hw::detect();
        s.first_run(&hw);
        // pick up models that are already on disk
        if s.parakeet_dir.is_empty() && crate::asr::parakeet_files(&models_dir().join(PARAKEET_DIR).to_string_lossy()).is_some() {
            s.parakeet_dir = models_dir().join(PARAKEET_DIR).to_string_lossy().to_string();
        }
        for (field, file) in [(&mut s.silero_onnx, SILERO_ONNX.file), (&mut s.local_mt_model, HYMT_MODEL.file)] {
            if field.is_empty() && models_dir().join(file).exists() {
                *field = models_dir().join(file).to_string_lossy().to_string();
            }
        }
        s.save();
        crate::net::apply(&s);
        crate::hw::set_low_priority(s.low_priority);
        let mut app = Self {
            series_ids: list_series(),
            series: None,
            episodes: vec![],
            sel_ep: None,
            sel_cue: None,
            tab: Tab::Episode,
            busy: false,
            progress: 0.0,
            status: "Ready".into(),
            status_color: MUTED,
            cancel: Arc::new(AtomicBool::new(false)),
            pause: Arc::new(AtomicBool::new(false)),
            hw,
            snap: None,
            ep_minutes: HashMap::new(),
            checking: false,
            last_check: None,
            moving: None,
            moved_to: None,
            tx,
            rx,
            ctx: cc.egui_ctx.clone(),
            downloads: HashMap::new(),
            provider_tests: HashMap::new(),
            show_keys: HashSet::new(),
            fetching: HashSet::new(),
            fetch_err: HashMap::new(),
            model_filter: HashMap::new(),
            proxy_test: None,
            job_start: None,
            mem_undo: None,
            gloss_filter: String::new(),
            kind_filter: String::new(),
            term_busy: HashSet::new(),
            term_open: HashSet::new(),
            kinds_busy: false,
            job_p0: None,
            proxy_testing: false,
            new_series: String::new(),
            filter: String::new(),
            rename: HashMap::new(),
            stats_all: true,
            stats: None,
            stats_sel: 0,
            queue: vec![],
            s,
        };
        if let Some(id) = app.s.last_series.clone() {
            app.open_series(&id);
        }
        if crate::asr::engine_ready(&app.s).is_err() {
            app.tab = Tab::Settings;
            app.set_status("Welcome! Download the Parakeet model (Speech recognition) and add an AI provider to begin.", ACCENT);
        }
        app
    }

    fn wctx(&self) -> Ctx {
        Ctx { tx: self.tx.clone(), repaint: self.ctx.clone(), cancel: self.cancel.clone(), pause: self.pause.clone() }
    }

    fn set_status(&mut self, s: impl Into<String>, c: Color32) {
        self.status = s.into();
        self.status_color = c;
    }

    fn open_series(&mut self, id: &str) {
        if let Some(s) = Series::open(id) {
            self.episodes = s.list_episodes();
            self.series = Some(s);
            self.sel_ep = if self.episodes.is_empty() { None } else { Some(0) };
            self.sel_cue = None;
            self.stats = None;
            self.s.last_series = Some(id.to_string());
            self.s.save();
        }
    }

    fn add_files(&mut self, paths: Vec<PathBuf>) {
        let Some(series) = &self.series else {
            self.set_status("Create or pick a series first.", WARN);
            return;
        };
        for p in paths {
            let name = p.file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "episode".into());
            let mut id = slug(&name);
            while self.episodes.iter().any(|e| e.id == id) {
                id.push('_');
            }
            let ep = Episode { id, name, source: p.to_string_lossy().to_string(), ..Default::default() };
            series.save_episode(&ep);
            self.episodes.push(ep);
            self.queue.push(self.episodes.len() - 1);
        }
        self.sel_ep = Some(self.episodes.len().saturating_sub(1));
        self.tab = Tab::Episode;
        self.pump_queue();
    }

    /// Transcribe queued episodes one after another.
    fn pump_queue(&mut self) {
        if self.busy || self.queue.is_empty() {
            return;
        }
        let i = self.queue.remove(0);
        if i < self.episodes.len() {
            self.start_process(i);
        }
    }

    fn start_job(&mut self, msg: &str) -> Option<(Ctx, String)> {
        if self.busy {
            return None;
        }
        let id = self.series.as_ref()?.id.clone();
        self.cancel.store(false, Ordering::Relaxed);
        self.pause.store(false, Ordering::Relaxed);
        self.busy = true;
        self.progress = 0.0;
        self.job_start = Some(std::time::Instant::now());
        self.job_p0 = None;
        self.set_status(msg, ACCENT);
        Some((self.wctx(), id))
    }

    fn start_process(&mut self, i: usize) {
        let ep = self.episodes[i].clone();
        if let Some((c, id)) = self.start_job(&format!("Processing {}…", ep.name)) {
            worker::process(c, self.s.clone(), id, ep);
        }
    }

    fn start_translate(&mut self, i: usize) {
        let ep = self.episodes[i].clone();
        if let Some((c, id)) = self.start_job("Translating…") {
            worker::translate(c, self.s.clone(), id, ep, true);
        }
    }

    fn start_speakers(&mut self, i: usize) {
        let ep = self.episodes[i].clone();
        if let Some((c, id)) = self.start_job("Detecting speakers…") {
            worker::detect_speakers(c, self.s.clone(), id, ep);
        }
    }

    fn start_memory(&mut self, i: usize) {
        let ep = self.episodes[i].clone();
        if let Some((c, id)) = self.start_job("Updating story memory…") {
            worker::update_memory(c, self.s.clone(), id, ep);
        }
    }

    fn save_current_episode(&mut self) {
        if let (Some(s), Some(i)) = (&self.series, self.sel_ep) {
            if let Some(e) = self.episodes.get(i) {
                s.save_episode(e);
            }
        }
    }

    fn poll(&mut self) {
        while let Ok(ev) = self.rx.try_recv() {
            match ev {
                Event::Progress(p, m) => {
                    self.progress = p;
                    if self.job_p0.is_none() {
                        self.job_p0 = Some(p);
                    }
                    self.set_status(m, ACCENT);
                }
                Event::Episode(e) => {
                    if let Some(x) = self.episodes.iter_mut().find(|x| x.id == e.id) {
                        *x = e;
                    }
                    self.stats = None;
                }
                Event::Memory(m) => {
                    if let Some(s) = &mut self.series {
                        s.memory = m;
                    }
                }
                Event::Done(m) => {
                    self.busy = false;
                    self.progress = 1.0;
                    self.set_status(format!("{m}"), OK);
                    self.pump_queue();
                }
                Event::Error(m) => {
                    self.busy = false;
                    self.set_status(format!("{m}"), ERR);
                    self.pump_queue();
                }
                Event::DownloadProgress(l, p) => {
                    self.downloads.insert(l, p);
                }
                Event::Downloaded(l, path) => {
                    self.downloads.remove(&l);
                    let p = path.to_string_lossy().to_string();
                    if l == PARAKEET_LABEL {
                        self.s.parakeet_dir = p;
                    } else if l == SILERO_ONNX.label {
                        self.s.silero_onnx = p;
                    } else if l == HYMT_MODEL.label {
                        self.s.local_mt_model = p;
                    } else if l == VAD_MODEL.label {
                        self.s.vad_model = p;
                    } else if l == SEG_MODEL.label {
                        self.s.seg_model = p;
                    } else if l == EMB_MODEL.label {
                        self.s.emb_model = p;
                    } else {
                        self.s.whisper_model = p;
                    }
                    self.s.save();
                    self.set_status(format!("Downloaded {l}"), OK);
                }
                Event::DownloadFailed(l, e) => {
                    self.downloads.remove(&l);
                    self.set_status(format!("Download of {l} failed: {e}"), ERR);
                }
                Event::ProviderTest(i, r) => {
                    self.provider_tests.insert(i, r);
                }
                Event::Models(i, r) => {
                    self.fetching.remove(&i);
                    match r {
                        Ok(list) => {
                            self.fetch_err.remove(&i);
                            if let Some(p) = self.s.providers.get_mut(i) {
                                let n = list.len();
                                p.models_cache = list;
                                self.s.save();
                                self.set_status(format!("{n} models found. Pick one from the list."), OK);
                            }
                        }
                        Err(e) => {
                            self.fetch_err.insert(i, e);
                        }
                    }
                }
                Event::ProxyTest(r) => {
                    self.proxy_testing = false;
                    self.proxy_test = Some(r);
                }
                Event::Readiness(snap, len) => {
                    self.checking = false;
                    if let Some((id, m)) = len {
                        self.ep_minutes.insert(id, m);
                    }
                    // battery guard: pause a running job on low battery
                    if self.busy && self.s.battery_guard && snap.on_battery == Some(true) && snap.battery_pct.map(|p| p < 25).unwrap_or(false) && !self.pause.load(Ordering::Relaxed) {
                        self.pause.store(true, Ordering::Relaxed);
                        self.set_status("Paused: battery below 25%. Plug in the charger and press Resume.", WARN);
                    }
                    self.snap = Some(snap);
                }
                Event::Speed(engine, v) => {
                    let slot = match engine {
                        Engine::Parakeet => &mut self.s.speed_parakeet,
                        Engine::Whisper => &mut self.s.speed_whisper,
                    };
                    *slot = if *slot > 0.0 { *slot * 0.5 + v * 0.5 } else { v };
                    self.s.save();
                }
                Event::DataMoveProgress(p) => self.moving = Some(p),
                Event::TermInfo(term, r) => {
                    let key = term.to_lowercase();
                    self.term_busy.remove(&key);
                    match r {
                        Ok(info) => {
                            if let Some(series) = &mut self.series {
                                if let Some(t) = series.memory.glossary.iter_mut().find(|t| t.term.to_lowercase() == key) {
                                    if t.kind.is_empty() {
                                        t.kind = info.kind.clone();
                                    }
                                    t.info = Some(info);
                                    self.term_open.insert(key);
                                }
                                series.save_memory();
                            }
                        }
                        Err(e) => self.set_status(format!("Online check of \"{term}\" failed: {e}"), ERR),
                    }
                }
                Event::TermExamples(term, r) => {
                    let key = term.to_lowercase();
                    self.term_busy.remove(&format!("more:{key}"));
                    match r {
                        Ok(ex) => {
                            if let Some(series) = &mut self.series {
                                if let Some(i) = series.memory.glossary.iter_mut().find(|t| t.term.to_lowercase() == key).and_then(|t| t.info.as_mut()) {
                                    for e in ex {
                                        if !i.examples.iter().any(|x| x.es == e.es) {
                                            i.examples.push(e);
                                        }
                                    }
                                }
                                series.save_memory();
                            }
                        }
                        Err(e) => self.set_status(format!("More examples for \"{term}\" failed: {e}"), ERR),
                    }
                }
                Event::Kinds(r) => {
                    self.kinds_busy = false;
                    match r {
                        Ok(map) => {
                            if let Some(series) = &mut self.series {
                                let mut n = 0;
                                for t in series.memory.glossary.iter_mut() {
                                    if let Some(k) = map.get(&t.term.to_lowercase()) {
                                        if t.kind.is_empty() && crate::lookup::KINDS.contains(&k.as_str()) {
                                            t.kind = k.clone();
                                            n += 1;
                                        }
                                    }
                                }
                                series.save_memory();
                                self.set_status(format!("Sorted {n} expressions into types"), OK);
                            }
                        }
                        Err(e) => self.set_status(format!("Sorting failed: {e}"), ERR),
                    }
                }
                Event::DataMoved(r) => {
                    self.moving = None;
                    match r {
                        Ok(p) => self.moved_to = Some(p),
                        Err(e) => self.set_status(format!("Moving the data folder failed: {e}"), ERR),
                    }
                }
            }
        }
    }

    // ───────────────────────────── UI ─────────────────────────────

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("Subtítulo").size(20.0).strong().color(ACCENT));
            ui.label(RichText::new("").size(16.0));
            ui.add_space(16.0);

            let cur = self.series.as_ref().map(|s| s.memory.title.clone()).unwrap_or_else(|| "Choose a series…".into());
            let mut pick: Option<String> = None;
            egui::ComboBox::from_id_salt("series").selected_text(cur).width(200.0).show_ui(ui, |ui| {
                for id in &self.series_ids {
                    let title = Series::open(id).map(|s| s.memory.title).unwrap_or_else(|| id.clone());
                    if ui.selectable_label(self.series.as_ref().map(|s| &s.id) == Some(id), title).clicked() {
                        pick = Some(id.clone());
                    }
                }
            });
            if let Some(id) = pick {
                self.open_series(&id);
            }
            let r = ui.add(egui::TextEdit::singleline(&mut self.new_series).hint_text("New series name").desired_width(150.0));
            clip_menu(&r, &mut self.new_series);
            if ui.small_button("Paste").clicked() {
                if let Some(t) = clip_get() { self.new_series = t.lines().next().unwrap_or("").trim().to_string(); }
            }
            if ui.add_enabled(!self.new_series.trim().is_empty(), egui::Button::new("+ Create")).clicked() {
                let s = Series::create(self.new_series.trim());
                let id = s.id.clone();
                self.new_series.clear();
                self.series_ids = list_series();
                self.open_series(&id);
            }

            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                for (t, label) in [
                    (Tab::Settings, "Settings"),
                    (Tab::Stats, "Vocabulary"),
                    (Tab::Memory, "Story memory"),
                    (Tab::Speakers, "Speakers"),
                    (Tab::Episode, "Episode"),
                ] {
                    if ui.selectable_label(self.tab == t, RichText::new(label).size(14.0)).clicked() {
                        self.tab = t;
                    }
                }
            });
        });
    }

    fn status_bar(&mut self, ui: &mut egui::Ui) {
        let ai = crate::llm::status();
        if self.busy {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
        }
        let route = if self.s.proxy_enabled { format!("proxy {}:{}", self.s.proxy_host, self.s.proxy_port) } else { "direct".to_string() };
        egui::Sides::new().shrink_left().show(
            ui,
            |ui| {
            if self.busy {
                // inside a translation request, count the lines already streamed in
                let mut p = self.progress;
                if let Some((f, t, tot)) = ai.chunk {
                    if tot > 0 {
                        p = p.max((f + ai.recv_lines.min(t - f)) as f32 / tot as f32);
                    }
                }
                ui.add(egui::Spinner::new());
                ui.add(egui::ProgressBar::new(p).desired_width(200.0).fill(Color32::from_rgb(14, 116, 144)).text(RichText::new(format!("{:.0}%", p * 100.0)).color(Color32::WHITE).strong()));
                if let Some(t0) = self.job_start {
                    let el = t0.elapsed().as_secs_f32();
                    let p0 = self.job_p0.unwrap_or(0.0).min(p);
                    let mut txt = format!("{} elapsed", fmt_dur(el));
                    if p - p0 > 0.01 && el > 5.0 {
                        let left = el * (1.0 - p) / (p - p0);
                        txt.push_str(&format!("  ·  ~{} left", fmt_dur(left)));
                    } else {
                        txt.push_str("  ·  estimating…");
                    }
                    ui.label(RichText::new(txt).monospace().color(Color32::from_rgb(210, 215, 225)));
                }
                let paused = self.pause.load(Ordering::Relaxed);
                if ui.button(if paused { "Resume" } else { "Pause" }).on_hover_text("Pause frees the CPU completely; nothing is lost").clicked() {
                    self.pause.store(!paused, Ordering::Relaxed);
                    if !paused {
                        self.set_status("Paused — the CPU is free. Press Resume to continue.", WARN);
                    }
                }
                if ui.button("Stop").on_hover_text("Stops and keeps everything done so far; continue later").clicked() {
                    self.pause.store(false, Ordering::Relaxed);
                    self.cancel.store(true, Ordering::Relaxed);
                    self.set_status("Stopping and saving progress…", WARN);
                }
            }
            for (l, p) in &self.downloads {
                ui.label(RichText::new(format!("{l}")).color(MUTED));
                ui.add(egui::ProgressBar::new(*p).desired_width(120.0).show_percentage());
            }
            if !self.queue.is_empty() {
                ui.label(RichText::new(format!("{} queued", self.queue.len())).color(MUTED));
            }
            ui.add(egui::Label::new(RichText::new(&self.status).color(self.status_color)).truncate());
            },
            |ui| {
                if ai.requests > 0 {
                    ai_panel(ui, &ai, &route);
                }
            },
        );
    }
}

/// Bottom-right of the status bar: live state of the AI connection.
fn ai_panel(ui: &mut egui::Ui, ai: &crate::llm::AiStatus, route: &str) {
    {
        use crate::llm::AiState;
        let secs = ai.since.map(|t| t.elapsed().as_secs()).unwrap_or(0);
        let (state, color) = match ai.state {
            AiState::Idle => ("idle".to_string(), MUTED),
            AiState::Waiting => (format!("waiting for server {secs}s"), if secs > 60 { ERR } else if secs > 15 { WARN } else { ACCENT }),
            AiState::Thinking => (format!("model thinking {secs}s"), if secs > 90 { WARN } else { ACCENT }),
            AiState::Receiving => {
                let n = ai.chunk.map(|(f, t, _)| t - f).unwrap_or(0);
                (if n > 0 { format!("receiving {}/{} lines", ai.recv_lines.min(n), n) } else { format!("receiving {} chars", ai.recv_chars) }, OK)
            }
            AiState::Done => (format!("ready, last reply {:.1}s", ai.last_total_ms.unwrap_or(0) as f32 / 1000.0), OK),
            AiState::RateLimited => ("rate-limited, waiting".to_string(), WARN),
            AiState::Error => ("error".to_string(), ERR),
        };
        let fmt_k = |n: u64| if n >= 10_000 { format!("{:.0}k", n as f32 / 1000.0) } else if n >= 1000 { format!("{:.1}k", n as f32 / 1000.0) } else { n.to_string() };
        let details = format!(
            "{} / {}\nRoute: {}\nState: {state}\nLast request: first text after {}, total {}\nPing (real request to the API through the same route): {}\nTokens this session: {} in ({} cached), {} out, {} thinking\nSpeed: {:.0} tokens/s\nRequests: {}, errors: {}{}",
            ai.provider,
            ai.model,
            route,
            ai.last_first_ms.map(|m| format!("{:.1}s", m as f32 / 1000.0)).unwrap_or("-".into()),
            ai.last_total_ms.map(|m| format!("{:.1}s", m as f32 / 1000.0)).unwrap_or("-".into()),
            if ai.ping_ok { ai.ping_ms.map(|m| format!("{m} ms")).unwrap_or("-".into()) } else if ai.ping_err.is_empty() { "-".into() } else { format!("failed: {}", ai.ping_err) },
            fmt_k(ai.tokens_in),
            fmt_k(ai.tokens_cached),
            fmt_k(ai.tokens_out),
            fmt_k(ai.tokens_think),
            ai.tps,
            ai.requests,
            ai.errors,
            if ai.last_error.is_empty() { String::new() } else { format!("\nLast error: {}", ai.last_error) }
        );
        // The right side of the status bar lays out right to left: tokens, ping, state, model, dot.
        ui.label(RichText::new(format!("{} in · {} out", fmt_k(ai.tokens_in), fmt_k(ai.tokens_out + ai.tokens_think))).color(MUTED)).on_hover_text(&details);
        let (ptxt, pc) = if ai.ping_ok {
            let m = ai.ping_ms.unwrap_or(0);
            (format!("ping {m} ms"), if m < 600 { OK } else if m < 1500 { WARN } else { ERR })
        } else if !ai.ping_err.is_empty() {
            ("ping failed".to_string(), ERR)
        } else {
            ("ping -".to_string(), MUTED)
        };
        ui.label(RichText::new(ptxt).color(pc)).on_hover_text(&details);
        ui.label(RichText::new(&state).color(color)).on_hover_text(&details);
        ui.label(RichText::new(&ai.model).strong().color(Color32::from_rgb(225, 230, 240))).on_hover_text(&details);
        let (r, resp) = ui.allocate_exact_size(egui::vec2(10.0, 10.0), Sense::hover());
        ui.painter().circle_filled(r.center(), 4.5, color);
        resp.on_hover_text(&details);
    }
}

impl App {

    fn episode_list(&mut self, ui: &mut egui::Ui) {
        ui.add_space(6.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new("EPISODES").small().strong().color(MUTED));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui.add_enabled(self.series.is_some(), egui::Button::new("+ Add")).on_hover_text("Video, audio or .srt — or drag files onto the window").clicked() {
                    if let Some(files) = rfd::FileDialog::new()
                        .add_filter("Media / subtitles", &["mkv", "mp4", "avi", "mov", "webm", "ts", "m4v", "mp3", "m4a", "aac", "wav", "flac", "ogg", "opus", "srt"])
                        .pick_files()
                    {
                        self.add_files(files);
                    }
                }
            });
        });
        ui.separator();
        if self.series.is_none() {
            ui.label(RichText::new("Create a series above to start.").color(MUTED));
            return;
        }
        if self.episodes.is_empty() {
            ui.add_space(20.0);
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("").size(32.0).color(MUTED));
                ui.label(RichText::new("Drop episodes here").color(MUTED));
            });
        }
        let mut delete: Option<usize> = None;
        egui::ScrollArea::vertical().show(ui, |ui| {
            for (i, e) in self.episodes.iter().enumerate() {
                let sel = self.sel_ep == Some(i);
                let n = e.cues.len();
                let pct = if n > 0 { e.translated_upto * 100 / n } else { 0 };
                let frame = egui::Frame::new()
                    .inner_margin(8.0)
                    .corner_radius(8.0)
                    .fill(if sel { ACCENT.gamma_multiply(0.18) } else { Color32::TRANSPARENT });
                let resp = frame
                    .show(ui, |ui| {
                        ui.set_width(ui.available_width());
                        ui.label(RichText::new(&e.name).strong());
                        ui.horizontal(|ui| {
                            if n == 0 {
                                ui.label(RichText::new("not transcribed").small().color(MUTED));
                            } else {
                                ui.label(RichText::new(format!("{n} lines")).color(MUTED));
                                let c = if pct == 100 { OK } else if pct > 0 { TEAL } else { MUTED };
                                ui.label(RichText::new(format!("{pct}% translated")).size(14.0).strong().color(c));
                                if e.in_memory {
                                    ui.label(RichText::new("").small()).on_hover_text("In story memory");
                                }
                            }
                        });
                        if n > 0 && pct > 0 {
                            ui.add(egui::ProgressBar::new(pct as f32 / 100.0).desired_height(5.0).fill(if pct == 100 { OK } else { TEAL }));
                        }
                    })
                    .response
                    .interact(Sense::click());
                if resp.clicked() {
                    self.sel_ep = Some(i);
                    self.sel_cue = None;
                    self.last_check = None;
                }
                resp.context_menu(|ui| {
                    if ui.button("Remove from series").clicked() {
                        delete = Some(i);
                        ui.close();
                    }
                });
            }
        });
        if let Some(i) = delete {
            if !self.busy {
                if let Some(s) = &self.series {
                    s.delete_episode(&self.episodes[i]);
                }
                self.episodes.remove(i);
                self.queue.clear();
                self.sel_ep = None;
            }
        }
    }

    fn episode_tab(&mut self, ui: &mut egui::Ui) {
        let Some(i) = self.sel_ep.filter(|&i| i < self.episodes.len()) else {
            ui.centered_and_justified(|ui| {
                ui.label(RichText::new("Add an episode (video, audio or SRT) to begin.").size(16.0).color(MUTED));
            });
            return;
        };
        let busy = self.busy;
        let has_cues = !self.episodes[i].cues.is_empty();
        let done = self.episodes[i].translated_upto >= self.episodes[i].cues.len() && has_cues;

        ui.horizontal(|ui| {
            ui.heading(&self.episodes[i].name);
            ui.add_space(12.0);
            let resumable = self.episodes[i].resumable();
            let t_label = if resumable { "Continue transcription" } else if has_cues { "Re-transcribe" } else { "Transcribe" };
            if ui.add_enabled(!busy, egui::Button::new(t_label)).clicked() {
                self.start_process(i);
            }
            let tr_label = if self.episodes[i].translated_upto > 0 && !done { "Continue translation" } else { "Translate" };
            if ui.add_enabled(!busy && has_cues, egui::Button::new(tr_label)).clicked() {
                if done {
                    self.episodes[i].translated_upto = 0;
                }
                self.start_translate(i);
            }
            let diar_ready = std::path::Path::new(&self.s.seg_model).exists() && std::path::Path::new(&self.s.emb_model).exists();
            let sp = ui
                .add_enabled(!busy && has_cues && diar_ready, egui::Button::new("Detect speakers"))
                .on_hover_text("Find who speaks each line again, without transcribing again. Speaker names you set before may need setting again.")
                .on_disabled_hover_text(if diar_ready { "Transcribe first" } else { "Download Pyannote segmentation and 3D-Speaker in Settings first" });
            if sp.clicked() {
                self.start_speakers(i);
            }
            if ui.add_enabled(!busy && has_cues, egui::Button::new("Update memory")).on_hover_text("Summarise this episode and learn characters & slang").clicked() {
                self.start_memory(i);
            }
            ui.menu_button("Export", |ui| {
                let ep = &self.episodes[i];
                let base = PathBuf::from(&ep.source).with_extension("");
                let save = |suffix: &str, content: String| {
                    let fname = format!("{}{suffix}", base.file_name().map(|s| s.to_string_lossy().to_string()).unwrap_or_default());
                    let mut dlg = rfd::FileDialog::new().set_file_name(&fname);
                    if let Some(dir) = base.parent() {
                        dlg = dlg.set_directory(dir);
                    }
                    if let Some(p) = dlg.save_file() {
                        let _ = std::fs::write(p, format!("\u{feff}{content}"));
                    }
                };
                if ui.button("Spanish .srt").clicked() {
                    save(".es.srt", write_srt(&ep.cues, SrtKind::Spanish, false));
                    ui.close();
                }
                if ui.button("Spanish .srt with speaker names").clicked() {
                    save(".es.speakers.srt", write_srt(&ep.cues, SrtKind::Spanish, true));
                    ui.close();
                }
                if ui.button("Translation .srt").clicked() {
                    save(".fa.srt", write_srt(&ep.cues, SrtKind::Translation, false));
                    ui.close();
                }
                if ui.button("Bilingual .srt (Spanish + translation)").clicked() {
                    save(".es-fa.srt", write_srt(&ep.cues, SrtKind::Bilingual, false));
                    ui.close();
                }
                if ui.button("Slang & idiom notes (.md)").clicked() {
                    let mut md = format!("# {}\n\n", ep.name);
                    for c in ep.cues.iter().filter(|c| !c.note.is_empty()) {
                        md.push_str(&format!("**{}** [{}] {}\n\n> {}\n\n{}\n\n---\n\n", fmt_short(c.start_ms), c.speaker, c.text, c.translation, c.note));
                    }
                    save(".notes.md", md);
                    ui.close();
                }
            });
            if !self.episodes[i].audio.is_empty() {
                let size = std::fs::metadata(&self.episodes[i].audio).map(|m| m.len()).unwrap_or(0);
                ui.label(RichText::new(format!("{:.1} MB opus", size as f32 / 1e6)).small().color(MUTED));
            }
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add(egui::TextEdit::singleline(&mut self.filter).hint_text("Search lines").desired_width(180.0));
            });
        });
        ui.add_space(4.0);
        if !busy && (!self.episodes[i].transcribed_fully() || !has_cues) {
            self.readiness_box(ui, i);
            ui.add_space(4.0);
        }

        if !has_cues {
            ui.add_space(40.0);
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("Press Transcribe. The audio is compressed to a small Opus file and recognised offline.").color(MUTED));
            });
            return;
        }

        // Detail editor for the selected line.
        let mut changed = false;
        if let Some(ci) = self.sel_cue.filter(|&c| c < self.episodes[i].cues.len()) {
            egui::Panel::bottom("cue_detail").resizable(true).default_size(210.0).show(ui, |ui| {
                ui.add_space(6.0);
                let c = &mut self.episodes[i].cues[ci];
                ui.horizontal(|ui| {
                    ui.label(RichText::new(format!("#{}  {} -> {}", ci + 1, fmt_short(c.start_ms), fmt_short(c.end_ms))).strong());
                    ui.label("Speaker:");
                    changed |= ui.add(egui::TextEdit::singleline(&mut c.speaker).desired_width(120.0)).changed();
                    if !c.speaker_guess.is_empty() && c.speaker_guess != c.speaker {
                        ui.label(RichText::new(format!("AI thinks: {}", c.speaker_guess)).color(MUTED));
                    }
                });
                egui::Grid::new("cue_edit").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
                    ui.label(RichText::new("Español").color(MUTED));
                    changed |= ui.add(egui::TextEdit::multiline(&mut c.text).desired_rows(2).desired_width(f32::INFINITY)).changed();
                    ui.end_row();
                    ui.label(RichText::new("Translation").color(MUTED));
                    ui.vertical(|ui| {
                        ui.with_layout(Layout::top_down(Align::Max), |ui| {
                            fa_text(ui, &c.translation, 16.0, Color32::from_rgb(235, 238, 245));
                        });
                        ui.collapsing("Edit translation", |ui| {
                            changed |= ui.add(egui::TextEdit::multiline(&mut c.translation).desired_rows(2).desired_width(f32::INFINITY)).changed();
                        });
                    });
                    ui.end_row();
                    if !c.note.is_empty() {
                        ui.label(RichText::new("Note").color(WARN));
                        ui.with_layout(Layout::top_down(Align::Max), |ui| {
                            fa_text(ui, &c.note, 14.0, Color32::from_rgb(230, 220, 180));
                        });
                        ui.end_row();
                    }
                });
            });
        }
        if changed {
            self.save_current_episode();
            self.stats = None;
        }

        // Lines table
        let filter = self.filter.to_lowercase();
        let rows: Vec<usize> = self.episodes[i]
            .cues
            .iter()
            .enumerate()
            .filter(|(_, c)| filter.is_empty() || c.text.to_lowercase().contains(&filter) || c.translation.contains(&self.filter) || c.speaker.to_lowercase().contains(&filter))
            .map(|(k, _)| k)
            .collect();
        let ep = &self.episodes[i];
        let mut clicked: Option<usize> = None;
        TableBuilder::new(ui)
            .striped(true)
            .sense(Sense::click())
            .resizable(true)
            .cell_layout(Layout::left_to_right(Align::Center))
            .column(Column::exact(62.0))
            .column(Column::initial(90.0).at_least(50.0))
            .column(Column::initial(430.0).at_least(150.0).clip(true))
            .column(Column::remainder().at_least(150.0).clip(true))
            .header(24.0, |mut h| {
                h.col(|ui| { ui.label(RichText::new("TIME").small().strong().color(MUTED)); });
                h.col(|ui| { ui.label(RichText::new("SPEAKER").small().strong().color(MUTED)); });
                h.col(|ui| { ui.label(RichText::new("ESPAÑOL").small().strong().color(MUTED)); });
                h.col(|ui| { ui.label(RichText::new("TRANSLATION").small().strong().color(MUTED)); });
            })
            .body(|body| {
                body.rows(34.0, rows.len(), |mut row| {
                    let k = rows[row.index()];
                    let c = &ep.cues[k];
                    row.set_selected(self.sel_cue == Some(k));
                    row.col(|ui| { ui.label(RichText::new(fmt_short(c.start_ms)).monospace().color(MUTED)); });
                    row.col(|ui| { ui.label(RichText::new(&c.speaker).color(speaker_color(&c.speaker))); });
                    row.col(|ui| {
                        ui.add(egui::Label::new(&c.text).truncate());
                    });
                    row.col(|ui| {
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if !c.note.is_empty() {
                                ui.label(RichText::new("").color(WARN));
                            }
                            ui.add(egui::Label::new(rtl::visual(&c.translation)).truncate());
                        });
                    });
                    if row.response().clicked() {
                        clicked = Some(k);
                    }
                });
            });
        if let Some(k) = clicked {
            self.sel_cue = Some(k);
        }
    }

    fn speakers_tab(&mut self, ui: &mut egui::Ui) {
        let Some(i) = self.sel_ep.filter(|&i| i < self.episodes.len()) else {
            ui.label("Pick an episode.");
            return;
        };
        ui.heading(format!("Speakers in {}", self.episodes[i].name));
        ui.label(RichText::new("Voices are detected per episode (S1, S2…). Give each one the character's name once; names carry into the vocabulary stats for the whole series.").color(MUTED));
        ui.add_space(8.0);

        let mut labels: Vec<(String, usize)> = Vec::new();
        for c in &self.episodes[i].cues {
            match labels.iter_mut().find(|(l, _)| *l == c.speaker) {
                Some(x) => x.1 += 1,
                None => labels.push((c.speaker.clone(), 1)),
            }
        }
        labels.sort_by(|a, b| b.1.cmp(&a.1));
        let guesses = crate::translate::speaker_suggestions(&self.episodes[i]);
        let names: Vec<String> = self.series.as_ref().map(|s| s.memory.characters.iter().map(|c| c.name.clone()).collect()).unwrap_or_default();

        let mut apply: Vec<(String, String)> = Vec::new();
        egui::ScrollArea::vertical().show(ui, |ui| {
            egui::Grid::new("spk").num_columns(5).striped(true).spacing([14.0, 8.0]).show(ui, |ui| {
                ui.label(RichText::new("LABEL").small().strong().color(MUTED));
                ui.label(RichText::new("LINES").small().strong().color(MUTED));
                ui.label(RichText::new("SAMPLE").small().strong().color(MUTED));
                ui.label(RichText::new("RENAME TO").small().strong().color(MUTED));
                ui.label("");
                ui.end_row();
                for (label, n) in &labels {
                    let shown = if label.is_empty() { "(none)" } else { label.as_str() };
                    ui.label(RichText::new(shown).strong().color(speaker_color(label)));
                    ui.label(n.to_string());
                    let sample: Vec<String> = self.episodes[i].cues.iter().filter(|c| &c.speaker == label).take(2).map(|c| c.text.clone()).collect();
                    ui.add(egui::Label::new(RichText::new(sample.join(" / ")).italics().color(MUTED)).truncate());
                    let buf = self.rename.entry(label.clone()).or_default();
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(buf).desired_width(130.0).hint_text("Character"));
                        egui::ComboBox::from_id_salt(("pick", label)).selected_text("").width(30.0).show_ui(ui, |ui| {
                            for nm in &names {
                                if ui.selectable_label(false, nm).clicked() {
                                    *buf = nm.clone();
                                }
                            }
                        });
                        if let Some((_, g, votes)) = guesses.iter().find(|(s, _, _)| s == label) {
                            if ui.small_button(format!("AI: {g} ({votes})")).on_hover_text("Use the AI's guess").clicked() {
                                *buf = g.clone();
                            }
                        }
                    });
                    if ui.add_enabled(!buf.trim().is_empty(), egui::Button::new("Apply")).clicked() {
                        apply.push((label.clone(), buf.trim().to_string()));
                    }
                    ui.end_row();
                }
            });
        });
        if !apply.is_empty() {
            for (from, to) in apply {
                for c in self.episodes[i].cues.iter_mut().filter(|c| c.speaker == from) {
                    c.speaker = to.clone();
                }
                self.rename.remove(&from);
                if let Some(s) = &mut self.series {
                    if !s.memory.characters.iter().any(|c| c.name.eq_ignore_ascii_case(&to)) {
                        s.memory.characters.push(Character { name: to.clone(), ..Default::default() });
                        s.save_memory();
                    }
                }
            }
            self.save_current_episode();
            self.stats = None;
        }
    }

    fn memory_tab(&mut self, ui: &mut egui::Ui) {
        let Some(series) = &mut self.series else {
            ui.label("Pick a series.");
            return;
        };
        let m: &mut Memory = &mut series.memory;
        let mut changed = false;
        let mut gl_actions: Vec<GlAction> = Vec::new();
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.heading("Story memory");
            ui.label(RichText::new("Sent with every translation request. It grows automatically after each episode, and you can edit anything.").color(MUTED));
            ui.add_space(8.0);
            ui.label(RichText::new("Your notes (genre, setting, era, anything that helps)").strong());
            changed |= ui.add(egui::TextEdit::multiline(&mut m.user_notes).desired_rows(2).desired_width(f32::INFINITY)).changed();
            ui.add_space(6.0);
            ui.label(RichText::new("Story so far").strong());
            changed |= ui.add(egui::TextEdit::multiline(&mut m.synopsis).desired_rows(4).desired_width(f32::INFINITY)).changed();

            // Undo bar for the last deleted card
            if let Some(u) = &self.mem_undo {
                let what = match u {
                    MemUndo::Char(_, c) => format!("Deleted character \"{}\"", c.name),
                    MemUndo::Term(_, t) => format!("Deleted expression \"{}\"", t.term),
                };
                let mut undo = false;
                let mut close = false;
                egui::Frame::new().fill(Color32::from_rgb(49, 38, 74)).corner_radius(12.0).inner_margin(egui::Margin::symmetric(12, 6)).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(what).color(Color32::from_rgb(233, 225, 255)));
                        undo = ui.button(RichText::new("Undo").strong().color(VIOLET)).clicked();
                        close = ui.button("Dismiss").clicked();
                    });
                });
                if undo {
                    match self.mem_undo.take() {
                        Some(MemUndo::Char(k, c)) => m.characters.insert(k.min(m.characters.len()), c),
                        Some(MemUndo::Term(k, t)) => m.glossary.insert(k.min(m.glossary.len()), t),
                        None => {}
                    }
                    changed = true;
                } else if close {
                    self.mem_undo = None;
                }
                ui.add_space(6.0);
            }

            ui.add_space(14.0);
            let mut add = false;
            section_header(ui, "Characters", m.characters.len(), VIOLET, &mut add, "Add character");
            if add {
                m.characters.insert(0, Character::default());
                changed = true;
            }
            let mut del = None;
            card_grid(ui, m.characters.len(), 300.0, |ui, k| {
                let c = &mut m.characters[k];
                let col = PALETTE[name_hash(&c.name) % PALETTE.len()];
                mem_card(ui, col, |ui| {
                    ui.horizontal(|ui| {
                        avatar(ui, &c.name, col);
                        ui.vertical(|ui| {
                            changed |= ui.add(egui::TextEdit::singleline(&mut c.name).frame(egui::Frame::NONE).hint_text("Name").font(egui::FontId::proportional(17.0)).text_color(Color32::WHITE).desired_width(f32::INFINITY)).changed();
                        });
                    });
                    ui.add_space(4.0);
                    changed |= ui.add(egui::TextEdit::multiline(&mut c.description).frame(egui::Frame::NONE).hint_text("Who they are").desired_rows(1).desired_width(f32::INFINITY).text_color(Color32::from_rgb(214, 220, 232))).changed();
                    ui.add_space(6.0);
                    egui::Frame::new().fill(col.gamma_multiply(0.14)).corner_radius(10.0).inner_margin(egui::Margin::symmetric(10, 5)).show(ui, |ui| {
                        ui.label(RichText::new("HOW THEY TALK").size(10.0).strong().color(col));
                        changed |= ui.add(egui::TextEdit::multiline(&mut c.speech_style).frame(egui::Frame::NONE).hint_text("Slang, tone, catchphrases").desired_rows(1).desired_width(f32::INFINITY).text_color(Color32::from_rgb(225, 228, 238))).changed();
                    });
                    if delete_link(ui) {
                        del = Some(k);
                    }
                });
            });
            if let Some(k) = del {
                let c = m.characters.remove(k);
                self.mem_undo = Some(MemUndo::Char(k, c));
                changed = true;
            }

            ui.add_space(18.0);
            let mut add = false;
            section_header(ui, "Chilean expressions", m.glossary.len(), PINK, &mut add, "Add expression");
            if add {
                m.glossary.insert(0, Term::default());
                self.gloss_filter.clear();
                self.kind_filter.clear();
                changed = true;
            }
            // filter row: search + type chips
            ui.horizontal_wrapped(|ui| {
                ui.add(egui::TextEdit::singleline(&mut self.gloss_filter).hint_text("Search expressions or meanings").desired_width(260.0));
                ui.add_space(6.0);
                let all = self.kind_filter.is_empty();
                if chip(ui, &format!("All {}", m.glossary.len()), Color32::from_rgb(200, 205, 215), all).clicked() {
                    self.kind_filter.clear();
                }
                for k in crate::lookup::KINDS {
                    let n = m.glossary.iter().filter(|t| t.kind == k).count();
                    if n > 0 && chip(ui, &format!("{} {n}", kind_label(k)), kind_color(k), self.kind_filter == k).clicked() {
                        self.kind_filter = if self.kind_filter == k { String::new() } else { k.to_string() };
                    }
                }
                let unsorted = m.glossary.iter().filter(|t| t.kind.is_empty() && !t.term.is_empty()).count();
                if unsorted > 0 {
                    ui.add_space(6.0);
                    let label = if self.kinds_busy { "Sorting…".to_string() } else { format!("Sort {unsorted} into types") };
                    if ui.add_enabled(!self.kinds_busy, egui::Button::new(label).corner_radius(12.0)).on_hover_text("Asks the AI to tag each card as slang, idiom, proverb, filler, pronunciation, interjection or word").clicked() {
                        gl_actions.push(GlAction::Classify(m.glossary.iter().filter(|t| t.kind.is_empty() && !t.term.is_empty()).map(|t| (t.term.clone(), t.meaning.clone())).collect()));
                    }
                }
            });
            ui.add_space(8.0);
            let f = self.gloss_filter.to_lowercase();
            let shown: Vec<usize> = (0..m.glossary.len())
                .filter(|&k| {
                    let t = &m.glossary[k];
                    t.term.is_empty() || ((f.is_empty() || t.term.to_lowercase().contains(&f) || t.meaning.to_lowercase().contains(&f)) && (self.kind_filter.is_empty() || t.kind == self.kind_filter))
                })
                .collect();
            let mut del = None;
            let busy_set = &self.term_busy;
            let open_set = &mut self.term_open;
            card_grid(ui, shown.len(), 300.0, |ui, j| {
                let k = shown[j];
                let t = &mut m.glossary[k];
                let col = kind_color(&t.kind);
                mem_card(ui, col, |ui| {
                    ui.horizontal(|ui| {
                        changed |= ui.add(egui::TextEdit::singleline(&mut t.term).frame(egui::Frame::NONE).hint_text("expression").font(egui::FontId::proportional(19.0)).text_color(col).desired_width(ui.available_width() - 96.0)).changed();
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            egui::ComboBox::from_id_salt(("kind", k))
                                .selected_text(RichText::new(if t.kind.is_empty() { "type" } else { kind_label(&t.kind) }).size(11.0).color(col))
                                .width(86.0)
                                .show_ui(ui, |ui| {
                                    for kk in crate::lookup::KINDS {
                                        changed |= ui.selectable_value(&mut t.kind, kk.to_string(), RichText::new(kind_label(kk)).color(kind_color(kk))).changed();
                                    }
                                });
                        });
                    });
                    if let Some(i) = &t.info {
                        ui.horizontal_wrapped(|ui| {
                            ui.spacing_mut().item_spacing = egui::vec2(4.0, 4.0);
                            if !i.level.is_empty() {
                                tag(ui, &format!("Level {}", i.level), Color32::from_rgb(129, 140, 248)).on_hover_text("Estimated level (AI, using frequency and dictionary data)");
                            }
                            let (sp, sc) = match i.spain.as_str() {
                                "common" => ("Spain: common", Color32::from_rgb(52, 211, 153)),
                                "understood" => ("Spain: understood", Color32::from_rgb(251, 191, 36)),
                                "rare" => ("Spain: rare", Color32::from_rgb(251, 146, 60)),
                                "not_used" => ("Spain: not used", Color32::from_rgb(251, 113, 133)),
                                _ => ("", MUTED),
                            };
                            if !sp.is_empty() {
                                tag(ui, sp, sc);
                            }
                            if !i.register.is_empty() {
                                tag(ui, &i.register, Color32::from_rgb(148, 163, 184));
                            }
                            if i.freq_rank > 0 {
                                tag(ui, crate::lookup::freq_band(i.freq_rank), Color32::from_rgb(56, 189, 248)).on_hover_text(format!("Rank {} in Spanish film and TV subtitles (OpenSubtitles)", i.freq_rank));
                            }
                        });
                        ui.add_space(4.0);
                    }
                    // Persian shows as a label (egui lays out RTL correctly there); click to edit.
                    let eid = egui::Id::unique(("gloss-edit", k));
                    let editing = ui.ctx().data(|d| d.get_temp::<bool>(eid).unwrap_or(false)) || t.meaning.is_empty();
                    ui.with_layout(Layout::top_down(Align::Max), |ui| {
                        if editing {
                            let r = ui.add(egui::TextEdit::multiline(&mut t.meaning).hint_text("meaning").desired_rows(2).desired_width(f32::INFINITY));
                            changed |= r.changed();
                            if r.lost_focus() {
                                ui.ctx().data_mut(|d| d.insert_temp(eid, false));
                            }
                        } else {
                            let r = fa_text(ui, &t.meaning, 15.0, Color32::from_rgb(232, 235, 242));
                            let r = ui.interact(r.rect, eid.with("click"), Sense::click()).on_hover_text("Click to edit");
                            if r.clicked() {
                                ui.ctx().data_mut(|d| d.insert_temp(eid, true));
                            }
                        }
                    });
                    if !t.example.is_empty() {
                        ui.add(egui::Label::new(RichText::new(&t.example).italics().size(13.0).color(MUTED)).wrap());
                    }
                    if let Some(i) = &t.info {
                        ui.add_space(4.0);
                        if !i.standard.is_empty() {
                            ui.label(RichText::new(format!("Standard form: {}", i.standard)).size(12.5).color(Color32::from_rgb(186, 230, 253)));
                        }
                        if !i.spain_equiv.is_empty() {
                            ui.add(egui::Label::new(RichText::new(format!("In Spain: {}", i.spain_equiv)).size(12.5).color(Color32::from_rgb(253, 224, 71))).wrap());
                        }
                        if !i.countries.is_empty() {
                            ui.add(egui::Label::new(RichText::new(format!("Also used in: {}", i.countries.join(", "))).size(12.5).color(Color32::from_rgb(203, 213, 225))).wrap());
                        }
                        if !i.wiktionary_regions.is_empty() {
                            ui.add(egui::Label::new(RichText::new(format!("Wiktionary labels: {}", i.wiktionary_regions.join(", "))).size(11.5).color(MUTED)).wrap())
                                .on_hover_text(i.wiktionary.join("\n"));
                        }
                        if i.seen > 0 {
                            ui.label(RichText::new(format!("Heard {} times in this series", i.seen)).size(11.5).color(MUTED));
                        }
                        ui.with_layout(Layout::top_down(Align::Max), |ui| {
                            for line in [&i.spain_note, &i.dele_tip] {
                                if !line.is_empty() {
                                    fa_text(ui, line, 13.0, Color32::from_rgb(214, 220, 232));
                                }
                            }
                        });
                        let key = t.term.to_lowercase();
                        let open = open_set.contains(&key) || i.examples.is_empty();
                        let lbl = if open { format!("Hide examples ({})", i.examples.len()) } else { format!("Examples ({})", i.examples.len()) };
                        if !i.examples.is_empty() && ui.add(egui::Button::new(RichText::new(lbl).size(12.5).color(col)).frame(false)).clicked() {
                            if open { open_set.remove(&key); } else { open_set.insert(key.clone()); }
                        }
                        if open {
                            for e in &i.examples {
                                egui::Frame::new().fill(col.gamma_multiply(0.08)).corner_radius(8.0).inner_margin(egui::Margin::symmetric(8, 4)).show(ui, |ui| {
                                    ui.set_width(ui.available_width());
                                    ui.add(egui::Label::new(RichText::new(&e.es).size(13.5).color(Color32::WHITE)).wrap());
                                    if !e.fa.is_empty() {
                                        ui.with_layout(Layout::top_down(Align::Max), |ui| {
                                            fa_text(ui, &e.fa, 13.0, Color32::from_rgb(203, 213, 225));
                                        });
                                    }
                                    ui.label(RichText::new(&e.source).size(10.5).color(MUTED));
                                });
                                ui.add_space(3.0);
                            }
                            let busy = busy_set.contains(&format!("more:{key}"));
                            if ui.add_enabled(!busy, egui::Button::new(if busy { "Finding examples…" } else if i.examples.is_empty() { "Find examples" } else { "More examples" }).corner_radius(10.0)).clicked() {
                                gl_actions.push(GlAction::More(t.term.clone(), i.examples.len()));
                            }
                        }
                    }
                    ui.add_space(4.0);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 8.0;
                        let key = t.term.to_lowercase();
                        let busy = busy_set.contains(&key);
                        if busy {
                            ui.spinner();
                            ui.label(RichText::new("Checking…").size(12.0).color(MUTED));
                        } else if !t.term.trim().is_empty() {
                            let l = if t.info.is_some() { "Check again" } else { "Check online" };
                            if ui.add(egui::Button::new(RichText::new(l).size(12.0).strong().color(Color32::from_rgb(20, 16, 34))).fill(col).corner_radius(10.0))
                                .on_hover_text("Where it is used (Spain, Latin America), register, level, frequency and examples. Uses your proxy.")
                                .clicked()
                            {
                                gl_actions.push(GlAction::Check(t.term.clone(), t.meaning.clone()));
                            }
                        }
                        let w = crate::lookup::enc(t.term.trim());
                        if !w.is_empty() {
                            ui.hyperlink_to(RichText::new("RAE").size(11.5), format!("https://dle.rae.es/{w}"));
                            ui.hyperlink_to(RichText::new("Americanismos").size(11.5), format!("https://www.asale.org/damer/{w}"));
                            ui.hyperlink_to(RichText::new("Wiktionary").size(11.5), format!("https://en.wiktionary.org/wiki/{w}#Spanish"));
                            ui.hyperlink_to(RichText::new("WordReference").size(11.5), format!("https://www.wordreference.com/es/en/translation.asp?spen={w}"));
                        }
                    });
                    if delete_link(ui) {
                        del = Some(k);
                    }
                });
            });
            if let Some(k) = del {
                let t = m.glossary.remove(k);
                self.mem_undo = Some(MemUndo::Term(k, t));
                changed = true;
            }

            ui.add_space(10.0);
            ui.label(RichText::new("Episode summaries").strong());
            for (name, sum) in &m.episode_summaries {
                ui.collapsing(name, |ui| {
                    ui.label(sum);
                });
            }
        });
        if changed {
            series.save_memory();
        }
        let sid = series.id.clone();
        for a in gl_actions {
            match a {
                GlAction::Check(term, meaning) => {
                    self.term_busy.insert(term.to_lowercase());
                    worker::lookup_term(self.wctx(), self.s.clone(), sid.clone(), term, meaning);
                }
                GlAction::More(term, have) => {
                    self.term_busy.insert(format!("more:{}", term.to_lowercase()));
                    worker::more_examples(self.wctx(), self.s.clone(), term, have);
                }
                GlAction::Classify(list) => {
                    self.kinds_busy = true;
                    worker::classify_terms(self.wctx(), self.s.clone(), list);
                }
            }
        }
    }

    fn stats_tab(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Character vocabulary");
            ui.add_space(12.0);
            if ui.radio_value(&mut self.stats_all, true, "Whole series").changed() | ui.radio_value(&mut self.stats_all, false, "This episode").changed() {
                self.stats = None;
            }
            if ui.button("Export CSV").clicked() {
                if let Some(st) = &self.stats {
                    if let Some(p) = rfd::FileDialog::new().set_file_name("vocabulary.csv").save_file() {
                        let _ = std::fs::write(p, format!("\u{feff}{}", stats::to_csv(st)));
                    }
                }
            }
        });
        if self.stats.is_none() {
            let eps: Vec<&Episode> = if self.stats_all {
                self.episodes.iter().collect()
            } else {
                self.sel_ep.and_then(|i| self.episodes.get(i)).into_iter().collect()
            };
            self.stats = Some(stats::compute(&eps, 60));
            self.stats_sel = 0;
        }
        let st = self.stats.as_ref().unwrap();
        if st.is_empty() {
            ui.label(RichText::new("No transcribed lines yet.").color(MUTED));
            return;
        }
        ui.add_space(6.0);
        egui::Panel::left("stats_people").resizable(false).default_size(190.0).show(ui, |ui| {
            egui::ScrollArea::vertical().show(ui, |ui| {
                for (k, s) in st.iter().enumerate() {
                    if ui
                        .selectable_label(self.stats_sel == k, RichText::new(format!("{}  ·  {} words", s.speaker, s.words)).color(speaker_color(&s.speaker)))
                        .clicked()
                    {
                        self.stats_sel = k;
                    }
                }
            });
        });
        let s = &st[self.stats_sel.min(st.len() - 1)];
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.label(RichText::new(format!("{} — {} lines, {} words", s.speaker, s.lines, s.words)).size(16.0).strong());
            ui.add_space(6.0);
            let chips = |ui: &mut egui::Ui, title: &str, v: &[(String, usize)], color: Color32| {
                ui.label(RichText::new(title).strong());
                ui.horizontal_wrapped(|ui| {
                    for (w, n) in v {
                        egui::Frame::new().fill(color.gamma_multiply(0.15)).corner_radius(12.0).inner_margin(egui::Margin::symmetric(8, 3)).show(ui, |ui| {
                            ui.label(RichText::new(format!("{w}  {n}")).color(color));
                        });
                    }
                });
                ui.add_space(10.0);
            };
            if !s.chilean.is_empty() {
                chips(ui, " Chilean slang", &s.chilean, WARN);
            }
            chips(ui, "Most used words", &s.top, ACCENT);
            if !s.bigrams.is_empty() {
                chips(ui, "Repeated phrases", &s.bigrams, OK);
            }
        });
    }

    fn settings_tab(&mut self, ui: &mut egui::Ui) {
        let mut dirty = false;
        egui::ScrollArea::vertical().show(ui, |ui| {
            card(ui, "Storage (no install needed)", |ui| {
                let dir = crate::config::data_dir();
                let free = self.snap.as_ref().and_then(|x| x.disk_free_gb);
                ui.horizontal(|ui| {
                    ui.label("Data folder:");
                    ui.label(RichText::new(dir.display().to_string()).monospace().color(ACCENT));
                    if let Some(f) = free {
                        ui.label(RichText::new(format!("{f:.1} GB free")).color(if f < 5.0 { WARN } else { MUTED }));
                    }
                });
                ui.label(RichText::new("Models, compressed audio, episodes, settings and all temporary files are kept only here. Subtitulo writes nothing big anywhere else.").small().color(MUTED));
                let on_c = dir.to_string_lossy().to_uppercase().starts_with("C:");
                if on_c {
                    ui.label(RichText::new("This folder is on drive C:. If C: is short on space, move it to another drive.").color(WARN));
                }
                ui.horizontal(|ui| {
                    if let Some(p) = self.moving {
                        ui.label("Moving…");
                        ui.add(egui::ProgressBar::new(p).desired_width(200.0).show_percentage());
                    } else if ui.add_enabled(!self.busy && self.downloads.is_empty(), egui::Button::new("Move to another folder…")).clicked() {
                        if let Some(to) = rfd::FileDialog::new().set_title("Choose where Subtitulo keeps its data (e.g. D:\\Subtitulo-data)").pick_folder() {
                            self.moving = Some(0.0);
                            worker::move_data(self.wctx(), self.s.clone(), to);
                        }
                    }
                    if ui.small_button("Open folder").clicked() {
                        let _ = open_in_explorer(&dir);
                    }
                });
            });

            card(ui, "Performance (laptop-friendly)", |ui| {
                ui.label(RichText::new(format!(
                    "This PC: {} CPU threads, {:.0} GB RAM. The graphics card is not used unless you turn it on below.",
                    self.hw.logical_cores, self.hw.ram_gb
                )).color(MUTED));
                ui.horizontal(|ui| {
                    for p in [Profile::Eco, Profile::Balanced, Profile::Fast] {
                        if ui.radio(self.s.profile == p, p.label()).clicked() {
                            self.s.apply_profile(p, &self.hw);
                            crate::hw::set_low_priority(self.s.low_priority);
                            dirty = true;
                        }
                    }
                    if self.s.profile == Profile::Custom {
                        ui.label(RichText::new("Custom").color(WARN));
                    }
                });
                ui.label(RichText::new("Eco keeps the laptop cool and quiet: few CPU threads, short rests between pieces, low priority. Slower, but you can keep using the PC.").small().color(MUTED));
                let mut custom = false;
                ui.horizontal(|ui| {
                    ui.label("CPU threads");
                    custom |= ui.add(egui::Slider::new(&mut self.s.threads, 1..=self.hw.logical_cores.max(2) as i32)).changed();
                    ui.label("Rest after each piece");
                    custom |= ui.add(egui::Slider::new(&mut self.s.rest_pct, 0..=100).suffix("%")).on_hover_text("40% = rest 4 s after every 10 s of work").changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Skip guard");
                    ui.add(egui::Slider::new(&mut self.s.blank_penalty, 0.0..=2.0).step_by(0.1))
                        .on_hover_text("Higher = Parakeet skips fewer words. Too high adds wrong extra words. 0 = off.");
                });
                ui.horizontal(|ui| {
                    if ui.checkbox(&mut self.s.low_priority, "Low priority (Windows stays smooth)").changed() {
                        crate::hw::set_low_priority(self.s.low_priority);
                        custom = true;
                    }
                    custom |= ui.checkbox(&mut self.s.use_gpu, "Use GPU for Whisper (Vulkan)").on_hover_text("Off is recommended for weak or old graphics cards").changed();
                });
                dirty |= ui.checkbox(&mut self.s.battery_guard, "Pause automatically on battery below 25%").changed();
                if custom {
                    self.s.profile = Profile::Custom;
                    dirty = true;
                }
            });

            card(ui, "Speech recognition (offline)", |ui| {
                ui.horizontal(|ui| {
                    ui.label("Engine:");
                    dirty |= ui.radio_value(&mut self.s.engine, Engine::Parakeet, "Parakeet v3 (recommended: fast on CPU, light)").changed();
                    dirty |= ui.radio_value(&mut self.s.engine, Engine::Whisper, "Whisper").changed();
                });
                ui.add_space(4.0);
                if self.s.engine == Engine::Parakeet {
                    self.parakeet_row(ui);
                    self.model_row(ui, &SILERO_ONNX, &self.s.silero_onnx.clone());
                    ui.label(RichText::new("Parakeet understands Spanish well and needs about 2 GB RAM. It can't take hints, so character names may be misspelled; the AI translator fixes most of them.").small().color(MUTED));
                } else {
                    for m in WHISPER_MODELS {
                        self.model_row(ui, m, &self.s.whisper_model.clone());
                    }
                    ui.horizontal(|ui| {
                        ui.label("Model file:");
                        ui.add(egui::Label::new(RichText::new(if self.s.whisper_model.is_empty() { "none" } else { &self.s.whisper_model }).monospace().color(MUTED)).truncate());
                        if ui.small_button("Browse…").clicked() {
                            if let Some(p) = rfd::FileDialog::new().add_filter("ggml model", &["bin"]).pick_file() {
                                self.s.whisper_model = p.to_string_lossy().to_string();
                                dirty = true;
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label("Beam size");
                        dirty |= ui.add(egui::Slider::new(&mut self.s.beam_size, 1..=5)).on_hover_text("1 = fastest. 5 = slightly more accurate, much slower.").changed();
                    });
                    dirty |= ui.checkbox(&mut self.s.use_vad, "Skip silence & music (VAD)").changed();
                    self.model_row(ui, &VAD_MODEL, &self.s.vad_model.clone());
                }
                ui.horizontal(|ui| {
                    ui.label("Max characters per subtitle");
                    dirty |= ui.add(egui::Slider::new(&mut self.s.max_line_chars, 0..=120)).changed();
                });
            });

            card(ui, "Offline translation (backup)", |ui| {
                dirty |= ui.checkbox(&mut self.s.local_mt_enabled, "When no online key is left, continue with the offline model").changed();
                self.model_row(ui, &HYMT_MODEL, &self.s.local_mt_model.clone());
                ui.horizontal(|ui| {
                    ui.label("llama-server:");
                    match crate::local::find_server(&self.s) {
                        Some(p) => ui.label(RichText::new(format!("{}", p.display())).color(OK)),
                        None => ui.label(RichText::new("not found (comes in the 'llama' folder of the release zip)").color(WARN)),
                    };
                    if ui.small_button("Browse…").clicked() {
                        if let Some(p) = rfd::FileDialog::new().pick_file() {
                            self.s.llama_server = p.to_string_lossy().to_string();
                            dirty = true;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Threads");
                    dirty |= ui.add(egui::Slider::new(&mut self.s.local_mt_threads, 1..=self.hw.logical_cores.max(2) as i32)).changed();
                });
                ui.label(RichText::new("Runs on the CPU only, starts when needed and closes right after. Plain translation: no slang notes and no story-memory updates.").small().color(MUTED));
            });

            card(ui, "Speaker detection (offline)", |ui| {
                if !crate::diar::available() {
                    ui.label(RichText::new("This build has no diarization. Build with --features diarize.").color(WARN));
                }
                dirty |= ui.checkbox(&mut self.s.diarize, "Detect who is speaking").changed();
                self.model_row(ui, &SEG_MODEL, &self.s.seg_model.clone());
                self.model_row(ui, &EMB_MODEL, &self.s.emb_model.clone());
                ui.horizontal(|ui| {
                    ui.label("Number of speakers");
                    dirty |= ui.add(egui::DragValue::new(&mut self.s.num_speakers).range(0..=30)).changed();
                    ui.label(RichText::new("0 = automatic").color(MUTED));
                    ui.label("  Threshold");
                    dirty |= ui.add(egui::Slider::new(&mut self.s.diar_threshold, 0.3..=0.9)).on_hover_text("Higher = fewer, merged speakers").changed();
                });
            });

            card(ui, "Audio", |ui| {
                let found = crate::media::find_ffmpeg(&self.s.ffmpeg_path);
                ui.horizontal(|ui| {
                    ui.label("ffmpeg:");
                    match &found {
                        Some(p) => ui.label(RichText::new(format!("{}", p.display())).color(OK)),
                        None => ui.label(RichText::new("not found — put ffmpeg.exe next to Subtitulo.exe").color(ERR)),
                    };
                    if ui.small_button("Browse…").clicked() {
                        if let Some(p) = rfd::FileDialog::new().pick_file() {
                            self.s.ffmpeg_path = p.to_string_lossy().to_string();
                            dirty = true;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Opus bitrate (kbps)");
                    dirty |= ui.add(egui::Slider::new(&mut self.s.opus_kbps, 12..=48)).on_hover_text("24 kbps mono ≈ 10 MB/hour and is transparent for speech").changed();
                });
            });

            card(ui, "Translation", |ui| {
                ui.horizontal(|ui| {
                    ui.label("Translate into");
                    dirty |= ui.add(egui::TextEdit::singleline(&mut self.s.target_lang).desired_width(200.0)).changed();
                });
                dirty |= ui.checkbox(&mut self.s.explain_idioms, "Explain slang & idioms in notes").changed();
                ui.horizontal(|ui| {
                    ui.label("Lines per request");
                    dirty |= ui.add(egui::Slider::new(&mut self.s.chunk_lines, 10..=80)).changed();
                    ui.label("Context lines");
                    dirty |= ui.add(egui::Slider::new(&mut self.s.context_lines, 0..=40)).changed();
                });
                ui.horizontal(|ui| {
                    ui.label("When a key fails:");
                    dirty |= ui.radio_value(&mut self.s.rotation, Rotation::Failover, "Use next (failover)").changed();
                    dirty |= ui.radio_value(&mut self.s.rotation, Rotation::RoundRobin, "Rotate every request").changed();
                });
            });

            card(ui, "Proxy (this app only)", |ui| {
                ui.label(RichText::new("Like Telegram's proxy: only Subtitulo's internet traffic goes through it, the rest of Windows is untouched. Works with v2rayN / Nekoray / Hiddify local ports.").small().color(MUTED));
                let before = (self.s.proxy_enabled, self.s.proxy_kind, self.s.proxy_host.clone(), self.s.proxy_port, self.s.proxy_user.clone(), self.s.proxy_pass.clone(), self.s.proxy_downloads);
                ui.checkbox(&mut self.s.proxy_enabled, "Use a proxy");
                ui.add_enabled_ui(self.s.proxy_enabled, |ui| {
                    ui.horizontal(|ui| {
                        ui.radio_value(&mut self.s.proxy_kind, ProxyKind::Socks5, "SOCKS5");
                        ui.radio_value(&mut self.s.proxy_kind, ProxyKind::Http, "HTTP");
                        ui.label("Host");
                        ui.add(egui::TextEdit::singleline(&mut self.s.proxy_host).desired_width(140.0));
                        ui.label("Port");
                        ui.add(egui::DragValue::new(&mut self.s.proxy_port).range(1..=65535));
                    });
                    ui.horizontal(|ui| {
                        ui.label("User (optional)");
                        ui.add(egui::TextEdit::singleline(&mut self.s.proxy_user).desired_width(120.0));
                        ui.label("Password");
                        ui.add(egui::TextEdit::singleline(&mut self.s.proxy_pass).password(true).desired_width(120.0));
                    });
                    ui.checkbox(&mut self.s.proxy_downloads, "Use it for model downloads too");
                    ui.horizontal(|ui| {
                        if self.proxy_testing {
                            ui.spinner();
                        } else if ui.button("Test proxy").clicked() {
                            self.proxy_testing = true;
                            self.proxy_test = None;
                            worker::test_proxy(self.wctx());
                        }
                        match &self.proxy_test {
                            Some(Ok(m)) => { ui.label(RichText::new(m).color(OK)); }
                            Some(Err(e)) => { ui.label(RichText::new(e).color(ERR)); }
                            None => {}
                        }
                    });
                });
                let after = (self.s.proxy_enabled, self.s.proxy_kind, self.s.proxy_host.clone(), self.s.proxy_port, self.s.proxy_user.clone(), self.s.proxy_pass.clone(), self.s.proxy_downloads);
                if before != after {
                    crate::net::apply(&self.s);
                    self.proxy_test = None;
                    dirty = true;
                }
            });

            card(ui, "AI providers (top = first)", |ui| {
                ui.label(RichText::new("Keys are tried in order. Out of quota, rate-limited or rejected keys are skipped automatically. Put several keys on separate lines.").small().color(MUTED));
                let mut action: Option<(usize, &str)> = None;
                let n = self.s.providers.len();
                for (k, p) in self.s.providers.iter_mut().enumerate() {
                    egui::Frame::new().stroke(egui::Stroke::new(1.0, Color32::from_gray(60))).corner_radius(8.0).inner_margin(10.0).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            dirty |= ui.checkbox(&mut p.enabled, "").changed();
                            dirty |= ui.add(egui::TextEdit::singleline(&mut p.name).desired_width(160.0)).changed();
                            let before = p.kind;
                            egui::ComboBox::from_id_salt(("kind", k)).selected_text(p.kind.label()).show_ui(ui, |ui| {
                                for kind in [ProviderKind::OpenAiCompatible, ProviderKind::Gemini, ProviderKind::Anthropic] {
                                    ui.selectable_value(&mut p.kind, kind, kind.label());
                                }
                            });
                            if before != p.kind {
                                p.base_url = p.kind.default_base_url().into();
                                p.model = p.kind.default_model().into();
                                dirty = true;
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button("Remove").clicked() { action = Some((k, "del")); }
                                if ui.add_enabled(k + 1 < n, egui::Button::new("Down").small()).clicked() { action = Some((k, "down")); }
                                if ui.add_enabled(k > 0, egui::Button::new("Up").small()).clicked() { action = Some((k, "up")); }
                                if ui.small_button("Test").clicked() { action = Some((k, "test")); }
                            });
                        });
                        egui::Grid::new(("pgrid", k)).num_columns(2).spacing([8.0, 4.0]).show(ui, |ui| {
                            ui.label("Base URL");
                            ui.horizontal(|ui| {
                                dirty |= ui.add(egui::TextEdit::singleline(&mut p.base_url).desired_width(420.0)).changed();
                                if ui.small_button("Paste").clicked() {
                                    if let Some(t) = clip_get() { p.base_url = t.trim().to_string(); dirty = true; }
                                }
                                if ui.small_button("Default").on_hover_text(p.kind.default_base_url()).clicked() {
                                    p.base_url = p.kind.default_base_url().to_string();
                                    dirty = true;
                                }
                            });
                            ui.end_row();
                            ui.label("Model");
                            ui.horizontal(|ui| {
                                dirty |= ui.add(egui::TextEdit::singleline(&mut p.model).desired_width(260.0)).changed();
                                if ui.small_button("Paste").clicked() {
                                    if let Some(t) = clip_get() { p.model = t.trim().trim_start_matches("models/").to_string(); dirty = true; }
                                }
                                if self.fetching.contains(&k) {
                                    ui.spinner();
                                } else if ui.small_button("Get models").on_hover_text("Ask the server which models this key can use").clicked() {
                                    action = Some((k, "models"));
                                }
                                if !p.models_cache.is_empty() {
                                    let filter = self.model_filter.entry(k).or_default();
                                    egui::ComboBox::from_id_salt(("models", k))
                                        .selected_text(format!("Pick ({})", p.models_cache.len()))
                                        .height(400.0)
                                        .show_ui(ui, |ui| {
                                            ui.add(egui::TextEdit::singleline(filter).hint_text("filter, e.g. flash").desired_width(240.0));
                                            let f = filter.to_lowercase();
                                            for m in p.models_cache.iter().filter(|m| f.is_empty() || m.to_lowercase().contains(&f)) {
                                                if ui.selectable_label(&p.model == m, m).clicked() {
                                                    p.model = m.clone();
                                                    dirty = true;
                                                }
                                            }
                                        });
                                }
                            });
                            ui.end_row();
                            if p.kind == ProviderKind::Gemini {
                                ui.label("Thinking");
                                ui.horizontal(|ui| {
                                    for (v, l) in [("low", "Low (fastest)"), ("medium", "Medium"), ("high", "High (slow)"), ("default", "Model default")] {
                                        dirty |= ui.radio_value(&mut p.thinking, v.to_string(), l).changed();
                                    }
                                })
                                .response
                                .on_hover_text("How long Gemini reasons before it writes. Google recommends Low for high-throughput work like subtitles; Gemini 4 uses High by default, which is much slower.");
                                ui.end_row();
                            }
                            ui.label("API keys");
                            let show = self.show_keys.contains(&k);
                            ui.horizontal(|ui| {
                                dirty |= ui.add(egui::TextEdit::multiline(&mut p.keys).password(!show).desired_rows(2).desired_width(420.0).hint_text("one key per line")).changed();
                                ui.vertical(|ui| {
                                    let mut sh = show;
                                    if ui.checkbox(&mut sh, "Show").changed() {
                                        if sh { self.show_keys.insert(k); } else { self.show_keys.remove(&k); }
                                    }
                                    if ui.small_button("Paste").on_hover_text("Adds the copied key on a new line").clicked() {
                                        if let Some(t) = clip_get() {
                                            for line in t.lines().map(str::trim).filter(|l| !l.is_empty()) {
                                                if !p.key_list().iter().any(|x| x == line) {
                                                    if !p.keys.trim().is_empty() && !p.keys.ends_with('\n') { p.keys.push('\n'); }
                                                    p.keys.push_str(line);
                                                    p.keys.push('\n');
                                                }
                                            }
                                            dirty = true;
                                        }
                                    }
                                    if ui.small_button("Copy").clicked() {
                                        clip_set(p.keys.trim());
                                    }
                                });
                            });
                            ui.end_row();
                        });
                        if let Some(e) = self.fetch_err.get(&k) {
                            ui.label(RichText::new(format!("Get models: {e}")).color(ERR));
                        }
                        if p.kind == ProviderKind::OpenAiCompatible {
                            dirty |= ui.checkbox(&mut p.json_mode, "Force JSON mode (turn off if the server rejects it)").changed();
                        }
                        if let Some(r) = self.provider_tests.get(&k) {
                            match r {
                                Ok(m) => ui.label(RichText::new(format!("works: {m}")).color(OK)),
                                Err(e) => ui.label(RichText::new(format!("{e}")).color(ERR)),
                            };
                        }
                    });
                    ui.add_space(4.0);
                }
                if let Some((k, a)) = action {
                    match a {
                        "del" => { self.s.providers.remove(k); self.provider_tests.clear(); self.show_keys.clear(); self.fetch_err.clear(); self.model_filter.clear(); }
                        "up" => { self.s.providers.swap(k, k - 1); self.provider_tests.clear(); }
                        "down" => { self.s.providers.swap(k, k + 1); self.provider_tests.clear(); }
                        "models" => {
                            self.fetching.insert(k);
                            self.fetch_err.remove(&k);
                            worker::fetch_models(self.wctx(), k, self.s.providers[k].clone());
                        }
                        _ => {
                            self.provider_tests.remove(&k);
                            worker::test_provider(self.wctx(), k, self.s.providers[k].clone());
                        }
                    }
                    dirty = true;
                }
                ui.horizontal(|ui| {
                    ui.label("Add:");
                    for (label, kind, url, model) in [
                        ("OpenAI", ProviderKind::OpenAiCompatible, "https://api.openai.com/v1", "gpt-4.1-mini"),
                        ("Gemini", ProviderKind::Gemini, "", ""),
                        ("Anthropic", ProviderKind::Anthropic, "", ""),
                        ("OpenRouter", ProviderKind::OpenAiCompatible, "https://openrouter.ai/api/v1", "google/gemini-2.5-flash"),
                        ("DeepSeek", ProviderKind::OpenAiCompatible, "https://api.deepseek.com/v1", "deepseek-chat"),
                        ("Groq", ProviderKind::OpenAiCompatible, "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
                        ("Ollama (local)", ProviderKind::OpenAiCompatible, "http://localhost:11434/v1", "qwen2.5:7b"),
                        ("Custom", ProviderKind::OpenAiCompatible, "https://", ""),
                    ] {
                        if ui.button(label).clicked() {
                            let mut p = Provider::new(kind);
                            p.name = label.to_string();
                            if !url.is_empty() { p.base_url = url.to_string(); }
                            if !model.is_empty() { p.model = model.to_string(); }
                            self.s.providers.push(p);
                            dirty = true;
                        }
                    }
                });
            });
            ui.label(RichText::new(format!("Data folder: {}", crate::config::data_dir().display())).small().color(MUTED));
        });
        if dirty {
            self.s.save();
        }
    }

    /// Re-check CPU/RAM/battery/disk every 20 s when idle (every 60 s during a job,
    /// for the battery guard).
    fn maybe_check_pc(&mut self) {
        let every = if self.busy { 60 } else { 20 };
        let due = self.last_check.map(|t| t.elapsed().as_secs() >= every).unwrap_or(true);
        if due && !self.checking {
            self.checking = true;
            self.last_check = Some(std::time::Instant::now());
            let ep = self.sel_ep.and_then(|i| self.episodes.get(i)).filter(|e| !self.ep_minutes.contains_key(&e.id) && !e.source.to_lowercase().ends_with(".srt")).cloned();
            worker::check_ready(self.wctx(), self.s.clone(), ep);
        }
        self.ctx.request_repaint_after(std::time::Duration::from_secs(every));
    }

    /// Rough minutes this PC needs for `audio_min` minutes of audio with the current settings.
    fn estimate_minutes(&self, audio_min: f32) -> (f32, bool) {
        let (measured, guess) = match self.s.engine {
            // first-run guesses for a 4-core laptop CPU; replaced by real measurements
            Engine::Parakeet => (self.s.speed_parakeet, 1.4 * self.s.threads as f32),
            Engine::Whisper => (self.s.speed_whisper, 0.25 * self.s.threads as f32),
        };
        if measured > 0.0 {
            (audio_min / measured, true)
        } else {
            (audio_min / guess.max(0.2) * (1.0 + self.s.rest_pct as f32 / 100.0), false)
        }
    }

    fn readiness_box(&mut self, ui: &mut egui::Ui, i: usize) {
        let Some(snap) = self.snap.clone() else {
            ui.label(RichText::new("Checking the PC…").small().color(MUTED));
            return;
        };
        let need_ram = if self.s.engine == Engine::Parakeet { 2.2 } else { 1.5 };
        let (verdict, why) = crate::hw::advise(&snap, need_ram, 0.5);
        let (col, title) = match verdict {
            crate::hw::Verdict::Good => (OK, "Ready"),
            crate::hw::Verdict::Caution => (WARN, "OK, with a note"),
            crate::hw::Verdict::Wait => (ERR, "Better wait"),
        };
        egui::Frame::new().stroke(egui::Stroke::new(1.0, col.gamma_multiply(0.6))).corner_radius(8.0).inner_margin(8.0).show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new(title).strong().color(col));
                let mut facts = vec![];
                if let Some(c) = snap.cpu_busy { facts.push(format!("CPU {c:.0}% busy")); }
                if let Some(r) = snap.ram_free_gb { facts.push(format!("{r:.1} GB RAM free")); }
                if let Some(d) = snap.disk_free_gb { facts.push(format!("{d:.0} GB free on data drive")); }
                match (snap.on_battery, snap.battery_pct) {
                    (Some(true), Some(p)) => facts.push(format!("battery {p}%")),
                    (Some(false), _) => facts.push("charger connected".into()),
                    _ => {}
                }
                ui.label(RichText::new(facts.join("  ·  ")).small().color(MUTED));
            });
            for w in &why {
                ui.label(RichText::new(w).small());
            }
            let ep = &self.episodes[i];
            if let Some(&m) = self.ep_minutes.get(&ep.id) {
                let left = (m - ep.asr_done_ms as f32 / 60_000.0).max(0.0);
                let (est, measured) = self.estimate_minutes(left);
                ui.label(RichText::new(format!(
                    "{left:.0} min of audio to transcribe: about {} on this PC with {} ({}).",
                    fmt_minutes(est),
                    self.s.profile.label().split(' ').next().unwrap_or(""),
                    if measured { "based on your previous runs" } else { "rough guess until the first run" }
                )).small().color(ACCENT));
            }
        });
    }

    fn parakeet_row(&mut self, ui: &mut egui::Ui) {
        let dir = models_dir().join(PARAKEET_DIR);
        let have = crate::asr::parakeet_files(&dir.to_string_lossy()).is_some();
        let active = have && PathBuf::from(&self.s.parakeet_dir) == dir;
        ui.horizontal(|ui| {
            ui.label(RichText::new(if active { "In use" } else { "·" }).color(if active { OK } else { MUTED }));
            ui.label(RichText::new(PARAKEET_LABEL).strong());
            ui.label(RichText::new("≈ 670 MB").color(MUTED));
            if let Some(p) = self.downloads.get(PARAKEET_LABEL) {
                ui.add(egui::ProgressBar::new(*p).desired_width(140.0).show_percentage());
            } else if have {
                if !active && ui.small_button("Use").clicked() {
                    self.s.parakeet_dir = dir.to_string_lossy().to_string();
                    self.s.save();
                }
            } else if ui.small_button("Download").clicked() {
                let _ = std::fs::create_dir_all(&dir);
                self.downloads.insert(PARAKEET_LABEL.to_string(), 0.0);
                let files = PARAKEET_FILES.iter().map(|(f, u, mb)| (u.to_string(), dir.join(f), *mb)).collect();
                worker::download_many(self.wctx(), PARAKEET_LABEL.to_string(), files, dir.clone());
            }
            ui.label(RichText::new("NVIDIA's multilingual model, int8. Spanish is one of its 25 languages.").small().color(MUTED));
        });
    }

    fn model_row(&mut self, ui: &mut egui::Ui, m: &ModelDef, current: &str) {
        let dest = models_dir().join(m.file);
        let have = dest.exists();
        let active = !current.is_empty() && PathBuf::from(current) == dest;
        ui.horizontal(|ui| {
            ui.label(RichText::new(if active { "In use" } else { "·" }).color(if active { OK } else { MUTED }));
            ui.label(RichText::new(m.label).strong());
            ui.label(RichText::new(m.size).color(MUTED));
            if let Some(p) = self.downloads.get(m.label) {
                ui.add(egui::ProgressBar::new(*p).desired_width(140.0).show_percentage());
            } else if have {
                if !active && ui.small_button("Use").clicked() {
                    let p = dest.to_string_lossy().to_string();
                    if m.file == SILERO_ONNX.file {
                        self.s.silero_onnx = p;
                    } else if m.file == HYMT_MODEL.file {
                        self.s.local_mt_model = p;
                    } else if m.file == VAD_MODEL.file {
                        self.s.vad_model = p;
                    } else if m.file == SEG_MODEL.file {
                        self.s.seg_model = p;
                    } else if m.file == EMB_MODEL.file {
                        self.s.emb_model = p;
                    } else {
                        self.s.whisper_model = p;
                    }
                    self.s.save();
                }
            } else if ui.small_button("Download").clicked() {
                self.downloads.insert(m.label.to_string(), 0.0);
                worker::download(self.wctx(), m.label.to_string(), m.url.to_string(), dest.clone());
            }
            ui.label(RichText::new(m.hint).small().color(MUTED));
        });
    }
}

impl Drop for App {
    fn drop(&mut self) {
        crate::local::stop();
    }
}

fn open_in_explorer(dir: &std::path::Path) -> std::io::Result<()> {
    let prog = if cfg!(windows) { "explorer" } else { "xdg-open" };
    std::process::Command::new(prog).arg(dir).spawn().map(|_| ())
}

fn fmt_minutes(m: f32) -> String {
    if m < 1.5 {
        "1 minute".into()
    } else if m < 90.0 {
        format!("{:.0} minutes", m)
    } else {
        format!("{:.1} hours", m / 60.0)
    }
}

fn card(ui: &mut egui::Ui, title: &str, add: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(ui.visuals().faint_bg_color)
        .corner_radius(10.0)
        .inner_margin(14.0)
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.label(RichText::new(title).size(15.0).strong().color(ACCENT));
            ui.add_space(6.0);
            add(ui);
        });
    ui.add_space(10.0);
}

fn speaker_color(s: &str) -> Color32 {
    if s.is_empty() {
        return MUTED;
    }
    let palette = [
        Color32::from_rgb(96, 165, 250),
        Color32::from_rgb(244, 114, 182),
        Color32::from_rgb(52, 211, 153),
        Color32::from_rgb(251, 146, 60),
        Color32::from_rgb(167, 139, 250),
        Color32::from_rgb(250, 204, 21),
        Color32::from_rgb(45, 212, 191),
        Color32::from_rgb(248, 113, 113),
    ];
    let h = s.bytes().fold(7u32, |a, b| a.wrapping_mul(31).wrapping_add(b as u32));
    palette[(h as usize) % palette.len()]
}

/// Persian text laid out word by word from the right. Each word is shaped on its own, so the
/// word order never depends on egui's bidi handling (which moved the last words on Windows).
/// Trailing punctuation becomes its own token so it lands on the left of its word.
fn fa_text(ui: &mut egui::Ui, text: &str, size: f32, col: Color32) -> egui::Response {
    const P: &str = ".،؛!؟?:,)»";
    let text = rtl::clean(text);
    let mut toks: Vec<(String, bool)> = Vec::new();
    for w in text.split_whitespace() {
        let core = w.trim_end_matches(|c: char| P.contains(c));
        let tail = &w[core.len()..];
        if !core.is_empty() {
            toks.push((core.to_string(), false));
        }
        if !tail.is_empty() {
            toks.push((tail.to_string(), true));
        }
    }
    let w = ui.available_width();
    ui.allocate_ui_with_layout(egui::vec2(w, 0.0), Layout::right_to_left(Align::Min).with_main_wrap(true), |ui| {
        ui.spacing_mut().item_spacing = egui::vec2(size * 0.27, 2.0);
        for (t, punct) in &toks {
            if *punct {
                ui.add_space(-size * 0.25); // keep punctuation against its word
            }
            ui.add(egui::Label::new(RichText::new(t).size(size).color(col)).extend());
        }
    })
    .response
}

enum GlAction {
    Check(String, String),
    More(String, usize),
    Classify(Vec<(String, String)>),
}

fn kind_color(k: &str) -> Color32 {
    match k {
        "slang" => Color32::from_rgb(244, 114, 182),
        "idiom" => Color32::from_rgb(167, 139, 250),
        "proverb" => Color32::from_rgb(251, 191, 36),
        "filler" => Color32::from_rgb(45, 212, 191),
        "pronunciation" => Color32::from_rgb(56, 189, 248),
        "interjection" => Color32::from_rgb(251, 113, 133),
        "word" => Color32::from_rgb(163, 230, 53),
        _ => Color32::from_rgb(160, 168, 184),
    }
}

fn kind_label(k: &str) -> &'static str {
    match k {
        "slang" => "Slang",
        "idiom" => "Idiom",
        "proverb" => "Proverb",
        "filler" => "Filler",
        "pronunciation" => "Pronunciation",
        "interjection" => "Interjection",
        "word" => "Frequent word",
        _ => "Unsorted",
    }
}

/// Small pill used for filters; filled when selected.
fn chip(ui: &mut egui::Ui, text: &str, col: Color32, on: bool) -> egui::Response {
    let (fill, fg) = if on { (col, Color32::from_rgb(20, 16, 34)) } else { (col.gamma_multiply(0.14), col) };
    ui.add(egui::Button::new(RichText::new(text).size(12.0).strong().color(fg)).fill(fill).corner_radius(12.0))
}

/// Read-only tag on a card.
fn tag(ui: &mut egui::Ui, text: &str, col: Color32) -> egui::Response {
    egui::Frame::new()
        .fill(col.gamma_multiply(0.16))
        .corner_radius(8.0)
        .inner_margin(egui::Margin::symmetric(7, 2))
        .show(ui, |ui| ui.add(egui::Label::new(RichText::new(text).size(11.0).strong().color(col)).extend()))
        .response
}

enum MemUndo {
    Char(usize, Character),
    Term(usize, Term),
}

const VIOLET: Color32 = Color32::from_rgb(167, 139, 250);
const PINK: Color32 = Color32::from_rgb(244, 114, 182);
const PALETTE: [Color32; 8] = [
    Color32::from_rgb(167, 139, 250),
    Color32::from_rgb(244, 114, 182),
    Color32::from_rgb(251, 191, 36),
    Color32::from_rgb(52, 211, 153),
    Color32::from_rgb(56, 189, 248),
    Color32::from_rgb(251, 113, 133),
    Color32::from_rgb(163, 230, 53),
    Color32::from_rgb(129, 140, 248),
];

fn name_hash(s: &str) -> usize {
    s.trim().to_lowercase().bytes().fold(7usize, |h, b| h.wrapping_mul(31).wrapping_add(b as usize))
}

fn section_header(ui: &mut egui::Ui, title: &str, n: usize, col: Color32, add: &mut bool, add_label: &str) {
    ui.horizontal(|ui| {
        let (r, _) = ui.allocate_exact_size(egui::vec2(4.0, 22.0), Sense::hover());
        ui.painter().rect_filled(r, 2.0, col);
        ui.label(RichText::new(title).size(20.0).strong().color(Color32::WHITE));
        egui::Frame::new().fill(col.gamma_multiply(0.18)).corner_radius(10.0).inner_margin(egui::Margin::symmetric(8, 2)).show(ui, |ui| {
            ui.label(RichText::new(n.to_string()).strong().color(col));
        });
        ui.add_space(8.0);
        let b = egui::Button::new(RichText::new(format!("+  {add_label}")).color(Color32::from_rgb(20, 16, 34)).strong()).fill(col).corner_radius(14.0);
        if ui.add(b).clicked() {
            *add = true;
        }
    });
    ui.add_space(8.0);
}

/// Lays out `n` cards in as many columns as fit, each row top-aligned.
fn card_grid(ui: &mut egui::Ui, n: usize, min_w: f32, mut f: impl FnMut(&mut egui::Ui, usize)) {
    let gap = 12.0;
    let avail = ui.available_width() - 4.0;
    let cols = (((avail + gap) / (min_w + gap)).floor() as usize).max(1);
    let w = (avail - gap * (cols as f32 - 1.0)) / cols as f32;
    let mut k = 0;
    while k < n {
        ui.with_layout(Layout::left_to_right(Align::Min), |ui| {
            ui.spacing_mut().item_spacing.x = gap;
            for _ in 0..cols {
                if k >= n {
                    break;
                }
                ui.allocate_ui_with_layout(egui::vec2(w, 0.0), Layout::top_down(Align::Min), |ui| {
                    ui.set_width(w);
                    f(ui, k);
                });
                k += 1;
            }
        });
        ui.add_space(gap);
    }
}

/// Rounded card with a soft border that lights up in its colour on hover.
fn mem_card(ui: &mut egui::Ui, col: Color32, add: impl FnOnce(&mut egui::Ui)) {
    let id = ui.next_auto_id();
    let hovered = ui.ctx().data(|d| d.get_temp::<bool>(id).unwrap_or(false));
    let stroke = if hovered { egui::Stroke::new(1.5, col.gamma_multiply(0.8)) } else { egui::Stroke::new(1.0, Color32::from_rgb(40, 47, 61)) };
    let r = egui::Frame::new()
        .fill(if hovered { Color32::from_rgb(29, 34, 46) } else { Color32::from_rgb(24, 28, 38) })
        .stroke(stroke)
        .corner_radius(16.0)
        .inner_margin(egui::Margin::same(14))
        .show(ui, |ui| {
            ui.set_width(ui.available_width());
            add(ui)
        })
        .response;
    let h = ui.rect_contains_pointer(r.rect);
    ui.ctx().data_mut(|d| d.insert_temp(id, h));
}

/// Quiet "Delete" at the bottom of a card, red only on hover.
fn delete_link(ui: &mut egui::Ui) -> bool {
    ui.add_space(2.0);
    let mut clicked = false;
    ui.with_layout(Layout::right_to_left(Align::Min), |ui| {
        let b = egui::Button::new(RichText::new("Delete").size(12.0).color(MUTED)).frame(false);
        let r = ui.add(b);
        if r.hovered() {
            ui.painter().text(r.rect.center(), egui::Align2::CENTER_CENTER, "Delete", egui::FontId::proportional(12.0), ERR);
        }
        clicked = r.clicked();
    });
    clicked
}

fn avatar(ui: &mut egui::Ui, name: &str, col: Color32) {
    let (r, _) = ui.allocate_exact_size(egui::vec2(36.0, 36.0), Sense::hover());
    ui.painter().circle_filled(r.center(), 18.0, col.gamma_multiply(0.22));
    ui.painter().circle_stroke(r.center(), 18.0, egui::Stroke::new(1.5, col));
    let ini: String = name.trim().chars().next().map(|c| c.to_uppercase().collect()).unwrap_or_else(|| "?".into());
    ui.painter().text(r.center(), egui::Align2::CENTER_CENTER, ini, egui::FontId::proportional(17.0), col);
}

fn fmt_dur(secs: f32) -> String {
    let s = secs.max(0.0) as u64;
    if s >= 3600 { format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60) } else { format!("{}:{:02}", s / 60, s % 60) }
}

fn clip_get() -> Option<String> {
    arboard::Clipboard::new().ok()?.get_text().ok().filter(|t| !t.is_empty())
}

/// Right-click menu for a text field: Paste at the cursor, Copy all, Select all is Ctrl+A, Clear.
fn clip_menu(resp: &egui::Response, text: &mut String) {
    let id = resp.id;
    let ctx = resp.ctx.clone();
    resp.context_menu(|ui| {
        if ui.button("Paste").clicked() {
            if let Some(t) = clip_get() {
                let at = egui::TextEdit::load_state(&ctx, id)
                    .and_then(|s| s.cursor.char_range())
                    .map(|r| r.primary.index.0)
                    .unwrap_or(text.chars().count());
                let byte = text.char_indices().nth(at).map(|(b, _)| b).unwrap_or(text.len());
                text.insert_str(byte, t.trim_end_matches(['\r', '\n']));
            }
            ui.close();
        }
        if ui.button("Copy all").clicked() {
            clip_set(text);
            ui.close();
        }
        if ui.button("Clear").clicked() {
            text.clear();
            ui.close();
        }
    });
}

fn clip_set(t: &str) {
    if let Ok(mut c) = arboard::Clipboard::new() {
        let _ = c.set_text(t.to_string());
    }
}

/// Ctrl+C / Ctrl+X / Ctrl+V / Shift+Insert work whatever the keyboard layout is
/// (with a Persian layout the letter keys don't arrive as C/X/V).
fn fix_clipboard_keys(raw: &mut egui::RawInput) {
    let has = |raw: &egui::RawInput, f: &dyn Fn(&egui::Event) -> bool| raw.events.iter().any(|e| f(e));
    let mut add = Vec::new();
    for e in &raw.events {
        if let egui::Event::Key { key, physical_key, pressed: true, modifiers, .. } = e {
            let k = physical_key.unwrap_or(*key);
            let ctrl = modifiers.command || modifiers.ctrl;
            if (ctrl && !modifiers.shift && k == egui::Key::V) || (modifiers.shift && k == egui::Key::Insert) {
                if !has(raw, &|e| matches!(e, egui::Event::Paste(_))) {
                    if let Some(t) = clip_get() { add.push(egui::Event::Paste(t)); }
                }
            } else if ctrl && k == egui::Key::C && !has(raw, &|e| matches!(e, egui::Event::Copy)) {
                add.push(egui::Event::Copy);
            } else if ctrl && k == egui::Key::X && !has(raw, &|e| matches!(e, egui::Event::Cut)) {
                add.push(egui::Event::Cut);
            }
        }
    }
    raw.events.extend(add);
}

impl eframe::App for App {
    fn raw_input_hook(&mut self, _ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        fix_clipboard_keys(raw_input);
    }

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll();
        self.maybe_check_pc();
        if let Some(p) = self.moved_to.clone() {
            #[allow(deprecated)]
            let modal_id = egui::Id::new("moved");
            egui::Modal::new(modal_id).show(ui.ctx(), |ui| {
                ui.heading("Data folder moved");
                ui.label(format!("Everything now lives in:\n{}", p.display()));
                ui.label("Subtitulo will close now. Open it again to continue.");
                if ui.button("Close Subtitulo").clicked() {
                    ui.ctx().send_viewport_cmd(egui::ViewportCommand::Close);
                }
            });
            return;
        }

        let dropped: Vec<PathBuf> = ui.ctx().input(|i| i.raw.dropped_files.iter().map(|f| f.path().to_path_buf()).filter(|p| !p.as_os_str().is_empty()).collect());
        if !dropped.is_empty() {
            self.add_files(dropped);
        }

        egui::Panel::top("top").frame(egui::Frame::side_top_panel(ui.style()).inner_margin(egui::Margin::symmetric(14, 10))).show(ui, |ui| self.top_bar(ui));
        egui::Panel::bottom("status").frame(egui::Frame::side_top_panel(ui.style()).inner_margin(egui::Margin::symmetric(14, 6))).show(ui, |ui| self.status_bar(ui));
        if matches!(self.tab, Tab::Episode | Tab::Speakers | Tab::Stats) {
            egui::Panel::left("episodes").resizable(true).default_size(250.0).show(ui, |ui| self.episode_list(ui));
        }
        egui::CentralPanel::default_margins().show(ui, |ui| match self.tab {
            Tab::Episode => self.episode_tab(ui),
            Tab::Speakers => self.speakers_tab(ui),
            Tab::Memory => self.memory_tab(ui),
            Tab::Stats => self.stats_tab(ui),
            Tab::Settings => self.settings_tab(ui),
        });
    }
}
