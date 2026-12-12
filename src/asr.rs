//! Offline Spanish speech-to-text, processed piece by piece so that:
//! - subtitles appear while the episode is still being processed,
//! - the job can be paused, stopped and resumed later from where it stopped,
//! - the CPU gets a rest after every piece (see hw::Breather).
//!
//! Two engines:
//! - Parakeet TDT 0.6B v3 (sherpa-onnx, int8): the default. Several times faster than
//!   Whisper on a laptop CPU and needs ~2 GB RAM.
//! - Whisper (whisper.cpp): slower, but accepts a prompt with character names/slang.

use crate::config::{Engine, Settings};
use crate::hw::Breather;
use crate::subs::Cue;
use anyhow::{anyhow, Result};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const SR: usize = 16_000;

pub struct AsrJob<'a> {
    pub settings: &'a Settings,
    /// Whole episode, 16 kHz mono.
    pub samples: &'a [f32],
    /// Resume point (everything before it is already transcribed).
    pub start_ms: i64,
    /// Character names + slang to bias Whisper toward this series.
    pub prompt: String,
    pub cancel: Arc<AtomicBool>,
    pub pause: Arc<AtomicBool>,
    /// New cues, audio done up to (ms), fraction of the episode done.
    pub on_chunk: Box<dyn FnMut(Vec<Cue>, i64, f32) + 'a>,
    /// Fine-grained progress (0..1 of the episode) while a piece is running.
    pub on_progress: Arc<dyn Fn(f32) + Send + Sync>,
}

impl AsrJob<'_> {
    fn stopped(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
    /// Blocks while paused. Returns false if the job was stopped.
    fn wait_if_paused(&self) -> bool {
        while self.pause.load(Ordering::Relaxed) && !self.stopped() {
            std::thread::sleep(std::time::Duration::from_millis(150));
        }
        !self.stopped()
    }
}

pub fn transcribe(job: AsrJob) -> Result<()> {
    match job.settings.engine {
        Engine::Parakeet => parakeet::run(job),
        Engine::Whisper => whisper(job),
    }
}

pub fn parakeet_files(dir: &str) -> Option<[PathBuf; 4]> {
    let d = Path::new(dir);
    let f = [d.join("encoder.int8.onnx"), d.join("decoder.int8.onnx"), d.join("joiner.int8.onnx"), d.join("tokens.txt")];
    (!dir.is_empty() && f.iter().all(|p| p.exists())).then_some(f)
}

/// Is the selected engine ready to run?
pub fn engine_ready(s: &Settings) -> Result<(), String> {
    match s.engine {
        Engine::Parakeet => {
            if parakeet_files(&s.parakeet_dir).is_none() {
                return Err("Parakeet model not downloaded (Settings → Speech recognition).".into());
            }
            if !Path::new(&s.silero_onnx).exists() {
                return Err("Silero VAD (ONNX) not downloaded (Settings → Speech recognition).".into());
            }
            Ok(())
        }
        Engine::Whisper => {
            if s.whisper_model.is_empty() || !Path::new(&s.whisper_model).exists() {
                return Err("No Whisper model selected (Settings → Speech recognition).".into());
            }
            Ok(())
        }
    }
}

// ───────────────────────── Parakeet (sherpa-onnx) ─────────────────────────

mod parakeet {
    use super::*;
    use sherpa_rs::silero_vad::{SileroVad, SileroVadConfig};
    use sherpa_rs::sherpa_rs_sys as sys;
    use std::ffi::{CStr, CString};

    struct Recognizer(*const sys::SherpaOnnxOfflineRecognizer);
    impl Drop for Recognizer {
        fn drop(&mut self) {
            unsafe { sys::SherpaOnnxDestroyOfflineRecognizer(self.0) }
        }
    }

    struct Word {
        text: String,
        start: f32,
    }

    fn cs(s: &str) -> CString {
        CString::new(s).unwrap_or_default()
    }

    fn create(files: &[PathBuf; 4], threads: i32, beam: bool, blank_penalty: f32) -> Result<Recognizer> {
        let enc = cs(&files[0].to_string_lossy());
        let dec = cs(&files[1].to_string_lossy());
        let join = cs(&files[2].to_string_lossy());
        let tokens = cs(&files[3].to_string_lossy());
        let provider = cs("cpu");
        let model_type = cs("nemo_transducer");
        let method = cs(if beam { "modified_beam_search" } else { "greedy_search" });
        unsafe {
            let mut cfg: sys::SherpaOnnxOfflineRecognizerConfig = std::mem::zeroed();
            cfg.model_config.transducer.encoder = enc.as_ptr();
            cfg.model_config.transducer.decoder = dec.as_ptr();
            cfg.model_config.transducer.joiner = join.as_ptr();
            cfg.model_config.tokens = tokens.as_ptr();
            cfg.model_config.num_threads = threads.max(1);
            cfg.model_config.provider = provider.as_ptr();
            cfg.model_config.model_type = model_type.as_ptr();
            cfg.feat_config.sample_rate = SR as i32;
            cfg.feat_config.feature_dim = 80;
            cfg.decoding_method = method.as_ptr();
            cfg.max_active_paths = 4;
            cfg.blank_penalty = blank_penalty.max(0.0);
            let r = sys::SherpaOnnxCreateOfflineRecognizer(&cfg);
            if r.is_null() {
                return Err(anyhow!("Could not load the Parakeet model (files damaged?)"));
            }
            Ok(Recognizer(r))
        }
    }

    /// Decode one speech segment → words with start times (seconds, relative to segment).
    fn decode(r: &Recognizer, samples: &[f32]) -> (String, Vec<Word>) {
        unsafe {
            let stream = sys::SherpaOnnxCreateOfflineStream(r.0);
            sys::SherpaOnnxAcceptWaveformOffline(stream, SR as i32, samples.as_ptr(), samples.len() as i32);
            sys::SherpaOnnxDecodeOfflineStream(r.0, stream);
            let res = sys::SherpaOnnxGetOfflineStreamResult(stream);
            let rr = &*res;
            let text = if rr.text.is_null() { String::new() } else { CStr::from_ptr(rr.text).to_string_lossy().to_string() };
            let mut words: Vec<Word> = Vec::new();
            let n = rr.count.max(0) as usize;
            if n > 0 && !rr.timestamps.is_null() && !rr.tokens_arr.is_null() {
                let ts = std::slice::from_raw_parts(rr.timestamps, n);
                let toks = std::slice::from_raw_parts(rr.tokens_arr, n);
                for i in 0..n {
                    let t = CStr::from_ptr(toks[i]).to_string_lossy().to_string();
                    let new_word = t.starts_with('▁') || t.starts_with(' ') || words.is_empty();
                    let clean = t.trim_start_matches('▁').trim_start_matches(' ').to_string();
                    if new_word {
                        words.push(Word { text: clean, start: ts[i] });
                    } else if let Some(w) = words.last_mut() {
                        w.text.push_str(&clean);
                    }
                }
                words.retain(|w| !w.text.is_empty());
            }
            sys::SherpaOnnxDestroyOfflineRecognizerResult(res);
            sys::SherpaOnnxDestroyOfflineStream(stream);
            (text.trim().to_string(), words)
        }
    }

    /// Turn one VAD segment into subtitle-sized cues.
    fn to_cues(text: String, words: Vec<Word>, seg_start_ms: i64, seg_end_ms: i64, max_chars: usize) -> Vec<Cue> {
        if text.is_empty() || is_noise(&text) {
            return vec![];
        }
        let max_chars = if max_chars == 0 { 84 } else { max_chars };
        if words.is_empty() || text.chars().count() <= max_chars {
            return vec![Cue { start_ms: seg_start_ms, end_ms: seg_end_ms, text, ..Default::default() }];
        }
        let mut out = Vec::new();
        let mut cur = String::new();
        let mut cur_start: Option<i64> = None;
        for (i, w) in words.iter().enumerate() {
            let w_start = seg_start_ms + (w.start * 1000.0) as i64;
            let next_start = words.get(i + 1).map(|n| seg_start_ms + (n.start * 1000.0) as i64);
            if cur_start.is_none() {
                cur_start = Some(w_start);
            }
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(&w.text);
            let len = cur.chars().count();
            let sentence_end = w.text.ends_with(['.', '?', '!', '…']);
            let gap = next_start.map(|n| n - w_start > 1200).unwrap_or(false) && len > 15;
            let dur = w_start - cur_start.unwrap_or(w_start);
            let next_len = words.get(i + 1).map(|n| n.text.chars().count() + 1).unwrap_or(0);
            let split = next_start.is_none()
                || len + next_len > max_chars
                || (sentence_end && (len > 25 || dur > 1500))
                || gap;
            if split {
                let end = next_start.unwrap_or(seg_end_ms).min(seg_end_ms).max(cur_start.unwrap() + 600);
                out.push(Cue { start_ms: cur_start.unwrap(), end_ms: end, text: std::mem::take(&mut cur), ..Default::default() });
                cur_start = None;
            }
        }
        out
    }

    pub fn run(mut job: AsrJob) -> Result<()> {
        let s = job.settings;
        let files = parakeet_files(&s.parakeet_dir).ok_or_else(|| anyhow!("Parakeet model not downloaded. Get it in Settings."))?;
        if !Path::new(&s.silero_onnx).exists() {
            return Err(anyhow!("Silero VAD model missing. Download it in Settings."));
        }
        let rec = create(&files, s.threads, s.beam, s.blank_penalty).or_else(|_| create(&files, s.threads, false, s.blank_penalty))?;
        let mut vad = SileroVad::new(
            SileroVadConfig {
                model: s.silero_onnx.clone(),
                min_silence_duration: 0.3,
                min_speech_duration: 0.25,
                max_speech_duration: 12.0,
                threshold: 0.45,
                sample_rate: SR as u32,
                window_size: 512,
                provider: Some("cpu".into()),
                num_threads: Some(1),
                debug: false,
            },
            60.0,
        )
        .map_err(|e| anyhow!("VAD: {e}"))?;

        let total = job.samples.len().max(1);
        let origin = ((job.start_ms.max(0) as usize) * SR / 1000).min(total);
        let block = SR * 30; // feed 30 s, then rest
        let mut pos = origin;
        let mut breather = Breather::new(s.rest_pct);
        let max_chars = s.max_line_chars.max(0) as usize;
        let pad = (SR as f32 * 0.15) as usize; // keep a little air around words

        let drain = |vad: &mut SileroVad, job: &mut AsrJob, flushed_to: usize, last: bool| -> Result<bool> {
            let mut cues = Vec::new();
            let mut done_ms = None;
            while !vad.is_empty() {
                if !job.wait_if_paused() {
                    return Ok(false);
                }
                let seg = vad.front();
                vad.pop();
                let a = origin + seg.start.max(0) as usize;
                let b = a + seg.samples.len();
                // decode a padded copy taken from the original audio
                let pa = a.saturating_sub(pad);
                let pb = (b + pad).min(job.samples.len());
                let (text, words) = decode(&rec, &job.samples[pa..pb]);
                let start_ms = (pa * 1000 / SR) as i64;
                let end_ms = (b * 1000 / SR) as i64 + 100;
                cues.extend(to_cues(text, words, start_ms, end_ms, max_chars));
                done_ms = Some((b * 1000 / SR) as i64);
                (job.on_progress)(b as f32 / total as f32);
            }
            let up_to = if last { (job.samples.len() * 1000 / SR) as i64 } else { done_ms.unwrap_or((flushed_to.saturating_sub(SR * 2) * 1000 / SR) as i64) };
            (job.on_chunk)(cues, up_to, flushed_to as f32 / total as f32);
            Ok(true)
        };

        while pos < job.samples.len() {
            if !job.wait_if_paused() {
                return Err(anyhow!("Cancelled"));
            }
            let end = (pos + block).min(job.samples.len());
            // feed in VAD-window steps so its max-speech-length cutting works
            for w in job.samples[pos..end].chunks(512) {
                vad.accept_waveform(w.to_vec());
            }
            pos = end;
            let last = pos >= job.samples.len();
            if last {
                vad.flush();
            }
            if !drain(&mut vad, &mut job, pos, last)? {
                return Err(anyhow!("Cancelled"));
            }
            breather.breathe(|| job.stopped());
        }
        Ok(())
    }
}

// ───────────────────────────── Whisper ─────────────────────────────

fn whisper(mut job: AsrJob) -> Result<()> {
    use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters, WhisperVadParams};
    let s = job.settings;
    if s.whisper_model.is_empty() || !Path::new(&s.whisper_model).exists() {
        return Err(anyhow!("No Whisper model selected. Download one in Settings."));
    }
    let mut cp = WhisperContextParameters::default();
    cp.use_gpu(s.use_gpu);
    cp.flash_attn(s.use_gpu);
    let ctx = WhisperContext::new_with_params(&s.whisper_model, cp).map_err(|e| anyhow!("Could not load model: {e:?}"))?;
    let mut state = ctx.create_state().map_err(|e| anyhow!("{e:?}"))?;

    let total = job.samples.len().max(1);
    let mut pos = ((job.start_ms.max(0) as usize) * SR / 1000).min(total);
    let piece = SR * 180; // 3-minute pieces
    let mut breather = Breather::new(s.rest_pct);

    while pos < job.samples.len() {
        if !job.wait_if_paused() {
            return Err(anyhow!("Cancelled"));
        }
        let mut end = (pos + piece).min(job.samples.len());
        if end < job.samples.len() {
            end = quietest_point(job.samples, end.saturating_sub(SR * 15), end);
        }
        let chunk = &job.samples[pos..end];

        let strategy = if s.beam_size > 1 {
            SamplingStrategy::BeamSearch { beam_size: s.beam_size, patience: -1.0 }
        } else {
            SamplingStrategy::Greedy { best_of: 1 }
        };
        let mut p = FullParams::new(strategy);
        p.set_language(Some("es"));
        p.set_translate(false);
        p.set_n_threads(s.threads.max(1));
        p.set_print_progress(false);
        p.set_print_realtime(false);
        p.set_print_special(false);
        p.set_print_timestamps(false);
        p.set_suppress_blank(true);
        p.set_suppress_nst(true);
        if s.max_line_chars > 0 {
            p.set_token_timestamps(true);
            p.set_max_len(s.max_line_chars);
            p.set_split_on_word(true);
        }
        if !job.prompt.is_empty() {
            p.set_initial_prompt(&job.prompt);
        }
        if s.use_vad && !s.vad_model.is_empty() && Path::new(&s.vad_model).exists() {
            p.set_vad_model_path(Some(&s.vad_model));
            p.enable_vad(true);
            let mut vp = WhisperVadParams::new();
            vp.set_threshold(0.5);
            vp.set_min_silence_duration(300);
            vp.set_speech_pad(200);
            p.set_vad_params(vp);
        }
        let prog = job.on_progress.clone();
        let (a, len) = (pos as f32 / total as f32, chunk.len() as f32 / total as f32);
        p.set_progress_callback_safe(move |pct: i32| prog(a + len * pct as f32 / 100.0));
        let cancel = job.cancel.clone();
        p.set_abort_callback_safe(move || cancel.load(Ordering::Relaxed));

        state.full(p, chunk).map_err(|e| anyhow!("Transcription failed: {e:?}"))?;
        if job.stopped() {
            return Err(anyhow!("Cancelled"));
        }
        let offset = (pos * 1000 / SR) as i64;
        let mut cues = Vec::new();
        for seg in state.as_iter() {
            let text = seg.to_str_lossy().map(|t| t.trim().to_string()).unwrap_or_default();
            if text.is_empty() || is_noise(&text) {
                continue;
            }
            cues.push(Cue { start_ms: offset + seg.start_timestamp() * 10, end_ms: offset + seg.end_timestamp() * 10, text, ..Default::default() });
        }
        pos = end;
        (job.on_chunk)(cues, (end * 1000 / SR) as i64, end as f32 / total as f32);
        breather.breathe(|| job.stopped());
    }
    Ok(())
}

/// Index of the quietest 100 ms between a and b (a good place to cut).
fn quietest_point(x: &[f32], a: usize, b: usize) -> usize {
    let win = SR / 10;
    let mut best = (f32::MAX, b);
    let mut i = a;
    while i + win <= b.min(x.len()) {
        let e: f32 = x[i..i + win].iter().map(|v| v * v).sum();
        if e < best.0 {
            best = (e, i + win / 2);
        }
        i += win / 2;
    }
    best.1
}

/// Drop typical hallucinations on silence/music.
fn is_noise(t: &str) -> bool {
    let l = t.to_lowercase();
    let junk = ["subtítulos realizados por", "subtitulos por", "amara.org", "suscríbete", "gracias por ver"];
    if junk.iter().any(|j| l.contains(j)) {
        return true;
    }
    (l.starts_with('[') && l.ends_with(']')) || (l.starts_with('(') && l.ends_with(')')) || l.chars().all(|c| !c.is_alphanumeric())
}
