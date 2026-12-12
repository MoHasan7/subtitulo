//! Background jobs. The UI never blocks: every heavy step runs on a thread and
//! reports back through a channel.

use crate::config::{Provider, Settings};
use crate::series::{Episode, Memory, Series};
use crate::{asr, diar, llm, local, media, subs, translate};
use anyhow::{anyhow, Result};
use crossbeam_channel::Sender;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub enum Event {
    Progress(f32, String),
    Episode(Episode),
    Memory(Memory),
    Done(String),
    Error(String),
    Downloaded(String, PathBuf),
    DownloadProgress(String, f32),
    DownloadFailed(String, String),
    ProviderTest(usize, Result<String, String>),
    Models(usize, Result<Vec<String>, String>),
    ProxyTest(Result<String, String>),
    /// PC check: snapshot, and the selected episode's (id, length in minutes).
    Readiness(crate::hw::Snapshot, Option<(String, f32)>),
    /// Measured speed of an engine: seconds of audio per second of work.
    Speed(crate::config::Engine, f32),
    DataMoveProgress(f32),
    DataMoved(Result<PathBuf, String>),
    /// Online check of a glossary card (term, result).
    TermInfo(String, Result<crate::series::TermInfo, String>),
    TermExamples(String, Result<Vec<crate::series::Example>, String>),
    Kinds(Result<std::collections::HashMap<String, String>, String>),
}

#[derive(Clone)]
pub struct Ctx {
    pub tx: Sender<Event>,
    pub repaint: eframe::egui::Context,
    pub cancel: Arc<AtomicBool>,
    pub pause: Arc<AtomicBool>,
}

impl Ctx {
    pub fn send(&self, e: Event) {
        let _ = self.tx.send(e);
        self.repaint.request_repaint();
    }
    fn progress(&self, f: f32, msg: impl Into<String>) {
        self.send(Event::Progress(f, msg.into()));
    }
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }
}

fn finish(ctx: &Ctx, r: Result<String>) {
    match r {
        Ok(m) => ctx.send(Event::Done(m)),
        Err(e) => ctx.send(Event::Error(format!("{e:#}"))),
    }
}

/// Audio/video/SRT -> Spanish cues (+ speakers). Resumes a stopped transcription.
pub fn process(ctx: Ctx, settings: Settings, series_id: String, mut ep: Episode) {
    std::thread::spawn(move || {
        let r = (|| -> Result<String> {
            let series = Series::open(&series_id).ok_or_else(|| anyhow!("series not found"))?;
            let src = PathBuf::from(&ep.source);
            let ext = src.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
            if ext == "srt" {
                let text = std::fs::read_to_string(&src)?;
                ep.cues = subs::parse_srt(&text);
                ep.translated_upto = 0;
                ep.asr_complete = true;
                series.save_episode(&ep);
                ctx.send(Event::Episode(ep.clone()));
                return Ok(format!("Imported {} lines from SRT", ep.cues.len()));
            }
            asr::engine_ready(&settings).map_err(|e| anyhow!(e))?;
            let ff = media::find_ffmpeg(&settings.ffmpeg_path)
                .ok_or_else(|| anyhow!("ffmpeg.exe not found. Put it next to Subtitulo.exe or set its path in Settings."))?;

            let audio = series.audio_dir().join(format!("{}.opus", ep.id));
            if !audio.exists() {
                ctx.progress(0.01, "Extracting compressed audio…");
                media::extract_opus(&ff, &src, &audio, settings.opus_kbps)?;
            }
            ep.audio = audio.to_string_lossy().to_string();
            ctx.progress(0.02, "Decoding audio…");
            let samples = media::decode_pcm(&ff, &audio)?;
            let minutes = samples.len() as f32 / 16000.0 / 60.0;
            if ctx.cancelled() {
                return Err(anyhow!("Cancelled"));
            }

            // fresh start unless we're resuming a stopped job
            if !ep.resumable() {
                ep.cues.clear();
                ep.asr_done_ms = 0;
                ep.asr_complete = false;
                ep.translated_upto = 0;
                ep.in_memory = false;
            }
            let resumed_at = ep.asr_done_ms;
            series.save_episode(&ep);
            ctx.send(Event::Episode(ep.clone()));

            let diar_on = settings.diarize && diar::available();
            let asr_share = if diar_on { 0.85 } else { 0.98 };
            let engine = match settings.engine {
                crate::config::Engine::Parakeet => "Parakeet",
                crate::config::Engine::Whisper => "Whisper",
            };
            ctx.progress(0.02, format!("Loading {engine} ({minutes:.0} min of audio)…"));
            let t_asr = std::time::Instant::now();
            let audio_left = (samples.len() as f32 / 16000.0 - resumed_at as f32 / 1000.0).max(0.0);
            let c3 = ctx.clone();
            {
                let ep_ref = &mut ep;
                let series_ref = &series;
                let ctx_ref = &ctx;
                asr::transcribe(asr::AsrJob {
                    settings: &settings,
                    samples: &samples,
                    start_ms: resumed_at,
                    prompt: series.asr_prompt(),
                    cancel: ctx.cancel.clone(),
                    pause: ctx.pause.clone(),
                    on_chunk: Box::new(move |cues, done_ms, frac| {
                        ep_ref.cues.extend(cues);
                        ep_ref.asr_done_ms = done_ms.max(1);
                        series_ref.save_episode(ep_ref);
                        ctx_ref.send(Event::Episode(ep_ref.clone()));
                        ctx_ref.progress(0.02 + frac * asr_share, format!("Transcribing with {engine}… {:.0}% ({} lines)", frac * 100.0, ep_ref.cues.len()));
                    }),
                    on_progress: std::sync::Arc::new(move |f| {
                        if !c3.pause.load(Ordering::Relaxed) {
                            c3.send(Event::Progress(0.02 + f * asr_share, format!("Transcribing with {engine}… {:.0}%", f * 100.0)));
                        }
                    }),
                })?;
            }
            ep.cues.sort_by_key(|c| c.start_ms);
            if audio_left > 120.0 {
                ctx.send(Event::Speed(settings.engine, audio_left / t_asr.elapsed().as_secs_f32().max(1.0)));
            }
            ep.asr_complete = true;
            series.save_episode(&ep);
            ctx.send(Event::Episode(ep.clone()));

            if diar_on && !ctx.cancelled() {
                ctx.progress(0.88, "Detecting speakers…");
                let c2 = ctx.clone();
                match diar::diarize(&settings, &samples, move |p| c2.progress(0.88 + p as f32 / 100.0 * 0.11, format!("Detecting speakers… {p}%"))) {
                    Ok(turns) if !turns.is_empty() => {
                        diar::assign(&mut ep.cues, &turns);
                        series.save_episode(&ep);
                        ctx.send(Event::Episode(ep.clone()));
                    }
                    Ok(_) => {}
                    Err(e) => ctx.progress(0.99, format!("Speaker detection skipped: {e}")),
                }
            }
            Ok(format!("Transcribed {} lines", ep.cues.len()))
        })();
        let r = r.map_err(|e| {
            if format!("{e}") == "Cancelled" {
                anyhow!("Stopped. Progress is saved — press Transcribe to continue from where it stopped.")
            } else {
                e
            }
        });
        finish(&ctx, r);
    });
}

/// Speakers only: run diarization on an episode that is already transcribed,
/// reusing its saved audio. The text is left as it is.
pub fn detect_speakers(ctx: Ctx, settings: Settings, series_id: String, mut ep: Episode) {
    std::thread::spawn(move || {
        let r = (|| -> Result<String> {
            let series = Series::open(&series_id).ok_or_else(|| anyhow!("series not found"))?;
            if ep.cues.is_empty() {
                return Err(anyhow!("Transcribe the episode first."));
            }
            let ff = media::find_ffmpeg(&settings.ffmpeg_path)
                .ok_or_else(|| anyhow!("ffmpeg.exe not found. Put it next to Subtitulo.exe or set its path in Settings."))?;
            let src = if !ep.audio.is_empty() && Path::new(&ep.audio).exists() { PathBuf::from(&ep.audio) } else { PathBuf::from(&ep.source) };
            if !src.exists() {
                return Err(anyhow!("Can't find the audio or the video file of this episode ({}).", src.display()));
            }
            ctx.progress(0.02, "Decoding audio…");
            let samples = media::decode_pcm(&ff, &src)?;
            ctx.progress(0.05, "Detecting speakers…");
            let c2 = ctx.clone();
            let turns = diar::diarize(&settings, &samples, move |p| c2.progress(0.05 + p as f32 / 100.0 * 0.94, format!("Detecting speakers… {p}%")))?;
            drop(samples);
            if turns.is_empty() {
                return Err(anyhow!("No speakers found in this audio."));
            }
            diar::assign(&mut ep.cues, &turns);
            series.save_episode(&ep);
            ctx.send(Event::Episode(ep.clone()));
            let n = ep.cues.iter().map(|c| c.speaker.clone()).collect::<std::collections::HashSet<_>>().len();
            Ok(format!("Found {n} voices. Name them in the Speakers tab."))
        })();
        finish(&ctx, r);
    });
}

/// Translate the rest of the episode, then fold it into the story memory.
/// Online keys first; when none is left, the offline Hy-MT3 model takes over.
pub fn translate(ctx: Ctx, settings: Settings, series_id: String, mut ep: Episode, update_memory_after: bool) {
    std::thread::spawn(move || {
        // Measure the real round trip to the AI server every 15 s while translating.
        let stop_ping = Arc::new(AtomicBool::new(false));
        {
            let stop = stop_ping.clone();
            let repaint = ctx.repaint.clone();
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(2));
                while !stop.load(Ordering::Relaxed) {
                    llm::ping_now();
                    repaint.request_repaint();
                    for _ in 0..30 {
                        if stop.load(Ordering::Relaxed) {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(500));
                    }
                }
            });
        }
        let r = (|| -> Result<String> {
            let mut series = Series::open(&series_id).ok_or_else(|| anyhow!("series not found"))?;
            let mut pool = llm::Pool::new(&settings.providers, settings.rotation);
            let local_ok = settings.local_mt_enabled && local::model_ready(&settings);
            if pool.is_empty() && !local_ok {
                return Err(anyhow!("No AI provider configured. Add one in Settings -> AI providers, or download the offline model."));
            }
            let mut offline = pool.is_empty();
            let total = ep.cues.len();
            let chunk = settings.chunk_lines.clamp(5, 100);
            let mem_text = series.memory_text(6);
            let mut terms = Vec::new();
            let mut i = ep.translated_upto.min(total);
            while i < total {
                if ctx.cancelled() {
                    return Err(anyhow!("Paused at line {i}. Press Translate to continue."));
                }
                while ctx.pause.load(Ordering::Relaxed) && !ctx.cancelled() {
                    std::thread::sleep(std::time::Duration::from_millis(150));
                }
                if offline {
                    let to = (i + 6).min(total);
                    ctx.progress(i as f32 / total as f32, format!("Translating {}–{} of {total} offline (Hy-MT3, CPU)…", i + 1, to));
                    let lines: Vec<String> = ep.cues[i..to].iter().map(|c| c.text.clone()).collect();
                    let out = local::translate_lines(&settings, &lines)?;
                    for (k, t) in out.into_iter().enumerate() {
                        ep.cues[i + k].translation = t;
                    }
                    i = to;
                } else {
                    let to = (i + chunk).min(total);
                    ctx.progress(i as f32 / total as f32, format!("Translating {}–{} of {total} via {}", i + 1, to, pool.current_label()));
                    llm::set_chunk(Some((i, to, total)));
                    let res = translate::translate_chunk(&mut pool, &settings, &mem_text, &mut ep, i, to, &mut terms);
                    llm::set_chunk(None);
                    match res {
                        Ok(()) => i = to,
                        Err(e) if local_ok && pool.all_exhausted() => {
                            ctx.progress(i as f32 / total as f32, format!("All online keys used up ({e}). Switching to offline translation…"));
                            offline = true;
                            continue;
                        }
                        Err(e) => return Err(e),
                    }
                }
                ep.translated_upto = i;
                series.save_episode(&ep);
                ctx.send(Event::Episode(ep.clone()));
            }
            local::stop();
            translate::merge_terms(&mut series.memory, terms);
            series.save_memory();
            ctx.send(Event::Memory(series.memory.clone()));
            if update_memory_after && !ep.in_memory && !offline {
                ctx.progress(0.99, "Updating story memory (summary, characters, slang)…");
                let mem_text = series.memory_text(6);
                translate::update_memory(&mut pool, &settings, &mem_text, &mut series.memory, &mut ep)?;
                ep.in_memory = true;
                series.save_memory();
                series.save_episode(&ep);
                ctx.send(Event::Memory(series.memory.clone()));
                ctx.send(Event::Episode(ep.clone()));
            }
            Ok(if offline {
                format!("Translated {total} lines (offline model; story memory needs an online key)")
            } else {
                format!("Translated {total} lines")
            })
        })();
        local::stop();
        stop_ping.store(true, Ordering::Relaxed);
        llm::set_chunk(None);
        finish(&ctx, r);
    });
}

pub fn update_memory(ctx: Ctx, settings: Settings, series_id: String, mut ep: Episode) {
    std::thread::spawn(move || {
        let r = (|| -> Result<String> {
            let mut series = Series::open(&series_id).ok_or_else(|| anyhow!("series not found"))?;
            let mut pool = llm::Pool::new(&settings.providers, settings.rotation);
            ctx.progress(0.5, "Updating story memory…");
            let mem_text = series.memory_text(6);
            translate::update_memory(&mut pool, &settings, &mem_text, &mut series.memory, &mut ep)?;
            ep.in_memory = true;
            series.save_memory();
            series.save_episode(&ep);
            ctx.send(Event::Memory(series.memory.clone()));
            ctx.send(Event::Episode(ep.clone()));
            Ok("Story memory updated".into())
        })();
        finish(&ctx, r);
    });
}

/// Check the PC (CPU load, RAM, battery, disk) and the episode length, in the background.
pub fn check_ready(ctx: Ctx, settings: Settings, ep: Option<Episode>) {
    std::thread::spawn(move || {
        let snap = crate::hw::snapshot(&crate::config::data_dir());
        let len = ep.and_then(|e| {
            let ff = media::find_ffmpeg(&settings.ffmpeg_path)?;
            let src = if !e.audio.is_empty() && Path::new(&e.audio).exists() { PathBuf::from(&e.audio) } else { PathBuf::from(&e.source) };
            media::probe_minutes(&ff, &src).map(|m| (e.id, m))
        });
        ctx.send(Event::Readiness(snap, len));
    });
}

/// Move the whole data folder (models, audio, episodes, settings) to `to`,
/// point data-location.txt at it, then delete the old copy.
pub fn move_data(ctx: Ctx, settings: Settings, to: PathBuf) {
    std::thread::spawn(move || {
        let r = (|| -> Result<PathBuf> {
            let from = crate::config::data_dir();
            let to = if to.file_name().map(|n| n.to_string_lossy().to_lowercase().contains("subtitulo")).unwrap_or(false) { to } else { to.join("Subtitulo-data") };
            if to.starts_with(&from) {
                return Err(anyhow!("Pick a folder outside the current data folder."));
            }
            std::fs::create_dir_all(&to)?;
            let loc = crate::config::location_file().ok_or_else(|| anyhow!("can't find the program folder"))?;
            // can we write the pointer file? (fails if the app sits in Program Files)
            std::fs::write(&loc, from.to_string_lossy().as_bytes())
                .map_err(|e| anyhow!("Can't write {} ({e}). Move the Subtitulo folder out of Program Files first.", loc.display()))?;
            let mut files = Vec::new();
            walk(&from, &mut files);
            let total: u64 = files.iter().map(|(_, n)| *n).sum::<u64>().max(1);
            let mut done = 0u64;
            for (f, n) in &files {
                let rel = f.strip_prefix(&from)?;
                if rel.starts_with("tmp") {
                    continue;
                }
                let dest = to.join(rel);
                if let Some(p) = dest.parent() {
                    std::fs::create_dir_all(p)?;
                }
                std::fs::copy(f, &dest)?;
                done += n;
                ctx.send(Event::DataMoveProgress(done as f32 / total as f32));
            }
            // settings: re-point model paths that lived in the old folder
            let old = from.to_string_lossy().to_string();
            let new = to.to_string_lossy().to_string();
            let mut s = settings;
            for f in [&mut s.parakeet_dir, &mut s.silero_onnx, &mut s.whisper_model, &mut s.vad_model, &mut s.seg_model, &mut s.emb_model, &mut s.local_mt_model] {
                if f.starts_with(&old) {
                    *f = f.replacen(&old, &new, 1);
                }
            }
            std::fs::write(to.join("settings.json"), serde_json::to_string_pretty(&s)?)?;
            // fix stored audio paths of episodes
            let mut eps = Vec::new();
            walk(&to.join("series"), &mut eps);
            for (f, _) in eps {
                if f.extension().map(|e| e == "json").unwrap_or(false) {
                    if let Ok(t) = std::fs::read_to_string(&f) {
                        let esc_old = serde_json::to_string(&old)?.trim_matches('"').to_string();
                        let esc_new = serde_json::to_string(&new)?.trim_matches('"').to_string();
                        if t.contains(&esc_old) {
                            let _ = std::fs::write(&f, t.replace(&esc_old, &esc_new));
                        }
                    }
                }
            }
            // only now switch over, then free the old place
            std::fs::write(&loc, to.to_string_lossy().as_bytes())?;
            let _ = std::fs::remove_dir_all(&from);
            Ok(to)
        })();
        ctx.send(Event::DataMoved(r.map_err(|e| format!("{e:#}"))));
    });
}

fn walk(dir: &Path, out: &mut Vec<(PathBuf, u64)>) {
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let p = e.path();
            if p.is_dir() {
                walk(&p, out);
            } else {
                let n = e.metadata().map(|m| m.len()).unwrap_or(0);
                out.push((p, n));
            }
        }
    }
}

pub fn fetch_models(ctx: Ctx, idx: usize, p: Provider) {
    std::thread::spawn(move || {
        let r = llm::fetch_models(&p).map_err(|e| format!("{e:#}"));
        ctx.send(Event::Models(idx, r));
    });
}

pub fn test_proxy(ctx: Ctx) {
    std::thread::spawn(move || {
        let r = llm::test_proxy().map_err(|e| format!("{e:#}"));
        ctx.send(Event::ProxyTest(r));
    });
}

pub fn test_provider(ctx: Ctx, idx: usize, p: Provider) {
    std::thread::spawn(move || {
        let r = llm::test_provider(&p).map_err(|e| format!("{e:#}"));
        ctx.send(Event::ProviderTest(idx, r));
    });
}

pub fn download(ctx: Ctx, label: String, url: String, dest: PathBuf) {
    std::thread::spawn(move || {
        match download_file(&ctx, &label, &url, &dest) {
            Ok(()) => ctx.send(Event::Downloaded(label, dest)),
            Err(e) => ctx.send(Event::DownloadFailed(label, format!("{e:#}"))),
        }
    });
}

/// Several files that form one model (e.g. Parakeet). Progress is weighted by size.
pub fn download_many(ctx: Ctx, label: String, files: Vec<(String, PathBuf, u64)>, folder: PathBuf) {
    std::thread::spawn(move || {
        let total: u64 = files.iter().map(|f| f.2).sum::<u64>().max(1);
        let mut done = 0u64;
        for (url, dest, mb) in &files {
            if !dest.exists() {
                let sub = Ctx { tx: ctx.tx.clone(), repaint: ctx.repaint.clone(), cancel: ctx.cancel.clone(), pause: ctx.pause.clone() };
                let (tx2, rx2) = crossbeam_channel::unbounded();
                let fwd = Ctx { tx: tx2, ..sub };
                let lab = label.clone();
                let ctx2 = ctx.clone();
                let base = done;
                let mb = *mb;
                let h = std::thread::spawn(move || {
                    for ev in rx2 {
                        if let Event::DownloadProgress(_, p) = ev {
                            ctx2.send(Event::DownloadProgress(lab.clone(), (base as f32 + p * mb as f32) / total as f32));
                        }
                    }
                });
                let r = download_file(&fwd, &label, url, dest);
                drop(fwd);
                let _ = h.join();
                if let Err(e) = r {
                    ctx.send(Event::DownloadFailed(label, format!("{e:#}")));
                    return;
                }
            }
            done += mb;
        }
        ctx.send(Event::Downloaded(label, folder));
    });
}

fn download_file(ctx: &Ctx, label: &str, url: &str, dest: &Path) -> Result<()> {
    let agent = crate::net::download_agent();
    let resp = agent.get(url).call()?;
    if resp.status().as_u16() >= 400 {
        anyhow::bail!("server answered HTTP {}", resp.status().as_u16());
    }
    let total: u64 = resp.headers().get("content-length").and_then(|v| v.to_str().ok()).and_then(|v| v.parse().ok()).unwrap_or(0);
    let tmp = dest.with_extension("part");
    let mut f = std::fs::File::create(&tmp)?;
    let mut reader = resp.into_body().into_reader();
    let mut buf = vec![0u8; 1 << 16];
    let mut done: u64 = 0;
    let mut last = 0.0f32;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        f.write_all(&buf[..n])?;
        done += n as u64;
        if total > 0 {
            let p = done as f32 / total as f32;
            if p - last > 0.005 {
                last = p;
                ctx.send(Event::DownloadProgress(label.to_string(), p));
            }
        }
    }
    f.flush()?;
    drop(f);
    std::fs::rename(&tmp, dest)?;
    Ok(())
}

/// Glossary card: online check (Wiktionary, Tatoeba, series lines, frequency, AI summary).
pub fn lookup_term(ctx: Ctx, settings: Settings, series_id: String, term: String, meaning: String) {
    std::thread::spawn(move || {
        let r = crate::lookup::check(&settings, &series_id, &term, &meaning).map_err(|e| e.to_string());
        ctx.send(Event::TermInfo(term, r));
    });
}

pub fn more_examples(ctx: Ctx, settings: Settings, term: String, have: usize) {
    std::thread::spawn(move || {
        let r = crate::lookup::more_examples(&settings, &term, have).map_err(|e| e.to_string());
        ctx.send(Event::TermExamples(term, r));
    });
}

pub fn classify_terms(ctx: Ctx, settings: Settings, terms: Vec<(String, String)>) {
    std::thread::spawn(move || {
        let mut all = std::collections::HashMap::new();
        let mut err = None;
        for chunk in terms.chunks(80) {
            match crate::lookup::classify(&settings, chunk) {
                Ok(m) => all.extend(m),
                Err(e) => err = Some(e.to_string()),
            }
        }
        ctx.send(Event::Kinds(if all.is_empty() { Err(err.unwrap_or_else(|| "nothing returned".into())) } else { Ok(all) }));
    });
}
