//! Offline speaker diarization (who speaks when) with sherpa-onnx.
//! Labels are per-episode (S1, S2…); the user names them once and the names
//! carry into series-wide character stats.

use crate::config::Settings;
use crate::subs::Cue;
use anyhow::Result;

#[derive(Clone, Debug)]
pub struct Turn {
    pub start: f32,
    pub end: f32,
    pub speaker: i32,
}

#[cfg(feature = "diarize")]
pub fn diarize(s: &Settings, samples: &[f32], progress: impl FnMut(i32) + Send + 'static) -> Result<Vec<Turn>> {
    use anyhow::anyhow;
    use sherpa_rs::diarize::{Diarize, DiarizeConfig};
    if !std::path::Path::new(&s.seg_model).exists() || !std::path::Path::new(&s.emb_model).exists() {
        return Err(anyhow!("Diarization models missing. Download them in Settings."));
    }
    let cfg = DiarizeConfig {
        num_clusters: Some(if s.num_speakers > 0 { s.num_speakers } else { -1 }),
        threshold: Some(s.diar_threshold),
        min_duration_on: Some(0.3),
        min_duration_off: Some(0.5),
        provider: Some("cpu".into()),
        debug: false,
    };
    let mut d = Diarize::new(&s.seg_model, &s.emb_model, cfg).map_err(|e| anyhow!("{e}"))?;
    // sherpa's callback must be Fn, so keep the FnMut progress behind a Mutex.
    let progress = std::sync::Mutex::new(progress);
    let segs = d
        .compute(
            samples.to_vec(),
            Some(Box::new(move |done: i32, total: i32| {
                if total > 0 {
                    if let Ok(mut p) = progress.lock() {
                        (*p)(done * 100 / total);
                    }
                }
                0
            })),
        )
        .map_err(|e| anyhow!("{e}"))?;
    Ok(segs.into_iter().map(|x| Turn { start: x.start, end: x.end, speaker: x.speaker }).collect())
}

#[cfg(not(feature = "diarize"))]
pub fn diarize(_s: &Settings, _samples: &[f32], _progress: impl FnMut(i32) + Send + 'static) -> Result<Vec<Turn>> {
    Err(anyhow::anyhow!("This build was compiled without speaker diarization."))
}

pub fn available() -> bool {
    cfg!(feature = "diarize")
}

/// Give every cue the speaker whose turn overlaps it most.
pub fn assign(cues: &mut [Cue], turns: &[Turn]) {
    for c in cues.iter_mut() {
        let (a, b) = (c.start_ms as f32 / 1000.0, c.end_ms as f32 / 1000.0);
        let mut best: Option<(f32, i32)> = None;
        for t in turns {
            let ov = (b.min(t.end) - a.max(t.start)).max(0.0);
            if ov > 0.0 && best.map(|(o, _)| ov > o).unwrap_or(true) {
                best = Some((ov, t.speaker));
            }
        }
        if best.is_none() {
            // nearest turn
            let mid = (a + b) / 2.0;
            best = turns
                .iter()
                .map(|t| ((t.start - mid).abs().min((t.end - mid).abs()), t.speaker))
                .min_by(|x, y| x.0.partial_cmp(&y.0).unwrap())
                .map(|(d, s)| (-d, s));
        }
        if let Some((_, spk)) = best {
            c.speaker = format!("S{}", spk + 1);
        }
    }
}
