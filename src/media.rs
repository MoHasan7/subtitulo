//! Audio handling through ffmpeg: compress any audio/video to a small speech-quality
//! Opus file, then decode it to the 16 kHz mono f32 PCM that Whisper expects.

use anyhow::{anyhow, bail, Context, Result};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};


fn command(exe: &Path) -> Command {
    crate::hw::command(exe)
}

/// Find ffmpeg: explicit setting, next to our exe, then PATH.
pub fn find_ffmpeg(configured: &str) -> Option<PathBuf> {
    let name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    let mut candidates: Vec<PathBuf> = Vec::new();
    if !configured.trim().is_empty() {
        candidates.push(PathBuf::from(configured.trim()));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(name));
            candidates.push(dir.join("ffmpeg").join("bin").join(name));
        }
    }
    candidates.push(PathBuf::from(name)); // PATH lookup
    candidates.into_iter().find(|p| {
        command(p).arg("-version").stdout(Stdio::null()).stderr(Stdio::null()).status().map(|s| s.success()).unwrap_or(false)
    })
}

/// Extract speech-quality mono Opus (16 kHz, ~24 kbps ≈ 10 MB per hour).
pub fn extract_opus(ffmpeg: &Path, input: &Path, out: &Path, kbps: u32) -> Result<()> {
    let status = command(ffmpeg)
        .args(["-y", "-hide_banner", "-loglevel", "error", "-threads", "1", "-i"])
        .arg(input)
        .args(["-threads", "1", "-vn", "-sn", "-dn", "-ac", "1", "-ar", "16000", "-c:a", "libopus", "-application", "voip"])
        .arg("-b:a")
        .arg(format!("{kbps}k"))
        .arg(out)
        .stdin(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .context("could not start ffmpeg")?;
    if !status.status.success() {
        bail!("ffmpeg failed: {}", String::from_utf8_lossy(&status.stderr));
    }
    Ok(())
}

/// Length of a media file in minutes (parsed from ffmpeg's "Duration:" line).
pub fn probe_minutes(ffmpeg: &Path, input: &Path) -> Option<f32> {
    let out = command(ffmpeg).args(["-hide_banner", "-i"]).arg(input).stdin(Stdio::null()).output().ok()?;
    let err = String::from_utf8_lossy(&out.stderr);
    let d = err.split("Duration: ").nth(1)?.split(',').next()?.trim().to_string();
    let p: Vec<f32> = d.split(':').filter_map(|x| x.parse().ok()).collect();
    (p.len() == 3).then(|| p[0] * 60.0 + p[1] + p[2] / 60.0)
}

/// Decode any audio to 16 kHz mono f32 samples.
pub fn decode_pcm(ffmpeg: &Path, input: &Path) -> Result<Vec<f32>> {
    let mut child = command(ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-threads", "1", "-i"])
        .arg(input)
        .args(["-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .context("could not start ffmpeg")?;
    let mut bytes = Vec::new();
    child.stdout.take().ok_or_else(|| anyhow!("no ffmpeg stdout"))?.read_to_end(&mut bytes)?;
    let st = child.wait()?;
    if !st.success() || bytes.is_empty() {
        bail!("ffmpeg could not decode {}", input.display());
    }
    Ok(bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}
