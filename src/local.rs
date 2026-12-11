//! Offline translation with Tencent Hy-MT3 (1.8B, GGUF) run by llama.cpp's llama-server.
//!
//! It is only a fallback: used when no online key is left (or none is configured).
//! The server is started on demand on the CPU (no GPU), with few threads and low
//! priority, and is shut down as soon as the translation job ends to free the RAM.

use crate::config::Settings;
use anyhow::{anyhow, bail, Result};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

const PORT: u16 = 38517;
static SERVER: Mutex<Option<Child>> = Mutex::new(None);

pub fn model_ready(s: &Settings) -> bool {
    !s.local_mt_model.is_empty() && Path::new(&s.local_mt_model).exists() && find_server(s).is_some()
}

pub fn find_server(s: &Settings) -> Option<PathBuf> {
    let name = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    let mut c: Vec<PathBuf> = vec![];
    if !s.llama_server.trim().is_empty() {
        c.push(PathBuf::from(s.llama_server.trim()));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(d) = exe.parent() {
            c.push(d.join("llama").join(name));
            c.push(d.join(name));
        }
    }
    c.into_iter().find(|p| p.exists())
}

fn agent(timeout: u64) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout)))
        .http_status_as_error(false)
        .build()
        .into()
}

fn healthy() -> bool {
    agent(3)
        .get(&format!("http://127.0.0.1:{PORT}/health"))
        .call()
        .map(|r| r.status().as_u16() == 200)
        .unwrap_or(false)
}

/// Start llama-server if it is not running yet.
pub fn ensure(s: &Settings) -> Result<()> {
    let mut g = SERVER.lock().unwrap();
    if let Some(ch) = g.as_mut() {
        if ch.try_wait().ok().flatten().is_none() && healthy() {
            return Ok(());
        }
    }
    let exe = find_server(s).ok_or_else(|| anyhow!("llama-server not found (it ships in the 'llama' folder next to Subtitulo.exe)."))?;
    if !Path::new(&s.local_mt_model).exists() {
        bail!("Offline translation model not downloaded (Settings → Offline translation).");
    }
    let child = crate::hw::command(&exe)
        .args(["-m", &s.local_mt_model])
        .args(["-t", &s.local_mt_threads.max(1).to_string()])
        .args(["-tb", &s.local_mt_threads.max(1).to_string()])
        .args(["-c", "4096", "-np", "1", "-ngl", "0", "--no-webui"])
        .args(["--host", "127.0.0.1", "--port", &PORT.to_string()])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| anyhow!("could not start llama-server: {e}"))?;
    *g = Some(child);
    let t0 = Instant::now();
    while t0.elapsed() < Duration::from_secs(180) {
        if healthy() {
            return Ok(());
        }
        if let Some(ch) = g.as_mut() {
            if let Ok(Some(st)) = ch.try_wait() {
                *g = None;
                bail!("llama-server exited ({st}). Not enough RAM, or the model file is damaged.");
            }
        }
        std::thread::sleep(Duration::from_millis(500));
    }
    bail!("llama-server did not start in time")
}

/// Stop the server and free its memory.
pub fn stop() {
    if let Some(mut ch) = SERVER.lock().unwrap().take() {
        let _ = ch.kill();
        let _ = ch.wait();
    }
}

fn lang_name(target: &str) -> String {
    // "Persian (فارسی)" → "Persian"
    target.split('(').next().unwrap_or(target).trim().to_string()
}

fn ask(prompt: &str) -> Result<String> {
    let body = json!({
        "messages": [{"role": "user", "content": prompt}],
        // recommended sampling for Hy-MT3 1.8B / 7B
        "temperature": 0.7, "top_p": 0.6, "top_k": 20, "repeat_penalty": 1.05,
        "max_tokens": 1024
    });
    let mut r = agent(600)
        .post(&format!("http://127.0.0.1:{PORT}/v1/chat/completions"))
        .header("Content-Type", "application/json")
        .send_json(&body)
        .map_err(|e| anyhow!("offline model: {e}"))?;
    let txt = r.body_mut().read_to_string()?;
    let v: Value = serde_json::from_str(&txt)?;
    v["choices"][0]["message"]["content"]
        .as_str()
        .map(|s| s.trim().to_string())
        .ok_or_else(|| anyhow!("offline model gave no answer"))
}

const SEP: &str = "|||";

/// Translate a few subtitle lines. Tries them together (keeps context between lines);
/// if the model drops or adds lines, falls back to one line at a time.
pub fn translate_lines(s: &Settings, lines: &[String]) -> Result<Vec<String>> {
    ensure(s)?;
    let lang = lang_name(&s.target_lang);
    let joined = lines.iter().map(|l| l.replace(SEP, " ")).collect::<Vec<_>>().join(&format!("\n{SEP}\n"));
    let prompt = format!(
        "Please accurately translate the following text into {lang}.\nYou must retain the exact same number of delimiters ({SEP}) in the translation. Strictly do not omit, escape, or translate these symbols, and pay close attention to their placement.\n\n{joined}"
    );
    if lines.len() > 1 {
        if let Ok(out) = ask(&prompt) {
            let parts: Vec<String> = out.split(SEP).map(|p| p.trim().to_string()).collect();
            if parts.len() == lines.len() && parts.iter().all(|p| !p.is_empty()) {
                return Ok(parts);
            }
        }
    }
    lines
        .iter()
        .map(|l| {
            ask(&format!(
                "Translate the following text into {lang}. Note that you should only output the translated result without any additional explanation:\n\n{l}"
            ))
        })
        .collect()
}
