//! AI providers (OpenAI-compatible, Gemini, Anthropic) with automatic rotation:
//! when a key runs out of quota, hits a rate limit or is rejected, the next one is used.

use crate::config::{Provider, ProviderKind, Rotation};
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::time::{Duration, Instant};

#[derive(Debug)]
enum CallError {
    /// Quota exhausted / billing / invalid key: skip this slot for the session.
    Dead(String),
    /// Rate limit: skip for a while.
    Cooldown(String, Duration),
    /// Network / 5xx: try another slot.
    Transient(String),
}

struct Slot {
    provider: Provider,
    key: String,
    dead: bool,
    until: Option<Instant>,
}

pub struct Pool {
    slots: Vec<Slot>,
    cur: usize,
    rotation: Rotation,
    agent: ureq::Agent,
    pub log: Vec<String>,
}

impl Pool {
    pub fn new(providers: &[Provider], rotation: Rotation) -> Self {
        let mut slots = Vec::new();
        for p in providers.iter().filter(|p| p.enabled) {
            let keys = p.key_list();
            if keys.is_empty() {
                // keyless local servers (Ollama, LM Studio)
                if p.kind == ProviderKind::OpenAiCompatible {
                    slots.push(Slot { provider: p.clone(), key: String::new(), dead: false, until: None });
                }
            }
            for k in keys {
                slots.push(Slot { provider: p.clone(), key: k, dead: false, until: None });
            }
        }
        let agent = crate::net::api_agent(180);
        Self { slots, cur: 0, rotation, agent, log: vec![] }
    }

    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Every key is disabled (quota / auth). Rate-limited keys don't count: they come back.
    pub fn all_exhausted(&self) -> bool {
        self.slots.iter().all(|s| s.dead)
    }

    /// Send a system + user prompt, get the text reply. Rotates across slots on failure.
    pub fn complete(&mut self, system: &str, user: &str, want_json: bool) -> Result<String> {
        if self.slots.is_empty() {
            return Err(anyhow!("No AI provider configured. Add one in Settings → AI providers."));
        }
        let n = self.slots.len();
        let mut transient_tries = 0;
        loop {
            // pick the next usable slot starting at cur
            let now = Instant::now();
            let pick = (0..n).map(|o| (self.cur + o) % n).find(|&i| {
                let s = &self.slots[i];
                !s.dead && s.until.map(|u| u <= now).unwrap_or(true)
            });
            let Some(i) = pick else {
                // everything is cooling down? wait for the soonest, unless all dead
                let soonest = self.slots.iter().filter(|s| !s.dead).filter_map(|s| s.until).min();
                match soonest {
                    Some(t) => {
                        let wait = t.saturating_duration_since(now).min(Duration::from_secs(90));
                        self.log.push(format!("All keys rate-limited, waiting {}s…", wait.as_secs()));
                        std::thread::sleep(wait);
                        continue;
                    }
                    None => return Err(anyhow!("All AI keys are exhausted or rejected.\n{}", self.log.join("\n"))),
                }
            };
            self.cur = i;
            let res = {
                let s = &self.slots[i];
                call(&self.agent, &s.provider, &s.key, system, user, want_json)
            };
            let label = self.label(i);
            match res {
                Ok(text) => {
                    if self.rotation == Rotation::RoundRobin {
                        self.cur = (i + 1) % n;
                    }
                    return Ok(text);
                }
                Err(CallError::Dead(m)) => {
                    self.log.push(format!("{label}: disabled ({m})"));
                    self.slots[i].dead = true;
                    self.cur = (i + 1) % n;
                }
                Err(CallError::Cooldown(m, d)) => {
                    self.log.push(format!("{label}: rate-limited for {}s ({m})", d.as_secs()));
                    self.slots[i].until = Some(Instant::now() + d);
                    self.cur = (i + 1) % n;
                }
                Err(CallError::Transient(m)) => {
                    self.log.push(format!("{label}: error ({m})"));
                    transient_tries += 1;
                    if transient_tries > n * 2 + 2 {
                        return Err(anyhow!("AI requests keep failing: {m}"));
                    }
                    self.slots[i].until = Some(Instant::now() + Duration::from_secs(5));
                    self.cur = (i + 1) % n;
                }
            }
        }
    }

    pub fn label(&self, i: usize) -> String {
        let s = &self.slots[i];
        let tail: String = s.key.chars().rev().take(4).collect::<Vec<_>>().into_iter().rev().collect();
        format!("{} / {} (…{})", s.provider.name, s.provider.model, tail)
    }

    pub fn current_label(&self) -> String {
        if self.slots.is_empty() { String::new() } else { self.label(self.cur.min(self.slots.len() - 1)) }
    }
}

fn classify(status: u16, body: &str) -> CallError {
    let b = body.to_lowercase();
    let short: String = body.chars().take(200).collect();
    let quota_words = ["insufficient_quota", "quota", "billing", "credit", "balance", "exceeded your current", "payment"];
    match status {
        401 | 403 => CallError::Dead(format!("HTTP {status}: {short}")),
        402 => CallError::Dead(format!("HTTP 402: {short}")),
        429 => {
            // Gemini & OpenAI use 429 for both rate limits and exhausted quotas.
            let daily = b.contains("per day") || b.contains("perday") || b.contains("insufficient_quota") || b.contains("billing");
            if daily {
                CallError::Dead(format!("quota exhausted: {short}"))
            } else {
                CallError::Cooldown(short, Duration::from_secs(60))
            }
        }
        400 if quota_words.iter().any(|w| b.contains(w)) => CallError::Dead(short),
        400 | 404 | 422 => CallError::Dead(format!("HTTP {status} (check model name / URL): {short}")),
        _ => CallError::Transient(format!("HTTP {status}: {short}")),
    }
}

fn call(agent: &ureq::Agent, p: &Provider, key: &str, system: &str, user: &str, want_json: bool) -> std::result::Result<String, CallError> {
    let base = p.base_url.trim_end_matches('/');
    let (url, body, headers): (String, Value, Vec<(&str, String)>) = match p.kind {
        ProviderKind::OpenAiCompatible => {
            let mut body = json!({
                "model": p.model,
                "temperature": 0.3,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user}
                ]
            });
            if want_json && p.json_mode {
                body["response_format"] = json!({"type": "json_object"});
            }
            let mut h = vec![];
            if !key.is_empty() {
                h.push(("Authorization", format!("Bearer {key}")));
            }
            (format!("{base}/chat/completions"), body, h)
        }
        ProviderKind::Gemini => {
            let mut gen = json!({"temperature": 0.3});
            if want_json {
                gen["responseMimeType"] = json!("application/json");
            }
            let body = json!({
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": gen
            });
            (format!("{base}/models/{}:generateContent", p.model), body, vec![("x-goog-api-key", key.to_string())])
        }
        ProviderKind::Anthropic => {
            let body = json!({
                "model": p.model,
                "max_tokens": 8192,
                "temperature": 0.3,
                "system": system,
                "messages": [{"role": "user", "content": user}]
            });
            (
                format!("{base}/messages"),
                body,
                vec![("x-api-key", key.to_string()), ("anthropic-version", "2023-06-01".to_string())],
            )
        }
    };

    let mut req = agent.post(&url).header("Content-Type", "application/json");
    for (k, v) in headers {
        req = req.header(k, v);
    }
    let mut resp = req.send_json(&body).map_err(|e| CallError::Transient(e.to_string()))?;
    let status = resp.status().as_u16();
    let text = resp.body_mut().read_to_string().map_err(|e| CallError::Transient(e.to_string()))?;
    if status != 200 {
        return Err(classify(status, &text));
    }
    let v: Value = serde_json::from_str(&text).map_err(|e| CallError::Transient(format!("bad JSON: {e}")))?;
    let out = match p.kind {
        ProviderKind::OpenAiCompatible => v["choices"][0]["message"]["content"].as_str().map(str::to_string),
        ProviderKind::Gemini => {
            let parts = v["candidates"][0]["content"]["parts"].as_array().cloned().unwrap_or_default();
            let s: String = parts.iter().filter_map(|p| p["text"].as_str()).collect();
            if s.is_empty() { None } else { Some(s) }
        }
        ProviderKind::Anthropic => {
            let parts = v["content"].as_array().cloned().unwrap_or_default();
            let s: String = parts.iter().filter_map(|p| p["text"].as_str()).collect();
            if s.is_empty() { None } else { Some(s) }
        }
    };
    out.ok_or_else(|| CallError::Transient(format!("empty answer: {}", text.chars().take(200).collect::<String>())))
}

/// Pull the first JSON object out of a model reply (handles ```json fences and chatter).
pub fn extract_json(s: &str) -> Result<Value> {
    if let Ok(v) = serde_json::from_str::<Value>(s.trim()) {
        return Ok(v);
    }
    let start = s.find('{').ok_or_else(|| anyhow!("no JSON in reply"))?;
    let end = s.rfind('}').ok_or_else(|| anyhow!("no JSON in reply"))?;
    Ok(serde_json::from_str(&s[start..=end])?)
}

/// Connection test for the Settings screen: every key is tried on its own, and for
/// OpenAI-compatible servers the model list is checked too. One line per finding.
pub fn test_provider(p: &Provider) -> Result<String> {
    let agent = crate::net::api_agent(40);
    let mut keys = p.key_list();
    if keys.is_empty() {
        if p.kind != ProviderKind::OpenAiCompatible {
            return Err(anyhow!("No API key entered."));
        }
        keys.push(String::new());
    }
    let mut lines = Vec::new();
    let mut ok = 0;
    for k in &keys {
        let tail: String = k.chars().rev().take(4).collect::<Vec<_>>().into_iter().rev().collect();
        let name = if k.is_empty() { "no key".to_string() } else { format!("key ...{tail}") };
        let t0 = Instant::now();
        match call(&agent, p, k, "Reply with exactly: ok", "ping", false) {
            Ok(r) => {
                ok += 1;
                let r: String = r.trim().chars().take(30).collect();
                lines.push(format!("{name}: OK in {:.1} s (answer: {r})", t0.elapsed().as_secs_f32()));
            }
            Err(CallError::Dead(m)) => lines.push(format!("{name}: rejected or out of quota ({m})")),
            Err(CallError::Cooldown(m, _)) => lines.push(format!("{name}: works but rate-limited right now ({m})")),
            Err(CallError::Transient(m)) => lines.push(format!("{name}: can't reach server ({m})")),
        }
    }
    {
        if let Ok(models) = list_models(&agent, p, &keys[0]) {
            let has = models.iter().any(|m| m == &p.model);
            let sample: Vec<&str> = models.iter().take(8).map(|s| s.as_str()).collect();
            lines.push(format!(
                "Server lists {} models{}. e.g. {}",
                models.len(),
                if has { ", including yours" } else { " (your model name isn't among them, check spelling)" },
                sample.join(", ")
            ));
        }
    }
    let text = lines.join("\n");
    if ok > 0 { Ok(text) } else { Err(anyhow!(text)) }
}

/// Every model the server offers for text generation, newest names first where the
/// server orders them. Uses the first key.
pub fn fetch_models(p: &Provider) -> Result<Vec<String>> {
    let agent = crate::net::api_agent(40);
    let key = p.key_list().into_iter().next().unwrap_or_default();
    if key.is_empty() && p.kind != ProviderKind::OpenAiCompatible {
        return Err(anyhow!("Enter an API key first."));
    }
    let mut m = list_models(&agent, p, &key)?;
    m.dedup();
    if m.is_empty() {
        return Err(anyhow!("The server listed no models."));
    }
    Ok(m)
}

/// GET {base}/models for each provider type.
fn list_models(agent: &ureq::Agent, p: &Provider, key: &str) -> Result<Vec<String>> {
    let base = p.base_url.trim().trim_end_matches('/');
    let mut out = Vec::new();
    let mut page = String::new();
    for _ in 0..20 {
        let url = match p.kind {
            ProviderKind::Gemini => {
                if page.is_empty() { format!("{base}/models?pageSize=1000") } else { format!("{base}/models?pageSize=1000&pageToken={page}") }
            }
            ProviderKind::Anthropic => format!("{base}/models?limit=1000"),
            ProviderKind::OpenAiCompatible => format!("{base}/models"),
        };
        let mut req = agent.get(&url);
        match p.kind {
            ProviderKind::Gemini => req = req.header("x-goog-api-key", key),
            ProviderKind::Anthropic => req = req.header("x-api-key", key).header("anthropic-version", "2023-06-01"),
            ProviderKind::OpenAiCompatible => {
                if !key.is_empty() {
                    req = req.header("Authorization", format!("Bearer {key}"));
                }
            }
        }
        let mut r = req.call().map_err(|e| anyhow!("can't reach server: {e}"))?;
        let code = r.status().as_u16();
        let body = r.body_mut().read_to_string().unwrap_or_default();
        if code != 200 {
            let msg = serde_json::from_str::<Value>(&body)
                .ok()
                .and_then(|v| v["error"]["message"].as_str().or(v["error"].as_str()).or(v["message"].as_str()).map(str::to_string))
                .unwrap_or_else(|| body.chars().take(200).collect());
            return Err(anyhow!("HTTP {code}: {msg}"));
        }
        let v: Value = serde_json::from_str(&body).map_err(|_| anyhow!("unexpected reply from server"))?;
        match p.kind {
            ProviderKind::Gemini => {
                for m in v["models"].as_array().cloned().unwrap_or_default() {
                    let gen = m["supportedGenerationMethods"]
                        .as_array()
                        .map(|a| a.iter().any(|x| x.as_str() == Some("generateContent")))
                        .unwrap_or(true);
                    if let (true, Some(n)) = (gen, m["name"].as_str()) {
                        out.push(n.trim_start_matches("models/").to_string());
                    }
                }
                match v["nextPageToken"].as_str() {
                    Some(t) if !t.is_empty() => page = t.to_string(),
                    _ => break,
                }
            }
            _ => {
                for m in v["data"].as_array().cloned().unwrap_or_default() {
                    if let Some(id) = m["id"].as_str() {
                        out.push(id.to_string());
                    }
                }
                break;
            }
        }
    }
    Ok(out)
}

/// Quick check that the proxy carries traffic: fetch a tiny Google page through it.
pub fn test_proxy() -> Result<String> {
    let agent = crate::net::api_agent(20);
    let t0 = Instant::now();
    let r = agent
        .get("https://www.gstatic.com/generate_204")
        .call()
        .map_err(|e| anyhow!("proxy not working: {e}"))?;
    Ok(format!("works (HTTP {}, {:.1} s)", r.status().as_u16(), t0.elapsed().as_secs_f32()))
}
