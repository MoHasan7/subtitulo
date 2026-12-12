//! AI providers (OpenAI-compatible, Gemini, Anthropic) with automatic rotation:
//! when a key runs out of quota, hits a rate limit or is rejected, the next one is used.

use crate::config::{Provider, ProviderKind, Rotation};
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::io::BufRead;
use std::sync::Mutex;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// Live status of the AI connection, read by the status bar every frame.

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AiState {
    #[default]
    Idle,
    /// Request sent, nothing back yet (connecting, proxy, server queue).
    Waiting,
    /// Server answered and the model is reasoning before it writes.
    Thinking,
    /// Text is streaming in.
    Receiving,
    Done,
    RateLimited,
    Error,
}

#[derive(Clone, Default)]
pub struct AiStatus {
    pub provider: String,
    pub model: String,
    pub state: AiState,
    /// When the current state began.
    pub since: Option<Instant>,
    /// Time to first token and total time of the last finished request.
    pub last_first_ms: Option<u64>,
    pub last_total_ms: Option<u64>,
    /// Round trip of a tiny request to the same server through the same route (proxy).
    pub ping_ms: Option<u64>,
    pub ping_ok: bool,
    pub ping_at: Option<Instant>,
    pub ping_err: String,
    pub tokens_in: u64,
    pub tokens_out: u64,
    pub tokens_think: u64,
    pub tokens_cached: u64,
    pub requests: u32,
    pub errors: u32,
    pub last_error: String,
    /// Text received so far in the current request, and translated lines in it.
    pub recv_chars: usize,
    pub recv_lines: usize,
    /// Output tokens per second of the last request.
    pub tps: f32,
    /// Lines [from, to) of `total` the current request is translating.
    pub chunk: Option<(usize, usize, usize)>,
    /// What to ping: provider and key in use.
    pub target: Option<(Provider, String)>,
}

static STATUS: Mutex<Option<AiStatus>> = Mutex::new(None);

pub fn status() -> AiStatus {
    STATUS.lock().ok().and_then(|s| s.clone()).unwrap_or_default()
}

fn upd(f: impl FnOnce(&mut AiStatus)) {
    if let Ok(mut g) = STATUS.lock() {
        f(g.get_or_insert_with(AiStatus::default));
    }
}

fn set_state(st: AiState) {
    upd(|s| {
        if s.state != st {
            s.state = st;
            s.since = Some(Instant::now());
        }
    });
}

pub fn set_chunk(c: Option<(usize, usize, usize)>) {
    upd(|s| s.chunk = c);
}

/// Real round trip to the API server (DNS + TLS + proxy + server), not just a socket test:
/// a small authenticated GET of the model's info.
pub fn ping_now() {
    let Some((p, key)) = status().target else { return };
    let agent = crate::net::api_agent(20);
    let base = p.base_url.trim().trim_end_matches('/');
    let mut req = match p.kind {
        ProviderKind::Gemini => agent.get(&format!("{base}/models/{}", p.model)).header("x-goog-api-key", &key),
        ProviderKind::Anthropic => agent.get(&format!("{base}/models?limit=1")).header("x-api-key", &key).header("anthropic-version", "2023-06-01"),
        ProviderKind::OpenAiCompatible => agent.get(&format!("{base}/models")),
    };
    if p.kind == ProviderKind::OpenAiCompatible && !key.is_empty() {
        req = req.header("Authorization", format!("Bearer {key}"));
    }
    let t0 = Instant::now();
    let r = req.call();
    let ms = t0.elapsed().as_millis() as u64;
    upd(|s| {
        s.ping_at = Some(Instant::now());
        match r {
            Ok(resp) if resp.status().as_u16() < 500 => {
                s.ping_ms = Some(ms);
                s.ping_ok = true;
                s.ping_err.clear();
            }
            Ok(resp) => {
                s.ping_ok = false;
                s.ping_err = format!("HTTP {}", resp.status().as_u16());
            }
            Err(e) => {
                s.ping_ok = false;
                s.ping_err = e.to_string();
            }
        }
    });
}

fn add_usage(v: &Value, kind: ProviderKind) -> (u64, u64, u64, u64) {
    let g = |x: &Value| x.as_u64().unwrap_or(0);
    match kind {
        ProviderKind::Gemini => {
            let u = &v["usageMetadata"];
            (g(&u["promptTokenCount"]), g(&u["candidatesTokenCount"]), g(&u["thoughtsTokenCount"]), g(&u["cachedContentTokenCount"]))
        }
        ProviderKind::OpenAiCompatible => {
            let u = &v["usage"];
            (g(&u["prompt_tokens"]), g(&u["completion_tokens"]), g(&u["completion_tokens_details"]["reasoning_tokens"]), g(&u["prompt_tokens_details"]["cached_tokens"]))
        }
        ProviderKind::Anthropic => {
            let u = &v["usage"];
            (g(&u["input_tokens"]) + g(&u["cache_read_input_tokens"]), g(&u["output_tokens"]), 0, g(&u["cache_read_input_tokens"]))
        }
    }
}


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
        let agent = crate::net::api_agent(300);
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
                let (pv, k) = (s.provider.clone(), s.key.clone());
                upd(|st| {
                    st.provider = pv.name.clone();
                    st.model = pv.model.clone();
                    st.target = Some((pv, k));
                });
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
                    set_state(AiState::RateLimited);
                    upd(|st| st.last_error = format!("rate-limited, retry in {}s", d.as_secs()));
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
    upd(|s| {
        s.recv_chars = 0;
        s.recv_lines = 0;
        s.requests += 1;
    });
    set_state(AiState::Waiting);
    let t0 = Instant::now();
    let mut r = call_once(agent, p, key, system, user, want_json, true, t0);
    // An older model that rejects the thinking setting: try once without it.
    if let Err(CallError::Dead(m)) = &r {
        if p.kind == ProviderKind::Gemini && m.to_lowercase().contains("think") {
            r = call_once(agent, p, key, system, user, want_json, false, t0);
        }
    }
    let total = t0.elapsed().as_millis() as u64;
    match &r {
        Ok(_) => {
            set_state(AiState::Done);
            upd(|s| s.last_total_ms = Some(total));
        }
        Err(e) => {
            let m = match e {
                CallError::Dead(m) | CallError::Transient(m) | CallError::Cooldown(m, _) => m.clone(),
            };
            if !matches!(e, CallError::Cooldown(..)) {
                set_state(AiState::Error);
            }
            upd(|s| {
                s.errors += 1;
                s.last_error = m.chars().take(160).collect();
            });
        }
    }
    r
}

#[allow(clippy::too_many_arguments)]
fn call_once(agent: &ureq::Agent, p: &Provider, key: &str, system: &str, user: &str, want_json: bool, thinking: bool, t0: Instant) -> std::result::Result<String, CallError> {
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
            // Gemini 4 ignores temperature; older models still use it.
            let mut gen = if p.model.starts_with("gemini-4") { json!({}) } else { json!({"temperature": 0.3}) };
            if want_json {
                gen["responseMimeType"] = json!("application/json");
            }
            let lvl = p.thinking.trim().to_lowercase();
            if thinking && !lvl.is_empty() && lvl != "default" {
                gen["thinkingConfig"] = json!({"thinkingLevel": lvl});
            }
            let body = json!({
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": gen
            });
            (format!("{base}/models/{}:streamGenerateContent?alt=sse", p.model), body, vec![("x-goog-api-key", key.to_string())])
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
    let resp = req.send_json(&body).map_err(|e| CallError::Transient(e.to_string()))?;
    let status = resp.status().as_u16();
    if status != 200 {
        let mut resp = resp;
        let text = resp.body_mut().read_to_string().unwrap_or_default();
        return Err(classify(status, &text));
    }
    let first_ms = |t0: Instant| upd(|s| if s.last_first_ms.is_none() || s.state != AiState::Receiving { s.last_first_ms = Some(t0.elapsed().as_millis() as u64) });

    if p.kind == ProviderKind::Gemini {
        // Server-sent events: one JSON object per "data:" line, text arrives piece by piece.
        set_state(AiState::Thinking);
        let reader = std::io::BufReader::new(resp.into_body().into_reader());
        let mut out = String::new();
        let mut usage = (0, 0, 0, 0);
        let mut first = true;
        let mut finish = String::new();
        for line in reader.lines() {
            let line = line.map_err(|e| CallError::Transient(format!("connection dropped: {e}")))?;
            let Some(data) = line.strip_prefix("data:") else { continue };
            let Ok(v) = serde_json::from_str::<Value>(data.trim()) else { continue };
            if let Some(e) = v.get("error") {
                return Err(CallError::Transient(e["message"].as_str().unwrap_or("error in stream").to_string()));
            }
            for part in v["candidates"][0]["content"]["parts"].as_array().cloned().unwrap_or_default() {
                if part["thought"].as_bool() == Some(true) {
                    continue;
                }
                if let Some(t) = part["text"].as_str() {
                    if first && !t.is_empty() {
                        first = false;
                        first_ms(t0);
                        set_state(AiState::Receiving);
                    }
                    out.push_str(t);
                }
            }
            if let Some(f) = v["candidates"][0]["finishReason"].as_str() {
                finish = f.to_string();
            }
            if v.get("usageMetadata").is_some() {
                usage = add_usage(&v, ProviderKind::Gemini);
            }
            let (n, lines) = (out.chars().count(), out.matches("\"id\"").count());
            upd(|s| {
                s.recv_chars = n;
                s.recv_lines = lines;
            });
        }
        record_usage(usage, t0);
        if out.trim().is_empty() {
            return Err(CallError::Transient(format!("empty answer (finish reason: {})", if finish.is_empty() { "none" } else { &finish })));
        }
        return Ok(out);
    }

    set_state(AiState::Thinking);
    let mut resp = resp;
    let text = resp.body_mut().read_to_string().map_err(|e| CallError::Transient(e.to_string()))?;
    first_ms(t0);
    let v: Value = serde_json::from_str(&text).map_err(|e| CallError::Transient(format!("bad JSON: {e}")))?;
    record_usage(add_usage(&v, p.kind), t0);
    let out = match p.kind {
        ProviderKind::OpenAiCompatible => v["choices"][0]["message"]["content"].as_str().map(str::to_string),
        _ => {
            let parts = v["content"].as_array().cloned().unwrap_or_default();
            let s: String = parts.iter().filter_map(|p| p["text"].as_str()).collect();
            if s.is_empty() { None } else { Some(s) }
        }
    };
    if let Some(o) = &out {
        let (n, lines) = (o.chars().count(), o.matches("\"id\"").count());
        upd(|s| {
            s.recv_chars = n;
            s.recv_lines = lines;
        });
    }
    out.ok_or_else(|| CallError::Transient(format!("empty answer: {}", text.chars().take(200).collect::<String>())))
}

fn record_usage((i, o, th, c): (u64, u64, u64, u64), t0: Instant) {
    let secs = t0.elapsed().as_secs_f32().max(0.1);
    upd(|s| {
        s.tokens_in += i;
        s.tokens_out += o;
        s.tokens_think += th;
        s.tokens_cached += c;
        if o + th > 0 {
            s.tps = (o + th) as f32 / secs;
        }
    });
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
