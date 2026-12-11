//! HTTP agents for the internet side of the app (AI providers, model lists, model
//! downloads), optionally through the app's own proxy. The local llama-server is
//! always reached directly.

use crate::config::{ProxyKind, Settings};
use std::sync::RwLock;
use std::time::Duration;

#[derive(Clone, Default)]
struct ProxyCfg {
    uri: Option<String>,
    downloads: bool,
}

static PROXY: RwLock<ProxyCfg> = RwLock::new(ProxyCfg { uri: None, downloads: false });

fn enc(s: &str) -> String {
    let mut o = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            o.push(b as char);
        } else {
            o.push_str(&format!("%{b:02X}"));
        }
    }
    o
}

/// The proxy URI the settings describe, or None when it's off or incomplete.
pub fn proxy_uri(s: &Settings) -> Option<String> {
    let host = s.proxy_host.trim();
    if !s.proxy_enabled || host.is_empty() || s.proxy_port == 0 {
        return None;
    }
    let scheme = match s.proxy_kind {
        ProxyKind::Http => "http",
        ProxyKind::Socks5 => "socks5",
    };
    let auth = if s.proxy_user.trim().is_empty() {
        String::new()
    } else {
        format!("{}:{}@", enc(s.proxy_user.trim()), enc(&s.proxy_pass))
    };
    Some(format!("{scheme}://{auth}{host}:{}", s.proxy_port))
}

/// Call at start-up and whenever the proxy settings change.
pub fn apply(s: &Settings) {
    if let Ok(mut p) = PROXY.write() {
        *p = ProxyCfg { uri: proxy_uri(s), downloads: s.proxy_downloads };
    }
}

fn build(timeout: Option<Duration>, use_proxy: bool) -> ureq::Agent {
    let uri = if use_proxy { PROXY.read().ok().and_then(|p| p.uri.clone()) } else { None };
    // An explicit None also stops ureq from picking up system proxy variables.
    let proxy = uri.and_then(|u| ureq::Proxy::new(&u).ok());
    ureq::Agent::config_builder()
        .timeout_global(timeout)
        .http_status_as_error(false)
        .proxy(proxy)
        .build()
        .into()
}

/// Agent for AI requests (proxy if enabled). HTTP errors come back as normal responses.
pub fn api_agent(timeout_secs: u64) -> ureq::Agent {
    build(Some(Duration::from_secs(timeout_secs)), true)
}

/// Agent for model downloads (proxy if enabled and "downloads too" is ticked).
pub fn download_agent() -> ureq::Agent {
    let use_proxy = PROXY.read().map(|p| p.downloads).unwrap_or(false);
    build(None, use_proxy)
}
