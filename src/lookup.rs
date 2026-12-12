//! Online check for a glossary card: where the expression is used, register, level and
//! more example sentences. Everything goes through the app's proxy (net::api_agent).
//!
//! Sources, in order of trust:
//! 1. Wiktionary (English edition, CC BY-SA): per-sense regional labels such as Chile, Spain,
//!    Argentina, read from the page's wikitext via the MediaWiki API.
//! 2. Tatoeba (CC BY 2.0 FR): real example sentences, open API.
//! 3. The series' own transcripts: the most authentic Chilean examples, found locally.
//! 4. FrequencyWords (OpenSubtitles 2018, MIT/CC BY-SA): word frequency rank, a 0.6 MB file
//!    downloaded once into the data folder.
//! 5. The configured AI provider, given 1-4 as evidence, writes the summary (Spain yes/no,
//!    other countries, register, estimated CEFR level, kind). Its answer is marked as AI.
//! RAE DLE, Diccionario de americanismos and WordReference forbid automated extraction,
//! so the card only links to them.

use crate::config::Settings;
use crate::llm;
use crate::series::{Example, Series, TermInfo};
use anyhow::{anyhow, Result};
use serde_json::Value;
use std::collections::HashMap;
use std::io::Read;

const UA: &str = "Subtitulo/0.3 (personal Spanish study app; desktop)";
const FREQ_URL: &str = "https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018/es/es_50k.txt";

pub fn enc(s: &str) -> String {
    let mut o = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => o.push(b as char),
            b' ' => o.push_str("%20"),
            _ => o.push_str(&format!("%{b:02X}")),
        }
    }
    o
}

fn get_text(url: &str) -> Result<String> {
    let agent = crate::net::api_agent(25);
    let mut r = agent.get(url).header("User-Agent", UA).call()?;
    let st = r.status().as_u16();
    let mut s = String::new();
    r.body_mut().as_reader().read_to_string(&mut s)?;
    if st >= 400 {
        return Err(anyhow!("HTTP {st}"));
    }
    Ok(s)
}

/// Senses of the Spanish entry with their labels: (labels, gloss).
pub fn wiktionary(term: &str) -> Vec<(Vec<String>, String)> {
    let mut out = Vec::new();
    for cand in [term.to_string(), term.to_lowercase()] {
        let url = format!("https://en.wiktionary.org/w/api.php?action=parse&page={}&prop=wikitext&format=json&formatversion=2&redirects=1", enc(cand.trim()));
        let Ok(txt) = get_text(&url) else { continue };
        let Ok(v) = serde_json::from_str::<Value>(&txt) else { continue };
        let Some(wt) = v["parse"]["wikitext"].as_str() else { continue };
        let start = if wt.starts_with("==Spanish==") { 0 } else if let Some(i) = wt.find("\n==Spanish==") { i + 1 } else { continue };
        let sec = &wt[start + 11..];
        // section ends at the next level-2 heading ("\n==X", not "\n===")
        let mut end = sec.len();
        let mut from = 0;
        while let Some(e) = sec[from..].find("\n==") {
            let at = from + e;
            if !sec[at..].starts_with("\n===") {
                end = at;
                break;
            }
            from = at + 3;
        }
        let sec = &sec[..end];
        let mut head: Vec<String> = Vec::new();
        for line in sec.lines() {
            // headword labels ({{tlb|es|Chile}}) apply to the senses that follow
            if line.starts_with("{{es-") {
                head.clear();
                if let Some(i) = line.find("{{tlb|es|") {
                    if let Some(j) = line[i..].find("}}") {
                        head = line[i + 9..i + j].split('|').map(|x| x.trim().to_string()).filter(|x| !x.is_empty() && !x.contains('=')).collect();
                    }
                }
            }
            if !(line.starts_with("# ") || line.starts_with("#{")) {
                continue;
            }
            let mut labels = head.clone();
            for tag in ["{{lb|es|", "{{lbl|es|", "{{label|es|"] {
                if let Some(i) = line.find(tag) {
                    if let Some(j) = line[i..].find("}}") {
                        for l in line[i + tag.len()..i + j].split('|') {
                            let l = l.trim();
                            if !l.is_empty() && l != "_" && !l.contains('=') {
                                labels.push(l.to_string());
                            }
                        }
                    }
                }
            }
            out.push((labels, strip_wiki(line.trim_start_matches('#').trim())));
            if out.len() >= 12 {
                break;
            }
        }
        if !out.is_empty() {
            break;
        }
    }
    out
}

fn strip_wiki(s: &str) -> String {
    let mut o = String::new();
    let mut depth = 0;
    let b: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < b.len() {
        if b[i] == '{' && b.get(i + 1) == Some(&'{') {
            depth += 1;
            i += 2;
            continue;
        }
        if b[i] == '}' && b.get(i + 1) == Some(&'}') && depth > 0 {
            depth -= 1;
            i += 2;
            continue;
        }
        if depth == 0 && b[i] != '[' && b[i] != ']' {
            o.push(b[i]);
        }
        i += 1;
    }
    // [[a|b]] leaves "a|b": keep the shown part
    o.split_whitespace()
        .map(|w| w.rsplit('|').next().unwrap_or(w))
        .collect::<Vec<_>>()
        .join(" ")
        .trim_matches(|c: char| c == ',' || c == ';' || c.is_whitespace())
        .to_string()
}

pub fn tatoeba(term: &str, page: usize) -> Vec<Example> {
    let url = format!("https://api.tatoeba.org/v1/sentences?lang=spa&q={}&sort=relevance&limit=100", enc(term.trim()));
    // Tatoeba matches word stems (tiro -> tirar), so keep only sentences with the exact expression.
    let key = term.trim().to_lowercase();
    let Ok(txt) = get_text(&url) else { return vec![] };
    let Ok(v) = serde_json::from_str::<Value>(&txt) else { return vec![] };
    v["data"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter(|s| s["text"].as_str().map(|t| t.to_lowercase().contains(&key)).unwrap_or(false))
                .skip(page * 5)
                .take(5)
                .filter_map(|s| {
                    Some(Example { es: s["text"].as_str()?.to_string(), source: format!("Tatoeba #{}", s["id"].as_u64().unwrap_or(0)), ..Default::default() })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Lines from this series' episodes that contain the term.
pub fn series_examples(series_id: &str, term: &str, max: usize) -> (Vec<Example>, usize) {
    let mut out = Vec::new();
    let mut n = 0;
    let key = term.to_lowercase();
    if key.trim().is_empty() {
        return (out, 0);
    }
    if let Some(s) = Series::open(series_id) {
        for ep in s.list_episodes() {
            for c in &ep.cues {
                if c.text.to_lowercase().contains(&key) {
                    n += 1;
                    if out.len() < max {
                        let who = if !c.speaker_guess.is_empty() { c.speaker_guess.clone() } else { c.speaker.clone() };
                        out.push(Example { es: c.text.clone(), fa: c.translation.clone(), source: format!("{} {}", ep.name, if who.is_empty() { String::new() } else { format!("- {who}") }) });
                    }
                }
            }
        }
    }
    (out, n)
}

/// Rank in the OpenSubtitles frequency list (1 = most frequent). For several words, the rarest.
pub fn freq_rank(term: &str) -> Option<u32> {
    let path = crate::config::data_dir().join("freq").join("es_50k.txt");
    if !path.exists() {
        let txt = get_text(FREQ_URL).ok()?;
        std::fs::create_dir_all(path.parent()?).ok()?;
        std::fs::write(&path, txt).ok()?;
    }
    let txt = std::fs::read_to_string(&path).ok()?;
    let map: HashMap<&str, u32> = txt.lines().enumerate().filter_map(|(i, l)| Some((l.split(' ').next()?, i as u32 + 1))).collect();
    let words: Vec<String> = term.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w.to_string()).collect();
    if words.is_empty() {
        return None;
    }
    let mut worst = 0;
    for w in &words {
        worst = worst.max(*map.get(w.as_str()).unwrap_or(&60_000));
    }
    Some(worst)
}

pub fn freq_band(rank: u32) -> &'static str {
    match rank {
        0..=1000 => "Very common",
        1001..=5000 => "Common",
        5001..=15000 => "Less common",
        15001..=50000 => "Rare",
        _ => "Not in top 50k",
    }
}

pub const KINDS: [&str; 7] = ["slang", "idiom", "proverb", "filler", "pronunciation", "interjection", "word"];

/// Full check of one card.
pub fn check(settings: &Settings, series_id: &str, term: &str, meaning: &str) -> Result<TermInfo> {
    let senses = wiktionary(term);
    let tat = tatoeba(term, 0);
    let (local, seen) = series_examples(series_id, term, 4);
    let rank = freq_rank(term);

    let wk: String = senses.iter().map(|(l, g)| format!("- [{}] {}\n", l.join(", "), g)).collect();
    let system = format!(
        "You are a Spanish dialectology assistant helping a {lang} speaker prepare DELE B2/C1. \
Given a Chilean expression heard in a TV series and evidence, return ONLY JSON:\n\
{{\"kind\":\"one of slang|idiom|proverb|filler|pronunciation|interjection|word\",\
\"standard\":\"standard Spanish form if this is a reduced pronunciation (e.g. 'mina amiga' -> 'mi amiga'), else empty\",\
\"spain\":\"common|understood|rare|not_used\",\"spain_equiv\":\"what people in Spain say instead, Spanish words only, or empty if the same\",\"spain_note\":\"one short sentence in {lang} about its use in Spain, with NO Latin-script words\",\
\"countries\":[\"other countries where it is used, Spanish names\"],\
\"register\":\"neutral|colloquial|vulgar|formal|youth\",\
\"level\":\"A2|B1|B2|C1|C2\",\"dele_tip\":\"one short sentence in {lang} with NO Latin-script words: should a DELE candidate use it, just understand it, or avoid it\",\
\"examples\":[{{\"es\":\"natural example sentence\",\"fa\":\"translation in {lang}\"}}]}}\n\
Base regions on the Wiktionary labels when present (they are reliable); otherwise use your knowledge and keep it conservative. \
Level is an estimate of when a learner meets it. Give 2 examples written in general Latin American usage.",
        lang = settings.target_lang
    );
    let user = format!(
        "Expression: {term}\nMeaning noted so far: {meaning}\nFrequency rank in Spanish subtitles: {}\nWiktionary senses (labels in brackets):\n{}\nTimes heard in this series: {seen}",
        rank.map(|r| r.to_string()).unwrap_or("unknown".into()),
        if wk.is_empty() { "none found\n".into() } else { wk }
    );
    let mut pool = llm::Pool::new(&settings.providers, settings.rotation);
    let reply = pool.complete(&system, &user, true)?;
    let v = crate::llm::extract_json(&reply)?;

    let mut examples = local;
    examples.extend(tat);
    if let Some(a) = v["examples"].as_array() {
        for e in a {
            if let Some(es) = e["es"].as_str() {
                examples.push(Example { es: es.into(), fa: e["fa"].as_str().unwrap_or("").into(), source: "AI example".into() });
            }
        }
    }
    let s = |k: &str| v[k].as_str().unwrap_or("").trim().to_string();
    let mut wk_regions: Vec<String> = Vec::new();
    for (l, _) in &senses {
        for x in l {
            if x.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) && !wk_regions.contains(x) {
                wk_regions.push(x.clone());
            }
        }
    }
    Ok(TermInfo {
        kind: s("kind"),
        standard: s("standard"),
        spain: s("spain"),
        spain_note: s("spain_note"),
        spain_equiv: s("spain_equiv"),
        countries: v["countries"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default(),
        register: s("register"),
        level: s("level"),
        dele_tip: s("dele_tip"),
        wiktionary: senses.iter().take(4).map(|(l, g)| if l.is_empty() { g.clone() } else { format!("({}) {}", l.join(", "), g) }).collect(),
        wiktionary_regions: wk_regions,
        freq_rank: rank.unwrap_or(0),
        seen,
        examples,
        checked: chrono_today(),
    })
}

/// More examples on request: next Tatoeba page + new AI sentences.
pub fn more_examples(settings: &Settings, term: &str, have: usize) -> Result<Vec<Example>> {
    let mut out = tatoeba(term, have / 5 + 1);
    let _ = have;
    let system = format!(
        "Return ONLY JSON {{\"examples\":[{{\"es\":\"\",\"fa\":\"translation in {}\"}}]}} with 4 new, varied, natural sentences using the expression \
as it is used in Chile and Latin America, from everyday conversation, B2-C1 level.",
        settings.target_lang
    );
    let mut pool = llm::Pool::new(&settings.providers, settings.rotation);
    if let Ok(r) = pool.complete(&system, term, true) {
        if let Ok(v) = crate::llm::extract_json(&r) {
            for e in v["examples"].as_array().cloned().unwrap_or_default() {
                if let Some(es) = e["es"].as_str() {
                    out.push(Example { es: es.into(), fa: e["fa"].as_str().unwrap_or("").into(), source: "AI example".into() });
                }
            }
        }
    }
    if out.is_empty() {
        return Err(anyhow!("No new examples found"));
    }
    Ok(out)
}

/// Sort cards without a kind into types, in one request.
pub fn classify(settings: &Settings, terms: &[(String, String)]) -> Result<HashMap<String, String>> {
    let list: String = terms.iter().map(|(t, m)| format!("{t} = {m}\n")).collect();
    let system = "Classify each Chilean Spanish expression. Return ONLY JSON {\"kinds\":{\"expression\":\"slang|idiom|proverb|filler|pronunciation|interjection|word\"}}. \
slang = chilenismo/colloquial word; idiom = fixed multi-word expression; proverb = refrán/dicho; filler = muletilla (po, cachai, igual); \
pronunciation = reduced/elided form (pa', mina amiga for mi amiga); interjection = exclamation; word = ordinary but frequent word.";
    let mut pool = llm::Pool::new(&settings.providers, settings.rotation);
    let v = crate::llm::extract_json(&pool.complete(system, &list, true)?)?;
    let mut out = HashMap::new();
    if let Some(o) = v["kinds"].as_object() {
        for (k, x) in o {
            if let Some(x) = x.as_str() {
                out.insert(k.to_lowercase(), x.to_string());
            }
        }
    }
    Ok(out)
}

fn chrono_today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let days = secs / 86_400;
    // civil from days (Howard Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}
