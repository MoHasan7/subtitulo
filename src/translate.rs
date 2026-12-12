//! Context-aware translation and the growing story memory.

use crate::config::Settings;
use crate::llm::{extract_json, Pool};
use crate::series::{Character, Episode, Memory, Term};
use anyhow::{anyhow, Result};
use serde_json::Value;

pub fn system_prompt(s: &Settings) -> String {
    format!(
        "You are an expert subtitle translator specialised in Chilean Spanish (chilenismos, coa, \
fast colloquial speech, dropped s's, 'po', 'cachai', 'weón/weona', 'al tiro', 'la raja', 'fome', 'pololo', \
'carrete', 'luca', 'pega', 'flaite', 'cuático', etc.). Translate into {lang}.\n\
Rules:\n\
- Translate meaning, tone and register, not word by word. Keep insults/swearing at the same strength.\n\
- Use the series memory and the previous lines to resolve who is who, pronouns, running jokes and slang.\n\
- The Spanish comes from automatic speech recognition and may contain mistakes; infer the intended words.\n\
- Keep each line short enough for a subtitle. One output line per input id, same ids.\n\
- 'n': {notes}\n\
- 's': the character you believe says the line (from context and the speaker label), or \"\" if unsure.\n\
Answer ONLY with JSON: {{\"lines\":[{{\"id\":0,\"t\":\"translation\",\"n\":\"\",\"s\":\"\"}}],\
\"terms\":[{{\"term\":\"Chilean expression\",\"meaning\":\"short meaning in {lang}\",\"kind\":\"slang|idiom|proverb|filler|pronunciation|interjection|word\"}}]}}",
        lang = s.target_lang,
        notes = if s.explain_idioms {
            format!("a very short note in {} explaining any slang, idiom, wordplay or cultural reference in that line (include the original Spanish expression); empty if none", s.target_lang)
        } else {
            "always empty".to_string()
        }
    )
}

/// Translate one chunk [from, to) of the episode in place.
pub fn translate_chunk(pool: &mut Pool, s: &Settings, memory_text: &str, ep: &mut Episode, from: usize, to: usize, new_terms: &mut Vec<Term>) -> Result<()> {
    let ctx_from = from.saturating_sub(s.context_lines);
    let mut user = String::new();
    user.push_str(memory_text);
    user.push_str(&format!("\nEPISODE: {}\n", ep.name));
    if ctx_from < from {
        user.push_str("\nPREVIOUS LINES (context only, do not translate):\n");
        for c in &ep.cues[ctx_from..from] {
            user.push_str(&format!("[{}] {} => {}\n", c.speaker, c.text, c.translation));
        }
    }
    user.push_str("\nTRANSLATE THESE LINES:\n");
    for (i, c) in ep.cues[from..to].iter().enumerate() {
        user.push_str(&format!("{} [{}] {}\n", from + i, if c.speaker.is_empty() { "?" } else { &c.speaker }, c.text));
    }
    // a few lines ahead help with sentences split across cues
    let ahead_to = (to + 4).min(ep.cues.len());
    if to < ahead_to {
        user.push_str("\nNEXT LINES (context only):\n");
        for c in &ep.cues[to..ahead_to] {
            user.push_str(&format!("[{}] {}\n", c.speaker, c.text));
        }
    }

    let mut last_err = anyhow!("no attempt");
    for _attempt in 0..2 {
        let reply = match pool.complete(&system_prompt(s), &user, true) {
            Ok(r) => r,
            Err(e) => return Err(e),
        };
        match extract_json(&reply) {
            Ok(v) => {
                let mut got = 0;
                if let Some(lines) = v["lines"].as_array() {
                    for l in lines {
                        let Some(id) = l["id"].as_u64().map(|x| x as usize).or_else(|| l["id"].as_str().and_then(|x| x.parse().ok())) else { continue };
                        if id < from || id >= to {
                            continue;
                        }
                        let c = &mut ep.cues[id];
                        c.translation = l["t"].as_str().unwrap_or("").trim().to_string();
                        c.note = l["n"].as_str().unwrap_or("").trim().to_string();
                        c.speaker_guess = l["s"].as_str().unwrap_or("").trim().to_string();
                        got += 1;
                    }
                }
                if let Some(terms) = v["terms"].as_array() {
                    for t in terms {
                        let term = t["term"].as_str().unwrap_or("").trim().to_string();
                        if !term.is_empty() {
                            new_terms.push(Term { term, meaning: t["meaning"].as_str().unwrap_or("").to_string(), kind: t["kind"].as_str().unwrap_or("").to_string(), ..Default::default() });
                        }
                    }
                }
                if got >= (to - from) * 3 / 4 {
                    return Ok(());
                }
                last_err = anyhow!("AI returned only {got} of {} lines", to - from);
            }
            Err(e) => last_err = e,
        }
    }
    Err(last_err)
}

pub fn merge_terms(mem: &mut Memory, terms: Vec<Term>) {
    for t in terms {
        let key = t.term.to_lowercase();
        if let Some(e) = mem.glossary.iter_mut().find(|x| x.term.to_lowercase() == key) {
            if e.meaning.is_empty() {
                e.meaning = t.meaning;
            }
            if e.kind.is_empty() {
                e.kind = t.kind;
            }
        } else {
            mem.glossary.push(t);
        }
    }
}

/// After an episode: summarise it and update synopsis, characters and glossary.
pub fn update_memory(pool: &mut Pool, s: &Settings, memory_text: &str, mem: &mut Memory, ep: &mut Episode) -> Result<()> {
    let mut transcript = String::new();
    for c in &ep.cues {
        transcript.push_str(&format!("[{}] {}\n", c.speaker, c.text));
    }
    // keep requests reasonable on long episodes
    let transcript: String = transcript.chars().take(60_000).collect();
    let system = format!(
        "You maintain the story bible of a Chilean TV series to help a translator. Read the current memory and the new \
episode transcript (automatic, may contain errors; speaker labels like S1/S2 are per-episode voice clusters, names \
are characters). Return ONLY JSON:\n\
{{\"episode_summary\":\"5-8 sentences in English\",\"synopsis\":\"updated story so far, max 250 words, English\",\
\"characters\":[{{\"name\":\"\",\"description\":\"who they are, relationships (English, short)\",\"speech_style\":\"how they talk: slang, tics, register\"}}],\
\"speaker_names\":{{\"S1\":\"character name or empty\"}},\
\"glossary\":[{{\"term\":\"Chilean expression used\",\"meaning\":\"meaning in {}\",\"example\":\"line from episode\",\"kind\":\"slang|idiom|proverb|filler|pronunciation|interjection|word\"}}]}}\n\
Include every important character (old and new). Glossary: only expressions from this episode worth remembering.",
        s.target_lang
    );
    let user = format!("{memory_text}\n\nNEW EPISODE: {}\nTRANSCRIPT:\n{transcript}", ep.name);
    let reply = pool.complete(&system, &user, true)?;
    let v: Value = extract_json(&reply)?;

    if let Some(sum) = v["episode_summary"].as_str() {
        mem.episode_summaries.retain(|(n, _)| n != &ep.name);
        mem.episode_summaries.push((ep.name.clone(), sum.to_string()));
    }
    if let Some(syn) = v["synopsis"].as_str() {
        if !syn.trim().is_empty() {
            mem.synopsis = syn.trim().to_string();
        }
    }
    if let Some(chars) = v["characters"].as_array() {
        for c in chars {
            let name = c["name"].as_str().unwrap_or("").trim().to_string();
            if name.is_empty() {
                continue;
            }
            let desc = c["description"].as_str().unwrap_or("").to_string();
            let style = c["speech_style"].as_str().unwrap_or("").to_string();
            if let Some(e) = mem.characters.iter_mut().find(|x| x.name.eq_ignore_ascii_case(&name)) {
                if !desc.is_empty() { e.description = desc; }
                if !style.is_empty() { e.speech_style = style; }
            } else {
                mem.characters.push(Character { name, description: desc, speech_style: style });
            }
        }
    }
    if let Some(map) = v["speaker_names"].as_object() {
        for c in ep.cues.iter_mut() {
            if let Some(name) = map.get(&c.speaker).and_then(|x| x.as_str()) {
                if !name.trim().is_empty() && c.speaker_guess.is_empty() {
                    c.speaker_guess = name.trim().to_string();
                }
            }
        }
    }
    if let Some(g) = v["glossary"].as_array() {
        let terms = g
            .iter()
            .filter_map(|t| {
                let term = t["term"].as_str()?.trim().to_string();
                (!term.is_empty()).then(|| Term {
                    term,
                    meaning: t["meaning"].as_str().unwrap_or("").to_string(),
                    example: t["example"].as_str().unwrap_or("").to_string(),
                    kind: t["kind"].as_str().unwrap_or("").to_string(),
                    info: None,
                })
            })
            .collect();
        merge_terms(mem, terms);
    }
    Ok(())
}

/// Speaker-name suggestions from the memory update, returned for the UI.
pub fn speaker_suggestions(ep: &Episode) -> Vec<(String, String, usize)> {
    use std::collections::HashMap;
    let mut votes: HashMap<String, HashMap<String, usize>> = HashMap::new();
    for c in &ep.cues {
        if c.speaker.is_empty() || c.speaker_guess.is_empty() {
            continue;
        }
        *votes.entry(c.speaker.clone()).or_default().entry(c.speaker_guess.clone()).or_default() += 1;
    }
    let mut out: Vec<(String, String, usize)> = votes
        .into_iter()
        .filter_map(|(spk, m)| m.into_iter().max_by_key(|(_, n)| *n).map(|(name, n)| (spk, name, n)))
        .collect();
    out.sort();
    out
}
