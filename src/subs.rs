//! Subtitle cues and SRT reading / writing.

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Cue {
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
    /// Diarization label (e.g. "S1") or a character name once renamed.
    pub speaker: String,
    /// Character the AI thinks is speaking, from story context.
    pub speaker_guess: String,
    pub translation: String,
    /// Explanation of slang / idioms in this line.
    pub note: String,
}

pub fn fmt_ts(ms: i64) -> String {
    let ms = ms.max(0);
    let h = ms / 3_600_000;
    let m = (ms / 60_000) % 60;
    let s = (ms / 1000) % 60;
    let r = ms % 1000;
    format!("{h:02}:{m:02}:{s:02},{r:03}")
}

pub fn fmt_short(ms: i64) -> String {
    let ms = ms.max(0);
    let h = ms / 3_600_000;
    let m = (ms / 60_000) % 60;
    let s = (ms / 1000) % 60;
    if h > 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m:02}:{s:02}")
    }
}

fn parse_ts(s: &str) -> Option<i64> {
    let s = s.trim().replace('.', ",");
    let (hms, ms) = s.split_once(',').unwrap_or((&s, "0"));
    let p: Vec<&str> = hms.split(':').collect();
    if p.len() != 3 {
        return None;
    }
    let h: i64 = p[0].trim().parse().ok()?;
    let m: i64 = p[1].trim().parse().ok()?;
    let sec: i64 = p[2].trim().parse().ok()?;
    let ms: i64 = ms.trim().chars().take(3).collect::<String>().parse().ok()?;
    Some(((h * 60 + m) * 60 + sec) * 1000 + ms)
}

pub fn parse_srt(src: &str) -> Vec<Cue> {
    let src = src.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    let mut out = Vec::new();
    for block in src.split("\n\n") {
        let lines: Vec<&str> = block.lines().filter(|l| !l.trim().is_empty()).collect();
        let Some(ti) = lines.iter().position(|l| l.contains("-->")) else { continue };
        let Some((a, b)) = lines[ti].split_once("-->") else { continue };
        let (Some(start), Some(end)) = (parse_ts(a), parse_ts(b.split_whitespace().next().unwrap_or(""))) else {
            continue;
        };
        let mut text = lines[ti + 1..].join(" ");
        let mut speaker = String::new();
        // Accept our own "[Name] text" convention on re-import.
        if text.starts_with('[') {
            if let Some(close) = text.find(']') {
                speaker = text[1..close].to_string();
                text = text[close + 1..].trim().to_string();
            }
        }
        out.push(Cue { start_ms: start, end_ms: end, text: strip_tags(&text), speaker, ..Default::default() });
    }
    out
}

fn strip_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' if in_tag => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SrtKind {
    Spanish,
    Translation,
    Bilingual,
}

pub fn write_srt(cues: &[Cue], kind: SrtKind, with_speaker: bool) -> String {
    let mut s = String::new();
    for (i, c) in cues.iter().enumerate() {
        let spk = if with_speaker && !c.speaker.is_empty() { format!("[{}] ", c.speaker) } else { String::new() };
        let body = match kind {
            SrtKind::Spanish => format!("{spk}{}", c.text),
            SrtKind::Translation => {
                // RLE … PDF keeps punctuation on the right side in most players.
                if c.translation.is_empty() { c.text.clone() } else { format!("\u{202B}{}\u{202C}", c.translation) }
            }
            SrtKind::Bilingual => {
                if c.translation.is_empty() {
                    format!("{spk}{}", c.text)
                } else {
                    format!("{spk}{}\n\u{202B}{}\u{202C}", c.text, c.translation)
                }
            }
        };
        s.push_str(&format!("{}\n{} --> {}\n{}\n\n", i + 1, fmt_ts(c.start_ms), fmt_ts(c.end_ms), body));
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn roundtrip() {
        let cues = vec![Cue { start_ms: 1500, end_ms: 3200, text: "¿Cachai, weón?".into(), ..Default::default() }];
        let s = write_srt(&cues, SrtKind::Spanish, false);
        let back = parse_srt(&s);
        assert_eq!(back.len(), 1);
        assert_eq!(back[0].start_ms, 1500);
        assert_eq!(back[0].text, "¿Cachai, weón?");
    }
}
