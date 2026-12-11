//! Per-character vocabulary: most frequent words and expressions.

use crate::series::Episode;
use std::collections::HashMap;

const STOP: &str = "a al algo algún alguna algunas alguno algunos ante antes aquel aquella aquí así aun aunque bien cada como con contra cual cuando de del desde donde dos e el él ella ellas ello ellos en entre era eran eres es esa esas ese eso esos esta está están estar estas este esto estos estoy fue fueron ha había han has hay he hemos hace hacer la las le les lo los más me mi mí mis mucho muy nada ni no nos nosotros o os otra otro para pero poco por porque que qué quien se sea ser si sí sido sin sobre son su sus también tan te tener tengo ti tiene tienen todo todos tu tú tus un una uno unos unas usted ustedes va vamos voy y ya yo estás estaba eh ah oh ay mm hm";

/// Chilean words worth highlighting.
pub const CHILENISMOS: &[&str] = &[
    "po", "cachai", "cachái", "weón", "weona", "huevón", "hueón", "wn", "al tiro", "fome", "bacán", "pololo", "polola", "pololear",
    "carrete", "carretear", "luca", "lucas", "pega", "flaite", "cuático", "cuática", "la raja", "pucha", "cabros", "cabro",
    "guagua", "altiro", "sipo", "nopo", "ya po", "pucha", "copete", "taco", "fondo", "caleta", "chela", "piola", "pituto",
    "cototo", "condoro", "gallo", "galla", "mina", "pinche", "pasarlo chancho", "chato", "chata", "harto", "harta", "brígido",
    "brigido", "funar", "cahuín", "sapear", "sapo", "cuea", "conchetumare", "ctm", "weá", "wea", "weás", "aweonao",
];

pub struct SpeakerStats {
    pub speaker: String,
    pub lines: usize,
    pub words: usize,
    pub top: Vec<(String, usize)>,
    pub bigrams: Vec<(String, usize)>,
    pub chilean: Vec<(String, usize)>,
}

fn tokens(s: &str) -> Vec<String> {
    s.split(|c: char| !(c.is_alphanumeric() || c == '\''))
        .filter(|w| !w.is_empty())
        .map(|w| w.to_lowercase())
        .collect()
}

pub fn compute(episodes: &[&Episode], top_n: usize) -> Vec<SpeakerStats> {
    let stop: std::collections::HashSet<&str> = STOP.split_whitespace().collect();
    struct Acc {
        lines: usize,
        words: usize,
        uni: HashMap<String, usize>,
        bi: HashMap<String, usize>,
        chi: HashMap<String, usize>,
    }
    let mut by: HashMap<String, Acc> = HashMap::new();
    for ep in episodes {
        for c in &ep.cues {
            let spk = if c.speaker.is_empty() { "(unknown)".to_string() } else { c.speaker.clone() };
            let a = by.entry(spk).or_insert_with(|| Acc { lines: 0, words: 0, uni: HashMap::new(), bi: HashMap::new(), chi: HashMap::new() });
            a.lines += 1;
            let t = tokens(&c.text);
            a.words += t.len();
            for w in &t {
                if w.chars().count() > 2 && !stop.contains(w.as_str()) && !w.chars().all(|c| c.is_numeric()) {
                    *a.uni.entry(w.clone()).or_default() += 1;
                }
            }
            for p in t.windows(2) {
                if !(stop.contains(p[0].as_str()) && stop.contains(p[1].as_str())) {
                    *a.bi.entry(format!("{} {}", p[0], p[1])).or_default() += 1;
                }
            }
            let low = format!(" {} ", t.join(" "));
            for ch in CHILENISMOS {
                let n = low.matches(&format!(" {ch} ")).count();
                if n > 0 {
                    *a.chi.entry(ch.to_string()).or_default() += n;
                }
            }
        }
    }
    let top = |m: HashMap<String, usize>, n: usize, min: usize| {
        let mut v: Vec<(String, usize)> = m.into_iter().filter(|(_, c)| *c >= min).collect();
        v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        v.truncate(n);
        v
    };
    let mut out: Vec<SpeakerStats> = by
        .into_iter()
        .map(|(speaker, a)| SpeakerStats {
            speaker,
            lines: a.lines,
            words: a.words,
            top: top(a.uni, top_n, 1),
            bigrams: top(a.bi, top_n / 2, 2),
            chilean: top(a.chi, 30, 1),
        })
        .collect();
    out.sort_by(|a, b| b.words.cmp(&a.words));
    out
}

pub fn to_csv(stats: &[SpeakerStats]) -> String {
    let mut s = String::from("speaker,kind,expression,count\n");
    for st in stats {
        for (w, n) in &st.top {
            s.push_str(&format!("\"{}\",word,\"{}\",{}\n", st.speaker, w, n));
        }
        for (w, n) in &st.bigrams {
            s.push_str(&format!("\"{}\",phrase,\"{}\",{}\n", st.speaker, w, n));
        }
        for (w, n) in &st.chilean {
            s.push_str(&format!("\"{}\",chilenismo,\"{}\",{}\n", st.speaker, w, n));
        }
    }
    s
}
