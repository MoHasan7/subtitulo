//! egui draws text left-to-right without Arabic-script shaping, so Persian text is
//! reshaped (joined letter forms) and reordered visually before display.

use unicode_bidi::BidiInfo;

pub fn has_rtl(s: &str) -> bool {
    s.chars().any(|c| matches!(c as u32, 0x0590..=0x08FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF))
}

/// Visual form of one line.
pub fn visual(s: &str) -> String {
    if !has_rtl(s) {
        return s.to_string();
    }
    let shaped = ar_reshaper::reshape_line(s);
    let info = BidiInfo::new(&shaped, None);
    let mut out = String::new();
    for para in &info.paragraphs {
        let line = para.range.clone();
        out.push_str(&info.reorder_line(para, line));
    }
    out.replace(['\u{202B}', '\u{202C}'], "")
}

/// Visual form wrapped to roughly `max_chars` per line (wrap before reordering
/// so each line reads right-to-left and lines go top-to-bottom).
pub fn visual_wrapped(s: &str, max_chars: usize) -> String {
    if !has_rtl(s) {
        return s.to_string();
    }
    let mut lines: Vec<String> = Vec::new();
    for para in s.lines() {
        let mut cur = String::new();
        for w in para.split_whitespace() {
            if !cur.is_empty() && cur.chars().count() + w.chars().count() + 1 > max_chars {
                lines.push(std::mem::take(&mut cur));
            }
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(w);
        }
        lines.push(cur);
    }
    lines.iter().map(|l| visual(l)).collect::<Vec<_>>().join("\n")
}
