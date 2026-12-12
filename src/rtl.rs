//! egui 0.38 shapes and orders Persian text itself (HarfRust). Reshaping or
//! reordering it here reverses it a second time. Only bidi control chars are removed.

#[allow(dead_code)]
pub fn has_rtl(s: &str) -> bool {
    s.chars().any(|c| matches!(c as u32, 0x0590..=0x08FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF))
}

pub fn clean(s: &str) -> String {
    s.chars().filter(|c| !matches!(*c, '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' | '\u{200E}' | '\u{200F}')).collect()
}

pub fn visual(s: &str) -> String {
    clean(s)
}

pub fn visual_wrapped(s: &str, _max_chars: usize) -> String {
    clean(s)
}
