#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod asr;
mod config;
mod diar;
mod hw;
mod llm;
mod local;
mod lookup;
mod media;
mod net;
mod rtl;
mod series;
mod stats;
mod subs;
mod translate;
mod worker;

use eframe::egui;
use std::sync::Arc;

fn setup_look(ctx: &egui::Context) {
    // Vazirmatn as fallback so Persian renders (Latin keeps egui's default font).
    let mut fonts = egui::FontDefinitions::default();
    fonts.font_data.insert(
        "vazirmatn".to_owned(),
        Arc::new(egui::FontData::from_static(include_bytes!("../assets/Vazirmatn-Regular.ttf"))),
    );
    for fam in [egui::FontFamily::Proportional, egui::FontFamily::Monospace] {
        fonts.families.entry(fam).or_default().push("vazirmatn".to_owned());
    }
    ctx.set_fonts(fonts);

    // Always dark: on Windows in light mode egui would otherwise switch to its light theme.
    ctx.set_theme(egui::ThemePreference::Dark);
    let mut v = egui::Visuals::dark();
    v.panel_fill = egui::Color32::from_rgb(17, 20, 26);
    v.window_fill = egui::Color32::from_rgb(22, 26, 33);
    v.faint_bg_color = egui::Color32::from_rgb(26, 31, 40);
    v.extreme_bg_color = egui::Color32::from_rgb(12, 14, 19);
    v.selection.bg_fill = app::ACCENT.gamma_multiply(0.35);
    v.selection.stroke = egui::Stroke::new(1.0, app::ACCENT);
    v.hyperlink_color = app::ACCENT;
    for w in [&mut v.widgets.inactive, &mut v.widgets.hovered, &mut v.widgets.active, &mut v.widgets.open, &mut v.widgets.noninteractive] {
        w.corner_radius = egui::CornerRadius::same(6);
    }
    v.widgets.inactive.weak_bg_fill = egui::Color32::from_rgb(34, 40, 51);
    v.widgets.hovered.weak_bg_fill = egui::Color32::from_rgb(44, 52, 66);
    v.window_corner_radius = egui::CornerRadius::same(10);
    ctx.set_visuals(v);
    ctx.all_styles_mut(|s| {
        s.spacing.item_spacing = egui::vec2(8.0, 6.0);
        s.spacing.button_padding = egui::vec2(10.0, 5.0);
        s.text_styles.insert(egui::TextStyle::Body, egui::FontId::proportional(14.0));
        s.text_styles.insert(egui::TextStyle::Button, egui::FontId::proportional(14.0));
        s.text_styles.insert(egui::TextStyle::Heading, egui::FontId::proportional(20.0));
    });
}

/// Headless test: `subtitulo --cli <media> [whisper] [threads] [rest%]`
/// (env: SUBTITULO_PARAKEET, SUBTITULO_SILERO, SUBTITULO_MODEL)
fn cli(args: &[String]) {
    use std::sync::atomic::AtomicBool;
    let media_path = std::path::PathBuf::from(&args[2]);
    let mut s = config::Settings::default(); s.beam = false; s.blank_penalty = std::env::var("SUBTITULO_BP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    s.engine = if args.get(3).map(|a| a == "whisper").unwrap_or(false) { config::Engine::Whisper } else { config::Engine::Parakeet };
    s.threads = args.get(4).and_then(|a| a.parse().ok()).unwrap_or(2);
    s.rest_pct = args.get(5).and_then(|a| a.parse().ok()).unwrap_or(0);
    s.parakeet_dir = std::env::var("SUBTITULO_PARAKEET").unwrap_or_default();
    s.silero_onnx = std::env::var("SUBTITULO_SILERO").unwrap_or_default();
    s.whisper_model = std::env::var("SUBTITULO_MODEL").unwrap_or_default();
    s.use_gpu = false;
    let ff = media::find_ffmpeg("").expect("ffmpeg");
    let samples = media::decode_pcm(&ff, &media_path).expect("decode");
    let t0 = std::time::Instant::now();
    let mut all = Vec::new();
    let r = asr::transcribe(asr::AsrJob {
        settings: &s,
        samples: &samples,
        start_ms: 0,
        prompt: String::new(),
        cancel: Arc::new(AtomicBool::new(false)),
        pause: Arc::new(AtomicBool::new(false)),
        on_chunk: Box::new(|c, done, f| {
            eprintln!("chunk: +{} cues, done {done} ms ({:.0}%)", c.len(), f * 100.0);
            all.extend(c)
        }),
        on_progress: Arc::new(|_| {}),
    });
    let secs = t0.elapsed().as_secs_f32();
    let audio = samples.len() as f32 / 16000.0;
    eprintln!("result: {r:?}; {audio:.0}s audio in {secs:.1}s = {:.2}x realtime", audio / secs);
    print!("{}", subs::write_srt(&all, subs::SrtKind::Spanish, false));
}

fn main() -> eframe::Result {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 2 && args[1] == "--wiktionary" {
        for (l, g) in lookup::wiktionary(&args[2]) {
            println!("[{}] {}", l.join(", "), g);
        }
        for e in lookup::tatoeba(&args[2], 0) {
            println!("TATOEBA {} ({})", e.es, e.source);
        }
        return Ok(());
    }
    if args.len() > 2 && args[1] == "--cli" {
        cli(&args);
        return Ok(());
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Subtítulo — Chilean Spanish transcriber & translator")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([900.0, 560.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "Subtitulo",
        options,
        Box::new(|cc| {
            setup_look(&cc.egui_ctx);
            Ok(Box::new(app::App::new(cc)))
        }),
    )
}
