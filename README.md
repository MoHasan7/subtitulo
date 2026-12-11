# Subtítulo

A lightweight Windows app (Rust + egui) for watching Chilean series: offline Spanish
transcription, speaker detection, context-aware AI translation with a growing story
memory, and per-character vocabulary stats.

برنامه‌ی سبک ویندوز (Rust) برای سریال‌های شیلیایی: ترنسکرایب آفلاین اسپانیایی، تشخیص گوینده،
ترجمه‌ی کانتکس‌محور با هوش مصنوعی و حافظه‌ی داستان، و آمار کلمات هر کاراکتر.

---

## How it works / روند کار

1. **Series**: create one per show. Everything (episodes, audio, memory) lives in it.
2. **Add episodes**: drag video, audio or `.srt` files onto the window (several at once = queue).
3. **Audio**: ffmpeg extracts 16 kHz mono **Opus at 24 kbps** (~10 MB per hour, transparent for speech),
   kept in the series folder.
4. **Speakers** (offline, sherpa-onnx + pyannote): each voice gets a label S1, S2…
   Name them once in the *Speakers* tab (or accept the AI's guess).
5. **Transcription** (offline, whisper.cpp): Spanish forced, VAD skips silence/music, and the
   prompt is biased with character names and Chilean slang the series memory has learned.
6. **Translation** (online, your API keys): 30 lines per request with the previous lines,
   the next lines, the story so far, characters and glossary. Each line can get a 💡 note
   explaining slang. Progress is saved per chunk; stop and continue any time.
7. **Story memory**: after each episode the AI writes a summary, updates the synopsis,
   characters (who they are, how they talk) and the Chilean glossary. Everything is editable
   and is sent with the next episode's translation.
8. **Vocabulary**: per character (whole series or one episode): most used words, repeated
   phrases, and Chilean slang counts. CSV export.
9. **Export**: Spanish SRT, Spanish SRT with `[Speaker]`, translation SRT, bilingual SRT,
   and a Markdown file of all slang notes. Re-importing an `.srt` keeps `[Speaker]` labels.

## AI providers & rotation / چرخش API

Settings → AI providers. Supported:

- **OpenAI-compatible** (OpenAI, OpenRouter, DeepSeek, Groq, Together, Mistral, xAI, any third-party
  proxy, local Ollama / LM Studio — just change Base URL + model)
- **Google Gemini** (native API)
- **Anthropic Claude** (native API)

Put several keys per provider (one per line). Keys are tried top to bottom:

- quota/billing exhausted, invalid key (401/402/403, daily-quota 429) → key disabled for the session, next one used
- rate limit (429) → key paused 60 s, next one used
- network/5xx → retried on another key

*Failover* stays on one key until it fails; *Rotate every request* spreads the load.
Keys are stored in plain text in `%APPDATA%\Subtitulo\data\settings.json`.

## Models (downloaded inside the app)

| Model | Size | Use |
|---|---|---|
| **Parakeet TDT 0.6B v3 (int8)** | 670 MB | **Default engine.** Fast on CPU, ~2 GB RAM |
| Silero VAD (ONNX) | 0.6 MB | Cuts audio into sentences for Parakeet |
| Whisper Large v3 Turbo / Medium / Small (ggml) | 190–574 MB | Optional second engine |
| Silero VAD (ggml) | 0.9 MB | For Whisper |
| Pyannote segmentation 3.0 + 3D-Speaker ERes2Net | 46 MB | Speaker detection |
| Hy-MT3 1.8B Q4 (GGUF) | ≈1.2 GB | Optional offline translator, used only when no online key is left |

## Laptop-friendly mode / حالت کم‌فشار

- **Eco profile** (default on 4-core laptops): 2–3 CPU threads, a rest after every 30 s piece
  (40% of the work time), *below normal* Windows priority, GPU off.
- **Pause / Resume / Stop**: Pause frees the CPU at once; Stop saves progress and
  *Continue transcription* picks up where it stopped. Subtitles appear live while it works.
- First start detects CPU threads and RAM and picks the profile automatically.
- Offline translation runs `llama/llama-server.exe` on the CPU only, starts on demand and is
  closed right after the job.

Measured in the dev sandbox (2 ARM cores): Parakeet ≈ 8–10× real time with 2 threads, peak RAM ≈ 1.9 GB.

## Getting the .exe / ساخت فایل اجرایی

### Easiest: GitHub builds it for you
1. Create a GitHub repo and upload this folder.
2. Actions → *Build Windows* → *Run workflow*.
3. Download `Subtitulo-gpu-vulkan.zip` (or `-cpu`) from the run's artifacts. It contains
   `Subtitulo.exe`, `ffmpeg.exe` and the needed DLLs. Unzip and run.

### Build locally
Requirements: Rust (rustup, MSVC toolchain), Visual Studio Build Tools (C++), CMake, LLVM (for bindgen),
and for GPU the Vulkan SDK.

```powershell
# CPU build
cargo build --release
# GPU build (Vulkan)
cargo build --release --features vulkan
# NVIDIA CUDA instead (needs CUDA toolkit)
cargo build --release --features cuda
```

Copy `target\release\subtitulo.exe`, all `*.dll` from `target\release`, and an `ffmpeg.exe`
into one folder.

## Data folder / پوشه‌ی داده

No installer. Unzip the release anywhere (e.g. `D:\Subtitulo`) and run `Subtitulo.exe`.
Everything (models, compressed audio, episodes, settings, temp files) goes to a `data` folder
next to the exe, so nothing large lands on drive C:. **Settings → Storage → Move to another folder…**
moves it anywhere later (the path is remembered in `data-location.txt` next to the exe).

## Before you start: PC check

The Episode screen shows whether now is a good time: CPU load from other programs, free RAM,
battery/charger and free disk space, plus an estimate of how long the episode will take
(learned from your own previous runs). On battery below 25% a running job pauses itself.

## License
App code: MIT. Bundled font Vazirmatn: SIL OFL 1.1 (`assets/OFL.txt`).
