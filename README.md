# PodGen v2.1 — OmniVoice AI Podcast Generator

**PodGen** converts multi-speaker podcast scripts into broadcast-mastered audio episodes (`WAV`, `FLAC`, `OGG`, `MP3`, `M4A`, `OPUS`) powered by **[`k2-fsa/OmniVoice`](https://github.com/k2-fsa/OmniVoice)** and a pure-NumPy/SciPy float32 audio mastering engine.

> **Breaking Change in v2.0.0:** PodGen v2.0 replaces the legacy `pydub`/ElevenLabs/Coqui/Bark/macOS-`say` architecture with a modern `src/podgen/` package (`requires-python >= 3.10`, tested on Python 3.10–3.13), subcommand CLI (`generate`, `validate`, `voices`, `voice-create`, `cache`, `doctor`, `qc`, `schema`), two-level content-addressed caching, and ITU-R BS.1770-4 / EBU R128 loudness mastering.

---

## Key Features

- **Multi-Provider Synthesis (OmniVoice + Commercial-Safe OpenAI-Compatible HTTP + `fake`):** Supports `omnivoice` (Voice Design with 17 built-in presets, Zero-Shot Cloning `clone:<audio>`, and locked `.pt` profiles), a zero-dependency commercial-safe `openai` HTTP provider (OpenAI Speech API & OpenAI-compatible servers like Kokoro-FastAPI, Chatterbox, Speaches, vLLM-Omni), plus a deterministic zero-ML `fake` provider for CI and dry runs.
- **Anchor-and-Clone Speaker Locking:** Automatically locks each speaker's timbre on a clean, language-native anchor turn (`VoiceClonePrompt`) so multi-turn episodes stay consistent even across mid-script `@lang` switches.
- **Iterative Direction Workflow (v2.1):** Preview exact turn ranges (`--turns 12-18`, `--turns 1,3-5`) or single chapters (`--chapter "Deep Dive"` / `--chapter 2`) while preserving full-script speaker anchors and cache keys, re-roll individual turn prosody via `@seed <int|reset>` or `--turn-seed <TURN>=<SEED>`, and control pronunciation with `pronunciations:` frontmatter or `--lexicon <file>` (`podgen validate --preview-tts`) without altering transcripts or show notes.
- **Opt-In Parallel Turn Synthesis (`--jobs N` / `PODGEN_JOBS`):** Synthesize dialogue turns on up to 32 worker threads (default `1`, i.e. the unchanged sequential path) for providers that declare concurrent-synthesis support (`openai` and `fake`; not `omnivoice`, which falls back to sequential with a warning). Workers = `min(jobs, cache-miss turns)`; voice preparation stays sequential, cache hits never reach the provider, and turn order, transcripts, chapter timings, and `--on-error` semantics are identical to a sequential run.
- **Broadcast Float32 DSP, EBU R128 QC & Pre-Cache Anomaly Guard:** In-house ITU-R BS.1770-4 / EBU R128 loudness metering (`-19 LUFS` mono speech-only, `-16 LUFS` stereo with music/SFX), single-pass 4× oversampled `-1.0 dBTP` true-peak limiting, non-clashing intro/background/outro ducking, pre-cache neural TTS anomaly detection with automatic seed-stepped retries (`--qc-retry`), and broadcast QC reports (`podgen qc`, `--qc-profile`, `--qc-report`, `--qc-strict`).
- **Rich Multi-Format Scripts, Transcripts, Show Notes & JSON Schemas:** Plain-text/Markdown (with optional YAML frontmatter), YAML, and lossless round-trip JSON scripts with `@chapter`, `@pause`, `@sfx`, `@speed`, `@lang`, `@seed`, inline `[laughter]`/`[sigh]`/CMU phoneme tags, sample-accurate transcripts (`--transcript vtt,srt,json,md`), Markdown show notes (`--show-notes`), and Draft 2020-12 JSON Schemas (`podgen schema script|voices|result|lexicon`).
- **Automation-First CLI & Diagnostics:** Run via `podgen` or `python -m podgen`, with zero-model-load execution planning (`--dry-run`), structured machine-readable JSON output (`--json`), configurable stderr progress (`--progress bar|lines|jsonl|none`), environment diagnostics (`podgen doctor`), and two-level `.podgen_cache/` inspection/clearing (`podgen cache`).
- **Permissive Core Dependencies:** Only 6 MIT/BSD runtime dependencies (`click`, `numpy`, `scipy`, `soundfile`, `pyyaml`, `python-dotenv`). `WAV`, `FLAC`, and `OGG` work natively without `ffmpeg`.

---

## Installation

### Core Package (Pure CPU Audio Engine + `fake` Provider)

Using [`uv`](https://docs.astral.sh/uv/) (recommended):

```bash
git clone https://github.com/sandeepkv93/podgen.git
cd podgen
uv sync
```

Or using `pip`:

```bash
git clone https://github.com/sandeepkv93/podgen.git
cd podgen
pip install -e .
```

### Installing OmniVoice & Text Normalization

PodGen keeps PyTorch and OmniVoice optional so CLI inspection (`podgen --help`, `podgen validate`, `podgen voices`) and testing remain lightweight:

```bash
# Install OmniVoice TTS support (downloads PyTorch + omnivoice>=0.2.1)
uv sync --extra omnivoice
# or with pip:
pip install "podgen[omnivoice]"

# Optional: English/Chinese text normalization (WeTextProcessing / tn)
uv sync --extra tn
# or with pip:
pip install "podgen[tn]"
```

- **PyTorch Accelerator Note:** Install the PyTorch build matching your CUDA/XPU/MPS/CPU environment (see [pytorch.org](https://pytorch.org/get-started/locally/)) if you need GPU acceleration.
- **macOS Apple Silicon (`arm64`) `podgen[tn]` Note:** `WeTextProcessing` depends on `pynini`, which frequently requires conda-forge wheels on `arm64`:
  ```bash
  conda install -c conda-forge pynini
  pip install "podgen[tn]"
  ```

### Optional FFmpeg (MP3 / M4A / OPUS Export & Embedded FLAC/OGG Chapters)

`WAV`, `FLAC`, and `OGG` export natively via `soundfile` with zero external binaries. Install `ffmpeg` to enable `.mp3`, `.m4a`, `.opus` export and embedded Vorbis chapter markers in `.flac`/`.ogg`:

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install ffmpeg

# macOS
brew install ffmpeg

# Windows
winget install Gyan.FFmpeg
```

---

## Quick Start

### 1. Dry Run Instantly with the Built-In `fake` Provider

`example_script.txt` works out of the box with zero external audio files:

```bash
uv run podgen validate example_script.txt
uv run podgen generate example_script.txt --provider fake -o episode.wav
```

### 2. Generate Real Speech with OmniVoice

```bash
uv run podgen generate example_script.txt \
  --provider omnivoice \
  --voice "Alex=host_male" \
  --voice "Ben=deep_male" \
  -o episode.mp3
```

---

## Voice Modes & Closed-Vocabulary Voice Design

Map speakers via YAML frontmatter (`voices:`), `--voices cast.yaml`, or repeatable `--voice "<Speaker>=<spec>"` flags:

| Mode | `--voice` Syntax | Description |
|---|---|---|
| **Preset** | `Alex=host_male` or `Alex=preset:host_male` | Selects one of the 17 validated built-in presets. |
| **Design** | `Alex=design:male, middle-aged, low pitch, british accent` | Custom closed-vocabulary attributes validated pre-load. |
| **Clone** | `Ben=clone:ben_ref.wav` or `Ben=clone:ben_ref.wav\|ref_text=Hello world.` | Clones voice from a clean 3–10 s reference clip (`<= 30s` with `ref_text`). |
| **Profile** | `Alex=profile:voices/Alex.pt` | Loads a pre-saved locked `.pt` profile directly. |
| **Auto** | `Alex=auto` (or omit speaker) | Deterministically cycles through EN or language-neutral presets. |

### Exact Closed-Vocabulary Voice Design Table

`k2-fsa/OmniVoice` uses a **strict closed vocabulary** (open-ended adjectives like `"warm"`, `"calm"`, or `"adult"` are rejected pre-load with close-match suggestions). Use at most one token per category, and never mix an English accent with a Chinese dialect:

| Category | English Tokens | Chinese Tokens |
|---|---|---|
| **Gender** | `male`, `female` | `男`, `女` |
| **Age** | `child`, `teenager`, `young adult`, `middle-aged`, `elderly` | `儿童`, `少年`, `青年`, `中年`, `老年` |
| **Pitch** | `very low pitch`, `low pitch`, `moderate pitch`, `high pitch`, `very high pitch` | `极低音调`, `低音调`, `中音调`, `高音调`, `极高音调` |
| **Style** | `whisper` | `耳语` |
| **Accent (EN-only, 10)** | `american accent`, `british accent`, `australian accent`, `chinese accent`, `canadian accent`, `indian accent`, `korean accent`, `portuguese accent`, `russian accent`, `japanese accent` | *(none)* |
| **Dialect (ZH-only, 12)** | *(none)* | `河南话`, `陕西话`, `四川话`, `贵州话`, `云南话`, `桂林话`, `济南话`, `石家庄话`, `甘肃话`, `宁夏话`, `青岛话`, `东北话` |

### 17 Built-In Presets

- **English Auto-Cycle (8):** `host_male`, `cohost_female`, `deep_male`, `bright_female`, `australian_male`, `canadian_female`, `elder_narrator`, `indian_host`
- **Language-Neutral Auto-Cycle (6, accent-free for non-EN scripts):** `neutral_male_1`, `neutral_female_1`, `neutral_male_2`, `neutral_female_2`, `neutral_male_3`, `neutral_female_3`
- **Specialty (3):** `whisper_female`, `zh_male`, `zh_female`

Inspect live providers, presets, and closed-vocabulary tokens anytime with:

```bash
uv run podgen voices
uv run podgen voices --json
```

---

## Script Formats & Directives

PodGen parses `.txt`, `.md` (with optional `--- ... ---` YAML frontmatter), `.yaml`/`.yml`, and lossless `.json` scripts.

### Plain-Text / Markdown + YAML Frontmatter

```markdown
---
title: "Systems Engineering Deep Dive"
show: "PodGen Radio"
author: "Alex & Ben"
language: "en"
target_lufs: -16.0
speed: 1.0
pause_scale: 1.0
denoise: true
pronunciations:
  Kubernetes: "koo-ber-net-eez"
  bass: "[B EY1 S]"
voices:
  Alex:
    mode: design
    preset: host_male
  Ben:
    mode: clone
    ref_audio: refs/ben.wav
    ref_text: "Good afternoon everyone, welcome back to the show."
---
@chapter Introduction
Alex: Welcome back to PodGen Radio! [laughter] Today we are exploring Kubernetes audio pipelines.
  Note: indent continuation lines (such as "Note:") by 2+ spaces so they stay
  attached to Alex instead of being parsed as a new speaker label.

@pause 750ms
@sfx assets/chime.wav gain=-8.0 mode=insert

@speed 1.15
@lang es
@seed 99
Ben: Hola amigos, bienvenidos al episodio de hoy.
@seed reset
@speed reset
@lang reset
```

### Supported Directives & Inline Tags

- **Chapters:** `@chapter <Title>` or legacy `Segment <N>: <Title>`
- **Pauses:** `@pause <float>[s|ms]` (`0 < duration <= 30.0s`, exact duration unscaled by `--pause-scale`)
- **Sound Effects:** `@sfx <path> [gain=<dB>] [mode=insert|overlay]` (`gain` in `[-60.0, 12.0]` dB relative to `target_lufs`; `insert` reserves a timeline slot with `0.25s * pause_scale` neighbor gaps, `overlay` mixes at the next turn start or cursor)
- **Sticky Speed / Language / Seed:** `@speed <0.25..4.0|reset>`, `@lang <code_or_name|reset>`, and `@seed <int >= 0|reset>` (re-roll individual turns without affecting other cached turns)
- **Pronunciation Lexicon:** Define `pronunciations:` in YAML frontmatter / structured metadata or pass `--lexicon lexicon.yaml` (`--lexicon` overrides frontmatter). Lexicon replacements apply strictly to TTS synthesis text (preserving existing `[...]` tags and keeping readable spelling in exported transcripts and show notes). Inspect transformed turns with `podgen validate <script> --lexicon lexicon.yaml --preview-tts`.
- **Comments:** Full-line `# ...` comments (note: Markdown `##` headers are treated as comments, use `@chapter` for chapters)
- **Inline Non-Verbal Tags (13):** `[laughter]`, `[sigh]`, `[confirmation-en]`, `[question-en]`, `[question-ah]`, `[question-oh]`, `[question-ei]`, `[question-yi]`, `[surprise-ah]`, `[surprise-oh]`, `[surprise-wa]`, `[surprise-yo]`, `[dissatisfaction-hnn]`
- **Inline CMU ARPAbet Phonemes:** e.g. `[B EY1 S]`
- **Short-Tag Caution:** Using a non-verbal tag like `[laughter]` in an utterance with `< 8` non-tag words (`< 16` CJK chars) emits a `NONVERBAL_SHORT_TURN` warning because OmniVoice can produce a low-frequency drone on very short tagged clips.

### Lossless YAML / JSON Export

```bash
uv run podgen validate episode.txt --export-json episode.json --strict
```

---

## Mastering, Mixing & Export

1. **Auto Audio Geometry (`--sample-rate auto`, `--channels auto`):** Speech-only episodes render at `24000 Hz` mono (`-19.0 LUFS` default). Adding any music or `@sfx` upgrades output to `44100 Hz` or `48000 Hz` stereo (`-16.0 LUFS` default).
2. **6-Stage Mastering Chain:** Channel-aware per-turn speech normalization (`-3.0103 dB` mono→stereo alignment) → speech-bus envelope compression → pre-mix LUFS re-alignment → non-clashing intro/background/outro music & `@sfx` mixing → final LUFS alignment → zero-phase centered 4× oversampled `-1.0 dBTP` true-peak limiter (`0`-sample latency).
3. **Speech-Bus Ducking:** Background music plays strictly between intro end and outro start (never clashing with intro/outro), ducking smoothly under active speech (`-18 dB` base offset, `-10 dB` ducking depth).
4. **Embedded Metadata & `--chapter-split`:** Exports embed episode metadata (`title`, `artist`, `album`, `comment`, `date`, `language`) and chapters (`ID3v2` `CHAP`/`CTOC` on MP3, QuickTime/MP4 chapters on M4A, Vorbis `CHAPTERxxx` comments on FLAC/OGG/OPUS). Passing `--chapter-split` also writes collision-proof `{stem}_{idx:02d}_{slug}.{ext}` chapter files (`00_opening` for pre-chapter turns, `01_episode` if no chapters exist).

---

## Caching, Slice Previews & Turn 1 Anchor Behavior

PodGen caches synthesized turns and locked voice prompts in `.podgen_cache/` (`turns/<sha256>.{wav,json}` and `prompts/<sha256>.{pt,json}`):

- **Identical Re-Runs:** 100% cache hits skip both model loading and synthesis (`0` TTS calls).
- **Slice Previews (`--turns`, `--chapter`):** Render a subset of turns (`--turns 12-18` or `--turns 1,3-5`) or a single chapter (`--chapter "Deep Dive"` or `--chapter 2`) while computing speaker anchors and cache keys on the full script first—so previewed turns warm and share the exact same cache as a full-episode render.
- **Single-Turn Re-Rolls (`--turn-seed`, `@seed`):** Pass `--turn-seed 7=99` (repeatable) or insert `@seed 99` / `@seed reset` in the script to re-synthesize only that turn with a new RNG seed while hitting cache for all other turns (including overriding Turn 1 without reusing its locked anchor clip).
- **Editing Turn 7 (or Later Turns):** Turns 1–6 hit cache while Turn 7 loads `<prompt_key>.pt` (or recovers the prompt from the cached Turn 1 WAV if `.pt` was deleted) and synthesizes only Turn 7 with the identical speaker timbre.
- **Editing Turn 1 (or Anchor Turn):** For `design`/`auto` speakers with `lock_voice=True`, Turn 1 is normally the speaker's Tier 1 voice anchor. Editing Turn 1 generates a new anchor and therefore busts downstream turn keys for that speaker.
- **Reusing Voices Across Episodes (`--save-voices-dir` / `voice-create`):** Export locked `.pt` profiles with `--save-voices-dir ./voices` (or `podgen voice-create -o alex.pt ...`) and reference them with `--voice "Alex=profile:voices/Alex.pt"` so every episode shares the exact same voice regardless of Turn 1 edits.
- **Bypass Caching:** Pass `--no-cache` or choose a custom directory with `--cache-dir /path/to/cache`.
- **Pruning (`podgen cache --prune`):** The cache otherwise grows unbounded. `podgen cache --prune --max-age-days 30 --max-size 5GiB` removes entries unused for more than 30 days, then evicts least-recently-used entries (oldest first, whole turn/prompt pairs) until the cache fits the budget; at least one of the two budgets is required. `--max-size` takes bytes or a number with a `B`/`KB`/`MB`/`GB`/`TB` (powers of 1000) or `KiB`/`MiB`/`GiB`/`TiB` (powers of 1024) suffix, case-insensitive. Recency is file mtime, which every validated cache hit refreshes (touch-on-hit), so it means *last used*; entries created before this feature keep their save-time mtime until their next hit. Prune also always removes orphaned halves of turn/prompt pairs and `.tmp_*` files older than one hour (fresher temp files may belong to an active run and are left alone). `--turns-only` / `--prompts-only` restrict pruning to one kind, and the size budget then applies to that kind only (the other kind's bytes neither count nor get evicted). `--dry-run` reports exactly what would be removed and deletes nothing; `--json` emits the full result. The same operation is available as `PodgenCache.prune(...)`.

---

## CLI & Python API Reference

All subcommands can be invoked as `podgen <command>` or `python -m podgen <command>`.

### Subcommands

| Command | Purpose |
|---|---|
| `podgen generate <SCRIPT> -o <OUT>` | Synthesize, mix, master, and export a podcast episode (`--provider omnivoice\|openai\|fake`, `--turns`, `--chapter`, `--turn-seed`, `--lexicon`, `--transcript`, `--show-notes`, `--dry-run`, `--json`, `--progress`, `--jobs`, `--qc-retry`, `--qc-profile`, `--qc-report`, `--qc-strict`). |
| `podgen validate <SCRIPT>` | Validate script syntax, assets, voice attributes, and inline tags (`--provider`, `--lexicon`, `--preview-tts`, `--strict`, `--export-json`, `--json`). |
| `podgen voices` | List available TTS providers (with commercial-safety & license metadata), 17 presets, and 6 closed-vocabulary categories (`--json`). |
| `podgen voice-create -o <OUT.pt>` | Create and save a reusable locked `.pt` voice profile (`--ref-audio`, `--design`, or `--preset`, optional `--audition <WAV>`, `--json`). |
| `podgen cache` | Inspect, clear or prune the `.podgen_cache/` turn and voice-prompt cache (`--clear`, `--prune` with `--max-age-days` / `--max-size` / `--dry-run`, `--turns-only`, `--prompts-only`, `--json`). |
| `podgen doctor` | Diagnose Python version, core/optional dependencies, accelerator, `ffmpeg`, provider availability, and cache writability (`--cache-dir`, `--json`). |
| `podgen qc <AUDIO_FILE>` | Evaluate an existing audio file against EBU R128 / podcast broadcast QC profiles (`--profile apple_podcasts\|ebu_r128\|mono_speech\|spotify`, `--json`). |
| `podgen schema <TARGET> [-o <FILE>]` | Emit Draft 2020-12 JSON Schema for `script`, `voices`, `result`, or `lexicon` to stdout or atomically to `-o <FILE>`. |

> **Migrating from v1:** Legacy root flags (`-s`, `--script`, `--speaker-map`, `--preview-voices`, `--export-json`) were removed in v2.0 and exit with code `2` and a migration hint.

### Configuration Precedence & `.env`

Precedence (highest → lowest):
1. Per-turn CLI overrides (`--turn-seed`) and inline directives (`@seed`, `@speed`, `@lang`)
2. Per-speaker `VoiceProfile` settings
3. Explicit CLI flags (`ParameterSource.COMMANDLINE` — omitted flags never override lower levels)
4. Script YAML frontmatter / plain-text header lines
5. Environment variables / `.env` (`PODGEN_PROVIDER`, `PODGEN_MODEL`, `PODGEN_DEVICE`, `PODGEN_DTYPE`, `PODGEN_LANGUAGE`, `PODGEN_SPEED`, `PODGEN_PAUSE_SCALE`, `PODGEN_TARGET_LUFS`, `PODGEN_NUM_STEP`, `PODGEN_JOBS`, `PODGEN_CACHE_DIR`)
6. Built-in defaults

> **Parallel synthesis (`--jobs N` / `PODGEN_JOBS`):** an execution knob, not an episode property, so it is **not** read from script frontmatter. It must be an integer in `[1, 32]` (default `1`); precedence is explicit `--jobs` flag (or `PipelineConfig(jobs=...)`) → `PODGEN_JOBS` → `1`. Parallelism only applies to providers whose capabilities declare `supports_concurrent_synthesis` (`openai`, `fake`); with `omnivoice` (or any provider that does not declare it) `--jobs > 1` logs a warning and runs sequentially (not an error). Effective workers are `min(jobs, number of turns that miss the cache)`. With `--on-error fail`, no new turns start after the first failure, in-flight turns finish, and the error from the lowest failed turn index is raised.

### Python API

`import podgen` has zero import-time side effects (no `print()`, no `.env` loading, and no `torch`, `omnivoice`, or `click` imports):

```python
from pathlib import Path
from podgen import (
    FakeTTSProvider,
    PipelineConfig,
    PodcastPipeline,
    VoiceProfile,
)

config = PipelineConfig(
    output_path=Path("episode.wav"),
    voices={
        "Alex": VoiceProfile(mode="design", preset="host_male"),
        "Ben": VoiceProfile(mode="design", instruct="male, middle-aged, low pitch, british accent"),
    },
    target_lufs=-19.0,
)

with FakeTTSProvider() as provider:
    pipeline = PodcastPipeline(config, provider=provider)
    result = pipeline.run(Path("example_script.txt"))
    print(f"Exported {result.output_path} ({result.duration_s:.2f}s, {result.integrated_lufs:.1f} LUFS)")
```

---

## Hardware & Offline Mode

- **Accelerators & Precision:** `--device auto` selects `cuda > xpu > mps > cpu`. `--dtype auto` uses `float16` on CUDA/XPU and `float32` on MPS/CPU (explicit `float16` on CPU is rejected pre-load to prevent NaN/crash issues).
- **GPU vs CPU Speed:** OmniVoice runs well above real-time on modern NVIDIA GPUs (`CUDA`, `float16`), whereas CPU inference (`float32`) is substantially slower (`>1×` real-time factor depending on core count and `--num-step`). Lower `--num-step` (e.g. `16–24`) for faster drafts.
- **Offline / Mirror Mode:** Pre-download `k2-fsa/OmniVoice` locally and pass `--model /path/to/local/OmniVoice` (or set `PODGEN_MODEL`), or configure `HF_ENDPOINT=https://hf-mirror.com` in `.env` / environment.

---

## Licensing & Responsible Use

PodGen's own code is MIT-licensed, while the default `OmniVoice` backend brings upstream model and tokenizer licenses that carry **non-commercial** and **usage-tier** restrictions. Review all four rows before deploying or distributing generated audio:

| Component | License | Commercial Use & Key Conditions |
|---|---|---|
| **PodGen** (`sandeepkv93/podgen`) | **MIT** | Permissive; commercial use allowed for PodGen source code. |
| **OmniVoice code** (`k2-fsa/OmniVoice`) | **Apache-2.0** | Permissive open-source library code. |
| **OmniVoice pretrained weights** (`huggingface.co/k2-fsa/OmniVoice`) | **CC-BY-NC** | **Non-commercial use only** (research/personal use; no commercial weights checkpoint is published). |
| **Bundled Audio Tokenizer** (`bosonai/higgs-audio-v2-tokenizer`) | **Boson Higgs Audio 2 Community License** | Attribution required; limited to ≤100,000 annual active users without an expanded license. |

### Voice Cloning Ethics & Consent Notice

- **Explicit Consent Only:** Never use `clone:` or `voice-create --ref-audio` to clone a real person's voice without their clear, informed consent.
- **No Impersonation or Deception:** Do not use generated audio for fraud, defamation, misleading political/news impersonation, or bypassing voice-biometric authentication.
- **Disclosure:** Clearly disclose synthetic or AI-generated voices to listeners in podcast metadata, show notes, or spoken intros.
